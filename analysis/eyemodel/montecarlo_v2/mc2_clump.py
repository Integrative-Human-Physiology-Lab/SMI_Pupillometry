"""Step (ii-c) of montecarlo_v2: Valentin's CLUMP model ("a bunch of lashes, clumped together, mostly pointing in one general direction...
with a good optimizer it can get those lumped lashes to look like what I see") as the PRIMARY representation of the dense regions.
Single detector strands stay where lashes are isolated.

A clump (CG hair practice; HAAR / Gaussian Haircut guide -> dense strands):
  guide    one smooth 3D lash (v1's clothoid: root on the lid-margin root curve, take-off, curl base / tip, yaw, length, root offsets)
  children N strands generated around it from FIXED per-child noise (so the clump parameters are differentiable):
           root spread along the margin sigma_s (mm), take-off / yaw spread sigma_a (deg), curl spread 0.5 sigma_a, length jitter
           exp(sigma_L n) (no imposed lengths), depth jitter 0.3 sigma_s; then CLUMPING toward the tip: P_i(t) += c t^2 (P_guide(t) - P_i(t))
  per clump: N (birth / death of children counts via the clump birth), sigma_s, sigma_a, sigma_L, c, darkness; width 0.09 mm (Valentin)
Losses (f531 only; the held-out frames are reported, never used to decide):
  photometric  pseudo-Huber on grey (sigma 4) over the lash band, sparkle masked, the 3D Unity-rig render (mc2_render: nvdiffrast tubes,
               MEASURED optics 81.7 mm / 0.5 mm / PSF 1.06) over the motion background (mc2_bgstack + mc2_bgclean)
  orientation  Gaussian Haircut's or_loss (utils/loss_utils.py, VERBATIM) between the rendered strand direction and GH's Gabor orientation
               map of f531 (calc_orients, mc2_orient.py), weighted by GH's own confidence, where a lash covers the pixel
  priors       weak ties of each guide to its start, curl up preferred (sagging allowed: log 0.05), Poisson count prior per third
Births / deaths of WHOLE clumps (greedy RJMCMC-style MAP moves, f531 only):
  proposals    the missed-lash map (ridge-filtered dark residual, away from current lashes) components, GROUPED into clump proposals
               (centroids < 45 px apart and orientations < 25 deg apart); guide = the longest component lifted to 3D; initial N = the
               number of components (+1 per 1.5 components of extra darkening, cap 12); initial direction = the image orientation field
               (GH map) along the component; Valentin's strokes (guide_strokes.json, mc2_strokes.py) are added as guides when present
  accept       net = data gain / 4 + sum_k log(lambda_third / (N_third + k)) for the N children + log 0.5 per clump + shape prior > 0
  deaths       after each round's joint refit, each clump is removed if that raises net (data / 4 + count prior)
Outputs: montecarlo_v2/step2c/<tag>/clump.npz + clump.json + moves.json."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("step2c clumps")
import numpy as np, torch, cv2, torch.nn.functional as Fn
import nvdiffrast.torch as dr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06
TAG = os.environ.get("MC2_TAG", "main"); FIELD = os.environ.get("MC2_FIELD", "1") == "1"; NOCOUNT = os.environ.get("MC2_NOCOUNT", "1") == "1"; BGMOVED = os.environ.get("MC2_BGMOVED", "1") == "1"
# 2026-12-24 Valentin: arches / hooks allowed ("don't knock it"): no shape penalty; "you need more hairs, a lot more": proposals traced along
# the ORIENTATION FIELD (Chai 2012 / HairStep-style streamlines) as clumps of 5-20, count prior dropped (data decide, inventory check after),
# background = motion stack only where lashes provably MOVED (stack spread), else an unknown smooth field (20 px knots: no thin strands)
OUT = DA.OUT + f"step2c/{TAG}/"; os.makedirs(OUT, exist_ok=True)
dev = RD.dev; torch.manual_seed(0); SIG_N = 4.0; CL = 0.25; LAMBDA = [48.0, 45.3, 43.4]; W_FIX = 0.09; NMAX = 20; L_OR = float(os.environ.get("MC2_LOR", "0.5"))
def log(*a): print(time.strftime("%X"), *a, flush=True)
def huber(r): return torch.sqrt(1 + r * r) - 1
def or_loss(network_output, gt, confs=None, weight=None, mask=None):          # Gaussian Haircut utils/loss_utils.py, verbatim
    weight = torch.ones_like(gt[:1]) if weight is None else weight
    loss = torch.minimum((network_output - gt).abs(), torch.minimum((network_output - gt - 1).abs(), (network_output - gt + 1).abs()))
    loss = loss * math.pi
    if confs is not None: loss = loss * confs - (confs + 1e-7).log()
    if mask is not None: loss = loss * mask
    return (loss * weight).sum() / weight.sum()

class MotionBG(torch.nn.Module):
    def __init__(s, Bm_lin, resolved, h, w, init_obs_lin, mask):
        super().__init__(); s.Bm = Bm_lin; s.res = resolved; gh, gw = int(h / 80) + 4, int(w / 80) + 4
        s.gain = torch.nn.Parameter(torch.full((1, 1, gh, gw), math.log(math.e - 1), device=dev)); s.h, s.w = h, w
        s.sm = BG.Background(h, w, 1, 0.3, dev); s.sm.init_from(init_obs_lin, torch.ones(1, h, w, device=dev), mask)
    def forward(s, _=None):
        f = Fn.interpolate(s.gain, size=(int((s.gain.shape[2] - 1) * 80), int((s.gain.shape[3] - 1) * 80)), mode="bicubic", align_corners=True)
        return s.res * Fn.softplus(f[0, 0, 120:120 + s.h, 120:120 + s.w]) * s.Bm + (1 - s.res) * s.sm.field()[0]
    def penalty(s):
        g = s.gain[0, 0]; return 50 * (((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum()) + s.sm.penalty()

def dir_map(R, view, P):
    """rendered strand direction at camera pixels: coverage-weighted (cos 2a, sin 2a) of the projected tangent -> angle / pi in [0, 1), coverage"""
    V, Tl, lid = RD.tube_mesh(P, torch.full(P.shape[:2], W_FIX / 2, device=dev))
    q = view.proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2); d = torch.cat([q[:, 1:2] - q[:, :1], q[:, 2:] - q[:, :-2], q[:, -1:] - q[:, -2:-1]], 1)
    a = torch.atan2(d[..., 1], d[..., 0]); c2, s2 = torch.cos(2 * a), torch.sin(2 * a)
    att_v = torch.stack([c2, s2], -1)[:, :, None].expand(-1, -1, 6, -1).reshape(-1, 2)
    rast, clip, Tr, no = R.raster(view, V, Tl); tid = rast[..., 3:4].long() - 1; isl = (tid >= no).float()
    attr = torch.cat([torch.zeros(R.oV.shape[0], 2, device=dev), att_v])[None].contiguous(); A, _ = dr.interpolate(attr, rast, Tr)
    A = A * isl; cov = RD.box(isl[0, ..., 0], view.ss); c = RD.box(A[0, ..., 0], view.ss); s = RD.box(A[0, ..., 1], view.ss)
    ang = torch.remainder(torch.atan2(s, c) / 2, math.pi) / math.pi; return ang, cov

def main():
    scene = SC.Scene(); R = RD.Renderer(scene); tiles = DA.tiles(); band = DA.band_mask()
    views = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
    bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B_stack"] if BGMOVED else bz["B"]; unres = bz["unresolved"]
    if BGMOVED:   # the stack is trusted only where its samples SPREAD (a lash passed through, the 70th pct is skin): spread 85-30 pct > 8 grey
        unres = bz["unresolved_motion"] | ~(bz["spread"] > 8.0)
    od = np.load(DA.OUT + "step1/ours_depth.npy"); orole = np.load(DA.OUT + "step1/ours_role.npy")
    occ_depth = torch.as_tensor(np.where(np.isin(orole, [0, 1, 4]), od, 1e4), dtype=torch.float32, device=dev)   # lid skin depth (camera axis)
    oz = np.load(DA.OUT + "orient/orient.npz")
    def frame(g):
        im, bad = DA.frame(g); sp = DA.sparkle(im, bad); obs, mask, th, cf = [], [], [], []
        for (nm, x0, y0, w, h, (c0, c1)) in tiles:
            obs.append(torch.as_tensor(im[y0:y0 + h, x0:x0 + w], device=dev)); cols = np.arange(x0, x0 + w)
            m = band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None]; mask.append(torch.as_tensor(m, device=dev, dtype=torch.float32))
            if f"theta_{g}" in oz.files:
                th.append(torch.as_tensor(oz[f"theta_{g}"][y0:y0 + h, x0:x0 + w] / math.pi, device=dev, dtype=torch.float32))
                cv = oz[f"conf_{g}"][y0:y0 + h, x0:x0 + w]; cf.append(torch.as_tensor(np.exp(-cv / np.median(oz[f"conf_{g}"][band])), device=dev, dtype=torch.float32))
        return dict(g=g, obs=obs, mask=mask, th=th, cf=cf)
    F = frame(DA.F531); HO = [frame(g) for g in DA.HELD]
    BmT = [RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev) for (nm, x0, y0, w, h, _) in tiles]
    resT = [torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32) for (nm, x0, y0, w, h, _) in tiles]
    def new_bgs(fr, init=None):
        out = []
        for k, v in enumerate(views):
            b = MotionBG(BmT[k], resT[k], v.h, v.w, RD.dec(fr["obs"][k]).to(dev), fr["mask"][k])
            if init is not None: b.load_state_dict(init[k].state_dict())
            out.append(b)
        return out
    l_lash = float(RD.dec(8.0))
    def pred(Ts, bgs): return [RD.enc(bgs[k]() * Ts[k] + l_lash * (1 - Ts[k])) for k in range(3)]
    def dloss_k(ps, fr): return [float((huber((ps[k] - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum()) for k in range(3)]
    def rms(ps, fr): return [float(torch.sqrt((((ps[k] - fr["obs"][k]) ** 2) * fr["mask"][k]).sum() / fr["mask"][k].sum())) for k in range(3)]
    def fit_bg(Ts, fr, iters=120, init=None):
        bgs = new_bgs(fr, init); opt = torch.optim.Adam([p for b in bgs for p in b.parameters()], lr=0.03); Ts = [t.detach() for t in Ts]
        for it in range(iters):
            opt.zero_grad(); L = sum((huber((p - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k, p in enumerate(pred(Ts, bgs))) + 0.5 * sum(b.penalty() for b in bgs); L.backward(); opt.step()
        with torch.no_grad(): p = pred(Ts, bgs)
        return bgs, p
    ones = [torch.ones(v.h, v.w, device=dev) for v in views]; results = {}; HOP = {}
    def score(name, Ts, init=None, iters=200):
        b, p = fit_bg(Ts, F, iters, init); ho = [fit_bg(Ts, h, 150, b) for h in HO]
        results[name] = dict(train=rms(p, F), held=[rms(x[1], h) for x, h in zip(ho, HO)]); HOP[name] = (p, [x[1] for x in ho]); log(name, results[name]); return b, p, ho
    bg_none, _, _ = score("none", ones, None, 300); mc2_gpu.guard("none")

    A = MG.anchors(); RL = MG.RootLine(A); z = np.load(MG.OUT + "anchor_marks.npz"); ids = [str(i) for i in z["ids"]]
    M0 = torch.as_tensor(z["marks"], dtype=torch.float32, device=dev); Pdet, Wdet, _, _ = MG.anchor_polylines(A, ids)
    with torch.no_grad(): Tdb = [R.lash_layers(v, Pdet, torch.full_like(Wdet, 0.06), torch.full((len(ids),), 0.3, device=dev))[0] for v in views]
    score("det_best", Tdb, bg_none); mc2_gpu.guard("det")
    proj = lambda PP: views[0].proj(PP.reshape(-1, 3))[0].reshape(PP.shape[0], PP.shape[1], 2)

    # ---------------------------------------------------------------- state: singles (detector strands) + clumps
    geo = [0, 1, 2, 3, 4, 5, 8, 12]; tether = torch.tensor([0.4, 0.5, 4.0, 20.0, 15.0, 20.0, 15.0, 0.6], device=dev)
    S = dict(M0=M0.clone(), dM=torch.zeros(len(ids), len(geo), device=dev), lr=torch.full((len(ids),), math.log(0.4 / 0.6), device=dev))
    C = []                                                         # clumps: dict(Mg (13,), p (6,): log s_s, log s_a, log s_L, logit c, logit rho, N, noise (NMAX, 6), M0g)
    def singles_marks(): D = torch.zeros_like(S["M0"]); D[:, geo] = S["dM"]; M = S["M0"] + D; return torch.cat([M[:, :2], M[:, 2:3].clamp(min=0.8), M[:, 3:]], 1)
    def clump_strands(c):
        N = c["N"]; Mg = torch.cat([c["Mg"][:2], c["Mg"][2:3].clamp(min=0.8), c["Mg"][3:]]); ss, sa, sL = torch.exp(c["p"][0]), torch.exp(c["p"][1]), torch.exp(c["p"][2]); cl = torch.sigmoid(c["p"][3])
        nz = c["noise"][:N]; M = Mg[None].repeat(N, 1)
        M = torch.stack([M[:, 0] + ss * nz[:, 0], M[:, 1] + 0.3 * ss * nz[:, 5], (M[:, 2] * torch.exp(sL * nz[:, 2])).clamp(min=0.8), M[:, 3] + sa * nz[:, 1], M[:, 4] + 0.5 * sa * nz[:, 4],
                         M[:, 5] + sa * nz[:, 3], M[:, 6], M[:, 7], M[:, 8] + 0.5 * sa * nz[:, 4], M[:, 9], M[:, 10], M[:, 11], M[:, 12]], 1)
        P, wv = MG.lash_curves(RL, M); Pg, _ = MG.lash_curves(RL, Mg[None]); t = torch.linspace(0, 1, P.shape[1], device=dev)[None, :, None]
        P = P + cl * t ** 2 * (Pg - P); return P, torch.full(P.shape[:2], W_FIX / 2, device=dev), torch.sigmoid(c["p"][4]).expand(N)
    def all_strands(skip_clump=None, extra=None):
        Ms = singles_marks(); P, wv = MG.lash_curves(RL, Ms); Ps, Rs, rs = [P], [wv / Ms[:, 6:7] * W_FIX / 2], [torch.sigmoid(S["lr"])]
        for j, c in enumerate(C + ([extra] if extra else [])):
            if j == skip_clump: continue
            a, b, r = clump_strands(c); Ps.append(a); Rs.append(b); rs.append(r)
        return torch.cat(Ps), torch.cat(Rs), torch.cat(rs)
    bgs = new_bgs(F, bg_none)
    def render(P, Rr, r):
        with torch.no_grad(): return [R.lash_layers(v, P, Rr, r)[0] for v in views]
    def refit(iters):
        params = [S["dM"], S["lr"]] + [c["Mg"] for c in C] + [c["p"] for c in C]
        for p_ in params: p_.requires_grad_(True)
        opt = torch.optim.Adam([{"params": [S["dM"]] + [c["Mg"] for c in C], "lr": 0.01}, {"params": [S["lr"]] + [c["p"] for c in C], "lr": 0.02}, {"params": [p for b in bgs for p in b.parameters()], "lr": 0.02}])
        tr = []
        for it in range(iters + 1):
            opt.zero_grad(); Ld = 0.0; Lo = 0.0
            for k in range(3):
                P, Rr, r = all_strands(); Tk = R.lash_layers(views[k], P, Rr, r)[0]; pk = RD.enc(bgs[k]() * Tk + l_lash * (1 - Tk))
                Lk = (huber((pk - F["obs"][k]) / SIG_N) * F["mask"][k]).sum()
                if L_OR > 0 and F["th"]:
                    ang, cov = dir_map(R, views[k], P); w = (cov > 0.3).float() * F["mask"][k]
                    if float(w.sum()) > 10: Lok = or_loss(ang[None], F["th"][k][None], weight=(F["cf"][k] * w)[None]) * float(w.sum()) * L_OR; Lk = Lk + Lok; Lo += float(Lok)
                if it < iters: Lk.backward()
                Ld += float(Lk); del Tk, pk, Lk
            Ms = singles_marks(); prior = (((S["dM"] / tether) ** 2).sum() * 0.5 + (((Ms[:, 4] - Ms[:, 8]) / 10.0) ** 2).sum() * 0.5 + (((torch.sigmoid(S["lr"]) - 0.4) / 0.12) ** 2).sum() * 0.5)
            for c in C:   # clump priors: spreads moderate, darkness near 0.4, guide near its start
                prior = prior + (((c["Mg"][geo] - c["M0g"][geo]) / tether) ** 2).sum() * 0.5 + ((c["p"][0] - math.log(0.3)) / 0.7) ** 2 * 0.5 + ((c["p"][1] - math.log(6.0)) / 0.7) ** 2 * 0.5 \
                        + ((c["p"][2] - math.log(0.15)) / 0.7) ** 2 * 0.5 + ((torch.sigmoid(c["p"][4]) - 0.4) / 0.12) ** 2 * 0.5
            reg = prior + 0.5 * sum(b.penalty() for b in bgs)
            if it % 50 == 0: tr.append(dict(it=it, data=Ld, orient=Lo)); mc2_gpu.guard("refit")
            if it == iters: break
            reg.backward(); opt.step()
        for p_ in params: p_.requires_grad_(False)
        return tr
    def canvas(lst, fill=np.nan):
        c = np.full((tiles[0][4], DA.W), fill, np.float32)
        for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles):
            a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
        return c
    def counts():
        Ms = singles_marks(); n = np.bincount(DA.third_of_col(proj(MG.lash_curves(RL, Ms)[0][:, :1])[:, 0, 0].cpu().numpy()), minlength=3).astype(int)
        for c in C: n[int(DA.third_of_col(float(proj(MG.lash_curves(RL, c["Mg"][None])[0][:, :1])[0, 0, 0])))] += c["N"]
        return n
    trace = [dict(stage="refit0", **x) for x in refit(200)]; moves = []
    strokes = []
    sp_ = DA.OUT + "guide_strokes.json"
    if os.path.exists(sp_): strokes = [np.array(s_["points"], float) for s_ in json.load(open(sp_)).get("strokes", []) if len(s_.get("points", [])) >= 2]
    rl_s = torch.linspace(0, RL.length, 600, device=dev); rl_px = proj(RL.torch_xyz(rl_s)[0][None])[0].cpu().numpy()
    def lift(P2, n_init):
        """2D polyline (from the root end) -> guide marks; root = nearest root-line point to the first point; multi-start incl. sagging"""
        # GENERAL fix (V01 diagnosis): the piece may be a lash body seen mid-length: roots searched along the root curve near EITHER end
        # (+-3 mm), visible part f0 free; both orientations of the piece
        cands_s = []
        for PP in (P2, P2[::-1].copy()):
            s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
            for ds in (-3.0, -1.5, 0.0, 1.5, 3.0): cands_s.append((PP, min(max(s_near + ds, 0.0), float(RL.length))))
        best = None
        for PP, s0 in cands_s:
            tgt_ = torch.as_tensor(PP, dtype=torch.float32, device=dev)
            G = np.array(np.meshgrid(np.arange(-70, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T
            Gt_ = torch.as_tensor(G, dtype=torch.float32, device=dev); Mg_ = torch.zeros(len(G), 13, device=dev); Mg_[:, 0] = s0; Mg_[:, 3] = Gt_[:, 0]; Mg_[:, 4] = Gt_[:, 1]; Mg_[:, 8] = Gt_[:, 1]; Mg_[:, 2] = Gt_[:, 2]; Mg_[:, 5] = Gt_[:, 3]; Mg_[:, 6] = W_FIX; Mg_[:, 7] = 0.4
            with torch.no_grad():
                q = Gt_[:, 4:5] + (1 - Gt_[:, 4:5]) * torch.linspace(0, 1, len(PP), device=dev)[None]; e_ = (proj(MG.curve_at(RL, Mg_, q)) - tgt_[None]).norm(dim=-1); L_ = torch.log1p((e_ / 2) ** 2).mean(1); j_ = int(torch.argmin(L_))
            if best is None or float(L_[j_]) < best[0]: best = (float(L_[j_]), PP, s0)
        _, P2, s0 = best; tgt = torch.as_tensor(P2, dtype=torch.float32, device=dev)
        G = np.array(np.meshgrid(np.arange(-70, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T
        Gt = torch.as_tensor(G, dtype=torch.float32, device=dev); Mg = torch.zeros(len(G), 13, device=dev); Mg[:, 0] = s0; Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = W_FIX; Mg[:, 7] = 0.4
        Q = len(P2)
        with torch.no_grad():
            q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, Q, device=dev)[None]; e = (proj(MG.curve_at(RL, Mg, q)) - tgt[None]).norm(dim=-1); j = int(torch.argmin(torch.log1p((e / 2) ** 2).mean(1)))
        raw = Mg[j:j + 1].clone().requires_grad_(True); f0 = torch.tensor([float(Gt[j, 4])], device=dev).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05)
        for it in range(150):
            opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9)
            e = (proj(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q, device=dev)[None])) - tgt[None]).norm(dim=-1)
            # GENERAL fix (V01 diagnosis): keep the lifted lash IN FRONT of the lid skin (a hidden lash has no data gain)
            Pall, _ = MG.lash_curves(RL, Mx); qa = proj(Pall)[0]; za = ((Pall[0] - views[0].C) * views[0].fw).sum(-1)
            gx = (qa[:, 0] / (DA.W - 1)) * 2 - 1; gy = (qa[:, 1] / (occ_depth.shape[0] - 1)) * 2 - 1
            zo = Fn.grid_sample(occ_depth[None, None], torch.stack([gx, gy], -1)[None, None], mode="nearest", align_corners=True)[0, 0, 0]
            vis = (torch.relu(za - zo + 0.1) ** 2).mean()
            (torch.log1p((e / 2) ** 2).mean() + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum() + 5.0 * vis).backward(); opt.step()
        Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach()[0]
        c = dict(Mg=Mx.clone(), M0g=Mx.clone(), p=torch.tensor([math.log(0.3), math.log(6.0), math.log(0.15), 0.0, math.log(0.4 / 0.6)], device=dev),
                 N=int(n_init), noise=torch.randn(NMAX, 6, device=dev)); c["noise"][0] = 0
        return c, float(e.detach().median())
    oz2 = np.load(DA.OUT + "orient/orient.npz"); STT, STC = oz2["st_theta"], oz2["st_coh"]
    def field_props(resid, occ):
        """Chai 2012 / HairStep-style streamline tracing of the ORIENTATION FIELD (structure tensor of f531, sigma 2 px) from seeds every 9 px
        where the residual is dark (raw darker than the model, smoothed 3 px > 1 grey) and the field is coherent (> 0.45), both directions,
        1 px steps, stop at coherence < 0.35, > 35 deg turn, the band edge or 140 px; streamlines >= 25 px, de-duplicated (3 px), grouped into
        CLUMPS (mean distance < 22 px, orientation < 20 deg): guide = the longest; N = clip(group size, 5, 20)"""
        gr = cv2.GaussianBlur(resid.astype(np.float32), (0, 0), 3); m = canvas(F["mask"], 0) > 0; Hh, Ww = m.shape
        seeds = [(x, y) for y in range(4, Hh - 4, 9) for x in range(4, Ww - 4, 9) if m[y, x] and gr[y, x] > 1.0 and STC[y, x] > 0.45 and not occ[y, x]]
        lines = []; taken = np.zeros_like(m, np.uint8)
        for (x, y) in seeds:
            if taken[y, x]: continue
            pts = []
            for sgn in (1, -1):
                px_, py_ = float(x), float(y); a = STT[y, x]; d = np.array([np.cos(a), np.sin(a)]) * sgn; seg = []
                for _ in range(140):
                    xi, yi = int(round(px_)), int(round(py_))
                    if not (0 <= xi < Ww and 0 <= yi < Hh) or not m[yi, xi] or STC[yi, xi] < 0.35: break
                    a = STT[yi, xi]; nd = np.array([np.cos(a), np.sin(a)]); nd = nd if nd @ d >= 0 else -nd
                    if nd @ d < np.cos(np.radians(35)): break
                    d = nd; px_ += d[0]; py_ += d[1]; seg.append((px_, py_))
                pts = seg[::-1] + [(x, y)] + pts if sgn == -1 else pts + seg
            P = np.array(pts, float)
            if len(P) < 25: continue
            P = P[np.argsort(P[:, 0] if np.ptp(P[:, 0]) > np.ptp(P[:, 1]) else P[:, 1])]
            q = np.round(P).astype(int); q[:, 0] = q[:, 0].clip(0, Ww - 1); q[:, 1] = q[:, 1].clip(0, Hh - 1)
            if taken[q[:, 1], q[:, 0]].mean() > 0.5: continue
            cv2.polylines(taken, [q.astype(np.int32)], False, 1, 5); lines.append(P[np.linspace(0, len(P) - 1, 16).round().astype(int)])
        used = [False] * len(lines); props_ = []
        for i in sorted(range(len(lines)), key=lambda i: -np.linalg.norm(lines[i][-1] - lines[i][0])):
            if used[i]: continue
            g_ = [i]; used[i] = True; ai = np.arctan2(*(lines[i][-1] - lines[i][0])[::-1]) % np.pi
            for j in range(len(lines)):
                if used[j]: continue
                aj = np.arctan2(*(lines[j][-1] - lines[j][0])[::-1]) % np.pi; da = min(abs(ai - aj), np.pi - abs(ai - aj))
                if np.linalg.norm(lines[i].mean(0) - lines[j].mean(0)) < 22 and da < np.radians(20): g_.append(j); used[j] = True
            props_.append((lines[i], int(np.clip(len(g_), 5, 20)), f"orientation field ({len(g_)} streamlines)"))
        log(f"field tracing: {len(seeds)} seeds -> {len(lines)} streamlines -> {len(props_)} clump proposals"); return props_
    for rnd in range(3):
        P, Rr, r = all_strands(); Ts = render(P, Rr, r)
        with torch.no_grad(): p = pred(Ts, bgs)
        resid = canvas([p[k] - F["obs"][k] for k in range(3)], 0) * canvas(F["mask"], 0)
        g = cv2.GaussianBlur(resid.astype(np.float32), (0, 0), 1.5); dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1)
        lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2); m = canvas(F["mask"], 0) > 0
        ridge = (-lam > np.percentile(-lam[m], 96)) & (g > 2.0) & m
        occ = np.zeros_like(ridge, np.uint8)
        for q in proj(P).cpu().numpy(): cv2.polylines(occ, [np.round(q).astype(np.int32)], False, 1, 7)
        ridge &= occ == 0
        n_, lab, st_, cen = cv2.connectedComponentsWithStats(ridge.astype(np.uint8), 8); comps = []
        for k in range(1, n_):
            ys, xs = np.nonzero(lab == k)
            if len(xs) < 18: continue
            P2 = np.stack([xs, ys], 1).astype(np.float64); cc = P2.mean(0); _, _, vt = np.linalg.svd(P2 - cc, full_matrices=False); t = (P2 - cc) @ vt[0]
            P2 = P2[np.argsort(t)]; P2 = P2[np.linspace(0, len(P2) - 1, 16).round().astype(int)]; comps.append(dict(P=P2, c=cc, a=math.atan2(vt[0][1], vt[0][0]) % math.pi, n=len(xs)))
        # group into clump proposals (proximity + orientation)
        used = [False] * len(comps); groups = []
        for i in sorted(range(len(comps)), key=lambda i: -comps[i]["n"]):
            if used[i]: continue
            gi = [i]; used[i] = True
            for j in range(len(comps)):
                if used[j]: continue
                da = abs(comps[i]["a"] - comps[j]["a"]) % math.pi; da = min(da, math.pi - da)
                if np.linalg.norm(comps[i]["c"] - comps[j]["c"]) < 45 and da < math.radians(25): gi.append(j); used[j] = True
            groups.append(gi)
        props = [(comps[g_[0]]["P"], min(NMAX, max(1, len(g_) + sum(comps[j]["n"] for j in g_) // 60)), "residual") for g_ in groups]
        if rnd == 0: props += [(s_, 3, "Valentin stroke") for s_ in strokes]
        if FIELD: props = field_props(resid, occ) + props
        if len(props) > 260: props = props[:260]
        log(f"round {rnd}: {len(comps)} residual components -> {len(props)} clump proposals")
        if not props: break
        base = sum(dloss_k(pred(render(P, Rr, r), bgs), F)); N3 = counts(); acc = 0
        for i, (P2, n0, src) in enumerate(props):
            third = int(DA.third_of_col(P2[len(P2) // 2][0])); c, err = lift(P2, n0)
            rec = dict(round=rnd, source=src, third=DA.THIRD_NAMES[third], N=int(n0), lift_err_px=round(err, 2), polyline=np.round(P2, 1).tolist())
            if err > 3.0: rec.update(decision="reject", reason="lift"); moves.append(rec); continue
            sag = bool(float(c["Mg"][4]) < -1 or float(c["Mg"][8]) < -1)
            Pn, Rn, rn = all_strands(extra=c); new = sum(dloss_k(pred(render(Pn, Rn, rn), bgs), F))
            gain = (base - new) * CL; prior = (0.0 if NOCOUNT else sum(math.log(LAMBDA[third] / (N3[third] + k)) for k in range(1, n0 + 1))) + math.log(0.5); shp = 0.0; net = gain + prior + shp   # permissive shapes; no count cap
            rec.update(sagging=sag, data_gain=round(gain, 2), count_prior=round(prior, 2), shape_prior=round(shp, 2), net=round(net, 2))
            if net > 0:
                rec.update(decision="accept"); C.append(c); N3[third] += n0; base = new; acc += 1
            else: rec.update(decision="reject", reason="data" if gain <= 0 else ("count prior" if gain + shp > 0 else "shape prior"))
            moves.append(rec)
            if i % 8 == 7: mc2_gpu.guard("births")
        log(f"round {rnd}: accepted {acc} clumps; lashes per third now {counts().tolist()}")
        trace += [dict(stage=f"refit{rnd + 1}", **x) for x in refit(200)]
        # deaths of whole clumps
        P, Rr, r = all_strands(); base = sum(dloss_k(pred(render(P, Rr, r), bgs), F)); N3 = counts(); kill = []
        for j, c in enumerate(C):
            Pk, Rk, rk = all_strands(skip_clump=j); new = sum(dloss_k(pred(render(Pk, Rk, rk), bgs), F)); third = int(DA.third_of_col(float(proj(MG.lash_curves(RL, c["Mg"][None])[0][:, :1])[0, 0, 0])))
            dnet = -(new - base) * CL - (0.0 if NOCOUNT else sum(math.log(LAMBDA[third] / (N3[third] - c["N"] + k)) for k in range(1, c["N"] + 1))) - math.log(0.5)
            if dnet > 0: kill.append(j); moves.append(dict(round=rnd, decision="death", clump=j, N=c["N"], third=DA.THIRD_NAMES[third], net=round(dnet, 2)))
        for j in sorted(kill, reverse=True): C.pop(j)
        P, Rr, r = all_strands(); base = sum(dloss_k(pred(render(P, Rr, r), bgs), F)); nh = 0
        for c in C:                                   # child deaths: halve N if the data prefer fewer children
            if c["N"] < 2: continue
            N0 = c["N"]; c["N"] = max(1, N0 // 2); Pk, Rk, rk = all_strands(); new = sum(dloss_k(pred(render(Pk, Rk, rk), bgs), F))
            if (base - new) * CL >= 0: base = new; nh += 1; moves.append(dict(round=rnd, decision="halve", N_from=N0, N_to=c["N"], net=round((base - new) * CL, 2)))
            else: c["N"] = N0
        log(f"round {rnd}: child halvings {nh}")
        log(f"round {rnd}: deaths {len(kill)}")
    # ---------------------------------------------------------------- final
    P, Rr, r = all_strands(); Tm = render(P, Rr, r); bg_m, p_m, ho_m = score("model", Tm, bgs, 200)
    origin = ["detector"] * len(ids) + sum([[f"clump{j}"] * c["N"] for j, c in enumerate(C)], [])
    with torch.no_grad(): angs = [dir_map(R, v, P) for v in views]
    sav = dict(origin=np.array(origin), obs=canvas(F["obs"]), obs_ho=np.stack([canvas(h["obs"]) for h in HO]), mask=canvas(F["mask"], 0), p_none=canvas(HOP["none"][0]), p_db=canvas(HOP["det_best"][0]),
               p_m=canvas(p_m), T_m=canvas(Tm), T_db=canvas(Tdb), B_m=canvas([bg_m[k]() for k in range(3)]), ho_none=np.stack([canvas(x) for x in HOP["none"][1]]),
               ho_det_best=np.stack([canvas(x) for x in HOP["det_best"][1]]), ho_model=np.stack([canvas(x) for x in HOP["model"][1]]), l_m=l_lash, px_model=proj(P).cpu().numpy(),
               P3=P.cpu().numpy(), rho=r.cpu().numpy(), ang_model=canvas([a[0] for a in angs]), cov_model=canvas([a[1] for a in angs], 0),
               guides_px=np.array([proj(MG.lash_curves(RL, c["Mg"][None])[0])[0].cpu().numpy() for c in C]) if C else np.zeros((0, 21, 2)),
               clump_params=np.array([[c["N"]] + [float(x) for x in torch.cat([torch.exp(c["p"][:3]), torch.sigmoid(c["p"][3:5])])] for c in C]) if C else np.zeros((0, 6)))
    np.savez_compressed(OUT + "clump.npz", **sav)
    summ = {t: dict(proposed=sum(1 for m_ in moves if m_.get("third") == t and m_["decision"] in ("accept", "reject")), accepted=sum(1 for m_ in moves if m_.get("third") == t and m_["decision"] == "accept"),
                    deaths=sum(1 for m_ in moves if m_.get("third") == t and m_["decision"] == "death"),
                    rejected_by={k: sum(1 for m_ in moves if m_.get("third") == t and m_.get("reason") == k) for k in ("data", "count prior", "shape prior", "lift")}) for t in DA.THIRD_NAMES}
    json.dump(dict(results=results, trace=trace, moves_summary=summ, n_clumps=len(C), lashes_per_third=counts().tolist(), lambda_prior=LAMBDA, l_orient=L_OR, held=list(DA.HELD),
                   tiles=[t[:5] + (list(t[5]),) for t in tiles], optics=dict(focus=RD.FOCUS, aperture=RD.APER, psf=RD.SIG0), sigma_n=SIG_N, knot_px=BG.KNOT, strokes_used=len(strokes)),
              open(OUT + "clump.json", "w"), indent=1)
    json.dump(moves, open(OUT + "moves.json", "w"), indent=0); log("saved", OUT, summ)

if __name__ == "__main__": main()
