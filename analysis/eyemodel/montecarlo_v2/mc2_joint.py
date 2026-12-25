"""PRIMARY arm (coordinator / Valentin 2026-12-24: "do what modern systems do"): FLOOD then JOINTLY OPTIMISE then PRUNE (the Gaussian /
Neural Haircut way), on f531, in the Unity-rig renderer (mc2_render, nvdiffrast tubes, MEASURED optics 81.7 / 0.5 mm, PSF 1.06, tone curve).
  flood     every LashNet (LASH_SYNTH v2) stroke on f531 (HANDOFF filter: mean_alpha > 0.3, length > 25 px, pupil interior 0.85 r out),
            lifted to 3D once (roots on the root line, the mc2 lift), + 4 perturbed copies each (root shift +-0.3 mm, length x e^+-0.15,
            base curl +-3 deg/mm, root offset +-0.2 mm), + the 88 detector-v6.1 strands
  optimise  all strands TOGETHER by gradient: photometric pseudo-Huber (sigma 4) on the 3 f531 tiles over the FIXED motion background
            (refit once midway), + LashNet orientation loss (Gaussian Haircut or_loss, VERBATIM, vs LashNet theta where alpha > 0.3),
            + priors (EYELASH_BIOLOGY): arc (total turn (k0+k1)/2 L ~ 20.6 deg +- 10, curl up, k0 >= k1), take-off th ~ subject mean
            (fitted) +- 14 deg, weak tether to the init, + EXISTENCE: per-strand weight sigmoid(e) scales its darkness, cost
            TAU = 20 Huber units per unit existence (the calibrated per-strand threshold)
  prune     strands with existence < 0.2 removed; final background refit; held-out f531-pose frames 48683 / 48689 scored (bg refit only)
Outputs: step4/<tag>/joint.npz (+ json), REVIEW/X_joint_x4.png (raw | render | residual x4, temporal + nasal SHADER crops) and the T9 file.
Held out: 48683 / 48689 and every T9 pose; the SANITY hair is never used."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("joint flood+optimise (primary arm)")
import numpy as np, torch, cv2, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06
TAG = os.environ.get("MC2_TAG", "joint1"); OUT = DA.OUT + f"step4/{TAG}/"; os.makedirs(OUT, exist_ok=True); REV = DA.OUT + "REVIEW/"
dev = RD.dev; torch.manual_seed(int(os.environ.get("MC2_SEED", "0"))); rng = np.random.default_rng(int(os.environ.get("MC2_SEED", "0")))
SIG_N = 4.0; TAU = float(os.environ.get("MC2_TAU", "20")); ITERS = int(os.environ.get("MC2_ITERS", "500")); NPERT = int(os.environ.get("MC2_NPERT", "4")); L_OR = 0.5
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
def dir_map(R, view, P, Rr):
    V, Tl, lid = RD.tube_mesh(P, Rr)
    q = view.proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2); d = torch.cat([q[:, 1:2] - q[:, :1], q[:, 2:] - q[:, :-2], q[:, -1:] - q[:, -2:-1]], 1)
    a = torch.atan2(d[..., 1], d[..., 0]); att_v = torch.stack([torch.cos(2 * a), torch.sin(2 * a)], -1)[:, :, None].expand(-1, -1, 6, -1).reshape(-1, 2)
    import nvdiffrast.torch as dr
    rast, clip, Tr, no = R.raster(view, V, Tl); tid = rast[..., 3:4].long() - 1; isl = (tid >= no).float()
    attr = torch.cat([torch.zeros(R.oV.shape[0], 2, device=dev), att_v])[None].contiguous(); A, _ = dr.interpolate(attr, rast, Tr)
    A = A * isl; cov = RD.box(isl[0, ..., 0], view.ss); c = RD.box(A[0, ..., 0], view.ss); s = RD.box(A[0, ..., 1], view.ss)
    return torch.remainder(torch.atan2(s, c) / 2, math.pi) / math.pi, cov

def main():
    t0 = time.time(); scene = SC.Scene(); R = RD.Renderer(scene); tiles = DA.tiles(); band = DA.band_mask()
    views = [RD.View(scene.cam, x0, y0, w, h, ss=2) for (nm, x0, y0, w, h, _) in tiles]
    bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B_stack"]; unres = bz["unresolved_motion"] | ~(bz["spread"] > 8.0)
    od = np.load(DA.OUT + "step1/ours_depth.npy"); orole = np.load(DA.OUT + "step1/ours_role.npy")
    occ_depth = torch.as_tensor(np.where(np.isin(orole, [0, 1, 4]), od, 1e4), dtype=torch.float32, device=dev)
    LS = os.environ.get("MC2_LASHNET_DIR", DA.OUT + "lashnet/v3da_20261224_2108/"); zl = np.load(LS + "g48686_lash.npz"); pc = np.asarray(zl["pupil_c"], float).ravel()[:2]; pr = float(np.nanmedian(zl["r_raw"]))   # LS = VERSIONED LashNet outputs (lashnet_v3da.pt; PROVENANCE.txt there), by path
    yy, xx = np.mgrid[0:zl["alpha"].shape[0], 0:zl["alpha"].shape[1]]; pupil = (xx - pc[0]) ** 2 + (yy - pc[1]) ** 2 < (0.85 * pr) ** 2
    alpha = np.where(pupil, 0, zl["alpha"]); theta = zl["theta"]; conf = np.where(pupil, 0, zl["conf"])
    V2 = os.environ.get("MC2_V2", "1") == "1"   # v2 (coordinator by eye on X_ens_s0_x4, nasal criss-cross): orientation mask without the
    # sparkle cut, weighted by LashNet confidence and DOWN over dense sparkle; root-neighbour direction coherence; G9 copies directions
    def frame(g):
        im, bad = DA.frame(g); sp = DA.sparkle(im, bad); obs, mask, th, cf = [], [], [], []
        spd = cv2.blur(sp.astype(np.float32), (31, 31))
        for (nm, x0, y0, w, h, (c0, c1)) in tiles:
            obs.append(torch.as_tensor(im[y0:y0 + h, x0:x0 + w], device=dev)); cols = np.arange(x0, x0 + w)
            m = band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None]; mask.append(torch.as_tensor(m, device=dev, dtype=torch.float32))
            a = alpha[y0:y0 + h, x0:x0 + w]; th.append(torch.as_tensor(theta[y0:y0 + h, x0:x0 + w] / math.pi, device=dev, dtype=torch.float32))
            c_ = np.where(a > 0.3, conf[y0:y0 + h, x0:x0 + w], 0)
            if V2: c_ = c_ * (1 + 2 * c_) * (1 - np.clip(spd[y0:y0 + h, x0:x0 + w] * 2, 0, 0.8)) * (band[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None])
            cf.append(torch.as_tensor(c_, device=dev, dtype=torch.float32))
        return dict(g=g, obs=obs, mask=mask, th=th, cf=cf)
    F = frame(DA.F531); HO = [frame(g) for g in DA.HELD]
    BmT = [RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev) for (nm, x0, y0, w, h, _) in tiles]
    resT = [torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32) for (nm, x0, y0, w, h, _) in tiles]
    l_lash = float(RD.dec(8.0))
    def new_bgs(fr, init=None):
        out = [MotionBG(BmT[k], resT[k], v.h, v.w, RD.dec(fr["obs"][k]).to(dev), fr["mask"][k]) for k, v in enumerate(views)]
        if init is not None: [b.load_state_dict(i.state_dict()) for b, i in zip(out, init)]
        return out
    def fit_bg(Ts, fr, iters, init=None):
        bgs = new_bgs(fr, init); opt = torch.optim.Adam([p for b in bgs for p in b.parameters()], lr=0.03); Ts = [t.detach() for t in Ts]
        for it in range(iters):
            opt.zero_grad(); L = sum((huber((RD.enc(b() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k, b in enumerate(bgs)) + 0.5 * sum(b.penalty() for b in bgs); L.backward(); opt.step()
        return bgs
    def rms(Ts, bgs, fr):
        with torch.no_grad(): return [float(torch.sqrt((((RD.enc(bgs[k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) ** 2) * fr["mask"][k]).sum() / fr["mask"][k].sum())) for k in range(3)]
    ones = [torch.ones(v.h, v.w, device=dev) for v in views]
    bg0 = fit_bg(ones, F, 300); res = dict(none=dict(train=rms(ones, bg0, F), held=[rms(ones, fit_bg(ones, h, 150, bg0), h) for h in HO])); log("no lashes", res["none"]); mc2_gpu.guard("bg")
    # ---------------------------------------------------------------- flood
    A = MG.anchors(); RL = MG.RootLine(A); z = np.load(MG.OUT + "anchor_marks.npz"); M_det = torch.as_tensor(z["marks"], dtype=torch.float32, device=dev)
    proj = lambda PP: views[0].proj(PP.reshape(-1, 3))[0].reshape(PP.shape[0], PP.shape[1], 2)
    rl_s = torch.linspace(0, RL.length, 600, device=dev); rl_px = proj(RL.torch_xyz(rl_s)[0][None])[0].cpu().numpy()
    G = np.array(np.meshgrid(np.arange(-70, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T
    Gt = torch.as_tensor(G, dtype=torch.float32, device=dev)
    def lift(P2):
        best = None
        for PP in (P2, P2[::-1].copy()):
            s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
            for ds in (-3.0, -1.5, 0.0, 1.5, 3.0):
                s0 = min(max(s_near + ds, 0.0), float(RL.length)); tgt = torch.as_tensor(PP, dtype=torch.float32, device=dev)
                Mg = torch.zeros(len(G), 13, device=dev); Mg[:, 0] = s0; Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = 0.09; Mg[:, 7] = 0.4
                with torch.no_grad():
                    q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, len(PP), device=dev)[None]; e = (proj(MG.curve_at(RL, Mg, q)) - tgt[None]).norm(dim=-1); L = torch.log1p((e / 2) ** 2).mean(1); j = int(torch.argmin(L))
                if best is None or float(L[j]) < best[0]: best = (float(L[j]), Mg[j].clone(), float(Gt[j, 4]), tgt)
        _, M0, f0v, tgt = best; raw = M0[None].clone().requires_grad_(True); f0 = torch.tensor([f0v], device=dev).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05); Q = len(tgt)
        for it in range(120):
            opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9)
            e = (proj(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q, device=dev)[None])) - tgt[None]).norm(dim=-1)
            Pall, _ = MG.lash_curves(RL, Mx); qa = proj(Pall)[0]; za = ((Pall[0] - views[0].C) * views[0].fw).sum(-1)
            gx = (qa[:, 0] / (DA.W - 1)) * 2 - 1; gy = (qa[:, 1] / (occ_depth.shape[0] - 1)) * 2 - 1
            zo = Fn.grid_sample(occ_depth[None, None], torch.stack([gx, gy], -1)[None, None], mode="nearest", align_corners=True)[0, 0, 0]
            (torch.log1p((e / 2) ** 2).mean() + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum() + 5.0 * (torch.relu(za - zo + 0.1) ** 2).mean()).backward(); opt.step()
        return torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach()[0], float(e.detach().median())
    # ================================================================ THE 9-GENERATOR ENSEMBLE (Valentin's "flood many times, many ways")
    canv_alpha = alpha[:tiles[0][4]]; Hc, Wc = canv_alpha.shape
    def resample16(q): s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t_ = np.linspace(0, s_[-1], 14); return np.stack([np.interp(t_, s_, q[:, k]) for k in range(2)], 1)
    def ok_poly(q): return len(q) >= 3 and np.linalg.norm(np.diff(q, axis=0), axis=1).sum() >= 25 and np.median(np.linalg.norm(q - pc[None], axis=1)) >= 0.85 * pr
    polys = []                                                                   # (2D polyline, generator)
    # G1 LashNet alpha x orientation traces on MANY frames (f531 + its neighbours 48684-48688; the held-out 48683 / 48689 are NOT used)
    for g_ in (48684, 48685, 48686, 48687, 48688):
        for st in json.load(open(LS + f"init_strokes_g{g_}.json")).get("strokes", []):
            q = np.array(st["points"], float)
            if st.get("mean_alpha", 0) > 0.3 and ok_poly(q): polys.append((resample16(q), "G1 LashNet traces"))
    # G3 orientation-field tracing (Chai / HairStep streamlines) on the LashNet field: seeds every 12 px where alpha > 0.5
    for y_ in range(6, Hc - 6, 12):
        for x_ in range(6, Wc - 6, 12):
            if canv_alpha[y_, x_] <= 0.5 or pupil[y_, x_]: continue
            pts = [(float(x_), float(y_))]
            for sgn in (1, -1):
                px_, py_ = float(x_), float(y_); a0 = theta[y_, x_]; d = np.array([np.cos(a0), np.sin(a0)]) * sgn; seg = []
                for _ in range(120):
                    xi, yi = int(round(px_)), int(round(py_))
                    if not (0 <= xi < Wc and 0 <= yi < Hc) or canv_alpha[yi, xi] < 0.2: break
                    nd = np.array([np.cos(theta[yi, xi]), np.sin(theta[yi, xi])]); nd = nd if nd @ d >= 0 else -nd
                    if nd @ d < np.cos(np.radians(35)): break
                    d = nd; px_ += d[0]; py_ += d[1]; seg.append((px_, py_))
                pts = seg[::-1] + pts if sgn == -1 else pts + seg
            q = np.array(pts)
            if ok_poly(q) and rng.random() < 0.35: polys.append((resample16(q), "G3 orientation-field tracing"))
    # G5 Valentin's strokes (direction hints)
    if os.path.exists(DA.OUT + "guide_strokes.json"):
        for x in json.load(open(DA.OUT + "guide_strokes.json")).get("strokes", []):
            q = np.array(x.get("points", []), float)
            if len(q) >= 2: polys.append((resample16(q), "G5 Valentin strokes"))
    # G6 the closure anchors (re-lifted with the FIXED sign, rigidly carried), as their f531 projections
    ap = DA.OUT + "step3/fixedsign/anchors_relifted_fixedsign.pt"
    if os.path.exists(ap):
        for P_ in torch.load(ap)["P"]:
            q = proj(P_[None].to(dev))[0].cpu().numpy(); ins = (q[:, 0] > 0) & (q[:, 0] < Wc) & (q[:, 1] > 0) & (q[:, 1] < Hc)
            if ins.sum() >= 4: polys.append((resample16(q[ins]), "G6 closure anchors"))
    log(f"ensemble: {len(polys)} 2D proposals to lift: " + json.dumps({k: sum(1 for _, g in polys if g == k) for k in sorted(set(g for _, g in polys))}))
    Ms, srcs, errs = [], [], []
    import hashlib
    CACHE = DA.OUT + "step4/lift_cache.pt"; cache = torch.load(CACHE) if os.path.exists(CACHE) else {}; n_hit = 0
    for i, (P2, gname) in enumerate(polys):
        key = hashlib.md5(np.round(P2, 1).astype(np.float32).tobytes()).hexdigest()
        if key in cache: m, e = cache[key][0].to(dev), cache[key][1]; n_hit += 1
        else: m, e = lift(P2); cache[key] = (m.cpu(), e)
        errs.append(e)
        if e <= 8.0: Ms.append(m); srcs.append(gname)
        if i % 100 == 99: log(f"  lifted {i + 1} / {len(polys)}"); mc2_gpu.guard("lift")
    try: torch.save(cache, CACHE + f".{os.getpid()}"); os.replace(CACHE + f".{os.getpid()}", CACHE)
    except OSError: pass
    log(f"lift cache: {n_hit} hits of {len(polys)}")
    Ml = torch.stack(Ms); src_l = list(srcs)
    # G2 perturbed copies of the lifted G1 / G3 strands
    base_i = [i for i, g in enumerate(src_l) if g.startswith(("G1", "G3"))]; pert = []
    for k in range(NPERT):
        Mb = Ml[base_i].clone(); Mb[:, 0] += torch.randn(len(Mb), device=dev) * 0.3; Mb[:, 1] += torch.randn(len(Mb), device=dev) * 0.2
        Mb[:, 4] += torch.randn(len(Mb), device=dev) * 3.0; Mb[:, 2] = Mb[:, 2] * torch.exp(torch.randn(len(Mb), device=dev) * 0.15); pert.append(Mb)
    # G4 detector v6.1 strands
    Mdet = M_det.clone(); Mdet[:, 6] = 0.09; Mdet[:, 7] = 0.4
    # G7 samples from the EYELASH_BIOLOGY / Kerbiriou priors where alpha is high: root s weighted by the alpha mass near its projection
    with torch.no_grad(): rpx = proj(RL.torch_xyz(rl_s)[0][None])[0].cpu().numpy()
    wa = np.array([canv_alpha[max(0, int(y_) - 60):max(1, int(y_) + 10), max(0, int(x_) - 25):int(x_) + 25].mean() if 0 <= x_ < Wc and 0 <= y_ < Hc else 0 for x_, y_ in rpx]) + 1e-6
    th_med = float(Mdet[:, 3].median())
    def prior_samples(n):
        i_ = rng.choice(len(rl_s), n, p=wa / wa.sum()); sv = rl_s[i_]; L = torch.as_tensor(np.clip(rng.normal(7.4, 0.8, n), 4, 11), dtype=torch.float32, device=dev)
        turn = torch.as_tensor(rng.normal(20.6, 5.0, n), dtype=torch.float32, device=dev); M_ = torch.zeros(n, 13, device=dev); M_[:, 0] = sv; M_[:, 1] = torch.as_tensor(rng.normal(0, 0.2, n), dtype=torch.float32, device=dev)
        M_[:, 2] = L; M_[:, 3] = torch.as_tensor(rng.normal(th_med, 14.0, n), dtype=torch.float32, device=dev); M_[:, 4] = 1.2 * turn / L; M_[:, 8] = 0.8 * turn / L
        M_[:, 5] = 11.5 * (1 - sv / RL.length); M_[:, 6] = 0.09; M_[:, 7] = 0.4; return M_
    Mpri = prior_samples(150)
    # G8 annealed-Langevin proposer: prior samples moved by Langevin dynamics on the alpha + orientation evidence (cheap score-based
    #    stand-in for the diffusion proposer): energy = -mean alpha under the projected lash - 0.5 orientation agreement, T annealed 1 -> 0.01
    A_t = torch.as_tensor(canv_alpha, dtype=torch.float32, device=dev)[None, None]; C2 = torch.as_tensor(np.cos(2 * theta[:Hc]), dtype=torch.float32, device=dev)[None, None]
    S2 = torch.as_tensor(np.sin(2 * theta[:Hc]), dtype=torch.float32, device=dev)[None, None]
    def energy(M_):
        P_, _ = MG.lash_curves(RL, M_); q = proj(P_); gx = q[..., 0] / (Wc - 1) * 2 - 1; gy = q[..., 1] / (Hc - 1) * 2 - 1; gr = torch.stack([gx, gy], -1)[None]
        a_ = Fn.grid_sample(A_t, gr, align_corners=True)[0, 0]; dq = q[:, 1:] - q[:, :-1]; an = torch.atan2(dq[..., 1], dq[..., 0])
        c_ = Fn.grid_sample(C2, gr[:, :, 1:], align_corners=True)[0, 0]; s_ = Fn.grid_sample(S2, gr[:, :, 1:], align_corners=True)[0, 0]
        agree = (torch.cos(2 * an) * c_ + torch.sin(2 * an) * s_)
        return -(a_.mean(1)) - 0.5 * agree.mean(1)
    Mlg = prior_samples(150); gidx = torch.tensor([0, 1, 2, 3, 4, 5, 8], device=dev); stepv = torch.tensor([0.05, 0.02, 0.1, 1.0, 0.3, 1.0, 0.3], device=dev)
    for it in range(150):
        T_ = 1.0 * (0.01 / 1.0) ** (it / 149); Mx = Mlg.clone().requires_grad_(True); E = energy(Mx).sum(); g_, = torch.autograd.grad(E, Mx)
        with torch.no_grad():
            upd = -g_[:, gidx] * stepv * 20 + torch.randn(len(Mlg), len(gidx), device=dev) * stepv * math.sqrt(2 * T_)
            Mlg[:, gidx] += upd; Mlg[:, 2] = Mlg[:, 2].clamp(3, 12); Mlg[:, 0] = Mlg[:, 0].clamp(0, float(RL.length))
    M0 = torch.cat([Ml] + pert + [Mdet, Mpri, Mlg])
    src = np.array(src_l + ["G2 perturbed copies"] * sum(len(p_) for p_ in pert) + ["G4 detector v6.1"] * len(Mdet) + ["G7 biology-prior samples"] * len(Mpri) + ["G8 annealed Langevin"] * len(Mlg))
    N = len(M0); log(f"flood: {N} strands: " + json.dumps({k: int((src == k).sum()) for k in sorted(set(src))}))
    # ---------------------------------------------------------------- jointly optimise (a function: stage 1 = the flood, stage 2 = + G9 clump growth)
    geo = [0, 1, 2, 3, 4, 5, 8, 12]; tether = torch.tensor([0.4, 0.5, 4.0, 20.0, 15.0, 20.0, 15.0, 0.6], device=dev)
    TH = [0.0]
    def optimise(M0, src, ITERS, bg_init, stage):
        N = len(M0)
        with torch.no_grad():
            sv = M0[:, 0]; dd = (sv[:, None] - sv[None]).abs(); ii = torch.nonzero((dd < 0.6) & (dd > 0) if True else dd, as_tuple=True); PAIRS = (ii[0], ii[1]); del dd
        dM = torch.zeros(N, len(geo), device=dev, requires_grad=True); e_ = torch.zeros(N, device=dev, requires_grad=True); bgs = new_bgs(F, bg_init)
        r_ = torch.full((N,), math.log(0.4 / 0.6), device=dev, requires_grad=True); th_mean = torch.tensor([float(M0[:, 3].median())], device=dev, requires_grad=True)
        def marks():
            D_ = torch.zeros_like(M0); D_[:, geo] = dM; M = M0 + D_; return torch.cat([M[:, :2], M[:, 2:3].clamp(min=1.0), M[:, 3:]], 1)
        def strands():
            M = marks(); P, wv = MG.lash_curves(RL, M); Rr = wv / M[:, 6:7] * 0.045; rho = torch.sigmoid(e_) * torch.sigmoid(r_); return P, Rr, rho, M
        opt = torch.optim.Adam([{"params": [dM], "lr": 0.01}, {"params": [e_, r_], "lr": 0.03}, {"params": [th_mean], "lr": 0.5}, {"params": [p for b in bgs for p in b.parameters()], "lr": 0.0}])
        trace = []
        for it in range(ITERS + 1):
            if it == ITERS // 2:                                  # refit the background once, with the lashes (held fixed during the rest)
                with torch.no_grad(): P, Rr, rho, _ = strands(); Ts = [R.lash_layers(v, P, Rr, rho)[0] for v in views]
                bgs = fit_bg(Ts, F, 150, bgs); opt.param_groups[3]["params"] = [p for b in bgs for p in b.parameters()]; log("background refit midway")
            opt.zero_grad(); Ld = 0.0; Lo = 0.0
            for k in range(3):
                P, Rr, rho, M = strands(); Tk = R.lash_layers(views[k], P, Rr, rho)[0]
                Lk = (huber((RD.enc(bgs[k]().detach() * Tk + l_lash * (1 - Tk)) - F["obs"][k]) / SIG_N) * F["mask"][k]).sum()
                if L_OR > 0:
                    ang, cov = dir_map(R, views[k], P, Rr); w = (cov > 0.3).float() * (F["cf"][k] > 0).float() * (1.0 if V2 else F["mask"][k])
                    if float(w.sum()) > 10: Lok = or_loss(ang[None], F["th"][k][None], weight=(F["cf"][k] * w)[None]) * float(w.sum()) * L_OR; Lk = Lk + Lok; Lo += float(Lok)
                if it < ITERS: Lk.backward()
                Ld += float(Lk); del Tk, Lk
            M = marks(); turn = 0.5 * (M[:, 4] + M[:, 8]) * M[:, 2]
            coh = torch.zeros((), device=dev)
            if V2:
                ex = torch.sigmoid(e_); a_, b_ = PAIRS; d2 = ((M[a_, 3] - M[b_, 3]) / 6.0) ** 2 + ((M[a_, 5] - M[b_, 5]) / 6.0) ** 2 + ((M[a_, 4] - M[b_, 4]) / 3.0) ** 2
                num = torch.zeros(N, device=dev).index_add(0, a_, ex[b_] * d2); den = torch.zeros(N, device=dev).index_add(0, a_, ex[b_]) + 1.0
                coh = (ex * num / den).sum() * 0.5
            prior = ((dM / tether) ** 2).sum() * 0.05 + (((turn - 20.6) / 10.0) ** 2).sum() * 0.5 + (torch.relu(M[:, 8] - M[:, 4]) ** 2).sum() * 0.05 \
                    + (((M[:, 3] - th_mean) / 14.0) ** 2).sum() * 0.5 + TAU * torch.sigmoid(e_).sum() + coh
            if it % 50 == 0:
                ex = torch.sigmoid(e_).detach(); trace.append(dict(it=it, data=round(Ld, 1), orient=round(Lo, 1), prior=round(float(prior), 1), n_exist_05=int((ex > 0.5).sum()), n_exist_02=int((ex > 0.2).sum())))
                log(trace[-1]); mc2_gpu.guard("joint")
            if it == ITERS: break
            prior.backward(); opt.step()
        with torch.no_grad():
            keep = torch.sigmoid(e_) > 0.2; P, Rr, rho, M = strands(); P, Rr, rho, M = P[keep], Rr[keep], rho[keep], M[keep]; srck = src[keep.cpu().numpy()]
        log(f"stage {stage}: kept {int(keep.sum())} of {N}"); TH[0] = float(th_mean); return P, Rr, rho, M, srck, bgs, trace
    P, Rr, rho, M, srck, bgs, trace1 = optimise(M0, src, ITERS, bg0, 1)
    # G9 clump growth from the accepted lashes: 2 neighbours each along the margin (root +-0.15..0.35 mm, take-off +-4 deg, length x e^+-0.1)
    nb = []
    for sg in (-1, 1):
        Mn = M.clone(); Mn[:, 0] += sg * torch.as_tensor(rng.uniform(0.15, 0.35, len(M)), dtype=torch.float32, device=dev)
        if not V2: Mn[:, 3] += torch.randn(len(M), device=dev) * 4.0
        Mn[:, 2] = Mn[:, 2] * torch.exp(torch.randn(len(M), device=dev) * 0.1); nb.append(Mn)
    M1 = torch.cat([M] + nb); src1 = np.concatenate([srck, np.array(["G9 clump growth"] * sum(len(x) for x in nb))])
    P, Rr, rho, M, srck, bgs, trace2 = optimise(M1, src1, ITERS // 2, bgs, 2); trace = trace1 + [dict(stage=2)] + trace2; N = len(M0)
    keep = torch.ones(len(P), dtype=torch.bool)
    with torch.no_grad(): Ts = [R.lash_layers(v, P, Rr, rho)[0] for v in views]
    bgf = fit_bg(Ts, F, 200, bgs); hb = [fit_bg(Ts, h, 150, bgf) for h in HO]
    res["joint"] = dict(train=rms(Ts, bgf, F), held=[rms(Ts, b_, h) for b_, h in zip(hb, HO)]); log("joint", res["joint"], f"final {len(P)} strands")
    # leave-one-generator-out HELD-OUT gain: held-out rms without that generator's strands minus with (positive = the generator helps)
    LOGO = {}; held_with = float(np.mean(res["joint"]["held"]))
    for gname in sorted(set(srck)):
        m_ = torch.as_tensor(srck != gname, device=dev)
        with torch.no_grad(): Tw = [R.lash_layers(v, P[m_], Rr[m_], rho[m_])[0] for v in views]
        hw = float(np.mean([rms(Tw, fit_bg(Tw, h, 150, b_), h) for b_, h in zip(hb, HO)])); LOGO[gname] = dict(n=int((~m_).sum()), heldout_gain_grey=round(hw - held_with, 4))
        log("LOGO", gname, LOGO[gname])
    def canvas(lst, fill=np.nan):
        c = np.full((tiles[0][4], DA.W), fill, np.float32)
        for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles): a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
        return c
    with torch.no_grad(): pred = [RD.enc(bgf[k]() * Ts[k] + l_lash * (1 - Ts[k])) for k in range(3)]; Bc = canvas([RD.enc(bgf[k]()) for k in range(3)])
    obs = canvas(F["obs"]); pm = canvas(pred); T = canvas(Ts, 1.0); msk = canvas(F["mask"], 0)
    cov = float(((1 - T) > 0.1)[(alpha[:T.shape[0]] > 0.3) & (msk > 0)].mean()); res["alpha_coverage"] = cov
    np.savez_compressed(OUT + "joint.npz", P3=P.cpu().numpy(), rho=rho.cpu().numpy(), w=(Rr[:, 0] * 2).cpu().numpy(), marks=M.cpu().numpy(), src=srck, obs=obs, pred=pm, T=T, B=Bc, mask=msk,
                        px=proj(P).cpu().numpy(), l_m=l_lash, origin=np.array(["joint"] * len(P)))
    json.dump(dict(results=res, trace=trace, n_flood=N, n_kept=int(keep.sum()), proposed_by_generator={s_: int((src == s_).sum()) for s_ in np.unique(src)},
                   kept_by_generator={s_: int((srck == s_).sum()) for s_ in np.unique(src)}, heldout_gain_by_generator=LOGO, tau=TAU, iters=ITERS, npert=NPERT,
                   lift_err_px_median=float(np.median(errs)), lifted=len(Ml), proposals_2d=len(polys), th_mean=TH[0], seed=int(os.environ.get("MC2_SEED", "0")), optics=dict(focus=RD.FOCUS, aperture=RD.APER, psf=RD.SIG0),
                   minutes=round((time.time() - t0) / 60, 1)), open(OUT + "joint.json", "w"), indent=1)
    # x4 figure: raw | render | lashes alone | residual, temporal + nasal SHADER crops
    CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; rows = []
    u8 = lambda a: np.clip(np.nan_to_num(a, nan=0), 0, 255).astype(np.uint8); z4 = lambda a: cv2.resize(a, (a.shape[1] * 4, a.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    for nm in ("temporal", "nasal"):
        c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"]))
        al = u8(14 + 241 * (0.5 * T[sl] + l_lash * (1 - T[sl])) ** 0.45); rs = u8(128 + 2 * (np.nan_to_num(obs[sl]) - np.nan_to_num(pm[sl])))
        panels = [z4(u8(obs[sl])), z4(u8(pm[sl])), z4(al), z4(rs)]
        for p_, t in zip(panels, ["RAW (nothing drawn)", "render: background + 3D lashes", "the 3D lashes alone", "raw - render (128 + 2x)"]): cv2.putText(p_, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
        r = np.hstack(panels); cv2.putText(r, nm.upper(), (6, r.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2); rows.append(r)
    head = np.zeros((70, rows[0].shape[1]), np.uint8)
    for k, t in enumerate([f"9-GENERATOR FLOOD + JOINT OPTIMISE, f531, x4 nearest. Flood {N} strands (G1-G8) + G9 clump growth -> final {len(P)} (existence > 0.2, cost {TAU:.0f} per strand); seed {os.environ.get('MC2_SEED', '0')}",
                           f"held-out rms T/C/N: no lashes {np.round(np.mean(res['none']['held'], 0), 2).tolist()}  joint {np.round(np.mean(res['joint']['held'], 0), 2).tolist()};  LashNet alpha covered by the lashes: {cov:.0%}"]):
        cv2.putText(head, t, (8, 26 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
    cv2.imwrite(REV + f"X_{TAG}_x4.png", np.vstack([head] + rows)); log("saved", OUT, json.dumps(res))

if __name__ == "__main__": main()
