"""Calibration of the birth ACCEPTANCE RULE on synthetic f531 scenes with KNOWN truth (coordinator 2026-12-24, after step (iii) and the
field run starved: 1/240, 1/220, 2 then 1 clumps).

Diagnosis that motivated it (moves.json): rejections were 'data', not the prior: step (iii) data gain median -1843 (Huber units), i.e.
the proposal as RENDERED made the fit worse. A proposal was scored straight after the 2D->3D lift, with default clump spreads (root
0.3 mm, angle 6 deg), random children and darkness 0.4: never refined before the decision.

Scene (in the SAME renderer, rig, optics, tiles, mask and motion background as mc2_clump):
  background  MotionBG fitted to the real f531 with no lashes (the 'none' model of mc2_clump)
  truth       20 single lashes + 12 clumps of 3-8 (clump model of mc2_clump: guide + children, clumping to the tip), marks drawn from the
              lifted detector anchors (s uniform along the root line, take-off +-8 deg, length x exp(0.15 n)), darkness U(0.25, 0.55)
  noise       A: sensor only, white 0.75 grey (measured: high-pass robust std 0.64 at sigma 1 px)
              B: lash-scale clutter, Gaussian noise blurred 1.5 px rescaled to 4.4 grey (the real model-residual robust std)
  the background used for scoring is REFIT to the synthetic frame with no lashes (as on real data, it may absorb some lash signal)
Proposals (known label):
  TRUE1   each visible truth strand's own projection (single lash)
  FALSE1  the same polylines shifted 7-12 px sideways, kept only where no truth lash lies under them
  NOISE   random straight polylines with truth-like orientations where no truth lash is
  DET     the residual-ridge proposer of mc2_clump run on the synthetic residual; label = truth coverage along it
  FAN / FALSEFAN  each truth clump's guide with its N (combined), and the guide shifted 10-15 px
Scores per proposal (Huber units, sigma 4, over a crop around it, against the no-lash background):
  raw   gain right after the lift (as the current rule)
  ref   gain after 60 Adam steps refining the guide marks, spreads and darkness on the crop (the prior terms are NOT counted in gain)
Output: step2c/calib/calib_<cond>.json + REVIEW/U_acceptance_calibration.png (ROC-style rates vs a per-strand threshold)."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("acceptance calibration")
import numpy as np, torch, cv2, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06
import mc2_background as BG
class CLP:                                                  # mc2_clump's MotionBG + huber, copied (importing mc2_clump would re-take the GPU lock: L21)
    @staticmethod
    def huber(r): return torch.sqrt(1 + r * r) - 1
    class MotionBG(torch.nn.Module):
        def __init__(s, Bm_lin, resolved, h, w, init_obs_lin, mask):
            super().__init__(); s.Bm = Bm_lin; s.res = resolved; gh, gw = int(h / 80) + 4, int(w / 80) + 4
            s.gain = torch.nn.Parameter(torch.full((1, 1, gh, gw), math.log(math.e - 1), device=RD.dev)); s.h, s.w = h, w
            s.sm = BG.Background(h, w, 1, 0.3, RD.dev); s.sm.init_from(init_obs_lin, torch.ones(1, h, w, device=RD.dev), mask)
        def forward(s, _=None):
            f = Fn.interpolate(s.gain, size=(int((s.gain.shape[2] - 1) * 80), int((s.gain.shape[3] - 1) * 80)), mode="bicubic", align_corners=True)
            return s.res * Fn.softplus(f[0, 0, 120:120 + s.h, 120:120 + s.w]) * s.Bm + (1 - s.res) * s.sm.field()[0]
        def penalty(s):
            g = s.gain[0, 0]; return 50 * (((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum()) + s.sm.penalty()
dev = RD.dev; SIG_N = 4.0; W_FIX = 0.09; NMAX = 20
OUT = DA.OUT + "step2c/calib/"; os.makedirs(OUT, exist_ok=True); TAGF = "" if os.environ.get("MC2_FAST", "1") == "1" else "_nvdr"; REV = DA.OUT + "REVIEW/"
FAST = os.environ.get("MC2_FAST", "1") == "1"; COND = os.environ.get("MC2_COND", "A"); SEED = int(os.environ.get("MC2_SEED", "0")); REFIT_IT = 60
def log(*a): print(time.strftime("%X"), *a, flush=True)
huber = CLP.huber
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)

scene = SC.Scene(); R = RD.Renderer(scene); tiles = DA.tiles(); band = DA.band_mask()
views = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B_stack"]; unres = bz["unresolved_motion"] | ~(bz["spread"] > 8.0)
od = np.load(DA.OUT + "step1/ours_depth.npy"); orole = np.load(DA.OUT + "step1/ours_role.npy")
occ_depth = torch.as_tensor(np.where(np.isin(orole, [0, 1, 4]), od, 1e4), dtype=torch.float32, device=dev)
im, bad = DA.frame(DA.F531); sp = DA.sparkle(im, bad); H, W = im.shape[0], DA.W
Y1 = tiles[0][4]
mask_c = np.zeros((Y1, W), bool)
for (nm, x0, y0, w, h, (c0, c1)) in tiles: mask_c[y0:y0 + h, c0:c1] = (band & ~sp)[y0:y0 + h, c0:c1]
BmT = [RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev) for (nm, x0, y0, w, h, _) in tiles]
resT = [torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32) for (nm, x0, y0, w, h, _) in tiles]
l_lash = float(RD.dec(8.0))
def tile_t(a): return [torch.as_tensor(a[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32) for (nm, x0, y0, w, h, _) in tiles]
def fit_bg(obs_t, iters):
    bgs = [CLP.MotionBG(BmT[k], resT[k], v.h, v.w, RD.dec(obs_t[k]).to(dev), mk) for k, (v, mk) in enumerate(zip(views, tile_t(mask_c.astype(np.float32))))]
    opt = torch.optim.Adam([p for b in bgs for p in b.parameters()], lr=0.03); mk = tile_t(mask_c.astype(np.float32))
    for it in range(iters):
        opt.zero_grad(); L = sum((huber((RD.enc(b()) - obs_t[k]) / SIG_N) * mk[k]).sum() for k, b in enumerate(bgs)) + 0.5 * sum(b.penalty() for b in bgs); L.backward(); opt.step()
    with torch.no_grad(): return [b().detach() for b in bgs]
def canvas(lst, fill=0.0):
    c = np.full((Y1, W), fill, np.float32)
    for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles):
        a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
    return c
proj = lambda PP: views[0].proj(PP.reshape(-1, 3))[0].reshape(PP.shape[0], PP.shape[1], 2)

# ------------------------------------------------------------------ background of the scene = the real no-lash fit
log("fitting the real no-lash background"); B_real = fit_bg(tile_t(im[:Y1].astype(np.float32)), 300); mc2_gpu.guard("bg")
A = MG.anchors(); RL = MG.RootLine(A); z = np.load(MG.OUT + "anchor_marks.npz"); M0 = torch.as_tensor(z["marks"], dtype=torch.float32, device=dev)
geo = [0, 1, 2, 3, 4, 5, 8, 12]; tether = torch.tensor([0.4, 0.5, 4.0, 20.0, 15.0, 20.0, 15.0, 0.6], device=dev)
def clump_strands(c):
    N = c["N"]; Mg = torch.cat([c["Mg"][:2], c["Mg"][2:3].clamp(min=0.8), c["Mg"][3:]]); ss, sa, sL = torch.exp(c["p"][0]), torch.exp(c["p"][1]), torch.exp(c["p"][2]); cl = torch.sigmoid(c["p"][3])
    nz = c["noise"][:N]; M = Mg[None].repeat(N, 1)
    M = torch.stack([M[:, 0] + ss * nz[:, 0], M[:, 1] + 0.3 * ss * nz[:, 5], (M[:, 2] * torch.exp(sL * nz[:, 2])).clamp(min=0.8), M[:, 3] + sa * nz[:, 1], M[:, 4] + 0.5 * sa * nz[:, 4],
                     M[:, 5] + sa * nz[:, 3], M[:, 6], M[:, 7], M[:, 8] + 0.5 * sa * nz[:, 4], M[:, 9], M[:, 10], M[:, 11], M[:, 12]], 1)
    P, wv = MG.lash_curves(RL, M); Pg, _ = MG.lash_curves(RL, Mg[None]); t = torch.linspace(0, 1, P.shape[1], device=dev)[None, :, None]
    P = P + cl * t ** 2 * (Pg - P); return P, torch.full(P.shape[:2], W_FIX / 2, device=dev), torch.sigmoid(c["p"][4]).expand(N)

# ------------------------------------------------------------------ truth
def rand_marks():
    m = M0[int(rng.integers(len(M0)))].clone(); m[0] = float(rng.uniform(0.03, 0.97) * RL.length); m[3] += float(rng.normal(0, 8)); m[2] = float(m[2] * math.exp(0.15 * rng.normal()))
    m[6] = W_FIX; return m
truth = []                                   # list of clump dicts (singles: N = 1)
for i in range(20):
    truth.append(dict(Mg=rand_marks(), p=torch.tensor([math.log(0.3), math.log(6.0), math.log(0.15), 0.0, math.log((r_ := rng.uniform(0.25, 0.55)) / (1 - r_))], device=dev),
                      N=1, noise=torch.zeros(NMAX, 6, device=dev), kind="single"))
for i in range(12):
    nz = torch.randn(NMAX, 6, device=dev); nz[0] = 0
    truth.append(dict(Mg=rand_marks(), p=torch.tensor([math.log(rng.uniform(0.15, 0.4)), math.log(rng.uniform(3, 8)), math.log(rng.uniform(0.1, 0.2)), float(rng.normal(0, 1)),
                                                       math.log((r_ := rng.uniform(0.25, 0.55)) / (1 - r_))], device=dev), N=int(rng.integers(3, 9)), noise=nz, kind="clump"))
with torch.no_grad():
    parts = [clump_strands(c) for c in truth]; Pt = torch.cat([p[0] for p in parts]); Rt = torch.cat([p[1] for p in parts]); rt = torch.cat([p[2] for p in parts])
    Tt = [R.lash_layers(v, Pt, Rt, rt)[0] for v in views]
    clean = [RD.enc(B_real[k] * Tt[k] + l_lash * (1 - Tt[k])) for k in range(3)]
cov_true = 1 - canvas(Tt, 1.0)                                                       # truth lash coverage (blurred) on the canvas
if COND == "A": noise = rng.normal(0, 0.75, (Y1, W)).astype(np.float32)
else:
    noise = cv2.GaussianBlur(rng.normal(0, 1, (Y1, W)).astype(np.float32), (0, 0), 1.5); noise *= 4.4 / noise[mask_c].std()
obs_c = canvas([c for c in clean]) + noise; obs_c = np.where(mask_c, obs_c, canvas(clean))
obs_t = tile_t(obs_c); mk_t = tile_t(mask_c.astype(np.float32))
log(f"truth: {len(Pt)} strands ({sum(c['N'] for c in truth if c['kind'] == 'single')} singles, {sum(c['N'] for c in truth if c['kind'] == 'clump')} in clumps); cond {COND}")
log("refitting the background to the synthetic frame with NO lashes (as on real data)"); B_fit = fit_bg(obs_t, 300); mc2_gpu.guard("bgfit")
B_fit_c = canvas(B_fit); obs_full = torch.as_tensor(obs_c, device=dev); mask_full = torch.as_tensor(mask_c.astype(np.float32), device=dev); B_full = torch.as_tensor(B_fit_c, device=dev)

# ------------------------------------------------------------------ lift (mc2_clump's, verbatim logic)
rl_s = torch.linspace(0, RL.length, 600, device=dev); rl_px = proj(RL.torch_xyz(rl_s)[0][None])[0].cpu().numpy()
def lift(P2, n_init, noise=None):
    cands_s = []
    for PP in (P2, P2[::-1].copy()):
        s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
        for ds in (-3.0, -1.5, 0.0, 1.5, 3.0): cands_s.append((PP, min(max(s_near + ds, 0.0), float(RL.length))))
    G = np.array(np.meshgrid(np.arange(-70, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T
    Gt = torch.as_tensor(G, dtype=torch.float32, device=dev); best = None
    for PP, s0 in cands_s:
        tgt_ = torch.as_tensor(PP, dtype=torch.float32, device=dev); Mg_ = torch.zeros(len(G), 13, device=dev); Mg_[:, 0] = s0; Mg_[:, 3] = Gt[:, 0]; Mg_[:, 4] = Gt[:, 1]; Mg_[:, 8] = Gt[:, 1]; Mg_[:, 2] = Gt[:, 2]; Mg_[:, 5] = Gt[:, 3]; Mg_[:, 6] = W_FIX; Mg_[:, 7] = 0.4
        with torch.no_grad():
            q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, len(PP), device=dev)[None]; e_ = (proj(MG.curve_at(RL, Mg_, q)) - tgt_[None]).norm(dim=-1); L_ = torch.log1p((e_ / 2) ** 2).mean(1); j_ = int(torch.argmin(L_))
        if best is None or float(L_[j_]) < best[0]: best = (float(L_[j_]), PP, Mg_[j_].clone(), float(Gt[j_, 4]))
    _, P2, m0, f00 = best; tgt = torch.as_tensor(P2, dtype=torch.float32, device=dev); Q = len(P2)
    raw = m0[None].clone().requires_grad_(True); f0 = torch.tensor([f00], device=dev).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05)
    for it in range(150):
        opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9)
        e = (proj(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q, device=dev)[None])) - tgt[None]).norm(dim=-1)
        Pall, _ = MG.lash_curves(RL, Mx); qa = proj(Pall)[0]; za = ((Pall[0] - views[0].C) * views[0].fw).sum(-1)
        gx = (qa[:, 0] / (W - 1)) * 2 - 1; gy = (qa[:, 1] / (occ_depth.shape[0] - 1)) * 2 - 1
        zo = Fn.grid_sample(occ_depth[None, None], torch.stack([gx, gy], -1)[None, None], mode="nearest", align_corners=True)[0, 0, 0]
        (torch.log1p((e / 2) ** 2).mean() + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum() + 5.0 * (torch.relu(za - zo + 0.1) ** 2).mean()).backward(); opt.step()
    Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach()[0]
    nz = torch.randn(NMAX, 6, device=dev) if noise is None else noise.clone(); nz[0] = 0
    c = dict(Mg=Mx.clone(), M0g=Mx.clone(), p=torch.tensor([math.log(0.3), math.log(6.0), math.log(0.15), 0.0, math.log(0.4 / 0.6)], device=dev), N=int(n_init), noise=nz)
    return c, float(e.detach().median())

# ------------------------------------------------------------------ crop scoring + local refinement
def crop_of(P, pad=30):
    q = proj(P).reshape(-1, 2).detach().cpu().numpy(); x0, y0 = np.floor(q.min(0)) - pad; x1, y1 = np.ceil(q.max(0)) + pad
    x0, x1 = int(max(0, x0)), int(min(W, x1)); y0, y1 = int(max(0, y0)), int(min(Y1, y1))
    if x1 - x0 < 8 or y1 - y0 < 8: return None
    return x0, y0, x1 - x0, y1 - y0
def crop_loss(T, cr):
    x0, y0, w, h = cr; sl = (slice(y0, y0 + h), slice(x0, x0 + w)); p = RD.enc(B_full[sl] * T + l_lash * (1 - T))
    return (huber((p - obs_full[sl]) / SIG_N) * mask_full[sl]).sum()
def gain_of(c, cr, vc):
    with torch.no_grad():
        P, Rr, r = clump_strands(c); T = R.lash_layers(vc, P, Rr, r)[0]; return float(crop_loss(torch.ones_like(T), cr) - crop_loss(T, cr))
def refine(c, cr, vc, iters=REFIT_IT):
    c = dict(c); dM = torch.zeros(len(geo), device=dev, requires_grad=True); p = c["p"].clone().requires_grad_(True); Mg0 = c["Mg"].clone()
    opt = torch.optim.Adam([{"params": [dM], "lr": 0.01}, {"params": [p], "lr": 0.02}])
    for it in range(iters):
        opt.zero_grad(); Mg = Mg0.clone(); Mg = Mg.index_add(0, torch.tensor(geo, device=dev), dM); cc = dict(c, Mg=Mg, p=p)
        P, Rr, r = clump_strands(cc); T = R.lash_layers(vc, P, Rr, r)[0]
        prior = ((dM / tether) ** 2).sum() * 0.5 + ((p[0] - math.log(0.3)) / 0.7) ** 2 * 0.5 + ((p[1] - math.log(6.0)) / 0.7) ** 2 * 0.5 + ((p[2] - math.log(0.15)) / 0.7) ** 2 * 0.5
        (crop_loss(T, cr) + prior).backward(); opt.step()
    with torch.no_grad(): Mg = Mg0.index_add(0, torch.tensor(geo, device=dev), dM.detach())
    return dict(c, Mg=Mg, p=p.detach())
# ---- fast path (sr_lash scoring + differentiable torch copy of its coverage for the refinement); nvdiffrast kept for the cross-check
if FAST:
    import mc2_fastscore as MF
    FS = MF.FastScorer(B_fit_c, obs_c, mask_c, y_off=0); FS.set_state(torch.zeros(0, 21, 3, device=dev), None, None)
    log(f"fast scorer: sr_lash band rows {FS.v.y0}..{FS.v.y0 + FS.v.h}; mask pixels outside it {FS.mask_lost:.0f} of {mask_c.sum()}")
    def gain_fast(c):
        with torch.no_grad(): P, Rr, r = clump_strands(c)
        return float(FS.gain(P, 2 * Rr, r))
    def refine_fast(c, rect, iters=REFIT_IT):
        c = dict(c); dM = torch.zeros(len(geo), device=dev, requires_grad=True); p = c["p"].clone().requires_grad_(True); Mg0 = c["Mg"].clone(); idx = torch.tensor(geo, device=dev)
        opt = torch.optim.Adam([{"params": [dM], "lr": 0.01}, {"params": [p], "lr": 0.02}])
        for it in range(iters):
            opt.zero_grad(); cc = dict(c, Mg=Mg0.index_add(0, idx, dM), p=p); P, Rr, r = clump_strands(cc)
            prior = ((dM / tether) ** 2).sum() * 0.5 + ((p[0] - math.log(0.3)) / 0.7) ** 2 * 0.5 + ((p[1] - math.log(6.0)) / 0.7) ** 2 * 0.5 + ((p[2] - math.log(0.15)) / 0.7) ** 2 * 0.5
            (FS.crop_loss(P, 2 * Rr, r, rect) + prior).backward(); opt.step()
        return dict(c, Mg=Mg0.index_add(0, idx, dM.detach()), p=p.detach())
    def refine_bg(c, rect, iters=REFIT_IT, with_lash=True, PEN=50.0):
        """profile gain over the nuisance background: lash params AND a local background correction refined together; returns
        (data loss + background penalty) at the optimum; with_lash False = the same background freedom with no lash"""
        c = dict(c); bg = MF.LocalBG(rect[3], rect[2], dev); idx = torch.tensor(geo, device=dev)
        dM = torch.zeros(len(geo), device=dev, requires_grad=True); p = c["p"].clone().requires_grad_(True); Mg0 = c["Mg"].clone()
        groups = [{"params": list(bg.parameters()), "lr": 0.02}] + ([{"params": [dM], "lr": 0.01}, {"params": [p], "lr": 0.02}] if with_lash else [])
        opt = torch.optim.Adam(groups)
        for it in range(iters + 1):
            opt.zero_grad()
            if with_lash:
                cc = dict(c, Mg=Mg0.index_add(0, idx, dM), p=p); P, Rr, r = clump_strands(cc); Ld = FS.crop_loss(P, 2 * Rr, r, rect, bg())
                prior = ((dM / tether) ** 2).sum() * 0.5 + ((p[0] - math.log(0.3)) / 0.7) ** 2 * 0.5 + ((p[1] - math.log(6.0)) / 0.7) ** 2 * 0.5 + ((p[2] - math.log(0.15)) / 0.7) ** 2 * 0.5
            else: Ld = FS.crop_loss(None, None, None, rect, bg()); prior = 0.0
            obj = Ld + PEN * bg.penalty()
            if it == iters: return (float(obj), dict(c, Mg=Mg0.index_add(0, idx, dM.detach()), p=p.detach()) if with_lash else None)
            (obj + prior).backward(); opt.step()
    def gain_bg(c, rect):
        o0, _ = refine_bg(c, rect, with_lash=False); o1, cR = refine_bg(c, rect, with_lash=True); return o0 - o1, cR
    def where_it_went(c):
        """truth coverage along the (refined) strands' own projections: the label of a proposal is where it ENDS, not where it started"""
        with torch.no_grad(): P, _, _ = clump_strands(c); q = proj(P).cpu().numpy()
        hits = []
        for qq in q:
            qi = np.round(qq).astype(int); ok = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < Y1)
            if ok.sum() < 3: continue
            ok[ok] &= mask_c[qi[ok, 1], qi[ok, 0]]
            if ok.sum() < 3: continue
            hits.append(float(covd[qi[ok, 1], qi[ok, 0]].mean()))
        return round(float(np.mean(hits)), 3) if hits else None
N_EVAL = [0]
def evaluate(P2, n0, kind, label, extra=None):
    N_EVAL[0] += 1
    if N_EVAL[0] % 20 == 0: json.dump(dict(partial=True, records=recs), open(OUT + f"partial_{COND}{SEED}{TAGF}.json", "w"))
    rec = dict(kind=kind, label=label, N=int(n0), polyline=np.round(P2, 1).tolist())
    c, err = lift(P2, n0); rec["lift_err_px"] = round(err, 2)
    with torch.no_grad(): P, _, _ = clump_strands(c)
    if FAST:
        rect = FS.rect_of(P)
        if rect is None or not FS.in_band(P): rec["skip"] = "outside the sr band"; return rec
        cF = refine_fast(c, rect); gb, cB = gain_bg(c, rect)
        rec["g_raw"] = round(gain_fast(c), 2); rec["g_ref"] = round(gain_fast(cF), 2); rec["g_refbg"] = round(gb, 2)
        rec["hit_raw"], rec["hit_ref"], rec["hit_refbg"] = where_it_went(c), where_it_went(cF), where_it_went(cB)
        if n0 > 1:
            c1 = dict(c, N=1); cF1 = refine_fast(c1, rect); gb1, cB1 = gain_bg(c1, rect)
            rec["g_raw1"] = round(gain_fast(c1), 2); rec["g_ref1"] = round(gain_fast(cF1), 2); rec["g_refbg1"] = round(gb1, 2)
            rec["hit_raw1"], rec["hit_ref1"], rec["hit_refbg1"] = where_it_went(c1), where_it_went(cF1), where_it_went(cB1)
        rec.update(extra or {}); return rec
    cr = crop_of(P)
    if cr is None: rec["skip"] = "crop"; return rec
    vc = RD.View(scene.cam, cr[0], cr[1], cr[2], cr[3], ss=3)
    rec["g_raw"] = round(gain_of(c, cr, vc), 2); cR = refine(c, cr, vc); rec["g_ref"] = round(gain_of(cR, cr, vc), 2)
    if n0 > 1:                                      # also the guide alone (single), raw and refined
        c1 = dict(c, N=1); rec["g_raw1"] = round(gain_of(c1, cr, vc), 2); rec["g_ref1"] = round(gain_of(refine(c1, cr, vc), cr, vc), 2)
    rec.update(extra or {}); return rec

def resample(P, n=16):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] < 1: return None
    q = np.linspace(0, s[-1], n); return np.stack([np.interp(q, s, P[:, k]) for k in range(2)], -1)
covd = cv2.dilate((cov_true > 0.03).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
def cov_along(P2):
    q = np.round(P2).astype(int); q[:, 0] = q[:, 0].clip(0, W - 1); q[:, 1] = q[:, 1].clip(0, Y1 - 1); return float(cov_true[q[:, 1], q[:, 0]].mean()), float(covd[q[:, 1], q[:, 0]].mean())
def in_band(P2):
    q = np.round(P2).astype(int); ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < Y1)
    return ok.all() and mask_c[q[:, 1], q[:, 0]].mean() > 0.6

recs = []; t0 = time.time()
if FAST:                                   # the two renderers on the SAME strands (truth clumps / singles as proposals, exact geometry)
    chk = []
    for c in truth[:6] + truth[20:26]:
        with torch.no_grad(): P, _, _ = clump_strands(c)
        cr = crop_of(P)
        if cr is None: continue
        vc = RD.View(scene.cam, cr[0], cr[1], cr[2], cr[3], ss=3); rr = FS.rect_of(P); chk.append((gain_fast(c), gain_of(c, cr, vc), gain_bg(c, rr)[0] if rr else 0.0))
    chk = np.array(chk); log("gain check on exact truth objects [sr_lash fixed bg, nvdiffrast fixed bg, sr profile over local bg]:", np.round(chk, 1).tolist(), "corr sr/nvdr", round(float(np.corrcoef(chk[:, :2].T)[0, 1]), 3))
# TRUE1 / FALSE1 from each truth strand
with torch.no_grad(): Ptp = proj(Pt).cpu().numpy()
for i in range(len(Pt)):
    q = Ptp[i]; qi = np.round(q).astype(int); ok = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < Y1)
    ok[ok] &= mask_c[qi[ok, 1], qi[ok, 0]]
    if ok.sum() < 6: continue
    P2 = resample(q[ok])
    if P2 is None or np.linalg.norm(P2[-1] - P2[0]) < 20: continue
    vis = cov_along(P2)[0]
    recs.append(evaluate(P2, 1, "TRUE1", 1, dict(truth_cov=round(vis, 3))))
    d = P2[-1] - P2[0]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    for _ in range(4):
        Ps = P2 + nrm * rng.choice([-1, 1]) * rng.uniform(7, 12)
        if in_band(Ps) and cov_along(Ps)[1] < 0.05: recs.append(evaluate(Ps, 1, "FALSE1", 0)); break
    if len(recs) % 20 == 0: log(f"{len(recs)} proposals scored ({time.time() - t0:.0f} s)"); mc2_gpu.guard("calib"); json.dump(dict(partial=True, records=recs), open(OUT + f"partial_{COND}{SEED}{TAGF}.json", "w"))
# FAN / FALSEFAN
for c in truth:
    if c["kind"] != "clump": continue
    with torch.no_grad(): Pg, _ = MG.lash_curves(RL, c["Mg"][None]); q = proj(Pg)[0].cpu().numpy()
    qi = np.round(q).astype(int); ok = (qi[:, 0] >= 0) & (qi[:, 0] < W) & (qi[:, 1] >= 0) & (qi[:, 1] < Y1); ok[ok] &= mask_c[qi[ok, 1], qi[ok, 0]]
    if ok.sum() < 6: continue
    P2 = resample(q[ok])
    if P2 is None or np.linalg.norm(P2[-1] - P2[0]) < 20: continue
    recs.append(evaluate(P2, c["N"], "FAN", 1, dict(truth_N=c["N"])))
    d = P2[-1] - P2[0]; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    for _ in range(6):
        Ps = P2 + nrm * rng.choice([-1, 1]) * rng.uniform(10, 15)
        if in_band(Ps) and cov_along(Ps)[1] < 0.05: recs.append(evaluate(Ps, c["N"], "FALSEFAN", 0)); break
mc2_gpu.guard("calib")
# NOISE
angs = [math.atan2(*(np.array(r_["polyline"][-1]) - np.array(r_["polyline"][0]))[::-1]) for r_ in recs if r_["kind"] == "TRUE1"]
ys, xs = np.nonzero(mask_c & ~covd); n_noise = 0; tries = 0
while n_noise < 50 and tries < 5000:
    tries += 1; j = int(rng.integers(len(xs))); a = angs[int(rng.integers(len(angs)))]; L = rng.uniform(40, 100)
    P2 = np.array([xs[j], ys[j]], float)[None] + np.linspace(-0.5, 0.5, 16)[:, None] * L * np.array([math.cos(a), math.sin(a)])[None]
    if in_band(P2) and cov_along(P2)[1] < 0.02: recs.append(evaluate(P2, 1, "NOISE", 0)); n_noise += 1
mc2_gpu.guard("calib")
# DET: mc2_clump's residual-ridge proposer on the synthetic residual (empty model)
resid = (B_fit_c * 0 + canvas([RD.enc(b) for b in B_fit]) - obs_c) * mask_c
g = cv2.GaussianBlur(resid.astype(np.float32), (0, 0), 1.5); dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1)
lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2); ridge = (-lam > np.percentile(-lam[mask_c], 96)) & (g > 2.0) & mask_c
n_, lab, st_, cen = cv2.connectedComponentsWithStats(ridge.astype(np.uint8), 8); comps = []
for k in range(1, n_):
    yy, xx = np.nonzero(lab == k)
    if len(xx) < 18: continue
    P2 = np.stack([xx, yy], 1).astype(np.float64); cc = P2.mean(0); _, _, vt = np.linalg.svd(P2 - cc, full_matrices=False); t = (P2 - cc) @ vt[0]
    P2 = P2[np.argsort(t)]; P2 = P2[np.linspace(0, len(P2) - 1, 16).round().astype(int)]; comps.append(dict(P=P2, c=cc, a=math.atan2(vt[0][1], vt[0][0]) % math.pi, n=len(xx)))
used = [False] * len(comps); groups = []
for i in sorted(range(len(comps)), key=lambda i: -comps[i]["n"]):
    if used[i]: continue
    gi = [i]; used[i] = True
    for j in range(len(comps)):
        if used[j]: continue
        da = abs(comps[i]["a"] - comps[j]["a"]) % math.pi; da = min(da, math.pi - da)
        if np.linalg.norm(comps[i]["c"] - comps[j]["c"]) < 45 and da < math.radians(25): gi.append(j); used[j] = True
    groups.append(gi)
log(f"DET: {len(comps)} residual components -> {len(groups)} proposals")
for g_ in groups[:120]:
    P2 = comps[g_[0]]["P"]; n0 = min(NMAX, max(1, len(g_) + sum(comps[j]["n"] for j in g_) // 60)); cv_, cd_ = cov_along(P2)
    recs.append(evaluate(P2, n0, "DET", int(cd_ > 0.5), dict(truth_cov=round(cv_, 3), truth_hit=round(cd_, 3))))
json.dump(dict(partial=True, records=recs), open(OUT + f"partial_{COND}{SEED}{TAGF}.json", "w")); log(f"done: {len(recs)} proposals in {time.time() - t0:.0f} s")
json.dump(dict(cond=COND, seed=SEED, fast=FAST, n_truth_strands=int(len(Pt)), refit_iters=REFIT_IT, records=recs), open(OUT + f"calib_{COND}{SEED}{TAGF}.json", "w"), indent=0)
np.savez_compressed(OUT + f"calib_{COND}{SEED}{TAGF}.npz", obs=obs_c, clean=canvas(clean), cov_true=cov_true, B_fit=canvas([RD.enc(b) for b in B_fit]), mask=mask_c, P_true_px=Ptp)
log("saved", OUT)
