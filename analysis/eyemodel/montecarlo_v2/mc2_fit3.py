"""Step (iii) rerun with the CALIBRATED acceptance rule (coordinator 2026-12-24; calibration in step2c/calib/, RESULTS 'Acceptance rule').
Same data, poses, backgrounds, optics and joint refit as mc2_closed.py (closed C1 frames posed by cl7 o T_CO V19, closed background = V19
bgc x a coarse gain, f531 motion background); only the BIRTH / DEATH decisions change:
  births    SINGLE strands (lifted 2D proposal, lift gate 8 px), each REFINED locally (60 Adam steps on the crop of 2 reference views,
            differentiable torch copy of sr_lash's coverage) BEFORE the decision; scored exactly with sr_lash propose() on every scoring
            view (closed: closed_train[::4]; stage C: f531 (tall sr view, rows 0-575, Unity occluder z-buffer) + the closed views)
  accept    mean gain over the informative views > TAU per strand (TAU 20 Huber units, sigma 4; 40 = the zero-false-accept setting),
            background FIXED during the decisions
  clumps    grown MEMBER BY MEMBER: every member is its own accepted single strand; clump = metadata (root within 25 px and direction
            within 20 deg of an earlier strand in the reference view), so a fan's combined gain = the sum of its refined members
  per round joint refit of all strands + backgrounds (nvdiffrast, as mc2_closed), then DEATHS: a strand whose keep value (mean over the
            views of the loss increase on removal) is < TAU is removed
  anchors   the closure agent's 16 closed-stack lashes start the closed side and face the same death test
CUE REVIEW (CUE_REVIEW.md, L22) applied: f531 birth proposals = LASH_SYNTH strokes (HANDOFF filter: mean_alpha > 0.6, length > 40 px,
pupil interior 0.85 r excluded) + log-ridge centre lines (Afshar log front end; sparkle masked) + Valentin's strokes as direction hints;
closed proposals = closed-residual ridges in the reference frame. Not yet in: V19 ridge guides, EyelashNet / OpenIRIS region priors, stacks.
Outputs: step3/<tag>/closed.npz + closed.json + moves.json (the mc2_closed format: mc2_figs step3 / mc2_to_t9 work unchanged), and
step3/<tag>_tau40/ with the strands whose final keep value > 40."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("fit3 calibrated rule (closed -> f531)")
import numpy as np, torch, cv2, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cuda_tools"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG
import importlib.util as _iu
_spec = _iu.spec_from_file_location("gpu_lock", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "closure", "gpu_lock.py"))
_gl = _iu.module_from_spec(_spec); _spec.loader.exec_module(_gl); _gl._held = True; sys.modules["gpu_lock"] = _gl
from c1data import C1
import mc2_fastscore as MF, mc2_streaks as MS, mc2_defocus_mf as MDF, mc2_render_batch as MRB, mc2_lidband as LB
if os.environ.get("MC2_FAST", "0") == "1":
    def _crop_T_nockpt(s, P, wv, rho, rect):
        """FAST: MF.FastScorer.crop_T without gradient checkpointing for <= 4 strands (the per-proposal refinement of ONE strand: the
        checkpoint only re-ran the forward in the backward; memory is small); identical values and gradients"""
        if P.shape[0] > 4: return _crop_T_orig(s, P, wv, rho, rect)
        seg2, _, segl, rho_ = s.R.segments(P, wv, rho); x0, y0, w, h = rect; v = s.v
        ys, xs = torch.meshgrid(torch.arange(y0, y0 + h, device=s.dev, dtype=torch.float32), torch.arange(x0, x0 + w, device=s.dev, dtype=torch.float32), indexing="ij")
        p = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1); zo = v.zocc[y0 - v.y0:y0 - v.y0 + h, x0 - v.x0:x0 - v.x0 + w].reshape(-1)
        N = P.shape[0]; K1 = seg2.shape[0] // N; S = torch.zeros(h * w, device=s.dev)
        for l in range(N): S = S + torch.log1p(-(rho_[l] * MF._lash_max_cov(seg2[l * K1:(l + 1) * K1], p, zo)).clamp(max=0.999))
        return torch.exp(S).reshape(h, w)
    _crop_T_orig = MF.FastScorer.crop_T; MF.FastScorer.crop_T = _crop_T_nockpt
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06
TAG = os.environ.get("MC2_TAG", "fit3"); OUT = DA.OUT + f"step3/{TAG}/"; os.makedirs(OUT, exist_ok=True)
dev = RD.dev; torch.manual_seed(0); SIG_N = 4.0; CL = 0.25; W_FIX = 0.09; NMAX = 20
TAU = float(os.environ.get("MC2_TAU", "20")); GATE = 8.0; REF_IT = 60; TALL = DA.OUT + "views/f531_tall_static.npz"
# fit5 (HANDOFF_fit5.md, 2026-12-25): MC2_ROOTBAND_MM > 0 restricts EVERY closed-view likelihood (joint refit, background, per-frame pose,
# births / deaths scorers, reported closed rms) to a band of that many mm (in px at the closed root depth) around the projected ROOT CURVE:
# closed-lid lash tips are contact-deflected (Valentin's squeeze; mc2_contact_test), so closed views constrain only the roots + near-root
# segment; the free shape comes from f531. The closed views are also cropped to the band's rows (speed; nothing scored is lost).
# MC2_SMOKE=1: a ~5 min path test (4 + 2 closed frames, 2 closed scoring views, iterations / 10, every birth accepted, the lower half of
# the keep values killed, one strand moved fully out of every view) -- exercises birth, death, out-of-view, save; numbers meaningless.
# fit6 (coordinator 2026-12-25 after fit5: 85 of 105 deaths were strands the joint refit walked off their own f531 evidence):
#   MC2_TETHER_PX > 0: during every joint refit each strand's f531 projection is tethered to its position at acceptance (anchors: after the
#   first f531 refit), penalty 0.5 sum over its 21 points (|dq| / TETHER_PX)^2;
#   MC2_SHAPE2=1: total turn of the 3D polyline (sum of joint angles) hinge at 0.36 rad (Kerbiriou), K (turn - 0.36)^2 with K calibrated so a
#   1 rad turn costs the MEDIAN ACCEPTED GAIN of fit5 (91.4 Huber units -> K = 91.4 / 0.64^2 = 223 per rad^2), and a length prior
#   0.5 ((L - 7.3) / 1.0)^2 on the model length L (root to tip incl. the hidden root part); both in the refit AND the birth refinement
#   (replace the v2 marks-based turn hinge).
TETHER = float(os.environ.get("MC2_TETHER_PX", "0")); SHAPE2 = os.environ.get("MC2_SHAPE2", "0") == "1"; K_TURN = float(os.environ.get("MC2_K_TURN", str(91.4 / 0.64 ** 2)))
def poly_turn(P):
    """total turn (rad) of polylines P (..., K, 3): sum of the angles between consecutive segments (differentiable, atan2 form)"""
    d = P[..., 1:, :] - P[..., :-1, :]; a, b = d[..., 1:, :], d[..., :-1, :]
    return torch.atan2(torch.cross(a, b, dim=-1).norm(dim=-1) + 1e-12, (a * b).sum(-1)).sum(-1)
# blur-aware proposals (coordinator 2026-12-25, mc2_streaks.py): MC2_STREAKS=1 adds the multi-scale (sigma 3-8 px) WIDE-STREAK generator on
# f531 with its own cap MC2_MAXP_STREAK (default 60, evaluated after the regular MAXP proposals, so attribution is clean);
# MC2_BLURDEPTH=1 gives every f531 lift a camera-depth prior from the proposal's blur profile (thin lens 81.7 / 0.5 / PSF 1.06).
STREAKS = os.environ.get("MC2_STREAKS", "0") == "1"; MAXP_S = int(os.environ.get("MC2_MAXP_STREAK", "60")); BLURDEPTH = os.environ.get("MC2_BLURDEPTH", "0") == "1"; W_ZP = 0.2
# MC2_FAST=1 (coordinator 2026-12-25 speed-up; profile: the joint refit was Python / launch bound, ~2 s per iteration for ~0.2 s of
# rendering): strands of single-lash clumps built in ONE batched lash_curves call; the refit builds the strands ONCE per iteration and
# back-propagates the summed loss of all tiles in one backward; the priors and the background penalties vectorised; lifts batched across
# proposals (lift_batch: the grid search and the 150 Adam steps for many proposals in one tensor; Adam is element-wise, so a summed loss
# of independent proposals gives each the same update as alone). Same model and objective; equivalence test: mc2_fast_equiv.py.
# MC2_LIDBAND=1 (Valentin 2026-12-25, corrected): lashes and lash shadows DO live in the lid-margin / lid-shadow zones (not masked); a strand
# must not run ALONG a lid contour (margin, lid-lip shadow edges; mc2_lidband): f531 proposals hugging a contour (within 3 px and 20 deg over
# > 30 % of the length) are rejected before the lift, and every refit / refinement adds mc2_lidband.hug_penalty_torch (~100+ for a strand
# hugging over half its length ~ a median accepted gain); crossing the zones at other angles is free
LIDBAND = os.environ.get("MC2_LIDBAND", "0") == "1"
FAST = os.environ.get("MC2_FAST", "0") == "1"; REALRULE = os.environ.get("MC2_SMOKE_REALRULE", "0") == "1"   # smoke data, the real decision rule (equivalence tests)
ROOTBAND = float(os.environ.get("MC2_ROOTBAND_MM", "0")); SMOKE = os.environ.get("MC2_SMOKE", "0") == "1"; ITS = 0.1 if (SMOKE and os.environ.get("MC2_SMOKE_FULLITS", "0") != "1") else 1.0
def IT(n): return max(3, int(round(n * ITS)))
DIAG = os.environ.get("MC2_DIAG", "0") == "1"; SHAPE = os.environ.get("MC2_SHAPE", "0") == "1"; BEND = os.environ.get("MC2_BEND", "0") == "1"; NA = int(os.environ.get("MC2_ROUNDS_A", "3")); NC = int(os.environ.get("MC2_ROUNDS_C", "2")); MAXP = int(os.environ.get("MC2_MAXP", "160"))
def log(*a): print(time.strftime("%X"), *a, flush=True)
def huber(r): return torch.sqrt(1 + r * r) - 1

class GainBG(torch.nn.Module):
    """B = softplus(gain field, 80 px knots) x B0 (a fixed lash-free estimate) -- cannot form a lash"""
    def __init__(s, B0, h, w):
        super().__init__(); s.B0 = B0; gh, gw = int(h / 80) + 4, int(w / 80) + 4; s.h, s.w = h, w
        s.gain = torch.nn.Parameter(torch.full((1, 1, gh, gw), math.log(math.e - 1), device=dev))
    def forward(s):
        f = Fn.interpolate(s.gain, size=(int((s.gain.shape[2] - 1) * 80), int((s.gain.shape[3] - 1) * 80)), mode="bicubic", align_corners=True)
        return Fn.softplus(f[0, 0, 120:120 + s.h, 120:120 + s.w]) * s.B0
    def penalty(s):
        g = s.gain[0, 0]; return 50 * (((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum())

def log_inputs():
    """input provenance (LESSONS L25): path + md5 of every input file, compared with HANDOFF_fit5's table"""
    import hashlib
    ld = os.environ.get("MC2_LASHNET_DIR", DA.OUT + "lashnet/v3da_20261224_2108/")
    exp = {DA.OUT + "views/lidbend.json": "a889e170f46c1ddc9c9452627657287d", TALL: "d45f5c44ece76b9ce274eea3452c1b54",
           DA.OUT + "bg/bg_motion.npz": "063c6e609c9e9c8414494a3b3675c8a3", DA.LM + "closure/tomo/V19.npz": "3cc22381794ec573bfd4f0a985fc7940",
           DA.LM + "closure/O_ref.npz": "88a610b6f191d91985d9db49393e3b0f", DA.LM + "closure/closed_lashes_C1.json": "de6e56514fbf4ea05d57e3a7afd3ce6b",
           DA.OUT + "guide_strokes.json": "f84c978a27567d7a70ff575f4060921f", ld + "MD5SUMS.txt": "adfa4cff45caafc1cbe588e3a6efba38",
           ld + "g48686_lash.npz": None, ld + "init_strokes_g48686.json": None}
    for p, e in exp.items():
        h = hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "MISSING"
        log(f"input {p} md5 {h}" + ("" if e is None else (" OK" if h == e else f" MISMATCH (handoff {e})")))
    log(f"flags LIDBAND {LIDBAND} FAST {FAST} REALRULE {REALRULE} STREAKS {STREAKS} MAXP_STREAK {MAXP_S} BLURDEPTH {BLURDEPTH} TETHER_PX {TETHER} SHAPE2 {SHAPE2} K_TURN {K_TURN:.1f} TAG {TAG} TAU {TAU} SHAPE {SHAPE} BEND {BEND} ROUNDS_A {NA} ROUNDS_C {NC} MAXP {MAXP} ROOTBAND_MM {ROOTBAND} SMOKE {SMOKE} LASHNET {ld}")

def main():
    log_inputs()
    scene = SC.Scene(); Rf = RD.Renderer(scene); Rc = RD.Renderer(scene, occluder_roles=())          # closed frames: no f531 occluders
    D = C1(tco_from="V19"); A = MG.anchors(); RL = MG.RootLine(A)
    M = np.load(DA.LM + "closure/O_ref.npz")["M_f531_to_O"]; rx0 = math.radians(+float(M[1, 2]) / 15.5)   # SIGN FIXED 2026-12-24: +4.01 deg (the f531 root line lands on the O border at the same offset as on the f531 border only with +; with - it was 107 px off)
    Rm = torch.tensor([[1, 0, 0], [0, math.cos(rx0), -math.sin(rx0)], [0, math.sin(rx0), math.cos(rx0)]], dtype=torch.float32, device=dev)
    def pose(g):
        R, t = D.pose_closed(g); return R.to(dev).float(), t.to(dev).float()
    def to_closed(P, g):
        R, t = pose(g); return (P @ Rm) @ R.T + t
    # ---------------------------------------------------------------- closed views (3 x-tiles each, rows YC0..1080)
    YC0 = D.YC0; HC = SC.H - YC0; xt = [(0, 520), (480, 1000), (960, 1451)]
    vc = [RD.View(scene.cam, a, YC0, b - a, HC, ss=2) for a, b in xt]
    tr = D.sets["closed_train"]; ho = D.sets["closed_held"][::3] + D.sets["creep_held"][::3]
    if SMOKE:
        _r63 = min(tr, key=lambda g: abs(g - 63000)); tr = sorted(set(list(tr[::16][:3]) + [_r63])); ho = ho[:2]
    def cframe(g):
        im = D.frame(g).astype(np.float32); m = D.mask_closed(im)
        return dict(g=g, obs=[torch.as_tensor(im[YC0:, a:b], device=dev) for a, b in xt], mask=[torch.as_tensor(m[:, a:b], device=dev, dtype=torch.float32) for a, b in xt])
    CT = [cframe(g) for g in tr]; CH = [cframe(g) for g in ho]; log(f"closed train {len(CT)}, held {len(CH)} frames; YC0 {YC0}")
    # closed-side background: the closure agent's background fitted JOINTLY with its lash volume (tomo V19 'bgc', linear light), so the
    # hanging lashes are in the volume, not in the background. (The 85th percentile of the closed frames CONTAINED the lashes: they sway
    # only ~5 deg; REVIEW/R_closed_background_check.png; the anchors then scored worse than no lashes and births starved, 2026-12-24.)
    zv = np.load(DA.LM + "closure/tomo/V19.npz", allow_pickle=True); Bc = zv["bgc"].astype(np.float32); assert int(zv["YC0"]) == YC0 and Bc.shape == (HC, SC.W)
    BcT = [torch.as_tensor(Bc[:, a:b], device=dev).clamp(min=1e-4) for a, b in xt]
    cbg = {fr["g"]: [GainBG(BcT[k], HC, b - a) for k, (a, b) in enumerate(xt)] for fr in CT + CH}
    l_lash = float(RD.dec(8.0))
    def closed_pred(fr, P, Rr, r, k):
        Tk = Rc.lash_layers(vc[k], to_closed(P, fr["g"]), Rr, r)[0]; return RD.enc(cbg[fr["g"]][k]() * Tk + l_lash * (1 - Tk)), Tk
    def closed_loss(frs, P, Rr, r, grad=False):
        tot = 0.0
        for fr in frs:
            for k in range(3):
                if grad: p, _ = closed_pred(fr, P, Rr, r, k)
                else:
                    with torch.no_grad(): p, _ = closed_pred(fr, P, Rr, r, k)
                L = (huber((p - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum()
                if grad: L.backward(retain_graph=True)
                tot += float(L)
        return tot
    def closed_rms(frs, P, Rr, r):
        se = n = 0.0
        with torch.no_grad():
            for fr in frs:
                for k in range(3):
                    p, _ = closed_pred(fr, P, Rr, r, k); se += float((((p - fr["obs"][k]) ** 2) * fr["mask"][k]).sum()); n += float(fr["mask"][k].sum())
        return math.sqrt(se / max(n, 1))
    def fit_cbg(frs, P, Rr, r, iters=60, chunk=25, _check=os.environ.get("MC2_CBG_CHECK", "0") == "1"):
        if FAST and _check:
            g0 = {fr["g"]: [b.gain.detach().clone() for b in cbg[fr["g"]]] for fr in frs}
            _fit_cbg_fast(frs, P, Rr, r, iters, chunk); gf = {g: [b.gain.detach().clone() for b in cbg[g]] for g in g0}
            for g in g0:
                for k in range(3): cbg[g][k].gain.data.copy_(g0[g][k])
            _fit_cbg_loop(frs, P, Rr, r, iters)
            log(f"CBG CHECK: max |gain fast - loop| {max(float((gf[g][k] - cbg[g][k].gain).abs().max()) for g in g0 for k in range(3)):.2e} over {len(g0)} frames")
            return
        if FAST: return _fit_cbg_fast(frs, P, Rr, r, iters, chunk)
        return _fit_cbg_loop(frs, P, Rr, r, iters)
    def _fit_cbg_fast(frs, P, Rr, r, iters=60, chunk=25):
        if True:
            # FAST: every frame's closed background in one Adam (per tile k one stacked (frames, 1, gh, gw) tensor; the per-frame losses are
            # independent, so the element-wise Adam updates equal the per-frame loop's); all frames share the base B0 = BcT[k]
            for c0 in range(0, len(frs), chunk):
                fs = frs[c0:c0 + chunk]
                with torch.no_grad():
                    Ts = [torch.stack([Rc.lash_layers(vc[k], to_closed(P, fr["g"]), Rr, r)[0] for fr in fs]) for k in range(3)]
                    Ob = [torch.stack([fr["obs"][k] for fr in fs]) for k in range(3)]; Mk = [torch.stack([fr["mask"][k] for fr in fs]) for k in range(3)]
                G = [torch.cat([cbg[fr["g"]][k].gain.detach() for fr in fs], 0).clone().requires_grad_(True) for k in range(3)]
                opt = torch.optim.Adam(G, lr=0.03)
                for it in range(IT(iters)):
                    opt.zero_grad(); L = 0.0
                    for k in range(3):
                        b0 = cbg[fs[0]["g"]][k]; g = G[k]
                        f = Fn.interpolate(g, size=(int((g.shape[2] - 1) * 80), int((g.shape[3] - 1) * 80)), mode="bicubic", align_corners=True)[:, 0, 120:120 + b0.h, 120:120 + b0.w]
                        B = Fn.softplus(f) * b0.B0
                        L = L + (huber((RD.enc(B * Ts[k] + l_lash * (1 - Ts[k])) - Ob[k]) / SIG_N) * Mk[k]).sum()
                        q = g[:, 0]; L = L + 50 * (((q[:, :, 2:] - 2 * q[:, :, 1:-1] + q[:, :, :-2]) ** 2).sum() + ((q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]) ** 2).sum())
                    L.backward(); opt.step()
                with torch.no_grad():
                    for j, fr in enumerate(fs):
                        for k in range(3): cbg[fr["g"]][k].gain.data.copy_(G[k][j:j + 1])
            return
    def _fit_cbg_loop(frs, P, Rr, r, iters=60):
        for fr in frs:
            ps = [p_ for b in cbg[fr["g"]] for p_ in b.parameters()]; opt = torch.optim.Adam(ps, lr=0.03)
            with torch.no_grad(): Ts = [Rc.lash_layers(vc[k], to_closed(P, fr["g"]), Rr, r)[0] for k in range(3)]
            for it in range(IT(iters)):
                opt.zero_grad(); L = sum((huber((RD.enc(cbg[fr["g"]][k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k in range(3)) + sum(b.penalty() for b in cbg[fr["g"]]); L.backward(); opt.step()
    # ---------------------------------------------------------------- f531 views (as mc2_clump: motion background trusted where lashes moved)
    tiles = DA.tiles(); band = DA.band_mask(); vf = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
    bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B_stack"]; unres = bz["unresolved_motion"] | ~(bz["spread"] > 8.0)
    def fframe(g):
        im, bad = DA.frame(g); sp = DA.sparkle(im, bad); obs, mask = [], []
        for (nm, x0, y0, w, h, (c0, c1)) in tiles:
            obs.append(torch.as_tensor(im[y0:y0 + h, x0:x0 + w], device=dev)); cols = np.arange(x0, x0 + w)
            mask.append(torch.as_tensor(band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None], device=dev, dtype=torch.float32))
        return dict(g=g, obs=obs, mask=mask)
    F = fframe(DA.F531); FH = [fframe(g) for g in DA.HELD]
    class MBG(torch.nn.Module):
        def __init__(s, k, fr):
            super().__init__(); x0, y0, w, h = tiles[k][1:5]; s.res = torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32)
            s.g = GainBG(RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev), h, w); s.sm = BG.Background(h, w, 1, 0.3, dev)
            s.sm.init_from(RD.dec(fr["obs"][k]).to(dev), torch.ones(1, h, w, device=dev), fr["mask"][k])
        def forward(s): return s.res * s.g() + (1 - s.res) * s.sm.field()[0]
        def penalty(s): return s.g.penalty() + s.sm.penalty()
    fbg = {fr["g"]: [MBG(k, fr) for k in range(3)] for fr in [F] + FH}
    def f_pred(fr, P, Rr, r, k): Tk = Rf.lash_layers(vf[k], P, Rr, r)[0]; return RD.enc(fbg[fr["g"]][k]() * Tk + l_lash * (1 - Tk))
    def f_rms(fr, P, Rr, r):
        with torch.no_grad(): return [float(torch.sqrt((((f_pred(fr, P, Rr, r, k) - fr["obs"][k]) ** 2) * fr["mask"][k]).sum() / fr["mask"][k].sum())) for k in range(3)]
    def fit_fbg(fr, P, Rr, r, iters=150):
        ps = [p_ for b in fbg[fr["g"]] for p_ in b.parameters()]; opt = torch.optim.Adam(ps, lr=0.03)
        with torch.no_grad(): Ts = [Rf.lash_layers(vf[k], P, Rr, r)[0] for k in range(3)]
        for it in range(IT(iters)):
            opt.zero_grad(); L = sum((huber((RD.enc(fbg[fr["g"]][k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k in range(3)) + 0.5 * sum(b.penalty() for b in fbg[fr["g"]]); L.backward(); opt.step()
    # ---------------------------------------------------------------- lash state: clumps only (a single lash = a clump of N 1)
    C = []
    def clump_strands(c):
        N = c["N"]; Mg = torch.cat([c["Mg"][:2], c["Mg"][2:3].clamp(min=0.8), c["Mg"][3:]]); ss, sa, sL = torch.exp(c["p"][0]), torch.exp(c["p"][1]), torch.exp(c["p"][2]); cl = torch.sigmoid(c["p"][3])
        nz = c["noise"][:N]; Mx = Mg[None].repeat(N, 1)
        Mx = torch.stack([Mx[:, 0] + ss * nz[:, 0], Mx[:, 1] + 0.3 * ss * nz[:, 5], (Mx[:, 2] * torch.exp(sL * nz[:, 2])).clamp(min=0.8), Mx[:, 3] + sa * nz[:, 1], Mx[:, 4] + 0.5 * sa * nz[:, 4],
                          Mx[:, 5] + sa * nz[:, 3], Mx[:, 6], Mx[:, 7], Mx[:, 8] + 0.5 * sa * nz[:, 4], Mx[:, 9], Mx[:, 10], Mx[:, 11], Mx[:, 12]], 1)
        P, _ = MG.lash_curves(RL, Mx); Pg, _ = MG.lash_curves(RL, Mg[None]); t = torch.linspace(0, 1, P.shape[1], device=dev)[None, :, None]
        sh = c["shift"] if "shift" in c else 0.0                              # smoke test only: a strand moved out of every view
        return P + cl * t ** 2 * (Pg - P) + sh, torch.full(P.shape[:2], W_FIX / 2, device=dev) * torch.linspace(1, 0.35, P.shape[1], device=dev)[None], torch.sigmoid(c["p"][4]).expand(N)
    _taper = torch.linspace(1, 0.35, MG.NSEG + 1, device=dev)[None] * (W_FIX / 2)
    def strands_fast(cs):
        """all clumps N == 1 (singles: the only kind fit3 / fit4 / fit5 / fit6 create): identical to clump_strands per clump (noise[0] = 0,
        so Mx = Mg with the length clamp and Pg == P), in one batched call"""
        Mg = torch.stack([c["Mg"] for c in cs]); Mg = torch.cat([Mg[:, :2], Mg[:, 2:3].clamp(min=0.8), Mg[:, 3:]], 1)
        P, _ = MG.lash_curves(RL, Mg)
        if any("shift" in c for c in cs): P = P + torch.stack([c["shift"] if "shift" in c else torch.zeros(3, device=dev) for c in cs])[:, None]
        return P, _taper.expand(len(cs), -1), torch.sigmoid(torch.stack([c["p"][4] for c in cs]))
    def strands(skip=None, extra=None):
        if FAST:
            cs = [c for j, c in enumerate(C + ([extra] if extra else [])) if j != skip]
            if cs and all(c["N"] == 1 for c in cs): return strands_fast(cs)
        Ps, Rs, rs = [], [], []
        for j, c in enumerate(C + ([extra] if extra else [])):
            if j == skip: continue
            a, b, r = clump_strands(c); Ps.append(a); Rs.append(b); rs.append(r)
        if not Ps: return torch.zeros(0, MG.NSEG + 1, 3, device=dev), torch.zeros(0, MG.NSEG + 1, device=dev), torch.zeros(0, device=dev)
        return torch.cat(Ps), torch.cat(Rs), torch.cat(rs)
    def new_clump(Mx, N, src):
        c = dict(Mg=Mx.clone(), M0g=Mx.clone(), p=torch.tensor([math.log(0.3), math.log(6.0), math.log(0.15), 0.0, math.log(0.4 / 0.6)], device=dev), N=int(N),
                 noise=torch.randn(NMAX, 6, device=dev), src=src); c["noise"][0] = 0; return c
    rl_s = torch.linspace(0, RL.length, 600, device=dev)
    def lift(P2, N, src, tf, view, zp=None):
        """2D polyline in a view -> guide marks: roots searched along the root curve near either end (+-3 mm), visible fraction free"""
        rl_px = view.proj(tf(RL.torch_xyz(rl_s)[0][None])[0])[0].cpu().numpy(); best = None
        G = np.array(np.meshgrid(np.arange(-80, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T; Gt = torch.as_tensor(G, dtype=torch.float32, device=dev)
        for PP in (P2, P2[::-1].copy()):
            s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
            for ds in (-3.0, -1.5, 0.0, 1.5, 3.0):
                s0 = min(max(s_near + ds, 0.0), float(RL.length)); tgt = torch.as_tensor(PP, dtype=torch.float32, device=dev)
                Mg = torch.zeros(len(G), 13, device=dev); Mg[:, 0] = s0; Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = W_FIX; Mg[:, 7] = 0.4
                with torch.no_grad():
                    q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, len(PP), device=dev)[None]; Pq = MG.curve_at(RL, Mg, q)
                    pq_, zq_ = view.proj(tf(Pq).reshape(-1, 3)); e = (pq_.reshape(len(G), len(PP), 2) - tgt[None]).norm(dim=-1); L = torch.log1p((e / 2) ** 2).mean(1)
                    if zp is not None: L = L + W_ZP * 0.5 * ((zq_.reshape(len(G), len(PP)).mean(1) - zp[0]) / zp[1]) ** 2
                    j = int(torch.argmin(L))
                if best is None or float(L[j]) < best[0]: best = (float(L[j]), Mg[j].clone(), float(Gt[j, 4]), tgt)
        _, M0, f0v, tgt = best; raw = M0[None].clone().requires_grad_(True); f0 = torch.tensor([f0v], device=dev).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05)
        for it in range(150):
            opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9); Q = tgt.shape[0]
            pq_, zq_ = view.proj(tf(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q, device=dev)[None])).reshape(-1, 3)); e = (pq_.reshape(1, Q, 2) - tgt[None]).norm(dim=-1)
            zl = W_ZP * 0.5 * ((zq_.mean() - zp[0]) / zp[1]) ** 2 if zp is not None else 0.0
            (torch.log1p((e / 2) ** 2).mean() + zl + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum()).backward(); opt.step()
        Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach()[0]; return new_clump(Mx, N, src), float(e.detach().median())
    _Gnp = np.array(np.meshgrid(np.arange(-80, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T
    def lift_batch(items, tf, view, chunk=6):
        """FAST: lift() for many proposals at once (same grid, same 150 Adam steps, same losses; returns [(clump, err)] in order).
        items: [(P2 (Q, 2), src, zp or None)], all with the same Q"""
        Gt = torch.as_tensor(_Gnp, dtype=torch.float32, device=dev); nG = len(Gt); out = []
        rl_px = view.proj(tf(RL.torch_xyz(rl_s)[0][None])[0])[0].cpu().numpy()
        for c0 in range(0, len(items), chunk):
            its = items[c0:c0 + chunk]; Q = len(its[0][0]); starts = []                      # per proposal: 10 (direction, ds) starts
            for b, (P2, src, zp) in enumerate(its):
                for PP in (P2, P2[::-1].copy()):
                    s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
                    for ds in (-3.0, -1.5, 0.0, 1.5, 3.0): starts.append((b, min(max(s_near + ds, 0.0), float(RL.length)), PP))
            S = len(starts); Mg = torch.zeros(S, nG, 13, device=dev); Mg[..., 3] = Gt[:, 0]; Mg[..., 4] = Gt[:, 1]; Mg[..., 8] = Gt[:, 1]; Mg[..., 2] = Gt[:, 2]; Mg[..., 5] = Gt[:, 3]; Mg[..., 6] = W_FIX; Mg[..., 7] = 0.4
            Mg[..., 0] = torch.tensor([st[1] for st in starts], device=dev)[:, None]; tg = torch.as_tensor(np.array([st[2] for st in starts]), dtype=torch.float32, device=dev)   # (S, Q, 2)
            zps = [its[st[0]][2] for st in starts]
            with torch.no_grad():
                q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, Q, device=dev)[None]; Pq = MG.curve_at(RL, Mg.reshape(-1, 13), q.repeat(S, 1))
                pq_, zq_ = view.proj(tf(Pq).reshape(-1, 3)); e = (pq_.reshape(S, nG, Q, 2) - tg[:, None]).norm(dim=-1); L = torch.log1p((e / 2) ** 2).mean(2)
                zpt = torch.tensor([[z[0], z[1]] if z is not None else [0.0, 1.0] for z in zps], device=dev); has = torch.tensor([z is not None for z in zps], device=dev).float()
                L = L + has[:, None] * W_ZP * 0.5 * ((zq_.reshape(S, nG, Q).mean(2) - zpt[:, :1]) / zpt[:, 1:]) ** 2
                jbest = L.argmin(1); Lb = L.gather(1, jbest[:, None])[:, 0].cpu().numpy()
            sel = []
            for b in range(len(its)):
                ii = [k for k in range(S) if starts[k][0] == b]; k = ii[int(np.argmin(Lb[ii]))]; sel.append(k)          # first minimum, start order as lift()
            M0 = torch.stack([Mg[k, int(jbest[k])] for k in sel]); f0v = torch.stack([Gt[int(jbest[k]), 4] for k in sel]); tgt = torch.stack([tg[k] for k in sel])
            B = len(its); zb = torch.tensor([[its[b][2][0], its[b][2][1]] if its[b][2] is not None else [0.0, 1.0] for b in range(B)], device=dev); hb = torch.tensor([its[b][2] is not None for b in range(B)], device=dev).float()
            raw = M0.clone().requires_grad_(True); f0 = f0v.clone().requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05)
            for it in range(150):
                opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9)
                pq_, zq_ = view.proj(tf(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q, device=dev)[None])).reshape(-1, 3)); e = (pq_.reshape(B, Q, 2) - tgt).norm(dim=-1)
                zl = hb * W_ZP * 0.5 * ((zq_.reshape(B, Q).mean(1) - zb[:, 0]) / zb[:, 1]) ** 2
                (torch.log1p((e / 2) ** 2).mean(1) + zl + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2)).sum().backward(); opt.step()
            Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach(); em = e.detach().median(1).values.cpu().numpy()
            for b in range(B): out.append((new_clump(Mx[b], 1, its[b][1]), float(em[b])))
        return out
    geo = [0, 1, 2, 3, 4, 5, 8, 12]; tether = torch.tensor([0.4, 0.5, 4.0, 20.0, 15.0, 20.0, 15.0, 0.6], device=dev)
    def refit(iters, use_f531, use_closed=True, ncl=2):
        params = [c["Mg"] for c in C] + [c["p"] for c in C]
        for p_ in params: p_.requires_grad_(True)
        bp = ([p_ for fr in CT for b in cbg[fr["g"]] for p_ in b.parameters()] if use_closed else []) + ([p_ for b in fbg[F["g"]] for p_ in b.parameters()] if use_f531 else [])
        opt = torch.optim.Adam([{"params": [c["Mg"] for c in C], "lr": 0.01}, {"params": [c["p"] for c in C], "lr": 0.02}, {"params": bp, "lr": 0.02}])
        if FAST and C and all(c["N"] == 1 for c in C):
            cbg_k = [[cbg[fr["g"]][k].gain for fr in CT] for k in range(3)] if use_closed else []
            def bg_pen():
                t = 0.0
                for k in range(len(cbg_k)):
                    g = torch.stack([q[0, 0] for q in cbg_k[k]])                  # (frames, gh, gw): the GainBG.penalty of every frame at once
                    t = t + 50 * (((g[:, :, 2:] - 2 * g[:, :, 1:-1] + g[:, :, :-2]) ** 2).sum() + ((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum())
                return t
            M0s = torch.stack([c["M0g"][geo] for c in C]); tq_i = [j for j, c in enumerate(C) if "q0" in c] if TETHER > 0 else []
            q0s = torch.stack([C[j]["q0"] for j in tq_i]) if tq_i else None
            for it in range(IT(iters)):
                opt.zero_grad(); P, Rr, r = strands(); L = 0.0      # strands built ONCE; each tile back-propagated at once (one render graph alive:
                if use_closed:                                      # a single backward of all 9 tiles OOMed at the 3 GB cap), retain_graph on the strand graph only
                    frs_ = [CT[i] for i in np.random.choice(len(CT), ncl, replace=False)]
                    Xs = torch.stack([to_closed(P, fr["g"]) for fr in frs_])                       # the ncl closed frames in ONE batched render per tile
                    for k in range(3):
                        Tk = MRB.lash_layers_batch(Rc, vc[k], Xs, Rr, r); Bk = torch.stack([cbg[fr["g"]][k]() for fr in frs_])
                        pk = RD.enc(Bk * Tk + l_lash * (1 - Tk)); Ob = torch.stack([fr["obs"][k] for fr in frs_]); Mk = torch.stack([fr["mask"][k] for fr in frs_])
                        ((huber((pk - Ob) / SIG_N) * Mk).sum() * (len(CT) / ncl) * 0.25).backward(retain_graph=True)
                if use_f531:
                    for k in range(3):
                        p = f_pred(F, P, Rr, r, k); (huber((p - F["obs"][k]) / SIG_N) * F["mask"][k]).sum().backward(retain_graph=True)
                Mgs = torch.stack([c["Mg"] for c in C]); ps = torch.stack([c["p"] for c in C])
                prior = ((((Mgs[:, geo] - M0s) / tether) ** 2).sum() * 0.5 + (((ps[:, 0] - math.log(0.3)) / 0.7) ** 2).sum() * 0.5 + (((ps[:, 1] - math.log(6.0)) / 0.7) ** 2).sum() * 0.5
                         + (((ps[:, 2] - math.log(0.15)) / 0.7) ** 2).sum() * 0.5 + (((torch.sigmoid(ps[:, 4]) - 0.4) / 0.12) ** 2).sum() * 0.5)
                if SHAPE:
                    turn = 0.5 * (Mgs[:, 4] + Mgs[:, 8]) * Mgs[:, 2]
                    if SHAPE2: prior = prior + (K_TURN * torch.relu(poly_turn(P) - 0.36) ** 2).sum() + (0.5 * ((Mgs[:, 2] - 7.3) / 1.0) ** 2).sum() + (torch.relu(-Mgs[:, 4] * Mgs[:, 8]) * 0.02).sum()
                    else: prior = prior + ((torch.relu(turn.abs() - 20.6) / 10.0) ** 2).sum() * 0.5 + (torch.relu(-Mgs[:, 4] * Mgs[:, 8]) * 0.02).sum()
                    sv = Mgs[:, 0]; dd = (sv[:, None] - sv[None]).abs(); W_ = ((dd < 0.6) & (dd > 0)).float()
                    d2 = ((Mgs[:, None, 3] - Mgs[None, :, 3]) / 6.0) ** 2 + ((Mgs[:, None, 5] - Mgs[None, :, 5]) / 6.0) ** 2
                    prior = prior + ((W_ * d2).sum(1) / (W_.sum(1) + 1.0)).sum() * 0.5
                if q0s is not None:
                    qt = vf[0].proj(P[tq_i].reshape(-1, 3))[0].reshape(len(tq_i), -1, 2); prior = prior + 0.5 * (((qt - q0s) / TETHER) ** 2).sum()
                if LIDBAND: prior = prior + LB.hug_penalty_torch(vf[0].proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2)).sum()
                reg = prior + (bg_pen() if use_closed else 0.0) + 0.5 * sum(b.penalty() for b in fbg[F["g"]]) * float(use_f531)
                (L + reg).backward(); opt.step()
                if it % 50 == 0: mc2_gpu.guard("refit")
            for p_ in params: p_.requires_grad_(False)
            return
        for it in range(IT(iters)):
            opt.zero_grad()
            if use_closed:
                for fr in [CT[i] for i in np.random.choice(len(CT), ncl, replace=False)]:
                    for k in range(3):
                        P, Rr, r = strands(); p, _ = closed_pred(fr, P, Rr, r, k); ((huber((p - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() * (len(CT) / ncl) * 0.25).backward()
            if use_f531:
                for k in range(3):
                    P, Rr, r = strands(); p = f_pred(F, P, Rr, r, k); (huber((p - F["obs"][k]) / SIG_N) * F["mask"][k]).sum().backward()
            prior = sum((((c["Mg"][geo] - c["M0g"][geo]) / tether) ** 2).sum() * 0.5 + ((c["p"][0] - math.log(0.3)) / 0.7) ** 2 * 0.5 + ((c["p"][1] - math.log(6.0)) / 0.7) ** 2 * 0.5
                        + ((c["p"][2] - math.log(0.15)) / 0.7) ** 2 * 0.5 + ((torch.sigmoid(c["p"][4]) - 0.4) / 0.12) ** 2 * 0.5 for c in C)
            if SHAPE and C:                                   # v2 shape priors (coordinator: fit3f's nasal tangle = one-view overfitting)
                Mgs = torch.stack([c["Mg"] for c in C]); turn = 0.5 * (Mgs[:, 4] + Mgs[:, 8]) * Mgs[:, 2]
                if SHAPE2:
                    Pg_ = torch.stack([clump_strands(c)[0][0] for c in C]); prior = prior + (K_TURN * torch.relu(poly_turn(Pg_) - 0.36) ** 2).sum() + (0.5 * ((Mgs[:, 2] - 7.3) / 1.0) ** 2).sum() + (torch.relu(-Mgs[:, 4] * Mgs[:, 8]) * 0.02).sum()
                else: prior = prior + ((torch.relu(turn.abs() - 20.6) / 10.0) ** 2).sum() * 0.5 + (torch.relu(-Mgs[:, 4] * Mgs[:, 8]) * 0.02).sum()
                sv = Mgs[:, 0]; dd = (sv[:, None] - sv[None]).abs(); W_ = ((dd < 0.6) & (dd > 0)).float()
                d2 = ((Mgs[:, None, 3] - Mgs[None, :, 3]) / 6.0) ** 2 + ((Mgs[:, None, 5] - Mgs[None, :, 5]) / 6.0) ** 2
                prior = prior + ((W_ * d2).sum(1) / (W_.sum(1) + 1.0)).sum() * 0.5
            if TETHER > 0:
                tq = [c for c in C if "q0" in c]
                if tq:
                    Pt = torch.stack([clump_strands(c)[0][0] for c in tq]); qt = vf[0].proj(Pt.reshape(-1, 3))[0].reshape(len(tq), -1, 2)
                    prior = prior + 0.5 * (((qt - torch.stack([c["q0"] for c in tq])) / TETHER) ** 2).sum()
            if LIDBAND and C:
                Pl_ = strands()[0]; prior = prior + LB.hug_penalty_torch(vf[0].proj(Pl_.reshape(-1, 3))[0].reshape(Pl_.shape[0], Pl_.shape[1], 2)).sum()
            reg = prior + sum(b.penalty() for fr in CT for b in cbg[fr["g"]]) * float(use_closed) + 0.5 * sum(b.penalty() for b in fbg[F["g"]]) * float(use_f531)
            reg.backward(); opt.step()
            if it % 50 == 0: mc2_gpu.guard("refit")
        for p_ in params: p_.requires_grad_(False)
    def residual_ridges(img_obs, img_pred, mask, occ_px):
        r = np.nan_to_num(img_pred - img_obs) * mask; g = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 1.5)
        dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1); lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)
        rid = (-lam > np.percentile(-lam[mask > 0], 95)) & (g > 2.0) & (mask > 0); occ = np.zeros_like(rid, np.uint8)
        for q in occ_px: cv2.polylines(occ, [np.round(q).astype(np.int32)], False, 1, 7)
        rid &= occ == 0; n, lab, st, cen = cv2.connectedComponentsWithStats(rid.astype(np.uint8), 8); out = []
        for k in range(1, n):
            ys, xs = np.nonzero(lab == k)
            if len(xs) < 15: continue
            P2 = np.stack([xs, ys], 1).astype(float); cc = P2.mean(0); _, _, vt = np.linalg.svd(P2 - cc, full_matrices=False); P2 = P2[np.argsort((P2 - cc) @ vt[0])]
            out.append(P2[np.linspace(0, len(P2) - 1, 14).round().astype(int)])
        return out
    moves = []; stage_scores = {}; t_start = time.time()
    # PER-FRAME RIGID CORRECTION of the lash complex in each closed frame (diagnosis 2026-12-24: an anchor's keep value flips sign between
    # closed frames, +150 -> -430: the lashes move against the posed lid by about their width; T9 applies the same 6-dof test-time pose
    # refinement): X' = Rd (X - c_g) + c_g + td, c_g = the posed root-line centre; prior sigma 1.5 deg, 0.3 mm
    if BEND:
        LBj = json.load(open(DA.OUT + "views/lidbend.json")); KNb = torch.tensor(LBj["knots_mm"], device=dev); Cb = torch.tensor([math.radians(x) for x in LBj["phi_deg_knots"]], device=dev)
        rl_sb = torch.linspace(0, RL.length, 400, device=dev); rl_xb = RL.torch_xyz(rl_sb)[0]
        def _phi(sv):
            n_ = len(Cb); t_ = (sv / RL.length * (n_ - 1)).clamp(0, n_ - 1 - 1e-6); i_ = t_.floor().long(); u_ = t_ - i_; cp = torch.cat([Cb[:1], Cb, Cb[-1:]])
            p0, p1, p2, p3 = cp[i_], cp[i_ + 1], cp[i_ + 2], cp[i_ + 3]
            return 0.5 * ((2 * p1) + (-p0 + p2) * u_ + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u_ ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u_ ** 3)
        _to_closed_flat = to_closed
        def to_closed(P, g):
            """closed pose o Rx(phi(s_root)) in the O frame: each strand rotated about the globe axis by the bend at its root"""
            if P.dim() != 3 or P.shape[0] == 0: return _to_closed_flat(P, g)
            with torch.no_grad(): sr = rl_sb[torch.cdist(P[:, 0], rl_xb).argmin(1)]
            a = _phi(sr)[:, None]; XO = P @ Rm; c_, s_ = torch.cos(a), torch.sin(a)
            XO = torch.stack([XO[..., 0], c_ * XO[..., 1] - s_ * XO[..., 2], s_ * XO[..., 1] + c_ * XO[..., 2]], -1)
            R_, t_ = pose(g); return XO @ R_.T + t_
    _to_closed_rigid = to_closed; DP = {}; PIV = {}
    def _rod(w):
        th = w.norm() + 1e-12; k = w / th; K = torch.zeros(3, 3, device=dev); K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
        return torch.eye(3, device=dev) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)
    def to_closed(P, g):
        X = _to_closed_rigid(P, g)
        if g not in DP: return X
        if g not in PIV:
            with torch.no_grad(): PIV[g] = _to_closed_rigid(RL.torch_xyz(torch.linspace(0, RL.length, 50, device=dev))[0][None], g)[0].mean(0)
        d = DP[g]; c = PIV[g]; return (X - c) @ _rod(d[:3]).T + c + d[3:]
    def fit_dpose(frs, iters=60, chunk=5):
        """per-frame rigid correction of the CURRENT lash set (backgrounds fixed), closed frames only"""
        P, Rr, r = strands()
        if not len(P): return
        if FAST:
            # FAST: frames batched (mc2_render_batch: one nvdiffrast call per tile for `chunk` frames); one Adam over the stacked 6-dof
            # corrections (element-wise: the same updates as one Adam per frame); backgrounds fixed (detached), as in the loop
            P_, Rr_, r_ = P.detach(), Rr.detach(), r.detach()
            for g in [fr["g"] for fr in frs]:
                if g not in PIV:
                    with torch.no_grad(): PIV[g] = _to_closed_rigid(RL.torch_xyz(torch.linspace(0, RL.length, 50, device=dev))[0][None], g)[0].mean(0)
            for c0 in range(0, len(frs), chunk):
                fs = frs[c0:c0 + chunk]; gs = [fr["g"] for fr in fs]
                D = torch.stack([DP.get(g, torch.zeros(6, device=dev)) for g in gs]).clone().requires_grad_(True); opt = torch.optim.Adam([D], lr=0.002)
                with torch.no_grad():
                    X0 = [_to_closed_rigid(P_, g) for g in gs]; Bk = [torch.stack([cbg[g][k]() for g in gs]) for k in range(3)]
                    Ob = [torch.stack([fr["obs"][k] for fr in fs]) for k in range(3)]; Mk = [torch.stack([fr["mask"][k] for fr in fs]) for k in range(3)]
                for it in range(IT(iters)):
                    opt.zero_grad()
                    Xs = torch.stack([(X0[j] - PIV[g]) @ _rod(D[j, :3]).T + PIV[g] + D[j, 3:] for j, g in enumerate(gs)])
                    L = 0.0
                    for k in range(3):
                        Tk = MRB.lash_layers_batch(Rc, vc[k], Xs, Rr_, r_); L = L + (huber((RD.enc(Bk[k] * Tk + l_lash * (1 - Tk)) - Ob[k]) / SIG_N) * Mk[k]).sum()
                    pr = ((D[:, :3] / math.radians(1.5)) ** 2).sum() * 0.5 + ((D[:, 3:] / 0.3) ** 2).sum() * 0.5
                    (L + pr).backward(); opt.step()
                for j, g in enumerate(gs): DP[g] = D[j].detach().clone()
            log("dpose: rot deg " + " ".join(f"{math.degrees(float(DP[f['g']][:3].norm())):.2f}" for f in frs) + " | trans mm " + " ".join(f"{float(DP[f['g']][3:].norm()):.2f}" for f in frs))
            return
        for fr in frs:
            g = fr["g"]; DP[g] = DP.get(g, torch.zeros(6, device=dev)).clone().requires_grad_(True); opt = torch.optim.Adam([DP[g]], lr=0.002)
            for it in range(IT(iters)):
                opt.zero_grad(); L = 0.0
                for k in range(3):
                    p, _ = closed_pred(fr, P.detach(), Rr.detach(), r.detach(), k); L = L + (huber((p - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum()
                pr = ((DP[g][:3] / math.radians(1.5)) ** 2).sum() * 0.5 + ((DP[g][3:] / 0.3) ** 2).sum() * 0.5
                (L + pr).backward(); opt.step()
            DP[g] = DP[g].detach()
        log("dpose: rot deg " + " ".join(f"{math.degrees(float(DP[f['g']][:3].norm())):.2f}" for f in frs) + " | trans mm " + " ".join(f"{float(DP[f['g']][3:].norm()):.2f}" for f in frs))
    cam = scene.cam
    band_info = {}
    if ROOTBAND > 0:
        # ROOT BAND (fit5): per closed frame, the root curve posed exactly as the lashes are (closed pose o lid bend at each root point;
        # the per-frame correction DP is not fitted yet: it moves the roots <= ~0.5 mm, inside the band), dilated by ROOTBAND mm
        sv_ = torch.linspace(0, RL.length, 900, device=dev); Xr = RL.torch_xyz(sv_)[0]
        Cc = torch.tensor(np.asarray(cam.pos, float), dtype=torch.float32, device=dev); Fw = torch.tensor(np.asarray(cam.fwd, float), dtype=torch.float32, device=dev)
        rows_lo, rows_hi, pxmm_all, frac_all = [], [], [], []
        for fr in CT + CH:
            with torch.no_grad():
                X = to_closed(Xr[:, None, :], fr["g"])[:, 0]; q = vc[0].proj(X)[0].cpu().numpy(); zc = ((X - Cc) @ Fw).cpu().numpy()
            pxmm = float(cam.F) / np.median(zc); rad = int(round(ROOTBAND * pxmm)); pxmm_all.append(pxmm)
            bm = np.zeros((HC, SC.W), np.uint8); qq = np.round(q - [0, YC0]).astype(np.int32)
            ok = (qq[:, 0] > -400) & (qq[:, 0] < SC.W + 400) & (qq[:, 1] > -400) & (qq[:, 1] < HC + 400)
            cv2.polylines(bm, [qq[ok]], False, 1, 2 * rad + 1)
            m0 = sum(float(fr["mask"][k].sum()) for k in range(3))
            for k, (a, b) in enumerate(xt): fr["mask"][k] = fr["mask"][k] * torch.as_tensor(bm[:, a:b], device=dev, dtype=torch.float32)
            m1 = sum(float(fr["mask"][k].sum()) for k in range(3)); frac_all.append(m1 / max(m0, 1))
            rr = np.nonzero(bm.any(1))[0]
            if len(rr): rows_lo.append(rr.min()); rows_hi.append(rr.max())
        # crop the closed views to the band's rows (+24 px for the blur), height a multiple of 16 (sr_lash tiles: nothing scored is trimmed)
        r0 = max(0, min(rows_lo) - 24); r1 = min(HC, max(rows_hi) + 25); h16 = int(math.ceil((r1 - r0) / 16) * 16); r0 = max(0, min(r0, HC - h16)); r1 = min(HC, r0 + h16)
        band_info = dict(mm=ROOTBAND, px_per_mm_median=float(np.median(pxmm_all)), band_px=int(round(ROOTBAND * np.median(pxmm_all))), frac_of_closed_mask_kept=float(np.median(frac_all)),
                         rows_full=[int(YC0 + r0), int(YC0 + r1)], YC0_before=int(YC0))
        for fr in CT + CH:
            fr["obs"] = [o[r0:r1].contiguous() for o in fr["obs"]]; fr["mask"] = [m[r0:r1].contiguous() for m in fr["mask"]]
        YC0 = YC0 + r0; HC = r1 - r0; vc = [RD.View(scene.cam, a, YC0, b - a, HC, ss=2) for a, b in xt]
        BcT = [B_[r0:r1].contiguous() for B_ in BcT]; cbg = {fr["g"]: [GainBG(BcT[k], HC, b - a) for k, (a, b) in enumerate(xt)] for fr in CT + CH}
        log(f"ROOT BAND {ROOTBAND} mm = {band_info['band_px']} px (closed root depth: {band_info['px_per_mm_median']:.1f} px/mm); median {100 * band_info['frac_of_closed_mask_kept']:.0f} % of the closed mask kept; closed views cropped to rows {YC0}..{YC0 + HC}")
    def full_c(lst): return np.concatenate([lst[0][:, :500], lst[1][:, 20:500], lst[2][:, 20:]], 1)
    def canvas_f(lst, fill=0.0):
        c_ = np.full((tiles[0][4], SC.W), fill, np.float32)
        for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles): a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c_[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
        return c_
    # ---------------------------------------------------------------- fast views (sr_lash crop-local scoring)
    SF = CT[::4]
    _rf = min(tr, key=lambda g: abs(g - 63000))
    if _rf not in [f["g"] for f in SF]: SF = sorted(SF + [next(f for f in CT if f["g"] == _rf)], key=lambda f: f["g"])
    ONLYF = os.environ.get("MC2_ONLYF", "0") == "1"           # decisions on f531 only (the calibrated setting); closed views reported only
    def cB(fr):
        with torch.no_grad(): return full_c([cbg[fr["g"]][k]().cpu().numpy() for k in range(3)])
    FSc = {fr["g"]: MF.FastScorer.from_dict(MF.view_dict(cam, 0, YC0, SC.W, HC, cB(fr), full_c([o.cpu().numpy() for o in fr["obs"]]),
                                                         full_c([m.cpu().numpy() for m in fr["mask"]]), None, f"closed {fr['g']}")) for fr in SF}
    def fB():
        with torch.no_grad(): return canvas_f([fbg[F["g"]][k]() for k in range(3)])
    FSf = MF.FastScorer.from_static(TALL, fB(), canvas_f(F["obs"]), canvas_f(F["mask"]))
    VC = [(FSc[fr["g"]], (lambda P, g=fr["g"]: to_closed(P, g)), f"closed {fr['g']}") for fr in SF]
    VF = (FSf, (lambda P: P), "f531")
    def sync(views, update_bg=True):
        """after a refit: new backgrounds into the scorers, full state = all current strands posed per view"""
        P, Rr, r = strands()
        for FS, tf, nm in views:
            if update_bg: FS.set_B(fB() if nm == "f531" else cB(next(f for f in SF if f"closed {f['g']}" == nm)))
            FS.set_state(tf(P) if len(P) else P, 2 * Rr, r)
    def refine(c, rviews, iters=REF_IT):
        """local refinement of ONE strand (guide marks + darkness) on the crops of the reference views, background fixed"""
        c = dict(c); idx = torch.tensor(geo, device=dev); dM = torch.zeros(len(geo), device=dev, requires_grad=True); p = c["p"].clone().requires_grad_(True); Mg0 = c["Mg"].clone()
        with torch.no_grad(): P0, _, _ = clump_strands(c)
        rr = [(FS, tf, FS.rect_of(tf(P0))) for FS, tf, nm in rviews]; rr = [(FS, tf, rc) for FS, tf, rc in rr if rc is not None and FS.in_band(tf(P0))]
        if not rr: return c
        opt = torch.optim.Adam([{"params": [dM], "lr": 0.01}, {"params": [p], "lr": 0.02}])
        for it in range(IT(iters)):
            opt.zero_grad(); cc = dict(c, Mg=Mg0.index_add(0, idx, dM), p=p); P, Rr, r = clump_strands(cc)
            L = sum(FS.crop_loss(tf(P), 2 * Rr, r, rc) for FS, tf, rc in rr)
            prior = ((dM / tether) ** 2).sum() * 0.5 + ((torch.sigmoid(p[4]) - 0.4) / 0.12) ** 2 * 0.5
            if SHAPE:
                Mg_ = cc["Mg"]; turn = 0.5 * (Mg_[4] + Mg_[8]) * Mg_[2]
                if SHAPE2: prior = prior + K_TURN * torch.relu(poly_turn(P[0]) - 0.36) ** 2 + 0.5 * ((Mg_[2] - 7.3) / 1.0) ** 2 + torch.relu(-Mg_[4] * Mg_[8]) * 0.02
                else: prior = prior + (torch.relu(turn.abs() - 20.6) / 10.0) ** 2 * 0.5 + torch.relu(-Mg_[4] * Mg_[8]) * 0.02
            if LIDBAND: prior = prior + LB.hug_penalty_torch(vf[0].proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2)).sum()
            (L + prior).backward(); opt.step()
        return dict(c, Mg=Mg0.index_add(0, idx, dM.detach()), M0g=Mg0.index_add(0, idx, dM.detach()), p=p.detach())
    def refine_batch(cs, rviews, iters=REF_IT):
        """FAST: refine() for several single-strand proposals at once against the SAME committed state (geometry, priors and Adam batched;
        each proposal's crop losses on its own rectangles as in refine()); returns (refined clumps, per proposal {view name: rect})"""
        B = len(cs); idx = torch.tensor(geo, device=dev); Mg0 = torch.stack([c["Mg"] for c in cs]); p0 = torch.stack([c["p"] for c in cs])
        with torch.no_grad(): P0, _, _ = strands_fast(cs)
        RR = []
        for b in range(B):
            rr = [(FS, tf, FS.rect_of(tf(P0[b:b + 1])), nm) for FS, tf, nm in rviews]; RR.append([(FS, tf, rc, nm) for FS, tf, rc, nm in rr if rc is not None and FS.in_band(tf(P0[b:b + 1]))])
        act = [b for b in range(B) if RR[b]]
        dM = torch.zeros(B, len(geo), device=dev, requires_grad=True); p = p0.clone().requires_grad_(True)
        opt = torch.optim.Adam([{"params": [dM], "lr": 0.01}, {"params": [p], "lr": 0.02}])
        if act:
            for it in range(IT(iters)):
                opt.zero_grad(); Mg = Mg0.index_add(1, idx, dM); Mgc = torch.cat([Mg[:, :2], Mg[:, 2:3].clamp(min=0.8), Mg[:, 3:]], 1)
                P, _ = MG.lash_curves(RL, Mgc); Rr = _taper.expand(B, -1); r = torch.sigmoid(p[:, 4])
                L = sum(FS.crop_loss(tf(P[b:b + 1]), 2 * Rr[b:b + 1], r[b:b + 1], rc) for b in act for FS, tf, rc, nm in RR[b])
                m = torch.zeros(B, device=dev); m[act] = 1.0
                prior = (m[:, None] * (dM / tether) ** 2).sum() * 0.5 + (m * ((torch.sigmoid(p[:, 4]) - 0.4) / 0.12) ** 2).sum() * 0.5
                if SHAPE:
                    turn = 0.5 * (Mg[:, 4] + Mg[:, 8]) * Mg[:, 2]
                    if SHAPE2: prior = prior + (m * (K_TURN * torch.relu(poly_turn(P) - 0.36) ** 2 + 0.5 * ((Mg[:, 2] - 7.3) / 1.0) ** 2 + torch.relu(-Mg[:, 4] * Mg[:, 8]) * 0.02)).sum()
                    else: prior = prior + (m * ((torch.relu(turn.abs() - 20.6) / 10.0) ** 2 * 0.5 + torch.relu(-Mg[:, 4] * Mg[:, 8]) * 0.02)).sum()
                if LIDBAND: prior = prior + (m * LB.hug_penalty_torch(vf[0].proj(P.reshape(-1, 3))[0].reshape(B, P.shape[1], 2))).sum()
                (L + prior).backward(); opt.step()
        out = []
        for b, c in enumerate(cs):
            if not RR[b]: out.append(c); continue
            M_ = Mg0[b].index_add(0, idx, dM[b].detach()); out.append(dict(c, Mg=M_, M0g=M_.clone(), p=p[b].detach()))
        return out, [{nm: rc for FS, tf, rc, nm in RR[b]} for b in range(B)]
    def birth_gain(c, views, own=0):
        """exact sr_lash gain of adding strand c on every view. Decision value = the gain on the proposal's OWN view (the calibrated
        single-view rule), vetoed (-> -inf) if the other informative views together disagree (sum < 0); returns (value, per-view gains)"""
        with torch.no_grad(): P, Rr, r = clump_strands(c)
        gs = []
        for FS, tf, nm in views: gs.append(float(FS.gain(tf(P), 2 * Rr, r)))
        others = [g for j, g in enumerate(gs) if j != own and abs(g) > 1e-3]
        return (gs[own] if sum(others) >= 0 else -1e9), gs
    def commit_where(views, gs):
        for (FS, tf, nm), g in zip(views, gs):
            if abs(g) > 1e-3 and FS.R._pending is not None: FS.commit()
    clump_of = []                                                           # clump id per strand (metadata)
    def assign_clump(c, refview_tf):
        with torch.no_grad(): Pn, _, _ = clump_strands(c); qn = vc[0].proj(refview_tf(Pn).reshape(-1, 3))[0].reshape(Pn.shape[1], 2).cpu().numpy()
        P, _, _ = strands(skip=len(C) - 1)
        if len(P):
            with torch.no_grad(): q = vc[0].proj(refview_tf(P).reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy()
            dn = qn[-1] - qn[0]; best = None
            for j in range(len(q)):
                d0 = np.linalg.norm(q[j, 0] - qn[0]); dj = q[j, -1] - q[j, 0]; a = abs(math.atan2(dn[0] * dj[1] - dn[1] * dj[0], dn @ dj))
                if d0 < 25 and a < math.radians(20) and (best is None or d0 < best[0]): best = (d0, j)
            if best is not None: return clump_of[best[1]]
        return (max(clump_of) + 1) if clump_of else 0
    def deaths(views, stage):
        """remove strands whose keep value (mean over informative views of the loss increase on removal) < TAU; anchors included"""
        n0 = len(C); killed = 0
        for i in range(len(C) - 1, -1, -1):
            gs = [float(FS.removal_gain(i)) for FS, tf, nm in views]; names = [nm for FS, tf, nm in views]
            oi = names.index(C[i].get("own")) if C[i].get("own") in names else 0
            others = [-g for j, g in enumerate(gs) if j != oi and abs(g) > 1e-3]
            keep = -gs[oi] if sum(others) >= 0 else -1e9                       # the birth rule, symmetric: own view > TAU, others not against
            C[i]["keep"] = keep
            if keep < TAU or (SMOKE and not REALRULE and i % 2 == 0):
                for (FS, tf, nm), g in zip(views, gs):
                    FS.R._pending = None
                moves.append(dict(stage=stage, decision="death", src=C[i]["src"], keep=round(keep, 2))); C.pop(i); clump_of.pop(i); killed += 1
                sync(views, update_bg=False)                                   # indices shift: rebuild the states
        log(f"{stage}: deaths {killed} of {n0}"); return killed
    def set_q0(c, force=False):
        """the tether target: the strand's f531 projection at acceptance (fit6)"""
        if TETHER > 0 and (force or "q0" not in c):
            with torch.no_grad(): c["q0"] = vf[0].proj(clump_strands(c)[0][0])[0].detach().clone()
    def births(props, views, rviews, stage, refview_tf, view_for_lift, rnd, own_idx=0, cap=None, depth_img=None):
        acc = 0; t0 = time.time(); cap = MAXP if cap is None else cap; pre = []
        if LIDBAND and stage == "C":
            keep_ = [it_ for it_ in props if not LB.huggers([np.asarray(it_[0], float)])[0]["hugger"]]
            for it_ in props:
                if LB.huggers([np.asarray(it_[0], float)])[0]["hugger"]: moves.append(dict(stage=stage, round=rnd, source=it_[1], decision="reject", reason="lid contour hugger", polyline=np.round(np.asarray(it_[0]), 1).tolist()))
            log(f"{stage} round {rnd}: {len(props) - len(keep_)} proposals hugging a lid contour rejected (margin / lid-lip shadow edges)"); props = keep_
        for item in props[:cap]:
            P2, srcname = item[0], item[1]; zp = item[2] if len(item) > 2 else None; bd = None      # (polyline, source[, (z, sd) depth prior])
            if zp is not None: bd = dict(ok=True, z=zp[0], sd=zp[1], sigma=float(MS.sigma_of_z(zp[0])))
            elif BLURDEPTH and depth_img is not None:
                bd = MS.blur_depth(depth_img, P2)
                if bd.get("ok"): zp = (bd["z"], bd["sd"])
            pre.append((P2, srcname, zp, bd))
        lifted = {}
        if FAST and pre:
            for Qn in sorted(set(len(x[0]) for x in pre)):
                idx = [i for i, x in enumerate(pre) if len(x[0]) == Qn]
                for i, res in zip(idx, lift_batch([(pre[i][0], pre[i][1], pre[i][2]) for i in idx], refview_tf, view_for_lift)): lifted[i] = res
        # FAST: speculative batched refinement (chunks of RB proposals refined against the state at the chunk start); a proposal whose
        # refinement rectangle overlaps one of a strand ACCEPTED earlier in the same chunk (same view) is re-refined alone against the
        # current state -> the same refinement as the sequential loop
        RB = 12; spec = {}; acc_rects = []
        def _ovl(a, b): return not (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1])
        n_rerefined = 0
        for i, (P2, srcname, zp, bd) in enumerate(pre):
            if FAST and i not in spec and i in lifted and lifted[i][1] <= GATE and lifted[i][0]["N"] == 1:
                j1 = [j for j in range(i, len(pre)) if j in lifted and lifted[j][1] <= GATE and lifted[j][0]["N"] == 1][:RB]
                if j1:
                    outs, rects = refine_batch([lifted[j][0] for j in j1], rviews)
                    for j, o, rc in zip(j1, outs, rects): spec[j] = (o, rc)
                    acc_rects = []
            c, err = lifted[i] if i in lifted else lift(P2, 1, srcname, refview_tf, view_for_lift, zp); rec = dict(stage=stage, round=rnd, source=srcname, lift_err_px=round(err, 2), polyline=np.round(P2, 1).tolist(),
                                                                                   blur_depth=None if not (bd and bd.get("ok")) else dict(z=bd["z"], sd=round(bd["sd"], 1), sigma=round(bd["sigma"], 2)))
            if err > GATE: rec.update(decision="reject", reason="lift"); moves.append(rec); continue
            if FAST and i in spec:
                cR, rc_i = spec[i]
                if any(nm in rc_i and _ovl(rc_i[nm], ra) for nm, ra in acc_rects): cR = refine(c, rviews); n_rerefined += 1
            else: cR = refine(c, rviews); rc_i = {}
            mg, gs = birth_gain(cR, views, own_idx); rec.update(mean_gain=round(mg, 2), n_informative=int(sum(abs(g) > 1e-3 for g in gs)), gains=[round(g, 1) for g in gs])
            if DIAG:
                mg0, gs0 = birth_gain(c, views, own_idx); rn = [nm for FS, tf, nm in rviews]
                log(f"DIAG {i} lift {err:.1f}px raw mean {mg0:.0f} refined mean {mg:.0f} | refined per view " + " ".join(f"{'*' if nm in rn else ''}{g:.0f}" for (FS, tf, nm), g in zip(views, gs)) + " | raw per view " + " ".join(f"{g:.0f}" for g in gs0))
                if i >= 11: log("DIAG done"); sys.exit(0)
            if mg > (-1e8 if (SMOKE and not REALRULE) else TAU):
                if FAST:
                    with torch.no_grad(): Pa, _, _ = clump_strands(cR)
                    for FS_, tf_, nm_ in rviews:
                        ra = FS_.rect_of(tf_(Pa))
                        if ra is not None: acc_rects.append((nm_, ra))
                commit_where(views, gs); cR["own"] = views[own_idx][2]; set_q0(cR); C.append(cR); clump_of.append(assign_clump(cR, refview_tf)); rec.update(decision="accept", clump=clump_of[-1]); acc += 1
            else: rec.update(decision="reject", reason="data")
            moves.append(rec)
            if i % 20 == 19: log(f"{stage} round {rnd}: {i + 1} proposals, {acc} accepted ({time.time() - t0:.0f} s)"); mc2_gpu.guard("births")
        log(f"{stage} round {rnd}: accepted {acc} of {min(len(props), cap)}" + (f" [{props[0][1].split(' sigma')[0]}]" if props else "") + (f"; speculative refinement: {n_rerefined} re-refined" if FAST else "")); return acc
    # ---------------------------------------------------------------- PROFILE (MC2_PROFILE=1): wall time per stage, CUDA-synchronised
    PROF = os.environ.get("MC2_PROFILE", "0") == "1"; TM = {}; NC_ = {}
    def timed(name, f):
        if not PROF: return f
        def g(*a, **k):
            torch.cuda.synchronize(); t0 = time.time(); r = f(*a, **k); torch.cuda.synchronize()
            TM[name] = TM.get(name, 0.0) + time.time() - t0; NC_[name] = NC_.get(name, 0) + 1; return r
        return g
    def prof_log(tag):
        if PROF: log(f"PROFILE {tag}: " + " | ".join(f"{k} {v:.1f} s / {NC_[k]} calls" for k, v in sorted(TM.items(), key=lambda kv: -kv[1])))
    if PROF:
        for R_, nm_ in ((Rf, "render f531 (nvdiffrast, fwd)"), (Rc, "render closed (nvdiffrast, fwd)")): R_.lash_layers = timed(nm_, R_.lash_layers)
        for FS_ in list(FSc.values()) + [FSf]:
            FS_.gain = timed("sr_lash gain (birth, per view)", FS_.gain); FS_.removal_gain = timed("sr_lash removal (death, per view)", FS_.removal_gain)
            FS_.crop_loss = timed("crop_loss (refine fwd)", FS_.crop_loss); FS_.set_state = timed("sr_lash set_state (sync)", FS_.set_state)
    lift = timed("lift", lift); lift_batch = timed("lift_batch", lift_batch); refine = timed("refine (per proposal)", refine); refine_batch = timed("refine_batch", refine_batch); birth_gain = timed("birth_gain (all views)", birth_gain)
    refit = timed("joint refit", refit); fit_dpose = timed("fit_dpose", fit_dpose); fit_cbg = timed("fit_cbg", fit_cbg); fit_fbg = timed("fit_fbg", fit_fbg)
    deaths = timed("deaths", deaths); sync = timed("sync", sync)
    # ---------------------------------------------------------------- A: closed side
    ref = min(tr, key=lambda g: abs(g - 63000)); tfr = lambda P, g=ref: to_closed(P, g)   # the frame the anchors were traced on (as mc2_closed)
    J0 = json.load(open(DA.LM + "closure/closed_lashes_C1.json"))
    A_items = []
    for L_ in J0["lashes"]:
        P2 = np.array(json.loads(L_["points_picture_px"]) if isinstance(L_["points_picture_px"], str) else L_["points_picture_px"], float)
        if len(P2) < 3: continue
        A_items.append((L_, P2[np.linspace(0, len(P2) - 1, min(14, len(P2))).round().astype(int)]))
    A_lift = {}
    if FAST:
        for Qn in sorted(set(len(P2) for _, P2 in A_items)):
            idx = [i for i, (_, P2) in enumerate(A_items) if len(P2) == Qn]
            for i, res in zip(idx, lift_batch([(A_items[i][1], f"closed anchor {A_items[i][0]['id']}", None) for i in idx], tfr, vc[0])): A_lift[i] = res
    for i_, (L_, P2) in enumerate(A_items):
        c, err = A_lift[i_] if i_ in A_lift else lift(P2, 1, f"closed anchor {L_['id']}", tfr, vc[0]); moves.append(dict(stage="A", decision="anchor", id=L_["id"], lift_err_px=round(err, 2)))
        if err < GATE: c["own"] = "f531" if ONLYF else f"closed {ref}"; C.append(c); clump_of.append(len(clump_of))
    log(f"A: {len(C)} closed-stack anchors lifted (gate {GATE} px)")
    if SMOKE and C:
        cx_ = dict(C[0]); cx_["shift"] = torch.tensor([60.0, 0.0, 0.0], device=dev); cx_["src"] = "SMOKE out-of-view copy"; C.append(cx_); clump_of.append(len(clump_of)); log("SMOKE: out-of-view strand injected")
    Pn = torch.zeros(0, MG.NSEG + 1, 3, device=dev)
    if DIAG: CT_, CH_ = CT, CH; CT, CH = SF, CH[:2]
    if ONLYF: NA_ = 0
    else: NA_ = NA
    fit_cbg(CT + CH, Pn, Pn[..., 0], Pn[:, 0, 0]); stage_scores["no_lashes_closed"] = dict(closed_train=closed_rms(CT, Pn, Pn[..., 0], Pn[:, 0, 0]), closed_held=closed_rms(CH, Pn, Pn[..., 0], Pn[:, 0, 0]))
    P, Rr, r = strands(); fit_cbg(CT + CH, P, Rr, r); stage_scores["A_start"] = dict(closed_train=closed_rms(CT, P, Rr, r), closed_held=closed_rms(CH, P, Rr, r))
    log("closed: no lashes", stage_scores["no_lashes_closed"], "anchors", stage_scores["A_start"])
    if not DIAG: refit(200, use_f531=False); fit_cbg(SF, *strands())
    else: fit_cbg(SF, *strands(), iters=30)
    sync(VC)
    def anchor_keep(tag):
        for i in range(len(C)):
            gs = [-float(FS.removal_gain(i)) for FS, tf, nm in VC]
            for FS, tf, nm in VC: FS.R._pending = None
            log(f"DIAG {tag} anchor {i} keep per view " + " ".join(f"{g:.0f}" for g in gs) + f" | min {min(gs):.0f}")
    if DIAG: anchor_keep("rigid")
    if not ONLYF: fit_dpose(SF); fit_cbg(SF, *strands(), iters=30); sync(VC)
    if DIAG: anchor_keep("dpose")
    rv_A = [VC[[f["g"] for f in SF].index(min([f["g"] for f in SF], key=lambda g: abs(g - ref)))], VC[len(VC) // 2]]
    for rnd in range(NA_):
        P, Rr, r = strands(); fr = next((f for f in CT if f["g"] == ref), None) or min(CT, key=lambda f: abs(f["g"] - ref))
        full_obs = np.zeros((HC, SC.W), np.float32); full_pred = np.zeros_like(full_obs); full_m = np.zeros_like(full_obs)
        with torch.no_grad():
            for k, (a, b) in enumerate(xt):
                p_, _ = closed_pred(fr, P, Rr, r, k); full_obs[:, a:b] = fr["obs"][k].cpu().numpy(); full_pred[:, a:b] = p_.cpu().numpy(); full_m[:, a:b] = np.maximum(full_m[:, a:b], fr["mask"][k].cpu().numpy())
        occ_px = vc[0].proj(to_closed(P, ref).reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy() - [0, YC0] if len(P) else []
        props = []
        for P2 in residual_ridges(full_obs, full_pred, full_m, occ_px):
            P2f = P2.copy(); P2f[:, 1] += YC0; props.append((P2f, "closed residual"))
        log(f"A round {rnd}: {len(props)} closed-side proposals"); births(props, VC, rv_A, "A", tfr, vc[0], rnd, own_idx=[f["g"] for f in SF].index(ref))
        refit(200, use_f531=False); fit_dpose(SF); fit_cbg(SF, *strands()); sync(VC); deaths(VC, "A"); mc2_gpu.guard("A")
        P, Rr, r = strands(); stage_scores[f"A_round{rnd}"] = dict(n=len(C), closed_train=closed_rms(CT[::4], P, Rr, r)); log(f"A round {rnd}", stage_scores[f"A_round{rnd}"])
    P, Rr, r = strands(); fit_cbg(CT + CH, P, Rr, r); stage_scores["A_closed_fit"] = dict(closed_train=closed_rms(CT, P, Rr, r), closed_held=closed_rms(CH, P, Rr, r), n=len(C)); log("A done", stage_scores["A_closed_fit"])
    PA = P.detach().clone()
    # ---------------------------------------------------------------- B: carry rigidly to f531
    def f_scores(P, Rr, r, tag):
        fit_fbg(F, P, Rr, r); [fit_fbg(h, P, Rr, r) for h in FH]
        stage_scores[tag] = dict(f531=f_rms(F, P, Rr, r), held=[f_rms(h, P, Rr, r) for h in FH]); log(tag, stage_scores[tag])
    f_scores(Pn, Pn[..., 0], Pn[:, 0, 0], "no_lashes_f531"); f_scores(P, Rr, r, "B_carried_to_f531")
    with torch.no_grad(): TB = [Rf.lash_layers(v, P, Rr, r)[0] for v in vf]; pB = [f_pred(F, P, Rr, r, k) for k in range(3)]
    # ---------------------------------------------------------------- C: f531 + multi-pose (f531 and the closed views), births on f531
    VALL = [VF] if ONLYF else [VF] + VC; rv_C = [VF] if ONLYF else [VF, rv_A[0]]
    refit(250, use_f531=True, use_closed=not ONLYF); fit_fbg(F, *strands())
    if not ONLYF: fit_dpose(SF); fit_cbg(SF, *strands())
    for c in C: set_q0(c)                                                  # anchors: tethered from their first f531 refit on
    sync(VALL); deaths(VALL, "C0")
    ls_npz = os.environ.get("MC2_LASHNET_DIR", DA.OUT + "lashnet/v3da_20261224_2108/") + "g48686_lash.npz"; pc, pr_ = None, None
    if os.path.exists(ls_npz):
        zl = np.load(ls_npz); pc = np.asarray(zl["pupil_c"], float).ravel()[:2]; pr_ = float(np.nanmedian(zl["r_raw"]))
    for rnd in range(NC):
        P, Rr, r = strands()
        with torch.no_grad(): pp = [f_pred(F, P, Rr, r, k) for k in range(3)]
        full_obs = canvas_f(F["obs"]); full_m = canvas_f(F["mask"])
        occ_px = vf[0].proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy() if len(P) else []
        occ = np.zeros(full_obs.shape, np.uint8)
        for q in occ_px: cv2.polylines(occ, [np.round(q).astype(np.int32)], False, 1, 7)
        props = []
        js = os.environ.get("MC2_LASHNET_DIR", DA.OUT + "lashnet/v3da_20261224_2108/") + "init_strokes_g48686.json"
        if os.path.exists(js) and rnd == 0:
            for st in json.load(open(js)).get("strokes", []):
                q = np.array(st["points"], float)
                if len(q) < 3 or st.get("mean_alpha", 0) <= 0.6 or np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < 40: continue
                if pc is not None and np.median(np.linalg.norm(q - pc[None], axis=1)) < 0.85 * pr_: continue
                qi = np.round(q).astype(int).clip(0, [SC.W - 1, full_obs.shape[0] - 1])
                if occ[qi[:, 1], qi[:, 0]].mean() > 0.5: continue
                props.append((np.stack([np.interp(np.linspace(0, 1, 14), np.linspace(0, 1, len(q)), q[:, k]) for k in range(2)], 1), "LASH_SYNTH stroke"))
        Lg = -np.log(cv2.GaussianBlur(full_obs.astype(np.float32), (0, 0), 1.0) + 12.0)
        dxx = cv2.Sobel(Lg, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(Lg, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(Lg, cv2.CV_32F, 1, 1); lmin = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)
        im8, bad8 = DA.frame(DA.F531); spk = DA.sparkle(im8, bad8)[:full_obs.shape[0]]
        rid = (-lmin > np.percentile(-lmin[full_m > 0], 92)) & (full_m > 0) & ~spk & (occ == 0)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(rid.astype(np.uint8), 8)
        for k in range(1, n_):
            ys, xs = np.nonzero(lab_ == k)
            if len(xs) < 18: continue
            P2 = np.stack([xs, ys], 1).astype(float); cc = P2.mean(0); _, _, vt = np.linalg.svd(P2 - cc, full_matrices=False); P2 = P2[np.argsort((P2 - cc) @ vt[0])]
            props.append((P2[np.linspace(0, len(P2) - 1, 14).round().astype(int)], "log-ridge"))
        sp_ = DA.OUT + "guide_strokes.json"
        if os.path.exists(sp_) and rnd == 0:
            st_ = [np.array(x["points"], float) for x in json.load(open(sp_)).get("strokes", []) if len(x.get("points", [])) >= 2]
            props = [(np.stack([np.interp(np.linspace(0, 1, 14), np.linspace(0, 1, len(q)), q[:, k]) for k in range(2)], 1), "Valentin stroke (direction hint)") for q in st_] + props
        log(f"C round {rnd}: {len(props)} f531 proposals"); births(props, VALL, rv_C, "C", lambda X: X, vf[0], rnd, depth_img=full_obs)
        if STREAKS:
            with torch.no_grad():
                P_, _, _ = strands(); occ2 = np.zeros(full_obs.shape, np.uint8)
                if len(P_):
                    for q in vf[0].proj(P_.reshape(-1, 3))[0].reshape(P_.shape[0], P_.shape[1], 2).cpu().numpy(): cv2.polylines(occ2, [np.round(q).astype(np.int32)], False, 1, 9)
            spk2 = DA.sparkle(*DA.frame(DA.F531))[:full_obs.shape[0]]
            # DEFOCUS MATCHED FILTER (mc2_defocus_mf; validated on synthetic scenes, step4/defocus_mf/validation.json): templates through the
            # camera model, NCC on dec(frame) / the f531 motion background (linear), proposals along high-score chains, depth prior = template depth
            mbg = canvas_f([fbg[F["g"]][k]().detach() for k in range(3)])
            Sm, zim, oim = MDF.response(full_obs, (full_m > 0) & ~spk2 & (occ2 == 0), mbg)
            sp_props = [(L_, f"defocus MF z {inf['z']:.0f} mm", (inf["z"], inf["sd"])) for L_, inf in MDF.proposals(Sm, zim, oim)]
            sp_props.sort(key=lambda t: t[2][0])                                      # nearest (most defocused) first
            log(f"C round {rnd}: {len(sp_props)} defocus matched-filter proposals (z bins {MDF.Z_BINS[0]:.0f}-{MDF.Z_BINS[-1]:.0f} mm, thr {MDF.THR})"); births(sp_props, VALL, rv_C, "C", lambda X: X, vf[0], rnd, cap=MAXP_S, depth_img=full_obs)
        refit(250, use_f531=True, use_closed=not ONLYF); fit_fbg(F, *strands())
        if not ONLYF: fit_dpose(SF); fit_cbg(SF, *strands())
        sync(VALL); deaths(VALL, "C"); mc2_gpu.guard("C")
        P, Rr, r = strands(); stage_scores[f"C_round{rnd}"] = dict(n=len(C), f531=f_rms(F, P, Rr, r)); log(f"C round {rnd}", stage_scores[f"C_round{rnd}"]); prof_log(f"after C round {rnd} (cumulative)")
    P, Rr, r = strands(); fit_cbg(CT + CH, P, Rr, r)
    stage_scores["C_joint_closed"] = dict(closed_train=closed_rms(CT, P, Rr, r), closed_held=closed_rms(CH, P, Rr, r)); f_scores(P, Rr, r, "C_joint_f531")
    # final keep values on all views (for the tau 40 subset)
    sync(VALL)
    for i in range(len(C)):
        gs = [float(FS.removal_gain(i)) for FS, tf, nm in VALL]; names = [nm for FS, tf, nm in VALL]; oi = names.index(C[i].get("own")) if C[i].get("own") in names else 0
        others = [-g for j, g in enumerate(gs) if j != oi and abs(g) > 1e-3]; C[i]["keep"] = -gs[oi] if sum(others) >= 0 else -1e9
        for FS, tf, nm in VALL: FS.R._pending = None
    # ---------------------------------------------------------------- save (mc2_closed format) + the tau-40 subset
    fr = next(f for f in CT if f["g"] == ref)
    def save(sel, out):
        os.makedirs(out, exist_ok=True)
        if len(sel):
            Ps, Rs, rs = zip(*[clump_strands(C[i]) for i in sel]); P_, R_, r_ = torch.cat(Ps), torch.cat(Rs), torch.cat(rs)
        else: P_, R_, r_ = Pn, Pn[..., 0], Pn[:, 0, 0]
        with torch.no_grad():
            cobs = full_c([o.cpu().numpy() for o in fr["obs"]]); cA = full_c([closed_pred(fr, P_, R_, r_, k)[0].cpu().numpy() for k in range(3)])
            cT = full_c([Rc.lash_layers(vc[k], to_closed(P_, ref), R_, r_)[0].cpu().numpy() for k in range(3)]); cM = full_c([m.cpu().numpy() for m in fr["mask"]])
            TC = [Rf.lash_layers(v, P_, R_, r_)[0] for v in vf]; pC = [f_pred(F, P_, R_, r_, k) for k in range(3)]
        np.savez_compressed(out + "closed.npz", ref=ref, YC0=YC0, closed_obs=cobs, closed_pred=cA, closed_T=cT, closed_mask=cM, f531_obs=canvas_f(F["obs"], np.nan), f531_T_carried=canvas_f(TB, np.nan),
                            f531_pred_carried=canvas_f(pB, np.nan), f531_T=canvas_f(TC, np.nan), f531_pred=canvas_f(pC, np.nan), mask=canvas_f(F["mask"], np.nan), P3=P_.cpu().numpy(), P3_closedfit=PA.cpu().numpy(),
                            rho=r_.cpu().numpy(), src=np.array([C[i]["src"] for i in sel]), clump=np.array([clump_of[i] for i in sel]), keep=np.array([C[i].get("keep", 0.0) for i in sel]),
                            px_f531=vf[0].proj(P_.reshape(-1, 3))[0].reshape(P_.shape[0], P_.shape[1], 2).cpu().numpy() if len(P_) else np.zeros((0, P_.shape[1], 2)), l_m=l_lash)
        json.dump(dict(stage_scores=stage_scores, n_clumps=int(len(set(clump_of[i] for i in sel))), n_strands=int(len(sel)), tau=TAU, lift_gate_px=GATE, refine_iters=REF_IT,
                       moves_summary={s_: dict(proposed=sum(1 for m in moves if m.get("stage") == s_ and m["decision"] in ("accept", "reject")),
                                               accepted=sum(1 for m in moves if m.get("stage") == s_ and m["decision"] == "accept"),
                                               rejected_lift=sum(1 for m in moves if m.get("stage") == s_ and m.get("reason") == "lift")) for s_ in ("A", "C")},
                       deaths=sum(1 for m in moves if m["decision"] == "death"), anchors=sum(1 for m in moves if m["decision"] == "anchor"), closed_train=len(CT), closed_held=len(CH),
                       scoring_views=[nm for FS, tf, nm in VALL], ref=int(ref), tco_src=D.tco_src, optics=dict(focus=RD.FOCUS, aperture=RD.APER, psf=RD.SIG0), rootband=band_info, smoke=SMOKE, flags=dict(streaks=STREAKS, maxp_streak=MAXP_S, blurdepth=BLURDEPTH, tether_px=TETHER, shape2=SHAPE2, k_turn=K_TURN, shape=SHAPE, bend=BEND, rounds_a=NA, rounds_c=NC, maxp=MAXP, lashnet=os.environ.get("MC2_LASHNET_DIR", DA.OUT + "lashnet/v3da_20261224_2108/")), minutes=round((time.time() - t_start) / 60, 1)),
                  open(out + "closed.json", "w"), indent=1)
        json.dump(moves, open(out + "moves.json", "w"), indent=0)
    save(list(range(len(C))), OUT); save([i for i in range(len(C)) if C[i].get("keep", 0) > 40.0], OUT.rstrip("/") + "_tau40/")
    prof_log("total"); log("saved", OUT, f"{len(C)} strands; tau40 subset {sum(1 for c in C if c.get('keep', 0) > 40.0)}")

if __name__ == "__main__": main()
