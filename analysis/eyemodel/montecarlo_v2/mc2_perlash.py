"""PER-LASH refinement ("camouflage" stage; coordinator 2026-12-25, Valentin on the sanity figure: "if this is the lash, what would it take to
morph it to camouflage"). Final stage on a fitted strand set (default: ensemble v2 best, ens2_s2).

Per strand, free (within biology bounds, as soft priors):
  shape     3D offsets of the whole centre line, a cubic in arc fraction t (4 x 3 coefficients: position, orientation, curvature, depth; the
            depth sets the thin-lens defocus 81.7 / 0.5 / PSF 1.06 px through the renderer), prior sd 0.25 mm per coefficient; total turn
            hinge at 0.36 rad (Kerbiriou) with the fit6 calibration (1 rad ~ the median accepted gain)
  width     root and tip log-scales of its radius profile, prior width 0.09 mm (log sd 0.3), hard range 0.05-0.15 mm
  darkness  rho (opacity in NIR), logit prior centred on its start (sd 1), range 0.05-0.97
Data: the f531 lash band (sparkle masked) of the TRAINING frames = f531 (48686) and its neighbours 48684, 48685, 48687, 48688 (same lid pose:
  one lash render per tile serves every frame; each frame has its own lash-free background: motion background x gain + smooth field, refitted
  with the lashes fixed between sweeps). HELD-OUT: 48683 / 48689 (only their background is fitted, lashes frozen): the overfit test.
Block coordinate descent: the strands are coloured into groups whose f531 footprints (bbox + 6 px) do not overlap; each sweep optimises one
  group at a time (Adam, the other strands fixed), cycling through the groups; backgrounds refitted after every sweep.
Report: per-strand tube residual (pixels within 3 px of the strand's f531 projection: mean raw - render, mean |raw - render|) before / after;
  fitted width / darkness / depth vs the biology; held-out rms per third before / after; outputs a closed.npz-format file for the sanity gate.
usage: mc2_perlash.py [in.npz] [out_tag]  (in: joint.npz of mc2_joint or closed.npz of mc2_fit3)"""
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("per-lash refinement")
import numpy as np, torch, cv2, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG, mc2_lidband as LB
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06; dev = RD.dev; torch.manual_seed(0); SIG_N = 4.0
IN = os.environ.get("PL_IN", sys.argv[1] if len(sys.argv) > 1 else DA.OUT + "step4/ens2_s2/joint.npz"); TAG = os.environ.get("PL_TAG", sys.argv[2] if len(sys.argv) > 2 else "ens2_s2_perlash")
OUT = DA.OUT + f"step4/{TAG}/"; os.makedirs(OUT, exist_ok=True)
SWEEPS = int(os.environ.get("PL_SWEEPS", "3")); ITS = int(os.environ.get("PL_ITS", "40")); TRAIN = (48684, 48685, 48686, 48687, 48688); HELD = DA.HELD
K_TURN = 91.4 / 0.64 ** 2
def log(*a): print(time.strftime("%X"), *a, flush=True)
def huber(r): return torch.sqrt(1 + r * r) - 1
import hashlib
log(f"input {IN} md5 {hashlib.md5(open(IN, 'rb').read()).hexdigest()}; train {TRAIN}; held-out {HELD}; sweeps {SWEEPS} x groups x {ITS} its")
for g in TRAIN + tuple(HELD): log(f"frame g{g} md5 {hashlib.md5(open(DA.FR + f'g{g}.png', 'rb').read()).hexdigest()}")
# ---------------------------------------------------------------- strands
z = np.load(IN, allow_pickle=True); P0 = torch.tensor(z["P3"], dtype=torch.float32, device=dev); N = len(P0); l_lash = float(RD.dec(8.0))
A = MG.anchors(); RL = MG.RootLine(A)
if "marks" in z.files:                                                   # mc2_joint: Rr = wv / w * 0.045 (its own taper)
    with torch.no_grad(): M = torch.tensor(z["marks"], dtype=torch.float32, device=dev); M = torch.cat([M[:, :2], M[:, 2:3].clamp(min=1.0), M[:, 3:]], 1); _, wv = MG.lash_curves(RL, M); R0 = wv / M[:, 6:7] * 0.045
else: R0 = torch.full(P0.shape[:2], 0.045, device=dev) * torch.linspace(1, 0.35, P0.shape[1], device=dev)[None]
rho0 = torch.tensor(z["rho"], dtype=torch.float32, device=dev).clamp(0.05, 0.97)
t_ = torch.linspace(0, 1, P0.shape[1], device=dev); BAS = torch.stack([torch.ones_like(t_), t_, t_ ** 2, t_ ** 3], 1)        # (K, 4)
# BIOLOGY PARAMETERISATION (coordinator 2026-12-25, EYELASH_BIOLOGY/README.md: root ~78 x 64 um, tip 5-10 um, a mostly uniform shaft
# thinning over the outer ~30-40 %, NIR transmission ~33-45 % at the centre, higher at the thin tip). Per lash (all bounded by sigmoids):
#   root width w0 in [50, 110] um; uniform up to the fraction fk in [0.50, 0.85] of the length, then a smoothstep taper to the tip width wt in
#   [5, 15] um; darkness follows the local thickness (Beer-Lambert): rho(t) = 1 - Tc ^ (w(t) / w0), Tc = the transmission through the root
#   in [0.20, 0.80] (prior 0.39 +- 0.06, the 33-45 % range). Per-VERTEX darkness rendered by lash_layers_pv (same image model as lash_layers).
# Priors (soft, nats): w0 log-normal around 78 um (sd 0.2 in log), fk 0.65 +- 0.10, wt 10 +- 4 um, Tc 0.39 +- 0.06.
def _lo(x): x = min(max(x, 1e-4), 1 - 1e-4); return math.log(x / (1 - x))
C = torch.zeros(N, 4, 3, device=dev, requires_grad=True)
Tc0 = (1 - rho0).clamp(0.21, 0.79); WS = torch.stack([torch.full((N,), _lo((0.090 - 0.050) / 0.060), device=dev), torch.full((N,), _lo((0.65 - 0.50) / 0.35), device=dev),
                                                       torch.full((N,), _lo((0.010 - 0.005) / 0.010), device=dev), torch.logit((Tc0 - 0.20) / 0.60)], 1).clone().requires_grad_(True)
RL_ = torch.zeros(N, device=dev, requires_grad=True); RL0 = torch.zeros(N, device=dev)          # (unused: darkness is in WS[:, 3])
def bio(WS):
    s_ = torch.sigmoid(WS); return 0.050 + 0.060 * s_[:, 0], 0.50 + 0.35 * s_[:, 1], 0.005 + 0.010 * s_[:, 2], 0.20 + 0.60 * s_[:, 3]
def geom(C, WS, RLg):
    P = P0 + torch.einsum("kb,nbd->nkd", BAS, C); w0, fk, wt, Tc = bio(WS)
    u = ((t_[None] - fk[:, None]) / (1 - fk[:, None])).clamp(0, 1); sm = u * u * (3 - 2 * u)
    w = w0[:, None] + (wt[:, None] - w0[:, None]) * sm; rho = 1 - Tc[:, None] ** (w / w0[:, None])
    return P, w / 2, rho.clamp(0.0, 0.97)
def poly_turn(P):
    d = P[..., 1:, :] - P[..., :-1, :]; a, b = d[..., 1:, :], d[..., :-1, :]
    return torch.atan2(torch.cross(a, b, dim=-1).norm(dim=-1) + 1e-12, (a * b).sum(-1)).sum(-1)
def prior(C, WS, RLg, P):
    w0, fk, wt, Tc = bio(WS)
    return (((C / 0.25) ** 2).sum((1, 2)) * 0.5 + ((torch.log(w0 / 0.078)) / 0.2) ** 2 * 0.5 + ((fk - 0.65) / 0.10) ** 2 * 0.5 + ((wt - 0.010) / 0.004) ** 2 * 0.5
            + ((Tc - 0.39) / 0.06) ** 2 * 0.5 + K_TURN * torch.relu(poly_turn(P) - 0.36) ** 2
            + LB.hug_penalty_torch(vf[0].proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2)))     # lid margin / lid-lip shadow are never lashes (Valentin)
def lash_pv(R, view, P, Rad, rho_pv, sides=6):
    """mc2_render.Renderer.lash_layers with a PER-VERTEX darkness rho_pv (N, K) (Beer-Lambert along the taper); otherwise identical"""
    focus, aper = RD.FOCUS, RD.APER
    if P.shape[0] == 0: return torch.ones(view.h, view.w, device=dev)
    V, Tl, lid = RD.tube_mesh(P, Rad, sides); rast, clip, Tr, no = R.raster(view, V, Tl)
    tid = rast[..., 3:4].long() - 1; is_l = (tid >= no).float()
    z_all = torch.cat([(R.oV - view.C) @ view.fw, (V - view.C) @ view.fw]); rho_v = torch.cat([torch.zeros(R.oV.shape[0], device=dev), rho_pv.reshape(-1).repeat_interleave(sides)])
    A_, _ = RD.dr.interpolate(torch.stack([rho_v, z_all], -1)[None].contiguous(), rast, Tr)
    a_ss = RD.dr.antialias((A_[..., 0:1] * is_l).contiguous(), rast, clip, Tr); z_ss = A_[0, ..., 1] * is_l[0, ..., 0]
    zn = Fn.max_pool2d(z_ss[None, None], 5, 1, 2)[0, 0]; z_use = torch.where(z_ss > 0, z_ss, torch.where(zn > 0, zn, torch.full_like(zn, focus)))
    sig_ss = torch.sqrt(RD.defocus_sigma(z_use, focus, aper, view.F) ** 2 + RD.SIG0 ** 2)
    lv = torch.tensor(RD.SIG_LEVELS, device=dev); ls = torch.log(sig_ss.clamp(RD.SIG_LEVELS[0], RD.SIG_LEVELS[-1])); lvl = torch.log(lv)
    i0 = (torch.searchsorted(lvl, ls.contiguous()) - 1).clamp(0, len(RD.SIG_LEVELS) - 2).float(); lo_, hi_ = lvl[i0.long()], lvl[i0.long() + 1]; f = ((ls - lo_) / (hi_ - lo_)).clamp(0, 1)
    a0 = a_ss[0, ..., 0]; Tt = torch.ones(view.h, view.w, device=dev)
    for k in range(len(RD.SIG_LEVELS)):
        wk = torch.where(i0 == k, 1 - f, torch.zeros_like(f)) + torch.where(i0 == k - 1, f, torch.zeros_like(f)); Lk = RD.box(a0 * wk, view.ss)
        if float(Lk.max()) <= 0: continue
        Tt = Tt * (1 - RD.gauss_blur(Lk[None], RD.SIG_LEVELS[k])[0].clamp(0, 0.999))
    return Tt
# ---------------------------------------------------------------- views, frames, backgrounds (as mc2_fit3 stage C)
scene = SC.Scene(); Rf = RD.Renderer(scene); tiles = DA.tiles(); band = DA.band_mask(); vf = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B_stack"]; unres = bz["unresolved_motion"] | ~(bz["spread"] > 8.0)
def fframe(g):
    im, bad = DA.frame(g); sp = DA.sparkle(im, bad); obs, mask = [], []
    for (nm, x0, y0, w, h, (c0, c1)) in tiles:
        obs.append(torch.as_tensor(im[y0:y0 + h, x0:x0 + w], device=dev)); cols = np.arange(x0, x0 + w)
        mask.append(torch.as_tensor(band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None], device=dev, dtype=torch.float32))
    return dict(g=g, obs=obs, mask=mask, im=im)
class GainBG(torch.nn.Module):
    def __init__(s, B0, h, w):
        super().__init__(); s.B0 = B0; gh, gw = int(h / 80) + 4, int(w / 80) + 4; s.h, s.w = h, w
        s.gain = torch.nn.Parameter(torch.full((1, 1, gh, gw), math.log(math.e - 1), device=dev))
    def forward(s):
        f = Fn.interpolate(s.gain, size=(int((s.gain.shape[2] - 1) * 80), int((s.gain.shape[3] - 1) * 80)), mode="bicubic", align_corners=True)
        return Fn.softplus(f[0, 0, 120:120 + s.h, 120:120 + s.w]) * s.B0
    def penalty(s):
        g = s.gain[0, 0]; return 50 * (((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum())
class MBG(torch.nn.Module):
    def __init__(s, k, fr):
        super().__init__(); x0, y0, w, h = tiles[k][1:5]; s.res = torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32)
        s.g = GainBG(RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev), h, w); s.sm = BG.Background(h, w, 1, 0.3, dev)
        s.sm.init_from(RD.dec(fr["obs"][k]).to(dev), torch.ones(1, h, w, device=dev), fr["mask"][k])
    def forward(s): return s.res * s.g() + (1 - s.res) * s.sm.field()[0]
    def penalty(s): return s.g.penalty() + s.sm.penalty()
FT = [fframe(g) for g in TRAIN]; FH = [fframe(g) for g in HELD]; bgs = {fr["g"]: [MBG(k, fr) for k in range(3)] for fr in FT + FH}
def render(C, WS, RLg, sel=None):
    P, Rr, r = geom(C, WS, RLg)
    if sel is not None: P, Rr, r = P[sel], Rr[sel], r[sel]
    return [lash_pv(Rf, v, P, Rr, r) for v in vf]
def fit_bg(fr, Ts, iters=150):
    ps = [p for b in bgs[fr["g"]] for p in b.parameters()]; opt = torch.optim.Adam(ps, lr=0.03)
    for it in range(iters):
        opt.zero_grad(); L = sum((huber((RD.enc(bgs[fr["g"]][k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k in range(3)) + 0.5 * sum(b.penalty() for b in bgs[fr["g"]])
        L.backward(); opt.step()
def rms(fr, Ts):
    with torch.no_grad(): return [float(torch.sqrt((((RD.enc(bgs[fr["g"]][k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) ** 2) * fr["mask"][k]).sum() / fr["mask"][k].sum())) for k in range(3)]
def canvas(lst, fill=np.nan):
    c_ = np.full((tiles[0][4], SC.W), fill, np.float32)
    for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles): a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c_[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
    return c_
def pred_canvas(fr, Ts):
    with torch.no_grad(): return canvas([RD.enc(bgs[fr["g"]][k]() * Ts[k] + l_lash * (1 - Ts[k])) for k in range(3)]), canvas([RD.enc(bgs[fr["g"]][k]()) for k in range(3)])
def proj(P): return vf[0].proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy()
def tube_stats(fr, Ts, P):
    """per strand: mean (raw - render) and mean |raw - render| over its tube (<= 3 px of its f531 projection, scored mask only)"""
    pr, _ = pred_canvas(fr, Ts); ob = canvas(fr["obs"]); mk = canvas(fr["mask"], 0) > 0; res = np.nan_to_num(ob - pr); q = proj(P); out = []
    for i in range(len(q)):
        m = np.zeros(ob.shape, np.uint8); cv2.polylines(m, [np.round(q[i]).astype(np.int32)], False, 1, 7); m = (m > 0) & mk
        out.append((float(res[m].mean()), float(np.abs(res[m]).mean()), int(m.sum())) if m.sum() >= 10 else (np.nan, np.nan, int(m.sum())))
    return np.array(out)
def fit_all_bgs(Ts, frs):
    for fr in frs: fit_bg(fr, Ts)
# ---------------------------------------------------------------- before
t0 = time.time()
with torch.no_grad(): Ts0 = [lash_pv(Rf, v, P0, R0, rho0[:, None].expand_as(R0)) for v in vf]      # the INPUT model exactly (its widths, one darkness per lash)
fit_all_bgs(Ts0, FT + FH)
before = dict(train={g: rms(fr, Ts0) for g, fr in zip(TRAIN, FT)}, held={g: rms(fr, Ts0) for g, fr in zip(HELD, FH)})
P_b = P0.clone(); TS_b = tube_stats(FT[TRAIN.index(DA.F531)], Ts0, P_b.detach()); pred_b, Bown_b = pred_canvas(FT[TRAIN.index(DA.F531)], Ts0); T_b = canvas(Ts0, 1.0)
log("before: train", before["train"], "held", before["held"])
# no-lash control on the held-out frames, same background model
one = [torch.ones_like(t) for t in Ts0]; nolash_bgs = {}
for fr in FH: fit_bg(fr, one)
nolash_held = {g: rms(fr, one) for g, fr in zip(HELD, FH)}; log("no lashes, held-out", nolash_held)
fit_all_bgs(Ts0, FH)
# ---------------------------------------------------------------- colouring (f531 footprints)
q0 = proj(P_b.detach()); bb = np.stack([q0[..., 0].min(1) - 6, q0[..., 1].min(1) - 6, q0[..., 0].max(1) + 6, q0[..., 1].max(1) + 6], 1); groups = []; gid = -np.ones(N, int)
for i in np.argsort(-(bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])):
    for gi, G in enumerate(groups):
        if not any((bb[i, 0] < bb[j, 2]) and (bb[j, 0] < bb[i, 2]) and (bb[i, 1] < bb[j, 3]) and (bb[j, 1] < bb[i, 3]) for j in G): G.append(i); gid[i] = gi; break
    else: groups.append([i]); gid[i] = len(groups) - 1
# merge tiny groups round-robin into at most 8 sweeps' blocks (a block = several non-overlapping groups is NOT exact BCD; keep groups as is
# but cap their number by chaining the smallest ones: strands of a chained group overlap at most one other group's strands)
log(f"colouring: {len(groups)} non-overlapping groups, sizes {sorted([len(G) for G in groups], reverse=True)[:12]}...")
order = sorted(range(len(groups)), key=lambda g: -len(groups[g])); blocks = []
for g in order:
    if len(blocks) < 6: blocks.append(list(groups[g]))
    else: min(blocks, key=len).extend(groups[g])
log(f"blocks for BCD: {len(blocks)} of sizes {[len(b) for b in blocks]}")
# ---------------------------------------------------------------- BCD sweeps
hist = []
for sw in range(SWEEPS):
    for bi, blk in enumerate(blocks):
        sel = torch.zeros(N, dtype=torch.bool, device=dev); sel[blk] = True; fsel = sel.float()
        opt = torch.optim.Adam([{"params": [C], "lr": 0.01}, {"params": [WS], "lr": 0.03}, {"params": [RL_], "lr": 0.05}])
        with torch.no_grad(): Bk = {fr["g"]: [bgs[fr["g"]][k]().detach() for k in range(3)] for fr in FT}
        for it in range(ITS):
            opt.zero_grad(); P, Rr, r = geom(C, WS, RL_)
            # the strands outside the block enter with stopped gradients (fixed); the block's own gradients only
            Pm = torch.where(sel[:, None, None], P, P.detach()); Rm = torch.where(sel[:, None], Rr, Rr.detach()); rm = torch.where(sel[:, None], r, r.detach())
            for k in range(3):
                Tk = lash_pv(Rf, vf[k], Pm, Rm, rm)
                Lk = sum((huber((RD.enc(Bk[fr["g"]][k] * Tk + l_lash * (1 - Tk)) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for fr in FT)
                Lk.backward(retain_graph=True)
            (prior(C, WS, RL_, P) * fsel).sum().backward()
            for p_ in (C, WS, RL_):
                if p_.grad is not None: p_.grad *= (fsel.view(-1, *([1] * (p_.dim() - 1))))
            opt.step()
        mc2_gpu.guard("perlash")
    with torch.no_grad(): Ts = render(C, WS, RL_)
    fit_all_bgs(Ts, FT); tr = {g: rms(fr, Ts) for g, fr in zip(TRAIN, FT)}; hist.append(dict(sweep=sw, train=tr)); log(f"sweep {sw}: train", tr, f"({time.time() - t0:.0f} s)")
# ---------------------------------------------------------------- after
with torch.no_grad(): Ts1 = render(C, WS, RL_)
fit_all_bgs(Ts1, FT + FH)
after = dict(train={g: rms(fr, Ts1) for g, fr in zip(TRAIN, FT)}, held={g: rms(fr, Ts1) for g, fr in zip(HELD, FH)})
P_a, R_a, r_a = [x.detach() for x in geom(C, WS, RL_)]; F531 = FT[TRAIN.index(DA.F531)]; TS_a = tube_stats(F531, Ts1, P_a); pred_a, Bown_a = pred_canvas(F531, Ts1); T_a = canvas(Ts1, 1.0)
log("after: train", after["train"], "held", after["held"])
zc = ((P_a - torch.tensor(np.asarray(scene.cam.pos, float), dtype=torch.float32, device=dev)) @ torch.tensor(np.asarray(scene.cam.fwd, float), dtype=torch.float32, device=dev)).mean(1).cpu().numpy()
zc0 = ((P_b.detach() - torch.tensor(np.asarray(scene.cam.pos, float), dtype=torch.float32, device=dev)) @ torch.tensor(np.asarray(scene.cam.fwd, float), dtype=torch.float32, device=dev)).mean(1).cpu().numpy()
w_a = (2 * R_a[:, 0]).cpu().numpy(); w_b = (2 * R0[:, 0]).cpu().numpy(); w0a, fka, wta, Tca = [x.detach().cpu().numpy() for x in bio(WS)]
# TIP FADE: darkening along each strand (own background - raw) vs (own background - render), 21 points, normalised by the strand's root-half mean
def prof(img_d, P):
    q = proj(P); out = []
    for i in range(len(q)):
        v = cv2.remap(np.nan_to_num(img_d).astype(np.float32), q[i][:, 0].astype(np.float32)[None], q[i][:, 1].astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=np.nan)[0]
        out.append(v)
    return np.array(out)
raw_d_a = prof(Bown_a - canvas(F531["obs"]), P_a); mod_d_a = prof(Bown_a - pred_a, P_a); raw_d_b = prof(Bown_b - canvas(F531["obs"]), P_b); mod_d_b = prof(Bown_b - pred_b, P_b)
def norm_prof(raw, mod):
    s0 = np.nanmean(raw[:, 2:10], 1); ok = s0 > 2.0
    return [round(float(x), 3) for x in np.nanmedian(raw[ok] / s0[ok, None], 0)], [round(float(x), 3) for x in np.nanmedian(mod[ok] / s0[ok, None], 0)], int(ok.sum())
tip_before = norm_prof(raw_d_b, mod_d_b); tip_after = norm_prof(raw_d_a, mod_d_a)
dshift = (P_a - P_b.detach()).norm(dim=-1).mean(1).cpu().numpy()
pct = lambda a: [round(float(x), 3) for x in np.nanpercentile(a, [10, 50, 90])]
mean3 = lambda d: [round(float(x), 3) for x in np.mean(list(d.values()), 0)]
summ = dict(input=IN, train_frames=TRAIN, held_out=list(HELD), sweeps=SWEEPS, its_per_block=ITS, blocks=[len(b) for b in blocks], minutes=round((time.time() - t0) / 60, 1),
            rms_train_before=mean3(before["train"]), rms_train_after=mean3(after["train"]), rms_held_before=mean3(before["held"]), rms_held_after=mean3(after["held"]), rms_held_nolash=mean3(nolash_held),
            tube_mean_residual_before_p10_50_90=pct(TS_b[:, 0]), tube_mean_residual_after_p10_50_90=pct(TS_a[:, 0]),
            tube_abs_residual_before_p10_50_90=pct(TS_b[:, 1]), tube_abs_residual_after_p10_50_90=pct(TS_a[:, 1]),
            width_mm_root_before=pct(w_b), width_mm_root_after=pct(w0a), uniform_fraction_after=pct(fka), tip_width_mm_after=pct(wta), root_transmission_after=pct(Tca),
            darkness_before=pct(rho0.cpu().numpy()), darkness_root_after=pct(r_a[:, 0].cpu().numpy()), darkness_tip_after=pct(r_a[:, -1].cpu().numpy()),
            tip_fade_profile_21pt=dict(note="median over strands of darkening / its root-half mean, root -> tip; raw = own background - raw frame, model = own background - render",
                                       before=dict(raw=tip_before[0], model=tip_before[1], n=tip_before[2]), after=dict(raw=tip_after[0], model=tip_after[1], n=tip_after[2])),
            depth_mm_before=pct(zc0), depth_mm_after=pct(zc), centre_line_shift_mm=pct(dshift),
            biology=dict(width_mm="root ~0.078 x 0.064 (bounds here 0.050-0.110); tip 0.005-0.010 (~0.07-0.13 of the root); uniform shaft, thinning over the outer ~30-40 %", nir_transmission_centre="33-45 % passes (EYELASH_BIOLOGY; darkness ~0.55-0.67)", depth="lash band 64-73 mm at f531 (measured blur)"),
            history=hist, rms_detail=dict(before=before, after=after, nolash_held=nolash_held))
json.dump(summ, open(OUT + "perlash.json", "w"), indent=1)
np.savez_compressed(OUT + "closed.npz", P3=P_a.cpu().numpy(), rho=r_a.cpu().numpy(), w=w_a, R=R_a.cpu().numpy(), f531_obs=canvas(F531["obs"]), f531_pred=pred_a, f531_T=T_a, f531_B=Bown_a,
                    f531_pred_before=pred_b, w0=w0a, fk=fka, wt=wta, Tc=Tca, rho_pv=r_a.cpu().numpy(), f531_T_before=T_b, mask=canvas(F531["mask"]), l_m=l_lash, tube_before=TS_b, tube_after=TS_a, px_f531=proj(P_a))
log("saved", OUT, json.dumps({k: v for k, v in summ.items() if k not in ("history", "rms_detail")}))
