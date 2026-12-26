"""goal95/closed: closed-state layered model of BN_070622 LEFT, closure C1. Shared pieces.
Layers (layered / canonical-space dynamic models: Layered Neural Atlases, Kasten 2021; Deformable 3D Gaussians, Yang 2024 - here explicit, low-dof):
  I_t(q) = enc( exp(gain_t(q)) * [ B(W^b_t(q)) * T(W^u_t(q)) + S ] ) convolved with the PSF
  W^u_t = rigid lid pose (6 dof, about the globe centre, on a shell for 2D layers; exact 3D for strands) + sum_k z_tk Phi_k (smooth, K small)
  W^b_t = camera-fixed + sum_k z_tk Psi_k (same few time-courses).
Frames: frames.npz (look0.py; c1data frames + standard masks). DEV=1: every 5th train frame is the validation set (choices are made there);
DEV=0: all 49 train frames; the 17 standard frames are only ever scored."""
import os, sys, json, time, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); EM = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(EM, "closure")); sys.path.insert(0, os.path.join(EM, "montecarlo_v2", "t9fix"))   # t9fix gpu_lock first (shared registry)
import gpu_lock; assert "t9fix" in gpu_lock.__file__   # must be in sys.modules BEFORE cl_tomo (which puts its own folder, with the old exclusive lock, first)
from cl_tomo import *

OUT95 = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; FOC, AP, PSF = 81.7, 0.5, 1.06          # measured optics (coordinator)
Z = np.load(OUT95 + "frames.npz"); GA = [int(x) for x in Z["g"]]; IA, MA, Y0 = Z["I"], Z["M"], int(Z["Y"]); TR = [int(x) for x in Z["tr"]]; HE = [int(x) for x in Z["he"]]
DEV = os.environ.get("DEV", "0") == "1"
if DEV: HE = TR[2::5]; TR = [g for g in TR if g not in HE]
if os.environ.get("TRSET"):     # gap test (cs_gapset.py): own list of training frames taken from frames_all.npz and own scored training-side frames; the official evaluation frames can never be in it
    _t = json.load(open(os.environ["TRSET"])); _z = np.load(OUT95 + "frames_all.npz"); _x = {int(g): i for i, g in enumerate(_z["g"])}; assert not set(_t["he"]) & set(HE) or DEV; assert not set(_t["tr"] + _t["he"]) & set(int(x) for x in Z["he"])
    _i = [_x[g] for g in _t["tr"]]; _k = [GA.index(g) for g in _t["he"]]; _n = IA.shape[1] * IA.shape[2]; IA = np.concatenate([_z["I"][_i].astype(IA.dtype), IA[_k]]); MA = np.concatenate([np.unpackbits(_z["M"][_i], axis=1)[:, :_n].reshape(-1, *IA.shape[1:]).astype(MA.dtype), MA[_k]]); TR, HE = list(_t["tr"]), list(_t["he"]); GA = TR + HE
Hh, Ww = IA.shape[1:]; PAD = 48; ix = {g: i for i, g in enumerate(GA)}
CROP = [int(x) for x in os.environ["CROP"].split(",")] if os.environ.get("CROP") else None        # x0,x1,y0,y1 (y rel. Y0): small-crop gate, same crop for every model
if CROP: c_ = np.zeros((Hh, Ww), bool); c_[CROP[2]:CROP[3], CROP[0]:CROP[1]] = True; MA = MA & c_
yt_, xt_ = np.mgrid[0:Hh, 0:Ww]; TILE = (((yt_ // 40) + (xt_ // 40)) % 2).astype(bool)                       # checkerboard for the tile-split secondary score
obsT = {g: T32(IA[ix[g]]) for g in TR + HE}; mskT = {g: T32(MA[ix[g]]) for g in TR + HE}
HALF = os.environ.get("HALF")
if HALF: TR = TR[int(HALF)::2]                                                # split halves of the train frames: do independent data give the same lashes?
TR49 = list(TR); WT = {g: 1.0 for g in TR} if not (os.environ.get("TRSET") and _t.get("weighted")) else {g: float(_z["w"][_x[g]] / _z["w"].max()) for g in TR}; DP = {}; ALL = os.environ.get("ALL") == "1"
class Lazy(dict):
    def __init__(s, base, fn): super().__init__(base); s.fn = fn
    def __missing__(s, g): return s.fn(g)
if ALL:   # every usable closed C1 frame outside the evaluation frames and their +-2 guard, weighted by blur and pose residual (cs_allframes.py)
    za = np.load(OUT95 + "frames_all.npz"); aI, aM = za["I"], za["M"]; ax = {int(g): i for i, g in enumerate(za["g"])}
    TR = [g for g in ax if not (DEV and min(abs(g - h) for h in HE) <= 2)]; wmx = za["w"].max(); WT = {g: float(za["w"][ax[g]] / wmx) for g in TR}; DP = {g: za["dpose"][ax[g]].astype(np.float32) for g in TR}
    def mk_(g): m = np.unpackbits(aM[ax[g]])[:Hh * Ww].reshape(Hh, Ww).astype(bool); return m & c_ if CROP else m
    obsT = Lazy({g: obsT[g] for g in HE}, lambda g: T32(aI[ax[g]])); mskT = Lazy({g: mskT[g] for g in HE}, lambda g: T32(mk_(g)))
    print("ALL frames: train", len(TR), "effective", round(sum(WT.values()), 1), flush=True)
cpM = np.load(OUT + "pose/C1_closedM.npz"); ciM = {int(g): i for i, g in enumerate(cpM["frames"])}
def pose0(g): p = cpM["pose"][ciM[g]]; return np.array([p[0], 0.0, p[1], p[2], p[3], 0.0], np.float32)   # rx, ry, rz (deg), tx, ty, tz (mm) rel. closed reference
qy, qx = torch.meshgrid(torch.arange(Y0, HP, device=dev, dtype=torch.float32), torch.arange(0, WP, device=dev, dtype=torch.float32), indexing="ij")
RAY = ray(qx, qy)
def Rt(p): return Rz(p[2] * D2R) @ Ry(p[1] * D2R) @ Rx(p[0] * D2R)
def compose(p, dp): Rd = Rt(dp); return Rd @ Rt(p), Rd @ p[3:6] + dp[3:6]
def back(Rm, tv, r, RAY=RAY):
    """frame pixel -> canonical (closed reference) picture px on the shell of radius r"""
    o = Rm.T @ (C0 - tv); dl = RAY @ Rm; b = (dl * o).sum(-1); cc = (o * o).sum() - r * r; sk = -b - torch.sqrt(torch.clamp(b * b - cc, min=1e-6))
    u, v, _ = proj(o + dl * sk[..., None]); return u, v
def field(P):   # (K,2,gh,gw) nodes over the canonical canvas
    return Fn.interpolate(P, (Hh + 2 * PAD, Ww), mode="bicubic", align_corners=True)
def samp(img, u, v):
    """img (C, Hh+2PAD, Ww) on canvas rows Y0-PAD.. ; bicubic"""
    g = torch.stack([u / (Ww - 1) * 2 - 1, (v - Y0 + PAD) / (Hh + 2 * PAD - 1) * 2 - 1], -1)[None]
    return Fn.grid_sample(img[None], g, mode="bicubic", padding_mode="border", align_corners=True)[0]
def samp_l(img, u, v):
    g = torch.stack([u / (Ww - 1) * 2 - 1, (v - Y0 + PAD) / (Hh + 2 * PAD - 1) * 2 - 1], -1)[None]
    return Fn.grid_sample(img[None], g, mode="bilinear", padding_mode="border", align_corners=True)[0]
def gainf(b): return torch.exp(Fn.interpolate(b[None, None], size=(Hh, Ww), mode="bilinear", align_corners=True)[0, 0])
def charb(r): return torch.sqrt(r * r + 4) - 2
def interp_lat(g, Zt, trs):
    """latent codes of an unseen frame: linear interpolation in time between its train neighbours (no test-time freedom)"""
    t = np.array(trs); j = np.searchsorted(t, g)
    if j == 0: return Zt[0].clone()
    if j >= len(t): return Zt[-1].clone()
    w = float((g - t[j - 1]) / (t[j] - t[j - 1])); return (1 - w) * Zt[j - 1] + w * Zt[j]
def std_fit(fn, g, zfree=None, iters=150, split=None):
    """the STANDARD test-time fit (gh_eval.fit_and_score): 6-dof pose + 3x3 gain, Adam lr 0.02, 150 it, same priors. zfree: optional extra
    latent codes also fitted (then the control must have the same freedom)."""
    dp = torch.zeros(6, device=dev, requires_grad=True); b = torch.zeros(3, 3, device=dev, requires_grad=True); ps = [dp, b]
    if zfree is not None: z0 = zfree.detach().clone(); dz = torch.zeros_like(z0, requires_grad=True); ps.append(dz)
    op = torch.optim.Adam(ps, lr=0.02); o, m = obsT[g], mskT[g]; m = m if split is None else m * T32(TILE == split); Rf = lambda: fn(dp, b, None if zfree is None else z0 + dz)
    for _ in range(iters):
        op.zero_grad(); p = Rf(); l = (charb(p - o) * m).sum() / m.sum() + 0.1 * (dp[:3] ** 2).sum() + 1.0 * (dp[3:] ** 2).sum()
        if zfree is not None: l = l + 0.02 * (dz ** 2).sum()
        l.backward(); op.step()
    with torch.no_grad(): p = Rf().cpu().numpy()
    mk = MA[ix[g]] if split is None else MA[ix[g]] & (TILE != split); ob = IA[ix[g]]; return dict(frame=int(g), dp=dp.detach().cpu().numpy().round(4).tolist(), hp_r=hp_corr(p, ob, mk), rmse=float(np.sqrt(((p - ob)[mk] ** 2).mean()))), p
def summ(R): return dict(hp_r=float(np.median([r["hp_r"] for r in R])), rmse=float(np.median([r["rmse"] for r in R])), per=[round(r["hp_r"], 3) for r in R])
P0T = np.stack([pose0(g) for g in TR])
def init_pose(g, pt):
    """the frame's OWN margin pose (cl7, as the standard protocol) + the train-learnt refinement interpolated in time"""
    return T32(pose0(g)) + gp_lat(g, pt - T32(P0T), 20.0, (1.6, 1.0, 0.6, 0.6), 0.1, 0.3)
def gp_lat(g, Zt, tl=80.0, pl=(3.2, 2.0, 1.2, 1.2), nz=0.01, wt=0.3):   # chosen by leave-one-out on TRAIN latents (cs_gploo.py)
    """latent code of an unseen frame from TRAIN codes: GP regression on (time, own lid pose); no test-time freedom"""
    t = np.array(TR, float); f = lambda ps: ps[:, [0, 2, 3, 4]] / np.array(pl); P = f(P0T); q = f(pose0(g)[None])
    d2 = lambda a, b: ((a[:, None] - b[None]) ** 2).sum(-1); k = lambda ta, A, tb, B: wt * np.exp(-0.5 * (ta[:, None] - tb[None]) ** 2 / tl ** 2) + (1 - wt) * np.exp(-0.5 * d2(A, B))
    Y = Zt.detach().cpu().numpy(); mu = Y.mean(0); K_ = k(t, P, t, P) + nz * np.diag([1 / max(WT.get(h, 1.0), 1e-3) for h in TR]); return T32((k(np.array([float(g)]), q, t, P) @ np.linalg.solve(K_, Y - mu))[0] + mu)
