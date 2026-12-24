"""Clump step 2: Valentin's lash clump (right of the iris, L Scratch f91-100) as ONE rigid 3D object in the lid frame, fitted to
its silhouette over the fullrec reopenings of the whole hour, validated on held-out reopenings. Repo .venv, torch on CPU.

Object: the clump's dark pixels in the f531 stack (band-pass log image sigma 2 - 30, darkness > 0.04, box (1040 +- 60, 257 +- 55)
picture px = the v9 caster box brought into f531 through fullrec's LS85 registration, ck1), every 3rd px. Point i sits on its
f531 camera ray at radius 13.36 + d_i mm from the globe centre (d_i = height in front of the lid-skin shell, the only shape
unknown per point; neighbour smoothness prior). Weight w_i = its f531 darkness.
Pose: reopening r's steady frame sees the lid through X -> Rz(roll_r) Rx(alpha_r) X + (dx, dy, dz)_r; frame t of the reopening
then turns the lid by fullrec's measured angle profile a_t(x) (classified/<id>.npz lid_coef, motion.lid_angle_at) about the
globe's horizontal axis; camera = geom_bn moved by the reopening's eye translation (fr_model.Reo). Exposure: 5 sub-steps over
e = 0.38 frame with the lid angle interpolated (blur_model / depth calibration e 0.32-0.42).
Silhouette render: bilinear splat of w_i, blurred by one Gaussian sigma = sqrt(1.5^2 + defocus^2) at the clump's median depth
(thin lens, focus 70 mm, aperture 4.486 mm), line amplitude x 1.5 / sigma; observation = the frame's band-pass darkness (glints masked); score = NCC over a window
around the predicted clump (+-25 px). Loss = 1 - NCC.
TRAIN = fullrec train reopenings (lashid NCC >= 0.4); HELD-OUT = fullrec held-out ones: each is ANCHORED on its steady frame only
(the 5 pose numbers fitted there), then every other frame is predicted. Predictors (same anchoring): 3D clump; flat clump at the
skin (d = 0); flat at the train median d; static (no lid motion).
Shadow check (not fitted): the 3D points cast from fullrec's fit-set light (az -9.0, el +13.9, 200 mm; distance_fit.json) onto
the sclera sphere (per-frame globe translation), rendered sigma 4 px, NCC with the observed darkness on the visible sclera
(> 40 px below the border, the lid-lip band excluded).
Writes clump/clump_fit.json, clump_model.npz."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["CL_CPU"] = "1"   # CPU worker: never touch the GPU
import sys, os, json, time, numpy as np, torch, cv2
torch.set_num_threads(6)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_common import *
import torch._dynamo  # before the fullrec paths: cotracker/code/profile.py shadows the stdlib profile module
sys.path += [FULLREC + "code", LM + "cotracker/code", LM + "depth/code"]
import geom_bn as G, fr_model as FM, motion as MO
from bundle import cast
dt = torch.float64; T = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=dt)
import sys as _sys, importlib.util as _iu   # SHARED_PARAMS.json via shared_params.py, loaded by PATH (no sys.path change, nothing shadowed)
SP = _sys.modules.get("shared_params") or _iu.module_from_spec(_iu.spec_from_file_location("shared_params", "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/shared_params.py"))
if "shared_params" not in _sys.modules: SP.__spec__.loader.exec_module(SP); _sys.modules["shared_params"] = SP   # SHARED_PARAMS.json (2026-12-24)
WP, HP = 1451, 1080; FOCUS, APER = SP.value("camera.focus_mm", variant="legacy_70"), SP.value("camera.aperture_mm", variant="legacy_4486")
E = SP.value("camera.exposure_fraction", variant="ck2_038"); NSUB = 5                                   # 70, 4.486, 0.38
bp = lambda g: (lambda L: cv2.GaussianBlur(L, (0, 0), 2) - cv2.GaussianBlur(L, (0, 0), 30))(np.log(np.asarray(g, np.float32) + 12))
def glints(g):
    g8 = np.clip(g, 0, 255).astype(np.uint8); th = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.dilate(((th > 18) | (g8 > 230)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
# ---------------- object
S = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S = np.where(np.isfinite(S), S, np.nanmedian(S))
Bs = -bp(S); ck = np.load(OUT + "clump/clump_f531.npz"); cx, cy = ck["f531_xy"]
yy, xx = np.mgrid[cy - 55:cy + 55:3, cx - 60:cx + 60:3]; dk = Bs[yy, xx]; sel = dk > 0.04
U = np.c_[xx[sel], yy[sel]].astype(float); Wt = dk[sel].astype(float); NP = len(U); print("clump points", NP, flush=True)
REF_T = np.load(FULLREC + "lash3d_r3_model.npz")["ref_eyeT"]
G.set_eye_translation(REF_T); C531 = G.C.copy(); D531 = G.ray(U[:, 0], U[:, 1])
def shell_points(d):
    """points on the f531 rays at radius 13.36 + d (near side)"""
    C = T(C531); Dd = T(D531); b = (Dd * C).sum(-1); r = 13.36 + d; disc = b * b - ((C * C).sum() - r * r); s = -b - torch.sqrt(torch.clamp(disc, min=1e-9))
    return C + Dd * s[:, None]
nb = [np.where((np.abs(U[:, 0] - U[i, 0]) <= 6) & (np.abs(U[:, 1] - U[i, 1]) <= 6) & (np.arange(NP) > i))[0] for i in range(NP)]
EI = np.array([(i, j) for i in range(NP) for j in nb[i]]); print("smoothness edges", len(EI), flush=True)
# ---------------- camera helpers (torch)
def cam(Cv):
    return T(Cv), T(G.Fw), T(G.Up), T(G.Rt), float(G.F)
def proj(P, Cv):
    C, Fw, Up, Rt, F = cam(Cv); v = P - C; z = (v * Fw).sum(-1); sx = WP / 2 + F * (v * Rt).sum(-1) / z; sy = HP / 2 + F * (v * Up).sum(-1) / z
    return torch.stack([WP - 1 - sx, HP - sy], -1), z
def rotx(P, deg):
    a = deg * np.pi / 180; c, s = torch.cos(a), torch.sin(a); return torch.stack([P[..., 0], c * P[..., 1] - s * P[..., 2], s * P[..., 1] + c * P[..., 2]], -1)
def rotz(P, deg):
    a = deg * np.pi / 180; c, s = torch.cos(a), torch.sin(a); return torch.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], -1)
# ---------------- reopenings
R = {r["id"]: r for r in json.load(open(FULLREC + "reopenings.json"))["reopenings"]}
ids = []
for f in sorted(os.listdir(FULLREC + "lashid")):
    i = f[:-4]; z = np.load(FULLREC + "lashid/" + f, allow_pickle=True)
    if float(z["ncc"]) >= 0.4 and os.path.exists(FULLREC + f"windows/{i}.npy"): ids.append(i)
class Reop:
    def __init__(s, rid):
        r = FM.Reo(rid); s.id = rid; s.split = r.split; s.eyeT = r.eyeT; s.coef = r.coef; s.tv = r.tvalid; s.Tn = r.T; s.il = r.il; s.gT = r.gT; s.border = r.border
        s.px = r.pupil_full[0]; G.set_eye_translation(s.eyeT); s.C = G.C.copy(); s.Wn = np.load(FULLREC + f"windows/{rid}.npy", mmap_mode="r")
        s.A = np.load(FULLREC + f"lashid/{rid}.npz", allow_pickle=True)["affine"].astype(float)
        s.obs = {}; s.gl = {}
        for t in range(s.Tn):
            if s.tv[t]:
                g = np.array(s.Wn[t]).astype(np.float32); s.obs[t] = np.clip(-bp(g), 0, None); s.gl[t] = glints(g)
    def coef_at(s, tau):
        f = int(np.floor(tau)); w = tau - f; f0 = min(max(f, 0), s.Tn - 1); f1 = min(max(f + 1, 0), s.Tn - 1)
        c0 = s.coef[f0] if s.tv[f0] else s.coef[f1]; c1 = s.coef[f1] if s.tv[f1] else c0; return (1 - w) * c0 + w * c1
def place(P, pose, Cv):
    """f531 lid points -> reopening steady frame: Rz(roll) Rx(alpha) P + t"""
    Q = rotz(rotx(P, pose[0]), pose[1]) + pose[2:5]; return Q
def frame_points(Q, rp, t, Cv, static=False):
    """steady-frame lid points -> list of (NSUB) projected positions + axial depths in frame t (exposure sub-steps)"""
    out = []
    p0, _ = proj(Q, Cv); xs = p0[:, 0].detach().numpy() + PIC_X0
    for j in range(NSUB):
        if static: out.append(proj(Q, Cv)); continue
        tau = t + E * (j + 0.5) / NSUB - E / 2; c = rp.coef_at(min(tau, rp.il))
        a = T(MO.lid_angle_at(type("S", (), {"pupil_full": np.array([rp.px, 0])}), c, xs))
        out.append(proj(rotx(Q, a), Cv))
    return out
def _gk(sig):
    r = int(np.ceil(3 * sig)); x = torch.arange(-r, r + 1, dtype=dt); k = torch.exp(-0.5 * (x / sig) ** 2); return k / k.sum(), r
def render(subs, w, box):
    """bilinear splat of the point weights (differentiable in the positions), then a Gaussian of the clump's mean sigma"""
    x0, y0, x1, y1 = box; H, Wd = y1 - y0, x1 - x0; img = torch.zeros(H * Wd, dtype=dt); zs = []
    for p, z in subs:
        x = p[:, 0] - x0; y = p[:, 1] - y0; xf = torch.floor(x).detach(); yf = torch.floor(y).detach(); fx = x - xf; fy = y - yf
        for ox, oy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi = (xf + ox).long(); yi = (yf + oy).long(); ok = (xi >= 0) & (xi < Wd) & (yi >= 0) & (yi < H)
            img = img.index_add(0, (yi * Wd + xi)[ok], (w * ww)[ok])
        zs.append(z.detach())
    z = float(torch.cat(zs).median()); sd = float(np.sqrt(1.5 ** 2 + (APER * float(G.F) * abs(z - FOCUS) / (z * FOCUS) / 4) ** 2))
    k, r = _gk(sd); im = img.view(1, 1, H, Wd) / len(subs) * (1.5 / sd)
    im = torch.nn.functional.conv2d(torch.nn.functional.pad(im, (r, r, 0, 0)), k.view(1, 1, 1, -1)); im = torch.nn.functional.conv2d(torch.nn.functional.pad(im, (0, 0, r, r)), k.view(1, 1, -1, 1))
    return im[0, 0]
def ncc(a, b, m):
    a = a[m]; b = b[m]; a = a - a.mean(); b = b - b.mean(); return (a * b).sum() / torch.sqrt((a * a).sum() * (b * b).sum() + 1e-12)
def frame_term(rp, t, d, pose, static=False, shadow=False):
    P = shell_points(d); Q = place(P, pose, rp.C)
    with torch.no_grad():
        sp = frame_points(Q, rp, t, rp.C, static)
        allp = torch.cat([p for p, _ in sp]).numpy()
    if not np.isfinite(allp).all(): return None
    x0, y0 = np.floor(allp.min(0)).astype(int) - 25; x1, y1 = np.ceil(allp.max(0)).astype(int) + 25
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, WP), min(y1, HP)
    if x1 - x0 < 20 or y1 - y0 < 20: return None
    sp = frame_points(Q, rp, t, rp.C, static); img = render(sp, T(Wt), (x0, y0, x1, y1))
    obs = T(rp.obs[t][y0:y1, x0:x1]); m = T(~rp.gl[t][y0:y1, x0:x1]).bool()
    return ncc(img, obs, m)
def init_pose(rp, d):
    """grid over (alpha, dx) on the steady frame, flat clump at d, starting from the 2D registration's mapped centroid"""
    best = (-2, None)
    for a in np.arange(-14, 14.1, 1.0):
        for dxm in np.arange(-1.5, 1.51, 0.25):
            pose = T([a, 0, dxm, 0, 0])
            with torch.no_grad(): v = frame_term(rp, rp.il, d, pose, static=True)
            if v is not None and float(v) > best[0]: best = (float(v), pose)
    return best
def fit_pose(rp, d, pose0, frames, iters=60, lr=0.05):
    pose = pose0.clone().requires_grad_(True); opt = torch.optim.Adam([pose], lr=lr)
    for _ in range(iters):
        opt.zero_grad(); L = 0
        for t in frames:
            v = frame_term(rp, t, d, pose, static=(t == rp.il))
            if v is not None: L = L + (1 - v)
        L = L + 0.5 * (pose[3] ** 2 + pose[4] ** 2) + 0.01 * pose[1] ** 2
        L.backward(); opt.step()
    return pose.detach()
def main():
    t0 = time.time(); RP = {i: Reop(i) for i in ids}; print("reopenings", {i: RP[i].split for i in ids}, "%.0f s" % (time.time() - t0), flush=True)
    tr = [i for i in ids if RP[i].split == "train"]; ho = [i for i in ids if RP[i].split != "train"]
    d = torch.full((NP,), 3.0, dtype=dt, requires_grad=True); poses = {}
    for i in tr:
        v, p = init_pose(RP[i], d.detach()); poses[i] = p.clone().requires_grad_(True); print("init", i, round(v, 3), p.numpy().round(2), flush=True)
    opt = torch.optim.Adam([dict(params=[d], lr=0.08), dict(params=list(poses.values()), lr=0.03)])
    hist = []
    for it in range(120):
        opt.zero_grad(); L = 0; n = 0
        for i in tr:
            rp = RP[i]
            for t in [t for t in range(rp.Tn) if rp.tv[t]]:
                v = frame_term(rp, t, d, poses[i], static=(t == rp.il))
                if v is not None: L = L + (1 - v); n += 1
        sm = ((d[EI[:, 0]] - d[EI[:, 1]]) ** 2).mean(); pr = ((d - 3.0) ** 2).mean() / 9.0
        tot = L / n + 2.0 * sm + 0.02 * pr + sum(0.5 * (p[3] ** 2 + p[4] ** 2) for p in poses.values()) / len(poses)
        tot.backward(); opt.step()
        with torch.no_grad(): d.clamp_(-1.0, 9.0)
        hist.append(float(L / n))
        if it % 10 == 0: print(it, "train 1-NCC %.4f" % (L / n), "d med %.2f p10 %.2f p90 %.2f" % tuple(np.percentile(d.detach().numpy(), [50, 10, 90])), "%.0f s" % (time.time() - t0), flush=True)
    dfit = d.detach(); dmed = float(dfit.median())
    np.savez_compressed(OUT + "clump/clump_model.npz", U_f531=U, w=Wt, d=dfit.numpy(), X_f531=shell_points(dfit).detach().numpy(), train_poses={k: v.detach().numpy() for k, v in poses.items()}, hist=np.array(hist))
    # ---- held-out prediction
    preds = dict(clump3d=lambda: dfit, flat_skin=lambda: torch.zeros(NP, dtype=dt), flat_median=lambda: torch.full((NP,), dmed, dtype=dt))
    L = json.load(open(FULLREC + "distance_fit.json"))["light"]; Lg = np.array(L["xyz"])
    res = {}
    for i in ho:
        rp = RP[i]; res[i] = {}
        for nm, df in list(preds.items()) + [("static", lambda: dfit)]:
            dd = df(); v0, p0 = init_pose(rp, dd); pose = fit_pose(rp, dd, p0, [rp.il])
            per = {}
            for t in [t for t in range(rp.Tn) if rp.tv[t] and t != rp.il]:
                with torch.no_grad(): v = frame_term(rp, t, dd, pose, static=(nm == "static"))
                per[int(t)] = None if v is None else float(v)
            # lid speed at the frame (deg/frame at the clump column)
            res[i][nm] = dict(anchor_ncc=float(frame_term(rp, rp.il, dd, pose, static=True).detach()), pose=pose.numpy().round(3).tolist(), ncc=per)
            if nm in ("clump3d", "flat_skin"):
                # shadow check
                sh = {}
                with torch.no_grad():
                    P = shell_points(dd); Q = place(P, pose, rp.C)
                    for t in [t for t in range(rp.Tn) if rp.tv[t]]:
                        p0, _ = proj(Q, rp.C); xs = p0[:, 0].numpy() + PIC_X0
                        a = MO.lid_angle_at(type("S", (), {"pupil_full": np.array([rp.px, 0])}), rp.coef[t], xs); Qt = rotx(Q, T(a)).numpy()
                        Sg = cast(Qt, Lg - rp.eyeT, rp.gT[t]); ok = np.all(np.isfinite(Sg), 1)
                        if ok.sum() < 20: continue
                        G.set_eye_translation(rp.eyeT); q, _ = G.proj(Sg[ok]); bt = np.interp(q[:, 0], np.arange(WP), np.nan_to_num(rp.border[t], nan=-1e4))
                        k = q[:, 1] > bt + 40
                        if k.sum() < 20: continue
                        q = q[k]; w = Wt[ok][k]; x0, y0 = np.floor(q.min(0)).astype(int) - 25; x1, y1 = np.ceil(q.max(0)).astype(int) + 25
                        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, WP), min(y1, HP)
                        gy, gx = np.mgrid[y0:y1, x0:x1]; img = np.zeros(gy.shape)
                        for (px, py), ww in zip(q, w): img += ww * np.exp(-((gx - px) ** 2 + (gy - py) ** 2) / (2 * 16.0))
                        o = rp.obs[t][y0:y1, x0:x1]; m = (~rp.gl[t][y0:y1, x0:x1]) & (gy > np.interp(gx, np.arange(WP), np.nan_to_num(rp.border[t], nan=-1e4)) + 40)
                        if m.sum() > 200: sh[int(t)] = float(np.corrcoef(img[m], o[m])[0, 1])
                res[i][nm]["shadow_ncc"] = sh
        print("held-out", i, {nm: (round(res[i][nm]["anchor_ncc"], 3), round(float(np.nanmean([v for v in res[i][nm]["ncc"].values() if v is not None])), 3)) for nm in res[i]}, "%.0f s" % (time.time() - t0), flush=True)
    json.dump(dict(note=__doc__, n_points=NP, train=tr, heldout=ho, d_median=dmed, d_pctl=np.percentile(dfit.numpy(), [10, 25, 50, 75, 90]).tolist(), heldout_results=res,
                   train_hist=hist), open(OUT + "clump/clump_fit.json", "w"), indent=1)
    print("done %.0f s" % (time.time() - t0))
if __name__ == "__main__":
    main()
