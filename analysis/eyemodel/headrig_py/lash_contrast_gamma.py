"""Lash CONTRAST real vs model after the camera encoding (2026-12-22): dip depth a/B and blur-invariant area (blur.lash_profile)
on (1) the REAL frame (grey - pupil black) at the detected real lash points (LASH_MATCH/depth BN_lashes_3d.json picture px) and
(2) the path-traced model full shot (linear .f32 -> L^gamma, gamma 0.30 / 0.45) at points along ALL rendered lashes (population
polylines projected with the job camera), both restricted to the lash-line band 5..150 px above the border. Also the model
lashes' VISIBILITY: fraction of their projected points where full < 0.9 x no-lash (a lash darkening the image at its own
position, i.e. not hidden behind the skin). usage: lash_contrast_gamma.py job_dir input.json lashes.json frame"""
import sys, json, numpy as np, cv2
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import blur
jd, ij, lj, F0 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); J = json.load(open(ij)); W, H = J["width"], J["height"]
fr = [f for f in J["frames"] if f["frame"] == F0][0]; bord = lambda x: np.interp(x, fr["lidX"], fr["lidY"]); B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"
fj = [f for f in json.load(open(f"{jd}/frames.json")) if f["frame"] == F0][0]; c = fj["cam"]; C = np.array(c["pos"]); Fw, Up, Rt = (np.array(c[k]) for k in ("fwd", "up", "right")); Fp = 540 / np.tan(np.radians(c["vfov"]) / 2)
def pic(P): v = np.atleast_2d(P) - C; z = v @ Fw; return np.stack([1450 - (725.5 + Fp * (v @ Rt) / z), 1080 - (540 + Fp * (v @ Up) / z)], 1)
z = np.load(f"{B}/frames/f{F0:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.float32); x0, y0 = z["crop"][:2]
R = np.full((1080, 1451), 128, np.float32); R[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; cx, cy, r = z["pupil"]
R = R - float(np.median(R[int(cy) - 40:int(cy) + 40, int(cx) - 40:int(cx) + 40]))
def lin(s): a = np.fromfile(f"{jd}/seed00/f{F0:05d}_{s}.f32", np.float32).reshape(H, W); return cv2.resize(a[::-1, ::-1].copy(), (1451, 1080), interpolation=cv2.INTER_CUBIC)
Fu, No = lin("full"), lin("nolash")
def inband(p): return 5 <= bord(p[0]) - p[1] <= 150
def prof(img, pts):
    out = []
    for k in range(1, len(pts) - 1):
        if not inband(pts[k]): continue
        t = pts[k + 1] - pts[k - 1]; n = np.linalg.norm(t)
        if n < 1e-6: continue
        p = blur.lash_profile(img, pts[k], t / n)
        if p and p["snr"] > 2 and p["B"] > 1e-6: out.append((p["a"] / p["B"], p["area_px"]))
    return np.array(out)
A = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/BN_lashes_3d.json"))["frames"][str(F0)]["lashes"]
rr = np.vstack([prof(R, np.array([q["px"] for q in l["points"]])) for l in A if len(l["points"]) > 3])
L = [l for l in json.load(open(lj))["lashes"] if l["frame"] == F0]; vis = []
mod = {g_: [] for g_ in (0.30, 0.45)}
for l in L:
    P3 = np.stack([l["x"], l["y"], l["z"]], 1); pp = pic(P3)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pp, axis=0), axis=1))]; s = np.arange(0, t[-1], 3.0)
    if len(s) < 4: continue
    pts = np.stack([np.interp(s, t, pp[:, 0]), np.interp(s, t, pp[:, 1])], 1); pts = pts[(pts[:, 0] > 2) & (pts[:, 0] < 1448) & (pts[:, 1] > 2) & (pts[:, 1] < 1077)]
    if len(pts) < 4: continue
    vis += [float(Fu[int(y), int(x)] < 0.9 * No[int(y), int(x)]) for x, y in pts if inband((x, y))]
    for g_ in mod: q = prof(np.clip(Fu, 0, None) ** g_, pts); mod[g_] += list(q) if len(q) else []
print(f"f{F0}: REAL lash dips (grey - black): n {len(rr)}, depth a/B median {np.median(rr[:, 0]):.3f}, area {np.median(rr[:, 1]):.2f} px")
for g_, q in mod.items():
    q = np.array(q); print(f"  MODEL gamma {g_:.2f}: n {len(q)}, depth a/B median {np.median(q[:, 0]):.3f}, area {np.median(q[:, 1]):.2f} px")
print(f"  model lash points visibly darkening the image (full < 0.9 x no-lash): {np.mean(vis):.2f} of {len(vis)}")
