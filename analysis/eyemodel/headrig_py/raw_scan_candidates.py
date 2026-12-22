"""Rank real Meta OCT scans as the default static iris for BN f531 (pupil r 3.29 mm): candidates = scans whose grid pupil
radius is within 0.2 mm; quality per point cloud (np.load allow_pickle=False): pupil-circle fit residual (RMS of the inner
margin points), angular coverage (fraction of 72 sectors with front AND back points over rho rp+0.3..5.5), radial reach
(min over sectors of the max rho with data), point counts front/back. usage: raw_scan_candidates.py target_rp out.md"""
import sys, glob, os, numpy as np
T = float(sys.argv[1]); out = sys.argv[2]; G = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/grids"; PC = "D:/Komisaruk_Lab/Iris Study/EYE_ANATOMY_REFERENCE/RL_WholeEye_OCT_Meta/point_clouds"
rows = []
for f in sorted(glob.glob(G + "/*.npz")):
    rp = float(np.load(f, allow_pickle=False)["rp"])
    if abs(rp - T) > 0.2: continue
    pid, sc = os.path.basename(f)[:-4].rsplit("_", 1); src = f"{PC}/{pid}__{pid}_{sc}_point_cloud.npy"
    if not os.path.exists(src): continue
    a = np.load(src, allow_pickle=False); cf = a[a[:, 3] == 3, :3]
    A = np.c_[2 * cf, np.ones(len(cf))]; s = np.linalg.lstsq(A, (cf ** 2).sum(1), rcond=None)[0]; C = s[:3]; R = np.sqrt(s[3] + C @ C); apex = C + np.array([0, 0, R])
    tf = lambda P: np.c_[P[:, 0] - apex[0], P[:, 1] - apex[1], apex[2] - P[:, 2]]; irf = tf(a[a[:, 3] == 4, :3]); irb = tf(a[a[:, 3] == 5, :3])
    r = np.hypot(irf[:, 0], irf[:, 1]); ang = np.arctan2(irf[:, 1], irf[:, 0]); inner = []
    for t in np.linspace(-np.pi, np.pi, 144, endpoint=False):
        mm = np.abs(np.angle(np.exp(1j * (ang - t)))) < np.pi / 144
        if mm.sum() > 10: inner.append(irf[mm][np.argmin(r[mm])])
    inner = np.array(inner); M = np.c_[2 * inner[:, :2], np.ones(len(inner))]; q = np.linalg.lstsq(M, (inner[:, :2] ** 2).sum(1), rcond=None)[0]
    cx, cy = q[:2]; r0 = np.sqrt(q[2] + q[:2] @ q[:2]); res = np.sqrt(np.mean((np.hypot(inner[:, 0] - cx, inner[:, 1] - cy) - r0) ** 2))
    def cov(P):
        dx, dy = P[:, 0] - cx, P[:, 1] - cy; rho = np.hypot(dx, dy); sec = (np.mod(np.arctan2(dy, dx), 2 * np.pi) / (2 * np.pi) * 72).astype(int)
        ok = (rho > r0 + 0.3) & (rho < 5.5); has = np.bincount(sec[ok], minlength=72) >= 20
        reach = np.array([rho[sec == k].max() if (sec == k).any() else 0 for k in range(72)]); return has, reach
    hf, reachF = cov(irf); hb, _ = cov(irb)
    rows.append((pid, sc, float(r0), float((hf & hb).mean()), float(np.percentile(reachF, 10)), float(res), len(irf), len(irb), int((a[:, 3] == 3).sum()), int((a[:, 3] == 2).sum()), int((a[:, 3] == 6).sum())))
import json; json.dump(rows, open(out + '.json', 'w'))
rows.sort(key=lambda x: (0 if x[3] >= 0.97 else 1, abs(x[2] - T) + 2 * x[5] - 0.2 * min(x[4], 5.8)))
L = [f"# Real Meta scans for the static BN iris (target pupil r {T}); {len(rows)} candidates within 0.2 mm", "",
     "| rank | pid | scan | pupil r (mm) | annulus coverage front&back | radial reach p10 (mm) | pupil fit resid (mm) | iris front pts | iris back pts | cornea front/back pts | sclera pts |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for i, x in enumerate(rows[:15]): L.append(f"| {i + 1} | {x[0]} | {x[1]} | {x[2]:.2f} | {100 * x[3]:.0f} % | {x[4]:.2f} | {x[5]:.3f} | {x[6]} | {x[7]} | {x[8]}/{x[9]} | {x[10]} |")
open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L[:12]))
