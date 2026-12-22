"""BN per-frame pupil/limbus apparent ratio (radial_profile measure: max-gradient pupil edge / largest outward limbus
brightening, lid side excluded) over the step-A frames with a visible pupil; converts to the TRUE pupil radius needed in the
model (ratio / 1.075 apparent-per-true factor of the model x 6.12 mm model limbus). Then scans the OCT person fits (grids, >= 4
scans, range >= 0.6 mm) for the person whose fitted pupil range covers it with the least extrapolation.
usage: bn_ratio_range.py frames_dir grids_dir"""
import sys, glob, os, numpy as np, cv2
d, gd = sys.argv[1:3]; R_ = []
for f in sorted(glob.glob(d + "/f?????.npz")):
    z = np.load(f, allow_pickle=False); g = z["gray"]
    m = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: continue
    k = 1 + np.argmax(st[1:, 4])
    if st[k, 4] < 0.8 * np.pi * 200 ** 2: continue        # pupil mostly visible only
    cx, cy = cen[k]; r0 = np.sqrt(st[k, 4] / np.pi); rr = np.arange(0.6 * r0, 1.9 * r0, 0.5); P = []
    for a in np.radians(np.r_[np.arange(150, 360, 3), np.arange(0, 30, 3)]):
        X = cx + rr * np.cos(a); Y = cy - rr * np.sin(a); ok = (X > 0) & (Y > 0) & (X < g.shape[1] - 1) & (Y < g.shape[0] - 1)
        v = np.full(len(rr), np.nan); v[ok] = cv2.remap(g.astype(np.float32), X[ok].astype(np.float32).reshape(1, -1), Y[ok].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]; P.append(v)
    p = np.nanmedian(P, 0); dd = np.gradient(cv2.GaussianBlur(p.reshape(1, -1), (0, 0), 2)[0])
    re = rr[np.nanargmax(dd[: len(rr) // 2])]; sel = (rr > 1.3 * r0) & (rr < 1.85 * r0); rl = rr[np.where(sel)[0][np.nanargmax(dd[sel])]]
    R_.append((int(z["frame"]), re, rl))
R_ = np.array(R_); ratio = R_[:, 1] / R_[:, 2]
print("BN frames %d: pupil edge %.0f-%.0f px, limbus edge median %.0f px (IQR %.0f-%.0f); apparent ratio %.3f-%.3f (2-98 %%: %.3f-%.3f), median %.3f" % (
    len(R_), R_[:, 1].min(), R_[:, 1].max(), np.median(R_[:, 2]), *np.percentile(R_[:, 2], [25, 75]), ratio.min(), ratio.max(), *np.percentile(ratio, [2, 98]), np.median(ratio)))
need = np.percentile(ratio, [2, 98]) / 1.075 * 6.12; print("needed TRUE pupil radius (model limbus 6.12 mm): %.2f-%.2f mm" % tuple(need))
P = {}
for f in glob.glob(os.path.join(gd, "*.npz")):
    z = np.load(f, allow_pickle=False); P.setdefault(os.path.basename(f).rsplit("_", 1)[0], []).append(float(z["rp"]))
rows = []
for pid, v in P.items():
    v = np.array(v)
    if len(v) < 4 or v.max() - v.min() < 0.6: continue
    ext = max(0, v.min() - need[0]) + max(0, need[1] - v.max()); rows.append((ext, pid, v.min(), v.max(), len(v)))
rows.sort()
for r in rows[:8]: print("person %s: rp %.2f-%.2f mm (%d scans), extrapolation %.2f mm" % (r[1], r[2], r[3], r[4], r[0]))
print("persons covering fully:", sum(r[0] == 0 for r in rows), "of", len(rows))
