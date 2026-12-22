"""Re-reference every Meta OCT iris grid to the eye's own axis: fit a plane depth = a + bx X + by Y to the iris ROOT ring
(mid-surface (F+B)/2 at rho 5.0-5.9 mm, absolute X,Y = pupil-centre offset (cx, cy) + rho (cos th, sin th), device frame)
and remove its tilt from F and B (small-angle rotation about the ring centre; lateral shift < 0.02 mm ignored). Writes the
levelled grids to out_dir and a tilt table. usage: level_grids.py grids_dir out_dir"""
import sys, os, glob, numpy as np
gd, od = sys.argv[1:3]; os.makedirs(od, exist_ok=True)
NA, NS, RROOT = 180, 40, 6.0; th = (np.arange(NA) + 0.5) / NA * 2 * np.pi; sc = (np.arange(NS) + 0.5) / NS
T = []
for f in sorted(glob.glob(os.path.join(gd, "*.npz"))):
    z = np.load(f, allow_pickle=False); F, B, rp, cx, cy = z["F"], z["B"], float(z["rp"]), float(z["cx"]), float(z["cy"])
    rho = rp + sc * (RROOT - rp); X = cx + np.cos(th)[:, None] * rho[None]; Y = cy + np.sin(th)[:, None] * rho[None]
    M = 0.5 * (F + B); ring = (rho[None] >= 5.0) & (rho[None] <= 5.9) & np.isfinite(M)
    ring = np.broadcast_to(ring, M.shape)
    if ring.sum() < 50: continue
    A = np.c_[np.ones(ring.sum()), X[ring], Y[ring]]; k, *_ = np.linalg.lstsq(A, M[ring], rcond=None)
    xc, yc = np.mean(X[ring]), np.mean(Y[ring]); corr = k[1] * (X - xc) + k[2] * (Y - yc)
    np.savez_compressed(os.path.join(od, os.path.basename(f)), F=(F - corr).astype(np.float32), B=(B - corr).astype(np.float32), rp=rp, cx=cx, cy=cy, R=z["R"], n=z["n"])
    T.append((np.degrees(np.arctan(k[1])), np.degrees(np.arctan(k[2]))))
T = np.array(T); np.save(os.path.join(od, "_tilts_deg.npy"), T)
print(f"{len(T)} scans levelled; root-ring tilt about Y (x-slope) {T[:, 0].mean():+.2f} +- {T[:, 0].std():.2f} deg, about X (y-slope) {T[:, 1].mean():+.2f} +- {T[:, 1].std():.2f} deg; |tilt| median {np.median(np.hypot(*T.T)):.2f} deg")
