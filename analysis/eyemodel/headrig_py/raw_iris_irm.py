"""RAW single-scan iris for IrisMorph (no temporal / pupil-size fitting, no population smoothing): ONE Meta OCT point cloud
(np.load allow_pickle=False; untrusted data) -> iris front/back depth on a FINE polar grid about the scan's own pupil centre
(NA 540 angles = 0.058 mm at r 5; NS 64 radial bins ~0.04 mm), bin medians, holes filled by angular/radial linear
interpolation, 3x3 median filter (noise only; no Gaussian smoothing, so crypts/folds stay), levelled to the iris-root plane
(as level_grids.py), written as an IrisMorph .irm with DEG = 0 (static shape) and rpMin = rpMax = the scan's pupil radius.
The rig loads it with LiveCommand iris_model raw_<pid>_<scan>. usage: raw_iris_irm.py <point_cloud.npy> <out.irm>"""
import sys, struct, numpy as np
src, out = sys.argv[1:3]; NA, NS, RROOT = 540, 64, 6.0   # 0.67 deg (0.058 mm at r 5) x (6 - rp)/64 (~0.04 mm)
from scipy.ndimage import median_filter as _mf
def median_filter(G, size=3, mode=None):   # wrap in angle (axis 0), nearest in radius
    p = size // 2; Gp = np.concatenate([G[-p:], G, G[:p]], axis=0); return _mf(Gp, size=size, mode="nearest")[p:-p]
a = np.load(src, allow_pickle=False)
def fit_sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]; s = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]; C = s[:3]; return C, np.sqrt(s[3] + C @ C)
cf = a[a[:, 3] == 3, :3]; C, R = fit_sphere(cf); apex = C + np.array([0, 0, R])
tf = lambda P: np.c_[P[:, 0] - apex[0], P[:, 1] - apex[1], apex[2] - P[:, 2]]
irf = tf(a[a[:, 3] == 4, :3]); irb = tf(a[a[:, 3] == 5, :3])
r = np.hypot(irf[:, 0], irf[:, 1]); ang = np.arctan2(irf[:, 1], irf[:, 0]); inner = []
for t in np.linspace(-np.pi, np.pi, 144, endpoint=False):
    mm = np.abs(np.angle(np.exp(1j * (ang - t)))) < np.pi / 144
    if mm.sum() > 10: inner.append(irf[mm][np.argmin(r[mm])])
inner = np.array(inner); M = np.c_[2 * inner[:, :2], np.ones(len(inner))]; q = np.linalg.lstsq(M, (inner[:, :2] ** 2).sum(1), rcond=None)[0]
cx, cy = q[:2]; rp = float(np.sqrt(q[2] + q[:2] @ q[:2]))
def grid(P):
    dx, dy = P[:, 0] - cx, P[:, 1] - cy; th = np.mod(np.arctan2(dy, dx), 2 * np.pi); rho = np.hypot(dx, dy); s = (rho - rp) / (RROOT - rp); m = (s >= 0) & (s < 1)
    ia = np.minimum((th[m] / (2 * np.pi) * NA).astype(int), NA - 1); js = np.minimum((s[m] * NS).astype(int), NS - 1); k = ia * NS + js; d = P[m, 2]
    o = np.argsort(k); k, d = k[o], d[o]; G = np.full(NA * NS, np.nan); u, st, cnt = np.unique(k, return_index=True, return_counts=True)
    for kk, s0, c in zip(u, st, cnt): G[kk] = np.median(d[s0:s0 + c])
    G = G.reshape(NA, NS); filled = np.isfinite(G).mean()
    for i in range(NA):   # radial gaps
        row = G[i]; ok = np.isfinite(row)
        if ok.sum() >= 2: idx = np.where(ok)[0]; row[~ok] = np.interp(np.where(~ok)[0], idx, row[idx])
    for j in range(NS):   # angular gaps (wrap)
        col = G[:, j]; ok = np.isfinite(col)
        if ok.sum() >= 2: idx = np.where(ok)[0]; col[~ok] = np.interp(np.where(~ok)[0], np.r_[idx - NA, idx, idx + NA], np.r_[col[idx], col[idx], col[idx]])
        else: col[:] = np.nanmean(G)
    return G, filled
F, fF = grid(irf); B, fB = grid(irb)
F = median_filter(F, size=3, mode=("wrap", "nearest")); B = median_filter(B, size=3, mode=("wrap", "nearest")); B = np.maximum(B, F + 0.05)
# level to the root ring (as level_grids.py)
th = (np.arange(NA) + 0.5) / NA * 2 * np.pi; sc = (np.arange(NS) + 0.5) / NS; rho = rp + sc * (RROOT - rp)
X = cx + np.cos(th)[:, None] * rho[None]; Y = cy + np.sin(th)[:, None] * rho[None]; Mid = 0.5 * (F + B); ring = np.broadcast_to((rho >= 5.0) & (rho <= 5.9), Mid.shape)
k, *_ = np.linalg.lstsq(np.c_[np.ones(ring.sum()), X[ring], Y[ring]], Mid[ring], rcond=None); corr = k[1] * (X - X[ring].mean()) + k[2] * (Y - Y[ring].mean())
F -= corr; B -= corr
with open(out, "wb") as fh:   # IRM1: NA NS DEG K; RROOT rpMin rpMax; F[DEG+1][NA][NS], B[...], centre[DEG+1][2]
    fh.write(b"IRM1"); fh.write(struct.pack("<4i", NA, NS, 0, 0)); fh.write(struct.pack("<3f", RROOT, rp, rp))
    fh.write(F.astype("<f4").tobytes()); fh.write(B.astype("<f4").tobytes()); fh.write(np.zeros(2, "<f4").tobytes())
print(f"{out}: pupil r {rp:.2f} mm, centre ({cx:.2f},{cy:.2f}), measured bins front {100 * fF:.0f} % back {100 * fB:.0f} %, root tilt {np.degrees(np.arctan(k[1])):+.1f}/{np.degrees(np.arctan(k[2])):+.1f} deg, front relief SD (after radial mean) {np.std(F - F.mean(0)):.3f} mm")
