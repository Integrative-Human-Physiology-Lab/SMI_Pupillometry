"""Limbus from the two LATERAL arcs (never under the lids): per row within +-0.45 pupil radii of the pupil centre, the
strongest outward brightness rise (sigma-8 low-pass) between 1.35 and 2.4 pupil radii on each side (glints excluded); circle
with its centre row fixed at the pupil centre row + dy (default -10 px, BN calibrated: limbus 13 px above the pupil) ->
least-squares cx, r from x_edge = cx +- sqrt(r^2 - (y - cy)^2). Can also be applied to a model render (.f32) for the same
measurement on both. usage: limbus_lateral.py image(.png|.f32) pupil_cx pupil_cy pupil_r [dy=-10]"""
import sys, numpy as np, cv2
from scipy.optimize import least_squares
src = sys.argv[1]; pcx, pcy, pr = (float(v) for v in sys.argv[2:5]); dy = float(sys.argv[5]) if len(sys.argv) > 5 else -10
if src.endswith(".f32"):
    M = np.fromfile(src, np.float32).reshape(540, 720); I = cv2.resize(np.fliplr(np.flipud(M)), (1451, 1080), interpolation=cv2.INTER_AREA); I = I / np.percentile(I, 99) * 200
else: I = cv2.imread(src, 0).astype(np.float32)
H, W = I.shape; S = cv2.GaussianBlur(I, (0, 0), 8); gl = cv2.dilate((I > 220).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
L, Rr = [], []
for y in range(int(pcy - 0.45 * pr), int(pcy + 0.45 * pr) + 1, 4):
    for sgn, acc in ((-1, L), (1, Rr)):
        xs = np.arange(int(pcx + sgn * 1.35 * pr), int(pcx + sgn * 2.4 * pr), sgn); xs = xs[(xs > 5) & (xs < W - 5)]
        if len(xs) < 20: continue
        d = np.gradient(S[y, xs]); j = np.argmax(d)
        if not gl[y, xs[j]] and d[j] > (0.05 if src.endswith(".f32") else 0.3): acc.append((xs[j], y))
L, Rr = np.array(L, float), np.array(Rr, float); cy = pcy + dy
def res(p):
    cx, r = p; return np.r_[L[:, 0] - (cx - np.sqrt(np.maximum(r * r - (L[:, 1] - cy) ** 2, 1))), Rr[:, 0] - (cx + np.sqrt(np.maximum(r * r - (Rr[:, 1] - cy) ** 2, 1)))]
f = least_squares(res, [pcx, 1.7 * pr], loss="soft_l1", f_scale=4); cx, r = f.x; e = res(f.x)
print(f"limbus {cx:.1f},{cy:.1f},{r:.1f}  (left pts {len(L)}, right pts {len(Rr)}, median |resid| {np.median(np.abs(e)):.1f} px; left x {np.median(L[:,0]):.0f}, right x {np.median(Rr[:,0]):.0f})")
