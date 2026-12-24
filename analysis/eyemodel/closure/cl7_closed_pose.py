"""Step 1b: per-frame lid pose in the CLOSED state relative to the closed reference frame, from the MARGIN itself.
The whole-skin flow fit (cl6) left 5 px residuals: the closed-lid skin higher up deforms relative to the margin (its flow is 2-4x
smaller than at the margin), so the tarsus/margin is tracked directly:
  margin curve y_t(x) per frame (cl_margin: DP path on the skin -> roots edge, checked by eye on 6 frames);
  horizontal motion: DIS flow (half res) median dx in the skin band 8..50 px above the reference margin (rigid with the tarsus).
3D: reference margin points back-projected onto the lid-skin sphere r 13.36 mm. Pose (dphi about x through the globe centre, roll
about z, dx, dy, dz) by robust LSQ: vertical residual of each projected margin point to y_t at its projected column + the
horizontal band shift (weight 20 points). 4 dof (dphi, roll, dx, dy; dz = 0): with dz free the curve fit is degenerate (dz ran to 100 mm); without dy the median residual rose to 4.2 px. Writes pose/NAME.npz (+ the margins).
usage: cl7_closed_pose.py NAME WINDOW REF G0 G1"""
import numpy as np, cv2, sys
from scipy.optimize import least_squares
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *; from cl_margin import margin
sys.path.insert(0, LM + "depth/code"); import geom_bn as G
name, win, ref, g0, g1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
W = np.load(OUT + f"windows/{win}.npy", mmap_mode="r"); w0 = int(np.load(OUT + f"windows/{win}_frames.npy")[0]); fr = lambda g: np.array(W[g - w0])
half = lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
R = fr(ref); xs, yr, _, _ = margin(R); ok = np.isfinite(yr); mx, my = xs[ok].astype(float), yr[ok]
d = G.ray(mx, my); C = G.C; b_ = (d * C).sum(-1); lam = -b_ - np.sqrt(np.maximum(b_ ** 2 - (C @ C - 13.36 ** 2), 0)); X = C + d * lam[:, None]
band = np.zeros(R.shape, bool)
for x, y in zip(mx, my): band[int(y - 50):int(y - 8), int(x):int(x) + 4] = True
th = cv2.morphologyEx(R, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))); band &= ~(cv2.dilate(((th > 18) | (R > 230)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
bh = band[::2, ::2]
def rot_z(P, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); return np.stack([c * P[..., 0] - s * P[..., 1], s * P[..., 0] + c * P[..., 1], P[..., 2]], -1)
def transform(p, P): return rot_z(G.rot_x(P, p[0]), p[1]) + np.array([p[2], p[3], 0.0])
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); Rh = half(R)
F, PO, RES, MY, DXB = [], [], [], [], []; prev = np.zeros(4)
for g in range(g0, g1):
    im = fr(g); xs_t, yt, _, _ = margin(im); okt = np.isfinite(yt)
    f = dis.calc(Rh, half(im), None); dxb = 2 * float(np.median(f[..., 0][bh]))
    if okt.sum() < 30: F.append(g); PO.append(np.full(4, np.nan)); RES.append(np.nan); MY.append(yt); DXB.append(dxb); continue
    def res(p):
        q, _ = G.proj(transform(p, X)); yi = np.interp(q[:, 0], xs_t[okt], yt[okt], left=np.nan, right=np.nan); r = np.nan_to_num(q[:, 1] - yi, nan=0.0)
        return np.r_[r, np.full(20, (np.median(q[:, 0] - mx) - dxb))]
    s = least_squares(res, prev, loss="soft_l1", f_scale=2.0); q, _ = G.proj(transform(s.x, X))
    yi = np.interp(q[:, 0], xs_t[okt], yt[okt], left=np.nan, right=np.nan); rr = np.abs(q[:, 1] - yi)
    F.append(g); PO.append(s.x); RES.append(float(np.nanmedian(rr))); MY.append(yt); DXB.append(dxb); prev = s.x
os.makedirs(OUT + "pose", exist_ok=True)
np.savez_compressed(OUT + f"pose/{name}.npz", frames=np.array(F), pose=np.array(PO), resid=np.array(RES), margin_y=np.array(MY), margin_x=xs, band_dx=np.array(DXB), ref=ref,
                    ref_margin=np.c_[mx, my], note="pose = (dphi deg about x through globe centre, roll deg about z, dx, dy mm) of the closed lid relative to ref; margins in picture px")
P = np.array(PO); r = np.array(RES); print(name, len(F), "dphi %.2f..%.2f" % (np.nanmin(P[:, 0]), np.nanmax(P[:, 0])), "resid med %.2f p90 %.2f" % (np.nanmedian(r), np.nanpercentile(r, 90)))
