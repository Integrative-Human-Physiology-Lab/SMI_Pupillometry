"""STEP 1 over the hour: is the upper lid's contact line predicted by a RIGID 3D curve (the f531 contact line lifted onto the eye) moved by
the lid? Per sample: coarse height search with the predicted curve (edge energy over all columns, phi 12 deg around the lid_phi value), then
the DP trace around it (+-16 px). Pose = rotation a (about the globe's x axis) + roll b + yaw c (3 numbers), FITTED ON THE EVEN 100-px column
blocks, scored on the ODD ones (held-out columns). -> data/margin_hour.npz (pose, trace, held-out error)."""
from px_common import *
import px_margin as PM
from scipy.optimize import least_squares
c = np.load(DAT + "contact531.npz"); XS = np.arange(60, 1221, 8); Y0 = np.interp(XS, c["x"], cv2.GaussianBlur(c["y"][None], (0, 0), 3).ravel())
B0 = eye_hit(rays(XS, Y0), P531)[0]; ok0 = np.isfinite(B0).all(1); B0 = B0[ok0]
def curve(p, ps):
    """lid pose p (deg: opening a, roll b, yaw c) -> predicted contact rows at XS: the 3D curve rotated about the globe centre, re-seated on the eye"""
    P = rot_lid(B0, p[0], P531.T) - P531.T; b, y = np.radians(p[1]), np.radians(p[2]); P = P @ np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]]); P = P @ np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    P = P + ps.T; d = unit(P - ps.T); tc = sph(ps.T, d, ps.cc, COR_R)[1]; r = np.fmax(SCL_R, np.nan_to_num(tc)); P = ps.T + d * r[:, None]; q = proj(P); o = np.argsort(q[:, 0]); return np.interp(XS, q[o, 0], q[o, 1], left=np.nan, right=np.nan)
def energy(gy, y):
    k = np.isfinite(y) & (y > 5) & (y < H - 6); return np.clip(-gy[y[k].round().astype(int), XS[k]], -1, 4).sum() / len(XS) if k.sum() > 60 else -9
FIT = (XS // 100) % 2 == 0
def one(im, ps, a0):
    g = cv2.GaussianBlur(im, (0, 0), 3.0); gy = (np.roll(g, -1, 0) - np.roll(g, 1, 0)) / 2; A = np.arange(a0 - 9, a0 + 9.1, 0.4); e = np.array([[energy(gy, curve((a, b, 0), ps)) for b in (-3, 0, 3)] for a in A]); i, j = np.unravel_index(e.argmax(), e.shape); a, b = A[i], (-3, 0, 3)[j]
    pr = curve((a, b, 0), ps); k = np.isfinite(pr) & (pr > 20) & (pr < H - 30)
    if k.sum() < 90: return None
    pr = np.interp(XS, XS[k], pr[k]); _, y, s = PM.trace(im, pr, 20, XS); y = cv2.GaussianBlur(y[None], (0, 0), 1.0).ravel(); use = k & (s > 0.5)
    f = lambda p: np.nan_to_num((curve(p, ps) - y)[use & FIT]); o = least_squares(f, [a, b, 0.0], loss="soft_l1", f_scale=2.0, diff_step=1e-3); r = curve(o.x, ps) - y; r[~use] = np.nan
    return o.x, y, s, r, e.max()
if __name__ == "__main__":
    mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); phi0 = np.load(DA.LM + "closure/lid_phi.npy")[48686]; sel = np.where(Q["src"] >= 0)[0]; n = len(m["g"])
    Z = dict(pose=np.full((n, 3), np.nan), y=np.full((n, len(XS)), np.nan), s=np.full((n, len(XS)), np.nan), r=np.full((n, len(XS)), np.nan), e=np.full(n, np.nan)); import time; t0 = time.time()
    for k, i in enumerate(sel):
        q = one(grey(mm, i), Pose(*Q["P"][i]), m["phi"][i] - phi0)
        if q: Z["pose"][i], Z["y"][i], Z["s"][i], Z["r"][i], Z["e"][i] = q
        if k % 300 == 0: print(k, len(sel), "%.0fs" % (time.time() - t0), flush=True)
    np.savez(DAT + "margin_hour.npz", XS=XS, FIT=FIT, **Z)
