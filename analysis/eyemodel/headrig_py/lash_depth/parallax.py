"""Lid-rotation parallax. The upper lid (tarsus + margin) slides on the globe: its rigid motion between two frames is a rotation
about the eye's horizontal axis through the globe centre by dtheta = theta_t - theta_ref, theta from the measured BORDER
back-projected onto the globe (median over the central +-250 px). A lash point at distance lam along its reference-frame
camera ray P = C + lam d(q) appears in frame t at q_t(lam) = proj(Rx(dtheta) P). Evidence for lam: normalised cross-
correlation of the reference log-image patch at q with frame t's log patch at q_t(lam) (patch rotated by the local in-image
rotation of the lash direction predicted by the same motion), summed over frames t -> a likelihood curve over lam."""
import numpy as np, cv2
import geom_bn as G
D_ = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames"
def theta(i, cx):
    b = np.load(f"{D_}/f{i:05d}_lidBorder.npy"); xs = np.linspace(cx - 250, cx + 250, 21); P, _ = G.globe_hit(xs, np.polyval(b, xs)); return float(np.nanmedian(G.lid_angle(P)))
def logimg(g): return np.log(g.astype(np.float32) + 12.0)
def patch(L, c, ax_u, ax_v, half):
    """sample L on a (2h+1)^2 grid centred at c with axes ax_u, ax_v (pixel vectors)"""
    k = np.arange(-half, half + 1, 1.0); U, V = np.meshgrid(k, k)
    X = c[0] + U * ax_u[0] + V * ax_v[0]; Y = c[1] + U * ax_u[1] + V * ax_v[1]
    return cv2.remap(L, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
def sweep(Lr, Lt, q, tdir, lam_grid, dth, half=8):
    """NCC(lam) for one point q (ref px) with in-image unit tangent tdir; the patch in frame t is warped by the local affine
    map of the predicted motion (finite differences of q_t over +-1 px in the reference image at the same lam)."""
    d0 = G.ray(*q); out = np.empty(len(lam_grid))
    ref = patch(Lr, q, np.array([1.0, 0]), np.array([0, 1.0]), half)
    for k, lam in enumerate(lam_grid):
        P = G.C + lam * d0; qt, _ = G.proj(G.rot_x(P, dth))
        # local affine: where do q+(1,0), q+(0,1) at the same depth go
        ex, _ = G.proj(G.rot_x(G.C + lam * G.ray(q[0] + 1, q[1]), dth)); ey, _ = G.proj(G.rot_x(G.C + lam * G.ray(q[0], q[1] + 1), dth))
        out[k] = ncc(ref, patch(Lt, qt, ex - qt, ey - qt, half))
    return out
