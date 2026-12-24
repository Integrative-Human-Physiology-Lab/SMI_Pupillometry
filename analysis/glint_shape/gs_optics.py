"""GLINT_SHAPE optics: exact specular glints on a general corneal quadric, the local image Jacobian of a finite source, and
the astigmatic virtual-image depths (for defocus). Geometry = the RIG_REFIT / light_model rig (rig.py, read-only import): virtual
camera C0 (f 4764 px), globe centre T, eye axis rot(gaze); cornea apex 5.96 + 7.89 = 13.85 mm in front of the globe centre.

Cornea in apex coordinates (x, y tangent, z INTO the eye, axes = rot(gaze) columns, then a toric axis rotation alpha about z):
    F = x^2/Rx + y^2/Ry - 2 z + (1 + Q) z^2 / Rm = 0,  Rm = (Rx + Ry)/2   (sphere: Rx = Ry = R, Q = 0)
    sag  z(x, y) = s / (1 + sqrt(1 - p s)),  s = x^2/Rx + y^2/Ry,  p = (1 + Q)/Rm
Glint of a point source L: the surface point that makes the optical path |C - S| + |S - L| stationary (Fermat), solved by
Newton in (x, y) with finite-difference derivatives, vectorised over frames.
Closed form check (sphere, Coddington for a convex mirror; d = source-to-glint, d_c = camera-to-glint, theta = incidence):
    angular magnification, tangential  m_t = 1 / (d + d_c + 2 d d_c / (R cos theta))
                             sagittal    m_s = 1 / (d + d_c + 2 d d_c cos theta / R)
    image px per mm of source = F * m."""
import sys, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/light_model")
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import rig
C0 = rig.C0; F = rig.F; FW = rig.FW / np.linalg.norm(rig.FW)
APEX_D = -rig.COR_Z + rig.COR_R     # 13.85 mm in front of the globe centre

def frames(gz, T, alpha=0.0):
    """apex point (n,3) and local axes ex, ey, ez (n,3) for gaze (n,2) deg, globe centre T (n,3)"""
    Rm = rig.rot(gz); ex, ey, ez = Rm[..., :, 0], Rm[..., :, 1], Rm[..., :, 2]
    if alpha:
        ca, sa = np.cos(np.radians(alpha)), np.sin(np.radians(alpha)); ex, ey = ca * ex + sa * ey, -sa * ex + ca * ey
    A = T - APEX_D * ez
    return A, ex, ey, ez

def surf(x, y, cor, A, ex, ey, ez):
    Rx, Ry, Q = cor; Rm = (Rx + Ry) / 2; p = (1 + Q) / Rm
    s = x * x / Rx + y * y / Ry; z = s / (1 + np.sqrt(np.clip(1 - p * s, 1e-9, None)))
    return A + x[..., None] * ex + y[..., None] * ey + z[..., None] * ez

def specular(L, cor, A, ex, ey, ez, cam=C0, xy0=None, it=12):
    """Fermat glint point for source(s) L ((3,) or (n,3)); returns S (n,3), (x, y) local"""
    n = len(A); L = np.broadcast_to(L, (n, 3)); cam = np.broadcast_to(cam, (n, 3))
    if xy0 is None:
        # start: sphere bisector about the apex-centre
        c = A + cor[0] * ez; u = cam - c; u /= np.linalg.norm(u, axis=1, keepdims=True); v = L - c; v /= np.linalg.norm(v, axis=1, keepdims=True)
        nn = u + v; nn /= np.linalg.norm(nn, axis=1, keepdims=True); S = c + cor[0] * nn; d = S - A
        xy = np.c_[(d * ex).sum(1), (d * ey).sum(1)]
    else: xy = xy0.copy()
    h = 1e-4
    def f(xy):
        S = surf(xy[:, 0], xy[:, 1], cor, A, ex, ey, ez)
        return np.linalg.norm(cam - S, axis=1) + np.linalg.norm(S - L, axis=1)
    for _ in range(it):
        f0 = f(xy); g = np.zeros((n, 2)); Hs = np.zeros((n, 2, 2))
        for i in range(2):
            e = np.zeros(2); e[i] = h; fp, fm = f(xy + e), f(xy - e); g[:, i] = (fp - fm) / (2 * h); Hs[:, i, i] = (fp - 2 * f0 + fm) / h ** 2
        e1 = np.array([h, h]); e2 = np.array([h, -h])
        Hs[:, 0, 1] = Hs[:, 1, 0] = (f(xy + e1) - f(xy + e2) - f(xy - e2) + f(xy - e1)) / (4 * h * h)
        st = np.linalg.solve(Hs, g[..., None])[..., 0]; xy = xy - st
        if np.max(np.abs(st)) < 1e-9: break
    return surf(xy[:, 0], xy[:, 1], cor, A, ex, ey, ez), xy

def proj(P):
    """picture px (RIG_REFIT rrmodel.proj with m = 1, roll 0)"""
    return rig.proj(P)

def source_basis(L, S):
    """orthonormal (u horizontal-ish, v vertical-ish) basis of the plane perpendicular to the line source -> glint"""
    w = S - L; w /= np.linalg.norm(w, axis=-1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0]); u = np.cross(up, w); u /= np.linalg.norm(u, axis=-1, keepdims=True); v = np.cross(w, u)
    return u, v

def jacobian(L, cor, A, ex, ey, ez, dd=0.05):
    """image Jacobian J (n,2,2): px per mm of source displacement along (u, v) of source_basis; plus the glint px (n,2)"""
    S, xy = specular(L, cor, A, ex, ey, ez); u, v = source_basis(np.broadcast_to(L, S.shape), S); n = len(S); J = np.zeros((n, 2, 2))
    for j, b in enumerate((u, v)):
        Sp, _ = specular(L + dd * b, cor, A, ex, ey, ez, xy0=xy); Sm, _ = specular(L - dd * b, cor, A, ex, ey, ez, xy0=xy)
        J[:, :, j] = (proj(Sp) - proj(Sm)) / (2 * dd)
    return J, proj(S), S, xy

def image_depths(L, cor, A, ex, ey, ez, da=1.0):
    """virtual-image distance along the camera axis seen through the aperture: horizontal (z_h) and vertical (z_v) parallax,
    mm from the camera centre. Rays from C0 +- da e to their glint points; depth = where the two apparent rays cross."""
    out = []
    S0, xy = specular(L, cor, A, ex, ey, ez)
    for e in (rig.RT / np.linalg.norm(rig.RT), rig.UP / np.linalg.norm(rig.UP)):
        P1, _ = specular(L, cor, A, ex, ey, ez, cam=C0 + da * e, xy0=xy); P2, _ = specular(L, cor, A, ex, ey, ez, cam=C0 - da * e, xy0=xy)
        d1 = P1 - (C0 + da * e); d2 = P2 - (C0 - da * e)
        # lines X = c1 + t1 d1, X = c2 + t2 d2: closest approach, component along e decides t
        c1, c2 = C0 + da * e, C0 - da * e; w0 = c1 - c2; a, b, c = (d1 * d1).sum(1), (d1 * d2).sum(1), (d2 * d2).sum(1)
        dd_, ee = (d1 * w0).sum(1), (d2 * w0).sum(1); den = a * c - b * b
        t1 = (b * ee - c * dd_) / den; X = c1 + t1[:, None] * d1
        out.append(((X - C0) * FW).sum(1))
    return np.stack(out, 1), S0

def blur_diam(z, D=4.486, s=70.0):
    """thin-lens geometric blur circle diameter (px) for an object at distance z mm, focus s mm, aperture D mm"""
    return D * F * np.abs(z - s) / (z * s)

def coddington(L, S, R, cam=C0):
    d = np.linalg.norm(L - S, axis=-1); dc = np.linalg.norm(cam - S, axis=-1)
    u = (cam - S) / dc[..., None]; v = (L - S) / d[..., None]; th = 0.5 * np.arccos(np.clip((u * v).sum(-1), -1, 1))
    mt = 1 / (d + dc + 2 * d * dc / (R * np.cos(th))); ms = 1 / (d + dc + 2 * d * dc * np.cos(th) / R)
    return F * mt, F * ms, np.degrees(th), d, dc
