"""Corneal mirror model for the Nishino & Nayar (SIGGRAPH 2004) re-implementation (T8, repo .venv; my code only).

Paper: K. Nishino, S. K. Nayar, "Eyes for Relighting", ACM TOG 23(3) 2004 (papers/nishino_nayar_sg04.pdf).
  Sec. 3.1, Eq. (1): cornea = conic of revolution  p z^2 - 2 R z + r^2 = 0  (z from the apex INTO the eye along the
                     optical axis, r^2 = x^2 + y^2, p = 1 - e^2). Paper values: R 7.8 mm, e 0.5 (p 0.75), limbus rL 5.5 mm.
  Sec. 3.3, Eq. (6): incident direction  Vi = Vr - 2 N (N . Vr),  Vr = (P - S) / |P - S|  (P = camera pupil, S = corneal point,
                     N = outward normal). We use the reversed convention: d = camera ray direction INTO the eye,
                     reflected ray  o = d - 2 N (N . d)  points from S OUT to the source; it equals -Vi of the paper.
SUBSTITUTIONS (ours, validated elsewhere, NOT the paper's averages):
  - shape: the Pentacam population FRONT conic of the anatomical eye (UNITY_RENDERS PROGRESS 2026-12-21; ray_validation):
    R 7.89 mm, Q -0.23  ->  p = 1 + Q = 0.77 (e = 0.48). The reflection needs only the front surface (no index: the
    1.376 / 1.369 indices only matter for rays refracted to the iris, which Nishino does not use).
  - placement: geom_bn's eye frame (globe centre origin, -z toward the camera, nasal -x): apex 13.85 mm in front of the globe
    centre on the eye axis (geom_bn COR_Z - COR_R), the axis rotated by the per-frame gaze (geom_bn.gaze_rot), the globe
    translated by the per-frame eye translation T (geom_bn.set_eye_translation moves the camera by -T instead).
  - self-calibration (Sec. 3.2, Eqs. 3-5: limbus ellipse -> distance + 2 tilt angles, weak perspective, two-way ambiguity
    broken by hand) is REPLACED by the validated per-frame eye pose (limbus calibration v6 + glints, fullrec/pose), in full
    perspective with the calibrated rig camera. No ambiguity remains.
Coordinates: picture px (full-frame x = picture x + 235); mm in the geom_bn eye frame."""
import sys, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code")
import geom_bn as G
R_APEX, Q_CONIC = 7.89, -0.23; P_CONIC = 1.0 + Q_CONIC; APEX_Z = G.COR_Z - G.COR_R   # -13.85 mm
R_LIMBUS = 5.85   # mm, the radius used by fullrec pose (D_LIM = sqrt(12^2 - 5.85^2)); Nishino Sec. 3.1 uses 5.5
def frame_axes(gaze):
    """apex point A and inward unit axis k (apex -> globe centre) of the cornea for a gaze (deg x, y, geom_bn convention)"""
    Rg = G.gaze_rot(gaze); A = Rg @ np.array([0.0, 0.0, APEX_Z]); k = Rg @ np.array([0.0, 0.0, 1.0]); return A, k, Rg
def intersect(o, d, gaze, p=None, R=None, rmax=None):
    """ray o + t d (d unit, (..., 3)) with the conic of Eq. (1); returns S (..., 3), outward unit normal N, r (radial mm), ok"""
    p = P_CONIC if p is None else p; R = R_APEX if R is None else R; rmax = R_LIMBUS if rmax is None else rmax
    A, k, Rg = frame_axes(gaze); d = np.asarray(d, float); o = np.broadcast_to(np.asarray(o, float), d.shape)
    w = o - A; wz = w @ k; dz = d @ k                    # axial coordinates (z inward from the apex)
    wr = w - wz[..., None] * k; dr = d - dz[..., None] * k
    # p (wz + t dz)^2 - 2 R (wz + t dz) + |wr + t dr|^2 = 0  ->  a t^2 + b t + c = 0
    a = p * dz * dz + (dr * dr).sum(-1); b = 2 * p * wz * dz - 2 * R * dz + 2 * (wr * dr).sum(-1); c = p * wz * wz - 2 * R * wz + (wr * wr).sum(-1)
    disc = b * b - 4 * a * c; sq = np.sqrt(np.maximum(disc, 0)); t1 = (-b - sq) / (2 * a); t2 = (-b + sq) / (2 * a)
    t = np.where(t1 > 0, t1, t2); S = o + t[..., None] * d
    z = (S - A) @ k; rv = (S - A) - z[..., None] * k; r = np.linalg.norm(rv, axis=-1)
    grad = 2 * rv + (2 * p * z - 2 * R)[..., None] * k    # gradient of F = p z^2 - 2 R z + r^2 ; outward (toward -k at the apex)
    N = grad / np.linalg.norm(grad, axis=-1, keepdims=True)
    ok = (disc > 0) & (t > 0) & (r <= rmax) & (z >= 0) & (z < R / p)   # front sheet only (z below the conic's equator)
    return S, N, r, ok
def reflect(d, N):
    """Eq. (6), reversed: camera ray direction d into the eye -> reflected direction (out toward the source)"""
    return d - 2 * N * (N * d).sum(-1, keepdims=True)
def pixel_rays(px, py):
    """camera centre (current geom_bn eye translation applied) and unit ray directions for picture px"""
    return G.C.copy(), G.ray(px, py)
def reflected(px, py, gaze):
    """picture px -> corneal point S, normal N, reflected unit direction o, ok"""
    C, d = pixel_rays(px, py); S, N, r, ok = intersect(C, d, gaze); return S, N, reflect(d, N), ok
def forward_glint(Lpos, gaze, iters=60):
    """predicted image position of the specular reflection of a point source at Lpos (eye frame mm): the corneal point whose
    reflected ray passes through Lpos (search in the image by Gauss-Newton on the angle; picture px)"""
    A, k, _ = frame_axes(gaze)
    # start: point on the conic where N bisects (to camera, to source) on the paraxial sphere
    u = (G.C - A); u /= np.linalg.norm(u); v = (Lpos - A); v /= np.linalg.norm(v); h = u + v; h /= np.linalg.norm(h)
    cc = A + R_APEX * k; S0 = cc + R_APEX * h; x = G.proj(S0)[0].astype(float)
    def err(xy):
        S, N, o, ok = reflected(np.array([xy[0]]), np.array([xy[1]]), gaze)
        if not ok[0]: return None
        want = Lpos - S[0]; want /= np.linalg.norm(want); return np.array([o[0] @ np.cross(want, [0, 1, 0]), o[0] @ np.cross(want, [1, 0, 0])]), o[0], want
    for _ in range(iters):
        e0 = err(x)
        if e0 is None: return None
        J = np.zeros((2, 2)); h_ = 0.25
        for j in range(2):
            dx = np.zeros(2); dx[j] = h_; e1 = err(x + dx)
            if e1 is None: return None
            J[:, j] = (e1[0] - e0[0]) / h_
        step = np.linalg.lstsq(J, -e0[0], rcond=None)[0]; x = x + np.clip(step, -50, 50)
        if np.linalg.norm(step) < 1e-3: break
    e0 = err(x); return (x, float(np.degrees(np.arccos(np.clip(e0[1] @ e0[2], -1, 1))))) if e0 is not None else None
def ray_point_distance(S, o, Lp):
    """distance (mm) from point Lp to the ray S + t o (t >= 0) and the closest t"""
    w = Lp - S; t = max(float(w @ o), 0.0); return float(np.linalg.norm(w - t * o)), t
def dir_to_azel(o):
    """unit direction (eye frame) -> geom_bn light az / el convention (bundle.sdir inverse: az + nasal, el + up)"""
    sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/code")
    from bundle import az_el
    a, e, _ = az_el(np.asarray(o, float) * 1000.0); return a, e
