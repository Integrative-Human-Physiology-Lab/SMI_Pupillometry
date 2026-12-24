"""Aspheric (optionally toric) anterior cornea for the rig_refit glint model, replacing the r 7.89 sphere.
Surface in the eye-local frame (apex origin, +z INTO the eye along the eye axis, +x temporal, +y up), apex fixed at 13.85 mm in front of
the globe centre (= the sphere model's apex, = Unity's ScanEye placement):
    x^2/Rx + y^2/Ry + (p/Rm) z^2 - 2 z = 0,   p = 1 + Q,  Rm = (Rx + Ry)/2      (Rx = Ry = R: r^2 + p z^2 - 2 R z = 0, the usual conic)
Outward normal n ~ (x/Rx, y/Ry, p z/Rm - 1). The point with a given outward unit normal m is closed form:
    x = t mx Rx, y = t my Ry, z = (1 + t mz) Rm / p,   t = sqrt((Rm/p) / (mx^2 Rx + my^2 Ry + Rm mz^2 / p))
Glint = exact specular point: fixed point S -> h = bisector(C - S, L - S) -> S(h) (as the sphere's glint_sphere).
Sphere check: R 7.89, Q 0 reproduces rrmodel.glint_sphere (centre 5.96 mm in front of the globe centre).
patch(R, Q, Rx=None, Ry=None) swaps rrmodel's corneal branch (the scleral branch and the forced-branch logic are unchanged)."""
import numpy as np, rrmodel as M
import sys as _sys, importlib.util as _iu   # SHARED_PARAMS.json via shared_params.py, loaded by PATH (no sys.path change, nothing shadowed)
SP = _sys.modules.get("shared_params") or _iu.module_from_spec(_iu.spec_from_file_location("shared_params", "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/shared_params.py"))
if "shared_params" not in _sys.modules: SP.__spec__.loader.exec_module(SP); _sys.modules["shared_params"] = SP   # SHARED_PARAMS.json (2026-12-24)
APEX = round(SP.value("eye.cornea_centre_ahead_of_globe_mm") + SP.value("eye.cornea_R_mm"), 6)   # 13.85
P = dict(Rx=SP.value("eye.cornea_R_mm"), Ry=SP.value("eye.cornea_R_mm"), Q=0.0)                  # the rig's sphere
def frame(gz, T):
    R = M.rig.rot(gz); ex, ey, ez = R[..., :, 0], R[..., :, 1], R[..., :, 2]      # columns: local x, y, z(axis +z = into the eye: gaze axis is -z)
    A = np.asarray(T, float) + (R @ np.array([0.0, 0.0, -APEX])); return A, ex, ey, ez
def point_for_normal(m, Rx, Ry, Q):
    p = 1.0 + Q; Rm = 0.5 * (Rx + Ry); mx, my, mz = m[..., 0], m[..., 1], m[..., 2]
    t = np.sqrt((Rm / p) / (mx ** 2 * Rx + my ** 2 * Ry + Rm * mz ** 2 / p)); return np.stack([t * mx * Rx, t * my * Ry, (1 + t * mz) * Rm / p], -1)
def glint_conic(gz, T, L, Rx=None, Ry=None, Q=None, it=12):
    Rx = P["Rx"] if Rx is None else Rx; Ry = P["Ry"] if Ry is None else Ry; Q = P["Q"] if Q is None else Q
    A, ex, ey, ez = frame(gz, T); Rm = 0.5 * (Rx + Ry)
    cc = A + Rm * ez; S = cc + Rm * (M.rig.C0 - cc) / np.linalg.norm(M.rig.C0 - cc, axis=-1, keepdims=True)   # start: apex sphere
    for _ in range(it):
        u = M.rig.C0 - S; u /= np.linalg.norm(u, axis=-1, keepdims=True); v = L - S; v /= np.linalg.norm(v, axis=-1, keepdims=True)
        h = u + v; h /= np.linalg.norm(h, axis=-1, keepdims=True)
        m = np.stack([(h * ex).sum(-1), (h * ey).sum(-1), (h * ez).sum(-1)], -1)
        s = point_for_normal(m, Rx, Ry, Q); S = A + s[..., 0:1] * ex + s[..., 1:2] * ey + s[..., 2:3] * ez
    nrm = np.stack([s[..., 0] / Rx, s[..., 1] / Ry, (1 + Q) * s[..., 2] / Rm - 1], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    on_cap = -nrm[..., 2] > np.cos(np.arcsin(np.clip(np.hypot(5.85 / Rx, 0) , 0, 1)))   # crude: normal within the limbus angle
    return S, s, on_cap
_orig_union = M.glint_union
def glint_union_conic(gz, T, L, scl=None):
    gz = np.atleast_2d(gz); T = np.atleast_2d(np.asarray(T, float)) * np.ones((len(gz), 1))
    Sc, s, cap = glint_conic(gz, T, L)
    if not M.UNION: return Sc
    Ss, ns = M.glint_sphere(np.asarray(T, float), M.SCL_R, L)
    on_cap = (np.hypot(s[:, 0], s[:, 1]) < 5.85) if scl is None else ~scl
    return np.where(on_cap[:, None], Sc, Ss)
def patch(R=7.89, Q=0.0, Rx=None, Ry=None):
    P["Rx"] = R if Rx is None else Rx; P["Ry"] = R if Ry is None else Ry; P["Q"] = Q; M.glint_union = glint_union_conic
def unpatch(): M.glint_union = _orig_union
if __name__ == "__main__":   # self-check against the sphere model
    rng = np.random.default_rng(0); gz = rng.uniform(-15, 15, (50, 2)); T = np.c_[rng.uniform(-1, 1, (50, 2)), np.zeros(50)]
    L = np.array([23.3, -2.4, -23.4]); a = _orig_union(gz, T, L, np.zeros(50, bool)); patch(7.89, 0.0); b = M.glint_union(gz, T, L, np.zeros(50, bool))
    print("sphere vs conic(7.89, 0): max |dS| mm", np.abs(a - b).max(), " px", np.abs(M.proj(a) - M.proj(b)).max())
