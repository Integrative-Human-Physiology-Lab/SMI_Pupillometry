"""Rig geometry for the light_model job (repo .venv). Imports the shared geom_bn READ-ONLY (the CURRENT camera aim: the lash job's
render camera, margin_fix/raster/frames.json) and never writes to it. Everything here is in the GOGGLE frame = geom_bn's eye frame
at the L Scratch f530 reference pose (globe centre origin, +y up, -z toward the camera, nasal -x). Picture px (full = picture + 235).

Eye pose per frame: globe centre at T (mm, goggle), eye axis rotated by gaze (deg, geom_bn gaze_rot). Cornea = sphere r 7.89 about
T + R(gaze) (0, 0, -5.96); limbus centre = T + R(gaze) (0, 0, -D_LIM) (fullrec pose convention, D_LIM 10.48 mm).
Glint of a point LED: the point S on the cornea sphere whose normal bisects (S->camera, S->LED); exact (fixed-point iteration),
NOT the distant-source approximation that fullrec/pose uses (glint = cornea centre)."""
import sys, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/code")
import geom_bn as G
OFF = 235; COR_R, COR_Z = G.COR_R, G.COR_Z; D_LIM = float(np.sqrt(12 ** 2 - 5.85 ** 2))
C0 = G.C_REF.copy(); FW, UP, RT, F, W, H = G.Fw.copy(), G.Up.copy(), G.Rt.copy(), float(G.F), G.W, G.H
LEDS_OLD = {k: v.copy() for k, v in G.LEDS_REF.items()}      # shared rig LED positions (fitted under the older camera aim)
def proj(P):
    """goggle-frame point(s) -> picture px (camera fixed in the goggle)"""
    v = np.asarray(P, float) - C0; z = v @ FW; sx = W / 2 + F * (v @ RT) / z; sy = H / 2 + F * (v @ UP) / z
    return np.stack([W - 1 - sx, H - sy], -1)
def rot(g):
    """(..., 2) gaze deg -> (..., 3, 3) geom_bn gaze_rot"""
    g = np.radians(np.asarray(g, float)); ax, ay = g[..., 0], g[..., 1]; c, s, cy, sy = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay)
    z, o = np.zeros_like(ax), np.ones_like(ax)
    Ry = np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
    Rx = np.stack([np.stack([o, z, z], -1), np.stack([z, cy, -sy], -1), np.stack([z, sy, cy], -1)], -2)
    return Rx @ Ry
def axis_point(g, T, d):
    """point d mm in front of the globe centre on the eye axis"""
    return np.asarray(T, float) + (rot(g) @ np.array([0.0, 0.0, -d]))
def cornea_centre(g, T): return axis_point(g, T, -COR_Z)
def glint_point(cc, L, it=12):
    """3D glint point on the sphere (centre cc (..., 3), r COR_R) for LED L (3,) seen from the camera C0"""
    cc = np.asarray(cc, float); u = C0 - cc; u /= np.linalg.norm(u, axis=-1, keepdims=True); v = L - cc; v /= np.linalg.norm(v, axis=-1, keepdims=True)
    n = u + v; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    for _ in range(it):
        S = cc + COR_R * n; u = C0 - S; u /= np.linalg.norm(u, axis=-1, keepdims=True); v = L - S; v /= np.linalg.norm(v, axis=-1, keepdims=True)
        n = u + v; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return cc + COR_R * n
def glint_px(g, T, L): return proj(glint_point(cornea_centre(g, T), L))
def limbus_px(g, T): return proj(axis_point(g, T, D_LIM))
def azel(P, about=np.zeros(3)):
    """light convention of bundle.py: az + nasal, el + up, distance, about a point (default globe centre at reference)"""
    v = np.asarray(P, float) - about; r = np.linalg.norm(v); return float(np.degrees(np.arctan2(-v[0], -v[2]))), float(np.degrees(np.arcsin(v[1] / r))), float(r)
