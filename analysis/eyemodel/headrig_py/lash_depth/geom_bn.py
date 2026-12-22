"""BN_070622 LEFT (L Scratch) camera + globe geometry in mm, eye centre at the origin (rig eye frame), picture px (1451x1080,
mirrored as the real frames). Shared goggle rig (lash_multiframe_geom.json: f_px 4764, rim LEDs) + BN's per-person eye pose:
camera AND LEDs moved 3.0 mm toward the eye along the camera axis (goggleShiftMm, eyesize/derivation.json), camera aimed once
so the on-axis limbus centre (gaze 0) lands on BN's f531 calibrated limbus centre (553.16, 528.59) = the lash job's aimPupil
convention. Globe = union of sclera sphere r 12 (origin) and cornea sphere r 7.89 at z -5.96 (LidMarginStrip.cs)."""
import json, numpy as np
G = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor/lash_multiframe_geom.json"))
W, H = 1451, 1080; F = H / 2 / np.tan(np.radians(G["vfov"] / 2))
SHIFT = 3.0; SCL_R, COR_R, COR_Z, THICK = 12.0, 7.89, -5.96, 1.36
REF_PIX = (553.1631469726562, 528.590576171875)
_Fw0, _Up0, _Rt0 = (np.array(G[k], float) for k in ("cam_fwd", "cam_up", "cam_right"))
C = np.array(G["cam_pos"]) * 1000 + SHIFT * _Fw0
LEDS = {l["name"]: np.array(l["pos"]) * 1000 + SHIFT * _Fw0 for l in G["leds"]}
def _ray(px, py, Fw, Up, Rt):
    sx, sy = W - 1 - px, H - py; d = Fw + Rt * (sx - W / 2) / F + Up * (sy - H / 2) / F; return d / np.linalg.norm(d)
def _rotmat(a, b):   # rotation taking unit a to unit b
    v = np.cross(a, b); c = a @ b; vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + vx + vx @ vx / (1 + c)
# CAMERA = the lash job's render camera (it aims at the first frame's pupil blob), recorded in margin_fix/raster/frames.json
# (identical for every frame); the old aim convention (on-axis limbus centre -> f531 limbus centre) was ~0.4 deg (~30 px) off it.
_cam = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix/raster/frames.json"))[0]["cam"]
C = np.array(_cam["pos"], float); Fw, Up, Rt = (np.array(_cam[k], float) for k in ("fwd", "up", "right"))
Fw /= np.linalg.norm(Fw); Up /= np.linalg.norm(Up); Rt /= np.linalg.norm(Rt); F = H / 2 / np.tan(np.radians(_cam["vfov"] / 2))
C_REF = C.copy(); LEDS_REF = {k: v.copy() for k, v in LEDS.items()}; EYE_T = np.zeros(3)
def set_eye_translation(T):
    """per-epoch eye position in the goggle: the globe moved by T (mm, rig/eye frame) relative to the reference pose (L Scratch
    f530/531); equivalently the camera and the goggle-fixed LEDs move by -T in the eye frame (eye centre stays the origin)"""
    global C, EYE_T
    EYE_T = np.asarray(T, float); C = C_REF - EYE_T
    for k in LEDS: LEDS[k] = LEDS_REF[k] - EYE_T
def ray(px, py):
    """unit direction(s) of the camera ray through picture pixel(s); px, py scalars or arrays"""
    px = np.asarray(px, float); py = np.asarray(py, float); sx, sy = W - 1 - px, H - py
    d = Fw[None] * np.ones_like(sx)[..., None] + Rt[None] * ((sx - W / 2) / F)[..., None] + Up[None] * ((sy - H / 2) / F)[..., None]
    d = d / np.linalg.norm(d, axis=-1, keepdims=True); return d[0] if px.ndim == 0 else d
def proj(P):
    """3D point(s) (..., 3) -> picture px (..., 2), camera axial depth (...)"""
    v = np.asarray(P, float) - C; z = v @ Fw; sx = W / 2 + F * (v @ Rt) / z; sy = H / 2 + F * (v @ Up) / z
    return np.stack([W - 1 - sx, H - sy], -1), z
def _entry(d, c, r):
    oc = C - c; b = d @ oc; cc = oc @ oc - r * r; disc = b * b - cc; t = -b - np.sqrt(np.maximum(disc, 0)); return np.where(disc > 0, t, np.inf)
DEFAULT_GAZE = (0.0, 0.0)   # (deg x, deg y) rotation of the cornea used when no gaze is passed (set per epoch by v5)
def globe_hit(px, py, gaze=None):
    """first entry into sclera U cornea for picture pixel(s); returns point(s), outward normal(s). gaze (deg x, y) rotates the cornea"""
    gaze = DEFAULT_GAZE if gaze is None else gaze; d = ray(px, py); cc = gaze_rot(gaze) @ np.array([0, 0, COR_Z])
    ts = _entry(d, np.zeros(3), SCL_R); tc = _entry(d, cc, COR_R); useC = tc < ts; t = np.minimum(ts, tc)
    P = C + d * t[..., None]; n = np.where(useC[..., None], P - cc, P)
    with np.errstate(invalid="ignore"): n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    return P, n
def gaze_rot(g):
    ax, ay = np.radians(g[0]), np.radians(g[1])
    Ry = np.array([[np.cos(ax), 0, np.sin(ax)], [0, 1, 0], [-np.sin(ax), 0, np.cos(ax)]]); Rx = np.array([[1, 0, 0], [0, np.cos(ay), -np.sin(ay)], [0, np.sin(ay), np.cos(ay)]])
    return Rx @ Ry
def lid_angle(P):
    """elevation of point(s) about the eye's horizontal (x) axis through the globe centre, deg: atan2(y, -z)"""
    P = np.asarray(P); return np.degrees(np.arctan2(P[..., 1], -P[..., 2]))
def rot_x(P, deg):
    """rotate point(s) about the x axis through the globe centre so that lid_angle increases by deg"""
    a = np.radians(deg); P = np.asarray(P, float); y, z = P[..., 1], P[..., 2]
    # in the (y, -z) plane: angle phi = atan2(y, -z); rotate by +a
    u, v = -z, y; u2, v2 = u * np.cos(a) - v * np.sin(a), u * np.sin(a) + v * np.cos(a)
    return np.stack([P[..., 0], v2, -u2], -1)
def point_on_ray_near(px, py, A):
    """point on the camera ray of (px, py) closest to 3D point A; returns point, distance along the ray"""
    d = ray(px, py); t = (np.asarray(A) - C) @ d if np.ndim(d) == 1 else ((np.asarray(A) - C) * d).sum(-1); return C + d * np.asarray(t)[..., None] if np.ndim(d) > 1 else C + d * t, t
def thin_lens_coc(z_axial, s_mm, D_mm):
    """blur-circle DIAMETER in picture px for an object at axial depth z (mm), focus s, aperture diameter D: D f_px |z-s|/(z s)"""
    return D_mm * F * np.abs(z_axial - s_mm) / (z_axial * s_mm)
