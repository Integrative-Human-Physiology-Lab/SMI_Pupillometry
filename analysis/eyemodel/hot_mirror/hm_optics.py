"""Hot-mirror optics for the SMI goggle (BN_070622 LEFT frame). Pure numpy, CPU.

Frame = geom_bn / light_model eye frame (globe centre origin at the L-Scratch f530 reference, +y up, -z toward the VIRTUAL
camera, +x temporal for this left eye; mm). The camera is the light_model camera (rig.py, read-only import): virtual camera
C0 ~83 mm in front of the eye, f = 4764 px, picture 1451 x 1080, mirrored picture x (picture x = W-1-sx).

Mirror (Unity RigParams / GoggleBuilder): plate yawed 45 deg about the vertical, eye-side normal n = (sin45, 0, cos45)
(toward the eye AND toward the temple box), front surface centred 48 mm from the lens along the camera axis
(Unity: lens-to-plate 48, plate-to-eye 38; the goggle shift of 3 mm moves both camera and plate). Plate outline = Unity's
pentagon (42 x 48 mm, local x = up x n = temporal-forward). Plate thickness t and index n_g are parameters.

Eye: Le Grand full theoretical eye, cornea front radius set to the rig's 7.89 mm and its centre to the rig's (0, 0, -5.96)
about the globe centre; the other surfaces are placed relative to the corneal apex (apex at z = -5.96 - 7.89)."""
import sys, json, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/code")
import rig as R                                         # read-only: camera, projection, LED glint helper

C0, FW, UP, RT, F, W, H = R.C0, R.FW, R.UP, R.RT, R.F, R.W, R.H
LEDJ = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/PROPOSED_RIG_LEDS.json"))
LED_T = np.array(LEDJ["LED_temporal"]["pos_mm"]); LED_N = np.array(LEDJ["LED_nasal"]["pos_mm"])
T_REF = np.r_[LEDJ["reference_T_mm"], 0.0]

# ---------------- mirror ----------------
import sys as _sys, importlib.util as _iu   # SHARED_PARAMS.json via shared_params.py, loaded by PATH (no sys.path change, nothing shadowed)
SP = _sys.modules.get("shared_params") or _iu.module_from_spec(_iu.spec_from_file_location("shared_params", "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/shared_params.py"))
if "shared_params" not in _sys.modules: SP.__spec__.loader.exec_module(SP); _sys.modules["shared_params"] = SP   # SHARED_PARAMS.json (2026-12-24)
YAW = SP.value("mirror.yaw_deg")                                       # 45.0
LENS_TO_PLATE = SP.value("mirror.lens_to_plate_mm", variant="legacy_48")   # 48.0 = the Unity value this module TESTS (HOT_MIRROR: 20-40 fits; CONFLICT)
PLATE_W, PLATE_H = 42.0, 48.0
def mirror(yaw=YAW, d=LENS_TO_PLATE):
    a = np.radians(yaw); n = np.array([np.sin(a), 0.0, np.cos(a)]); c = C0 + d * FW
    u = np.cross([0.0, 1.0, 0.0], n); u /= np.linalg.norm(u); v = np.cross(n, u)
    return dict(c=c, n=n, u=u, v=v)
M0 = mirror()
def reflect_pt(P, m=M0, off=0.0):
    """mirror image of P in the plane n.(X - c) = -off (off > 0: a plane `off` mm behind the front surface)"""
    P = np.asarray(P, float); s = (P - m["c"]) @ m["n"] + off; return P - 2 * s[..., None] * m["n"]
def reflect_dir(d, m=M0):
    d = np.asarray(d, float); return d - 2 * (d @ m["n"])[..., None] * m["n"]
def side(P, m=M0):
    """> 0: eye side of the front surface"""
    return (np.asarray(P, float) - m["c"]) @ m["n"]
def plate_outline(m=M0, W_=PLATE_W, H_=PLATE_H):
    """Unity pentagon (GoggleBuilder.Plate) in 3D, eye frame"""
    hw, hh = W_ / 2, H_ / 2
    uv = [(-hw, -hh), (hw, -hh), (hw, hh - 0.24 * H_), (-hw + 0.36 * W_, hh), (-hw, hh - 0.14 * H_)]
    return np.array([m["c"] + a * m["u"] + b * m["v"] for a, b in uv]), np.array(uv)
def in_plate(X, m=M0):
    """(..., 3) points on the plane -> inside the pentagon"""
    _, uv = plate_outline(m); X = np.asarray(X, float); a = (X - m["c"]) @ m["u"]; b = (X - m["c"]) @ m["v"]
    inside = np.zeros(a.shape, bool); n = len(uv)
    for i in range(n):
        (x1, y1), (x2, y2) = uv[i], uv[(i + 1) % n]
        cond = ((y1 > b) != (y2 > b)) & (a < (x2 - x1) * (b - y1) / (y2 - y1 + 1e-12) + x1); inside ^= cond
    return inside
def plane_hit(P, d, m=M0, off=0.0):
    """intersection of the ray P + s d with the plane n.(X-c) = -off"""
    s = -((P - m["c"]) @ m["n"] + off) / (d @ m["n"]); return P + s[..., None] * d if np.ndim(s) else P + s * d, s

# ---------------- camera ----------------
def proj(P): return R.proj(P)
def cam_ray(px, py):
    """unit direction of the virtual-camera ray through picture px (inverse of rig.proj)"""
    sx = W - 1 - np.asarray(px, float); sy = H - np.asarray(py, float)
    d = FW[None] + RT[None] * ((sx - W / 2) / F)[..., None] + UP[None] * ((sy - H / 2) / F)[..., None]
    d = d / np.linalg.norm(d, axis=-1, keepdims=True); return d

# ---------------- Le Grand eye (radii mm, indices), rig cornea ----------------
COR_C = np.array([0.0, 0.0, R.COR_Z])                    # cornea centre at the reference (gaze 0), globe frame
APEX_Z = R.COR_Z - R.COR_R                               # -13.85
SURF = [  # (name, depth of vertex behind the apex, radius (+ convex toward the camera), n after)
    ("cornea_front", 0.00, R.COR_R, 1.3771),
    ("cornea_back", 0.55, 6.50, 1.3374),
    ("lens_front", 3.60, 10.20, 1.4200),
    ("lens_back", 7.60, -6.00, 1.3360)]
def _sph(name, T=T_REF, g=(0.0, 0.0)):
    """sphere centre (eye frame) of a surface for eye translation T and gaze g (deg); vertex on the eye axis"""
    for nm, dz, r, _ in SURF:
        if nm == name:
            Rm = R.rot(np.asarray(g, float)); vz = APEX_Z + dz; cz = vz + r          # axis toward -z; convex: centre behind
            return T + Rm @ np.array([0.0, 0.0, cz]), r
def _hit(P, d, cc, r, near):
    oc = P - cc; b = (d * oc).sum(-1); c = (oc * oc).sum(-1) - r * r; disc = b * b - c
    sq = np.sqrt(np.maximum(disc, 0)); t = -b - sq if near else -b + sq
    return np.where(disc > 0, t, np.nan)
def _refr(d, nrm, n1, n2):
    """Snell, nrm against d"""
    nrm = np.where(((d * nrm).sum(-1) > 0)[..., None], -nrm, nrm); ci = -(d * nrm).sum(-1); eta = n1 / n2
    k = 1 - eta ** 2 * (1 - ci ** 2); return eta * d + (eta * ci - np.sqrt(np.maximum(k, 0)))[..., None] * nrm
def trace_purkinje(px, py, k, T=T_REF, g=(0.0, 0.0)):
    """camera ray through picture (px, py) -> enters the eye, reflects at surface k (1 cornea front ... 4 lens back), exits.
    Returns the exit point and direction (toward the LED side). P1 = surface 1."""
    d = cam_ray(px, py); P = np.broadcast_to(C0, d.shape).astype(float).copy(); n = 1.0; path = []
    names = [s[0] for s in SURF]; idx = {s[0]: s for s in SURF}
    seq_in = names[:k]                                   # surfaces crossed going in (the last one reflects)
    for j, nm in enumerate(seq_in):
        cc, r = _sph(nm, T, g); near = r > 0
        t = _hit(P, d, cc, abs(r), near); P = P + t[..., None] * d; nrm = (P - cc) / abs(r)
        if j == len(seq_in) - 1:                         # reflect
            d = d - 2 * (d * nrm).sum(-1)[..., None] * nrm
        else:
            n2 = idx[nm][3]; d = _refr(d, nrm, n, n2); n = n2
    for nm in reversed(seq_in[:-1]):                     # back out
        cc, r = _sph(nm, T, g); near = r < 0
        t = _hit(P, d, cc, abs(r), near); P = P + t[..., None] * d; nrm = (P - cc) / abs(r)
        i = names.index(nm); n2 = SURF[i - 1][3] if i > 0 else 1.0; d = _refr(d, nrm, n, n2); n = n2
    return P, d
def purkinje_px(L, k, T=T_REF, g=(0.0, 0.0), x0=None):
    """picture position of Purkinje image k of a point source L: the pixel whose traced ray exits toward L"""
    from scipy.optimize import least_squares
    def res(p):
        P, d = trace_purkinje(np.array([p[0]]), np.array([p[1]]), k, T, g); P, d = P[0], d[0]
        if not np.all(np.isfinite(P)): return [1e3, 1e3]
        v = L - P; v = v / np.linalg.norm(v); e = np.cross(d, v); return e[:2] * 1e3 + [0, 0] if False else np.r_[e[0], e[1], e[2]] * 1e3
    if x0 is None: x0 = R.glint_px(g, T, L)
    best = None
    sols = []
    for dx in (0, -400, -200, 200, 400, -600, 600):
        try:
            s = least_squares(res, np.array(x0, float) + [dx, 0], diff_step=1e-3)
            if s.cost < 1e-8: sols.append(s.x)
        except Exception: pass
    if not sols: return np.array([np.nan, np.nan]), np.inf
    sols = np.array(sols); u = [sols[0]]
    for p in sols[1:]:
        if min(np.hypot(*(p - q)) for q in u) > 3: u.append(p)
    return (u[0], 0.0) if len(u) == 1 else (np.array(u), 0.0)
def pupil_contains(px, py, T=T_REF, g=(0.0, 0.0), r_pupil_mm=3.9):
    """is the picture point inside the (entrance) pupil? approx: the camera ray reaches the iris plane (lens front vertex
    depth) within the pupil radius after cornea refraction"""
    d = cam_ray(px, py); P = np.broadcast_to(C0, d.shape).astype(float).copy()
    cc, r = _sph("cornea_front", T, g); t = _hit(P, d, cc, r, True); P = P + t[..., None] * d; nrm = (P - cc) / r
    d = _refr(d, nrm, 1.0, 1.3375)
    Rm = R.rot(np.asarray(g, float)); ax = Rm @ np.array([0, 0, -1.0]); ip = T + Rm @ np.array([0, 0, APEX_Z + 3.6])
    s = ((ip - P) @ ax) / (d @ ax); Q = P + s[..., None] * d; rr = np.linalg.norm((Q - ip) - ((Q - ip) @ ax)[..., None] * ax, axis=-1)
    return rr < r_pupil_mm

# ---------------- plate thickness: back-surface ghost ----------------
def ghost_offset_px(px, py, t, n_g=1.52, depth=None, m=M0):
    """picture shift (dx, dy) of the back-surface ghost relative to the front-surface image of an object seen at picture
    (px, py). depth = the object's distance from the virtual camera along the ray (mm; default: the cornea, |C0| - 13.9).
    Derivation: the real camera ray meets the front surface at A with AOI th, refracts to th_r = asin(sin th / n_g), crosses
    the plate twice (back-surface reflection) and leaves at A' = A + 2 t tan(th_r) s_hat (s_hat = the ray's in-plane
    direction), parallel to the front-surface ray. In the unfolded (virtual-camera) frame the ghost ray is the main ray
    displaced by delta = A' - A; its component perpendicular to the ray, delta_perp = 2 t tan(th_r) cos(th) (magnitude),
    is what moves the image: an object point O is seen in the ghost where the main ray sees O - delta_perp."""
    d = cam_ray(np.atleast_1d(px), np.atleast_1d(py)); ci = np.abs(d @ m["n"]); th = np.arccos(ci)
    thr = np.arcsin(np.sin(th) / n_g); s_hat = d - (d @ m["n"])[..., None] * m["n"]; s_hat /= np.linalg.norm(s_hat, axis=-1, keepdims=True)
    delta = (2 * t * np.tan(thr))[..., None] * s_hat; dperp = delta - (delta * d).sum(-1)[..., None] * d
    depth = np.linalg.norm(C0) - 13.9 if depth is None else depth
    O = C0 + depth * d; p0 = proj(O); p1 = proj(O - dperp)
    return p1 - p0, np.degrees(th)
