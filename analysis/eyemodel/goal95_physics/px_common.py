"""Shared bits of the physics layer (goal95_physics): paths, camera, eye geometry per frame pose, figures. CPU numpy."""
import os, sys, numpy as np, cv2
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1"); cv2.setNumThreads(2)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "montecarlo_v2"))
import mc2_data as DA, mc2_scene as SC
OUT = DA.LM + "goal95/physics/"; DAT = OUT + "data/"; REV = OUT + "REVIEW/"; W, H = DA.W, DA.H
CAM = SC.Camera([-0.1220, -0.0180, -83.002], [-0.0279, -0.0096, 0.9996], [0, 1, 0], 12.933)   # replaced by the export below
_sc = None
def scene():
    global _sc, CAM
    if _sc is None: _sc = SC.Scene(); CAM = _sc.cam
    return _sc
scene()
SCL_R, COR_R, COR_Z, LIM_R, N_EYE, IRIS_D = 12.0, 7.89, 5.96, 5.85, 1.3375, 3.6
LED = dict(T=np.array([23.335, -2.377, -23.398]), Nfar=np.array([-63.91, 1.69, -63.15]), Nnear=np.array([-23.566, 0.622, -27.048]))
def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)
def rot(g):
    ax, ay = np.radians(g[0]), np.radians(g[1]); Ry = np.array([[np.cos(ax), 0, np.sin(ax)], [0, 1, 0], [-np.sin(ax), 0, np.cos(ax)]])
    return np.array([[1, 0, 0], [0, np.cos(ay), -np.sin(ay)], [0, np.sin(ay), np.cos(ay)]]) @ Ry
class Pose:
    """eye pose of a frame: gaze (deg x, y) + globe centre T (mm). axis = unit vector from the globe centre to the corneal apex"""
    def __init__(s, gx=0.0, gy=0.0, tx=0.0, ty=0.0, tz=0.0):
        s.R = rot((gx, gy)); s.T = np.array([tx, ty, tz], float); s.axis = s.R @ np.array([0, 0, -1.0]); s.cc = s.T + COR_Z * s.axis; s.apex = s.cc + COR_R * s.axis
        s.ic = s.apex - IRIS_D * s.axis; s.eu = s.R @ np.array([1.0, 0, 0]); s.ev = s.R @ np.array([0, 1.0, 0])
P531 = Pose(0, 0, 0.4464, -0.5347, 0)                      # the export's f531 globe centre; gaze 0 there by convention
def rays(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); c = CAM; sx, sy = W - 1 - x, H - y
    return unit(c.fwd + ((sx - W / 2) / c.F)[..., None] * c.rt + ((sy - H / 2) / c.F)[..., None] * c.up)
def proj(P): return CAM.proj(P)[0]
def sph(o, d, c, r):
    """first and second hits of rays o + t d with a sphere (nan = miss)"""
    oc = o - c; b = (oc * d).sum(-1); q = b * b - ((oc * oc).sum(-1) - r * r); s = np.sqrt(np.where(q > 0, q, np.nan)); return -b - s, -b + s
def eye_hit(d, ps, o=None):
    """first surface of the eye (sclera sphere U cornea inside the limbus) along rays: point, normal, on-cornea flag"""
    o = CAM.pos if o is None else o; ts = sph(o, d, ps.T, SCL_R)[0]; tc = sph(o, d, ps.cc, COR_R)[0]
    Pc = o + tc[..., None] * d; rho = np.linalg.norm(np.cross(Pc - ps.cc, ps.axis), axis=-1); front = ((Pc - ps.cc) @ ps.axis) > 0
    cor = np.isfinite(tc) & front & (rho < LIM_R + 0.15) & ~(ts < tc)
    t = np.where(cor, tc, ts); P = o + t[..., None] * d; n = np.where(cor[..., None], unit(P - ps.cc), unit(P - ps.T)); return P, n, cor
def refract(d, n, eta):
    c = -(d * n).sum(-1, keepdims=True); k = 1 - eta * eta * (1 - c * c); return unit(eta * d + (eta * c - np.sqrt(np.where(k > 0, k, np.nan))) * n)
def iris_hit(d, ps, n_eye=N_EYE):
    """camera rays -> point on the iris plane through the refracting cornea (nan outside); n_eye 1 = unrefracted"""
    P, n, cor = eye_hit(d, ps); d1 = refract(d, n, 1 / n_eye); s = ((ps.ic - P) @ ps.axis) / (d1 @ ps.axis); X = P + s[..., None] * d1
    X[~cor | ~(s > 0)] = np.nan; return X, P
def iris_to_px(X, ps, n_eye=N_EYE, it=25):
    """iris-plane points (n, 3) -> picture px through the cornea (Newton on the forward ray map)"""
    q = proj(X)
    for _ in range(it):
        f = lambda qq: iris_hit(rays(qq[:, 0], qq[:, 1]), ps, n_eye)[0]
        A = f(q); e = np.stack([(X - A) @ ps.eu, (X - A) @ ps.ev], -1); h = 0.5; Ax = f(q + [h, 0]); Ay = f(q + [0, h])
        J = np.stack([np.stack([(Ax - A) @ ps.eu, (Ay - A) @ ps.eu], -1), np.stack([(Ax - A) @ ps.ev, (Ay - A) @ ps.ev], -1)], -2) / h
        st = np.linalg.solve(J, e[..., None])[..., 0]; q = q + np.clip(st, -40, 40)
        if np.nanmax(np.abs(st)) < 1e-3: break
    return q
def rot_lid(P, deg, c):
    """lid rotation about the horizontal axis through c; + = opening (up)"""
    a = np.radians(deg); Q = P - c; u, v = -Q[..., 2], Q[..., 1]; return np.stack([Q[..., 0], u * np.sin(a) + v * np.cos(a), -(u * np.cos(a) - v * np.sin(a))], -1) + c
# ---------------------------------------------------------------- the hour
def hour():
    m = np.load(DAT + "hour_meta.npz"); return np.memmap(DAT + "hour.dat", np.uint16, "r", shape=(len(m["g"]), H, W)), m
def grey(mm, i): return mm[i].astype(np.float32) / 128
# ---------------------------------------------------------------- figures
def u8(a): return np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
def crop(im, x0, y0, w, h, z=4, gain=1.6, off=10):
    a = np.full((h, w), 0, np.float32); X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, im.shape[1]), min(y0 + h, im.shape[0]); a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = im[Y0:Y1, X0:X1]
    return cv2.cvtColor(cv2.resize(u8((a - off) * gain), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
def line(img, x, y, x0, y0, z, col, th=1):
    ok = np.isfinite(x) & np.isfinite(y); p = np.stack([(np.asarray(x)[ok] - x0 + 0.5) * z, (np.asarray(y)[ok] - y0 + 0.5) * z], 1).round().astype(np.int32)
    if len(p) > 1: cv2.polylines(img, [p], False, col, th, cv2.LINE_AA)
def text(img, s, y=16, col=(0, 255, 255)): cv2.putText(img, s, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(img, s, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA); return img
def vst(rows):
    w = max(r.shape[1] for r in rows); return np.vstack([np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in rows])
def hst(cols):
    h = max(r.shape[0] for r in cols); return np.hstack([np.pad(r, ((0, h - r.shape[0]), (0, 4), (0, 0))) for r in cols])
def nblur(a, k=3):
    """box mean that ignores missing pixels (cv2.blur spreads a NaN along whole rows / columns)"""
    a = np.asarray(a, np.float32); m = np.isfinite(a).astype(np.float32); return np.where(m > 0, cv2.blur(np.nan_to_num(a), (k, k)) / np.maximum(cv2.blur(m, (k, k)), 1e-3), np.nan)
