"""shader_render/eyeoptics.py -- the ANALYTIC eye of the shader renderer, in numpy (CPU reference; the GLSL / HLSL ports mirror it).

Eye = coaxial conic surfaces (iq 'intersectors': ray-quadric in closed form; here the general conic of revolution) along the corneal
axis a (unit, pointing INTO the eye), vertex depths h0 below the anterior corneal apex A:
    surface k:  F(p) = |p'|^2 + Q (p'.a)^2 - 2 R (p'.a) = 0,  p' = p - (A + h0 a)      (R > 0 convex toward the camera, R < 0 concave)
    grad F = 2 p' + 2 Q (p'.a) a - 2 R a  (points toward the camera at the vertex for R > 0)
Surfaces (950 nm indices, ForwardIris.cs / AnatomicalEye.cs / Navarro 1985 for the lens):
    0 cornea front   R 7.80  Q -0.19  h0 0      air 1.000 -> cornea 1.369     (BN joint fit, RIG_REFIT/CORNEA_BN/joint.json)
    1 cornea back    R 6.18  Q -0.31  h0 0.55   cornea 1.369 -> aqueous 1.329 (Pentacam population)
    2 lens front     R 10.2  Q -3.13  h0 3.60   aqueous 1.329 -> lens 1.405   (Navarro unaccommodated, ACD 3.05 behind the back cornea)
    3 lens back      R -6.0  Q -1.00  h0 7.60   lens 1.405 -> vitreous 1.329
    iris plane at h_iris (default 3.6, = lens front vertex), pupil radius rp (true).
Purkinje images: P1 = reflection at 0 seen directly; P2 = refract 0, reflect at 1, refract 0; P3 = reflect at 2; P4 = reflect at 3
(through the pupil twice). Reflectance at normal incidence ((n1 - n2)/(n1 + n2))^2.
Camera: mc2_scene.Camera (Unity export of the saved scene, the geom_bn camera)."""
import sys, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import mc2_scene as SC

N_AIR, N_COR, N_AQ, N_LENS, N_VIT = 1.0, 1.369, 1.329, 1.405, 1.329
SURF = [dict(name="cornea_front", R=7.80, Q=-0.19, h0=0.0, n=(N_AIR, N_COR), ap=6.2),
        dict(name="cornea_back", R=6.18, Q=-0.31, h0=0.55, n=(N_COR, N_AQ), ap=6.0),
        dict(name="lens_front", R=10.2, Q=-3.13, h0=3.60, n=(N_AQ, N_LENS), ap=4.5),
        dict(name="lens_back", R=-6.0, Q=-1.00, h0=7.60, n=(N_LENS, N_VIT), ap=4.5)]

def fresnel0(n1, n2): return ((n1 - n2) / (n1 + n2)) ** 2

def unit(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)

class Eye:
    def __init__(s, A, a, pupil_r=2.5 / 1.09, h_iris=3.6, surf=SURF):
        s.A = np.asarray(A, float); s.a = unit(np.asarray(a, float)); s.rp = pupil_r; s.h_iris = h_iris; s.surf = surf
    @staticmethod
    def fit_front(V, R=7.80, Q=-0.19, a0=(0, 0, 1)):
        """apex + axis of the anterior conic (R, Q fixed) from mesh vertices V (n, 3) (rig frame): least squares on F(p) / |grad F|"""
        from scipy.optimize import least_squares
        a0 = unit(np.asarray(a0, float)); A0 = V[np.argmin(V @ a0)]
        def res(x):
            A = x[:3]; a = unit(np.array([x[3], x[4], 1.0])); p = V - A; h = p @ a
            F = (p * p).sum(1) + Q * h * h - 2 * R * h; g = 2 * p + 2 * Q * h[:, None] * a - 2 * R * a
            return F / np.linalg.norm(g, axis=1)
        r = least_squares(res, np.r_[A0, a0[0] / a0[2], a0[1] / a0[2]], x_scale=[1, 1, 1, 0.01, 0.01])
        A = r.x[:3]; a = unit(np.array([r.x[3], r.x[4], 1.0]))
        return A, a, np.abs(r.fun)
    def isect(s, k, o, d, sign=+1):
        """ray o + t d (n, 3) vs surface k: smallest t > 1e-6 inside the aperture; returns t (nan = miss), point, unit normal toward -a side"""
        S = s.surf[k]; V0 = s.A + S["h0"] * s.a; p = o - V0; R, Q = S["R"], S["Q"]
        da = d @ s.a; pa = p @ s.a
        qa = (d * d).sum(-1) + Q * da * da; qb = 2 * ((p * d).sum(-1) + Q * pa * da - R * da); qc = (p * p).sum(-1) + Q * pa * pa - 2 * R * pa
        disc = qb * qb - 4 * qa * qc; sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
        t1 = (-qb - sq) / (2 * qa); t2 = (-qb + sq) / (2 * qa)
        out = np.full(len(o), np.nan)
        for t in (t1, t2):
            P = o + t[:, None] * d; pp = P - V0; h = pp @ s.a; rho = np.sqrt(np.maximum((pp * pp).sum(-1) - h * h, 0))
            # the branch of the conic near the vertex: |h| < |R| (prolate / sphere cap), inside aperture
            ok = (t > 1e-6) & (rho < S["ap"]) & (np.abs(h) < abs(R) * 0.95) & np.isnan(out)
            out = np.where(ok, t, out)
        P = o + out[:, None] * d; pp = P - V0; h = pp @ s.a
        g = 2 * pp + 2 * Q * h[:, None] * s.a - 2 * R * s.a; nrm = unit(g)
        nrm = np.where(((nrm @ s.a) > 0)[:, None], -nrm, nrm)               # normal toward the camera side (-a)
        return out, P, nrm
    @staticmethod
    def refract(d, n, eta):
        """d incident unit, n unit normal facing the incident ray's origin side, eta = n1 / n2"""
        c = -(d * n).sum(-1, keepdims=True); k = 1 - eta * eta * (1 - c * c)
        return np.where(k >= 0, eta * d + (eta * c - np.sqrt(np.maximum(k, 0))) * n, np.nan)
    @staticmethod
    def reflect(d, n): return d - 2 * (d * n).sum(-1, keepdims=True) * n
    def trace(s, o, d, kind):
        """camera rays -> outgoing ray (origin, direction) for P1 / P2 / P3 / P4, nan where blocked. Directions unit."""
        t, P, n = s.isect(0, o, d)
        if kind == "P1": return P, s.reflect(d, n)
        d1 = unit(s.refract(d, n, N_AIR / N_COR)); P0 = P
        path = {"P2": [1], "P3": [1, 2], "P4": [1, 2, 3]}[kind]
        down = path[:-1]; mirror = path[-1]
        o_, d_ = P, d1
        for k in down:                                       # refract inward through surfaces before the mirror surface
            t, P, n = s.isect(k, o_, d_); S = s.surf[k]; d_ = unit(s.refract(d_, s._facing(n, d_), S["n"][0] / S["n"][1])); o_ = P
            if k == 2: o_ = s._pupil(o_)                     # the lens front sits at the iris plane: through the pupil only
        t, P, n = s.isect(mirror, o_, d_); d_ = unit(s.reflect(d_, n)); o_ = P
        for k in reversed(down):                             # back out
            t, P, n = s.isect(k, o_, d_); S = s.surf[k]; d_ = unit(s.refract(d_, s._facing(n, d_), S["n"][1] / S["n"][0])); o_ = P
            if k == 2: o_ = s._pupil(o_)
        t, P, n = s.isect(0, o_, d_); d_ = unit(s.refract(d_, s._facing(n, d_), N_COR / N_AIR))
        return P, d_
    @staticmethod
    def _facing(n, d):
        """normal oriented against the ray direction"""
        return np.where(((n * d).sum(-1) > 0)[:, None], -n, n)
    def _pupil(s, P):
        pp = P - (s.A + s.h_iris * s.a); h = pp @ s.a; rho = np.sqrt(np.maximum((pp * pp).sum(-1) - h * h, 0))
        return np.where((rho < s.rp)[:, None], P, np.nan)

def cam_rays(cam, xs, ys):
    """picture px (x right, y down) -> rig rays (origin, unit direction); mc2_scene's camera convention"""
    X, Y = np.meshgrid(xs, ys); sx = SC.W - 1 - X; sy = SC.H - Y
    d = cam.fwd + ((sx - SC.W / 2) / cam.F)[..., None] * cam.rt + ((sy - SC.H / 2) / cam.F)[..., None] * cam.up
    d = unit(d.reshape(-1, 3)); o = np.broadcast_to(cam.pos, d.shape).copy()
    return o, d, X.ravel(), Y.ravel()

def find_glint(eye, cam, src, kind, box=(0, 1451, 0, 1080), step=2.0, refine=True):
    """picture position of the glint of point source src (rig) in kind P1..P4: the pixel whose outgoing ray passes nearest the source
    (angular miss); coarse grid then a fine grid around the best; returns (x, y), miss (deg)"""
    x0, x1, y0, y1 = box
    for it, st in enumerate((step, 0.25)):
        o, d, X, Y = cam_rays(cam, np.arange(x0, x1, st), np.arange(y0, y1, st))
        P, r = eye.trace(o, d, kind); v = unit(src - P); miss = np.degrees(np.arccos(np.clip((v * r).sum(-1), -1, 1)))
        miss = np.where(np.isfinite(miss), miss, 1e9); i = int(np.argmin(miss))
        if not refine: break
        x0, x1, y0, y1 = X[i] - 4 * st, X[i] + 4 * st, Y[i] - 4 * st, Y[i] + 4 * st
    return np.array([X[i], Y[i]]), float(miss[i])

def bn_eye(scene=None, pupil_r=None):
    sc = scene or SC.Scene(); cor = sc.by_role("cornea")[0]
    A, a, r = Eye.fit_front(cor["V"]); pr = pupil_r if pupil_r is not None else sc.js["eye"]["pupilR"] / 1.09
    return Eye(A, a, pr), sc, float(np.median(r))
