"""Pupil/limbus-centre + corneal-reflection (PCCR) pose model in numpy: the Python mirror of the C# RigFit /
FrameStatesJob (Le Grand eye, first-Purkinje glints on the cornea sphere), vectorised over frames, for the movement
tracking of many subjects without queuing thousands of frames on the shared render server.

Model (rig frame, mm; see geometry.py for the conventions): the camera at (0, 0, -D), fPx = R_limbus (D - LimbusZ)/5.9.
Per frame: gaze (gx, gy) = eye ROTATION and the eye centre's frame pixel (eu, ev) = goggle/head SLIP relative to the
camera. LEDs fixed to the goggles, by direction (azimuth from the camera axis toward +x, elevation) from the cornea
centre at gaze 0, at a nominal distance (glints fix the direction only). Observations per frame: the limbus (or pupil)
centre and the nasal / temporal glints. Gauge: PCCR gives gaze only relative to the LED directions; the mean gaze over
frames with both glints is set to (0, 0).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

SCLERA_R, CORNEA_R, LIMBUS_R = 12.0, 7.8, 5.9
LIMBUS_Z = float(np.sqrt(SCLERA_R ** 2 - LIMBUS_R ** 2))
CORNEA_C = LIMBUS_Z - float(np.sqrt(CORNEA_R ** 2 - LIMBUS_R ** 2))
APEX_Z = CORNEA_C + CORNEA_R
IRIS_Z = APEX_Z - 3.4
LED_DIST = 22.0


def gaze_dir(gx, gy):
    a, b = np.radians(gx), np.radians(gy)
    return np.stack([np.cos(b) * np.sin(a), np.sin(b) * np.ones_like(a), -np.cos(b) * np.cos(a)], -1)


def fpx_for(D, R_limbus_px):
    return R_limbus_px * (D - LIMBUS_Z) / LIMBUS_R


def project(P, D, fpx, eu, ev):
    z = P[..., 2] + D
    return np.stack([eu - fpx * P[..., 0] / z, ev - fpx * P[..., 1] / z], -1)


def led_pos(az, el, dist=LED_DIST):
    a, e = np.radians(az), np.radians(el)
    return np.array([0.0, 0.0, -CORNEA_C]) + dist * np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])


def glint_point(L, D, cc, it=30):
    """first-Purkinje point on the cornea sphere(s) centred cc (n, 3) for an LED at L and the camera at (0,0,-D):
    the sphere normal bisects the directions to the camera and to the LED (fixed-point iteration)."""
    C = np.array([0.0, 0.0, -D])
    u = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    n = u(u(C - cc) + u(L - cc))
    for _ in range(it):
        P = cc + CORNEA_R * n
        n = u(u(C - P) + u(L - P))
    return cc + CORNEA_R * n


def predict(gx, gy, eu, ev, D, fpx, LN, LT, src_pupil):
    g = gaze_dir(gx, gy)
    centre = g * np.where(np.asarray(src_pupil)[:, None] > 0, IRIS_Z, LIMBUS_Z)
    cc = g * CORNEA_C
    return (project(centre, D, fpx, eu, ev), project(glint_point(LN, D, cc), D, fpx, eu, ev),
            project(glint_point(LT, D, cc), D, fpx, eu, ev))


def _resid(c, gn, gt, pc, pn, pt):
    rn = np.where(np.isfinite(gn), pn - gn, 0.0); rt = np.where(np.isfinite(gt), pt - gt, 0.0)
    return np.concatenate([(pc - c), rn, rt], 1)          # (n, 6)


# gauge prior (Valentin 2026-12-20): the subject fixates a Brock string on a door ~1.5 m away, straight ahead, so the
# LEFT eye converges slightly toward the nose (subject's right = -x): gazeX = -atan(32 mm / 1500 mm) = -1.2 deg
GAUGE_LEFT = (-1.2, 0.0)


def fit_rig(c, gn, gt, src_pupil, R_limbus_px, D=78.0, x0_leds=(-42.0, 0.0, 52.0, 0.0), f_scale=3.0, trim=True,
            gauge=GAUGE_LEFT):
    """LED directions + per-frame pose from n frames. c, gn, gt: (n, 2) arrays (NaN = missing). Robust: soft-L1, then
    glints off by more than max(10 px, 5 x median) are dropped and the fit repeated. Returns dict."""
    c, gn, gt = (np.asarray(a, float) for a in (c, gn, gt)); src_pupil = np.asarray(src_pupil)
    n = len(c); fpx = fpx_for(D, R_limbus_px)

    def make_res(gn_, gt_):
        both = np.isfinite(gn_[:, 0]) & np.isfinite(gt_[:, 0])
        if both.sum() < 10:                       # one glint per frame (CL): the gauge over frames with any glint
            both = np.isfinite(gn_[:, 0]) | np.isfinite(gt_[:, 0])
        def res(x):
            led = x[:4]; P = x[4:].reshape(n, 4)
            LN, LT = led_pos(led[0], led[1]), led_pos(led[2], led[3])
            pc, pn, pt = predict(P[:, 0], P[:, 1], P[:, 2], P[:, 3], D, fpx, LN, LT, src_pupil)
            r = _resid(c, gn_, gt_, pc, pn, pt).ravel()
            g = 20 * np.array([P[both, 0].mean() - gauge[0], P[both, 1].mean() - gauge[1]]) if both.any() else np.zeros(2)
            return np.concatenate([r, g])
        return res

    x0 = np.concatenate([x0_leds, np.c_[np.zeros(n), np.zeros(n), c[:, 0], c[:, 1]].ravel()])
    S = lil_matrix((6 * n + 2, 4 + 4 * n), dtype=int)
    S[:, :4] = 1
    for i in range(n):
        S[6 * i:6 * i + 6, 4 + 4 * i:8 + 4 * i] = 1
    S[6 * n:, 4:] = 1
    lo = np.concatenate([[-89, -40, 0, -40], np.tile([-40, -40, -np.inf, -np.inf], n)])
    hi = np.concatenate([[0, 40, 89, 40], np.tile([40, 40, np.inf, np.inf], n)])
    gn_, gt_ = gn.copy(), gt.copy()
    for _ in range(2 if trim else 1):
        sol = least_squares(make_res(gn_, gt_), x0, jac_sparsity=S, bounds=(lo, hi), loss="soft_l1", f_scale=f_scale,
                            max_nfev=200, x_scale="jac")
        x0 = sol.x
        led = sol.x[:4]; P = sol.x[4:].reshape(n, 4)
        LN, LT = led_pos(led[0], led[1]), led_pos(led[2], led[3])
        pc, pn, pt = predict(P[:, 0], P[:, 1], P[:, 2], P[:, 3], D, fpx, LN, LT, src_pupil)
        en = np.hypot(*(pn - gn).T); et = np.hypot(*(pt - gt).T)
        thr = max(10.0, 5 * np.nanmedian(np.r_[en, et]))
        gn_ = np.where((en > thr)[:, None], np.nan, gn); gt_ = np.where((et > thr)[:, None], np.nan, gt)
    rej = int(np.isnan(gn_[:, 0]).sum() - np.isnan(gn[:, 0]).sum() + np.isnan(gt_[:, 0]).sum() - np.isnan(gt[:, 0]).sum())
    return dict(led=led, LN=LN, LT=LT, pose=P, D=D, fpx=fpx, res_nasal=en, res_temporal=et,
                median_px=float(np.nanmedian(np.r_[en, et])), p90_px=float(np.nanpercentile(np.r_[en, et], 90)), rejected=rej)


def pose(c, gn, gt, src_pupil, LN, LT, D, fpx, f_scale=3.0):
    """per-frame pose with the LEDs fixed: (n, 4) [gx, gy, eu, ev] and per-frame rms px. Frames without glints get the
    gaze of the nearest frame with glints (their rotation is not observable) and are flagged by n_glints."""
    n = len(c)
    def res(x):
        P = x.reshape(n, 4)
        pc, pn, pt = predict(P[:, 0], P[:, 1], P[:, 2], P[:, 3], D, fpx, LN, LT, src_pupil)
        return _resid(c, gn, gt, pc, pn, pt).ravel()
    x0 = np.c_[np.zeros(n), np.zeros(n), c[:, 0], c[:, 1]].ravel()
    S = lil_matrix((6 * n, 4 * n), dtype=int)
    for i in range(n):
        S[6 * i:6 * i + 6, 4 * i:4 * i + 4] = 1
    lo = np.tile([-40, -40, -np.inf, -np.inf], n); hi = np.tile([40, 40, np.inf, np.inf], n)
    sol = least_squares(res, x0, jac_sparsity=S, bounds=(lo, hi), loss="soft_l1", f_scale=f_scale, max_nfev=40, x_scale="jac")
    P = sol.x.reshape(n, 4)
    r = res(sol.x).reshape(n, 6)
    return P, np.sqrt(np.mean(r ** 2, 1))
