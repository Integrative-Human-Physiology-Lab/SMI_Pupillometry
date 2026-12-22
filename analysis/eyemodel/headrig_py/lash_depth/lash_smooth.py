"""v2 lash geometry (2026-12-22 follow-up): the per-point depths zig-zag along the view ray (per-point blur noise), and the 3D
arc length of the raw points counted that zig-zag (sum |dlam| ~ 3x the net depth change on the >18 mm lashes; no chaining
jumps, no grid edge). Here each lash's depth along the rays is modelled as a SMOOTH function of projected arc length:
lam(s) = weighted polynomial (deg 2 for >= 8 points, else 1), weights 1/(sd_random^2 + rms^2). Length, take-off and curl come
from the smoothed curve; curl from ONE arc (parabola) fitted in the SAGITTAL plane to the smoothed points beyond the first 0.5 mm (3D) of the
lash. Uncertainty by Monte Carlo: random (fit-residual noise per point, refit) + systematic (forward offset of every point
from the root scaled by 1 + N(0, sd_sys/forward), the calibration draws' relative spread). Lengths > CAP_MM are flagged
implausible and capped."""
import numpy as np
import geom_bn as G
CAP_MM = 14.0; ROOT_SKIP_MM = 0.5
UP, FWD = np.array([0, 1.0, 0]), np.array([0, 0, -1.0])
def smooth_lam(s, lam, sd, deg=None):
    deg = (2 if len(s) >= 8 else 1) if deg is None else deg; w = 1 / (sd ** 2 + 0.05)
    c = np.polyfit(s, lam, deg, w=np.sqrt(w)); fit = np.polyval(c, s); rms = float(np.sqrt(np.average((lam - fit) ** 2, weights=w)))
    w2 = 1 / (sd ** 2 + rms ** 2); c = np.polyfit(s, lam, deg, w=np.sqrt(w2)); return np.polyval(c, s), rms, deg
def curve(root, q, lam_s):
    d = G.ray(q[:, 0], q[:, 1]); P = G.C + lam_s[:, None] * d; return np.vstack([root[None], P]) if root is not None else P
def arclen(P): return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
def circle3d(P):
    """least-squares circle through 3D points: plane by SVD, Kasa fit in the plane. returns centre, radius, normal"""
    c0 = P.mean(0); U, S, Vt = np.linalg.svd(P - c0); e1, e2, n = Vt[0], Vt[1], Vt[2]; x = (P - c0) @ e1; y = (P - c0) @ e2
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]; b = x * x + y * y; sol, *_ = np.linalg.lstsq(A, b, rcond=None); a_, b_, cc = sol
    R = np.sqrt(max(cc + a_ * a_ + b_ * b_, 1e-9)); return c0 + a_ * e1 + b_ * e2, float(R), n
def arc_curl(P):
    """curl in the SAGITTAL plane (forward u, up v, both from the root), the plane the lash generator's take-off / tip angles
    live in: one circular arc ~ parabola v(u) = a + b u + c u^2 fitted to the points beyond the first ROOT_SKIP_MM (3D arc
    length) of the lash. Curvature at the span centre (deg/mm), total turning = change of the tangent angle over the span
    (deg), + = the lash turns UPWARD. (A free 3D circle was ill-posed: the lashes run almost along the view rays, the best
    plane is undefined and the circle fitted the in-image wiggles.) Needs >= 5 points spanning >= 1 mm forward."""
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; Q = P[cum >= ROOT_SKIP_MM] - P[0]
    u = Q @ FWD; v = Q @ UP
    if len(Q) < 5 or u.max() - u.min() < 1.0: return None
    c, b, a = np.polyfit(u, v, 2); u0, u1 = u.min(), u.max(); um = (u0 + u1) / 2
    t0, t1 = np.degrees(np.arctan(b + 2 * c * u0)), np.degrees(np.arctan(b + 2 * c * u1))
    k = np.degrees(2 * c / (1 + (b + 2 * c * um) ** 2) ** 1.5); span = float(np.sum(np.hypot(np.diff(u), np.diff(v))))
    return dict(curv_deg_per_mm=float(k), curl_deg=float(t1 - t0), radius_mm=float(abs(np.radians(1) / np.radians(k))) if abs(k) > 1e-6 else float("inf"), span_mm=span)
def sag(v): return float(np.degrees(np.arctan2(v @ FWD, v @ UP)))
def lash_v2(root, q, lam, sd_rand, sd_sys, nmc=200, seed=0):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    lam_s, rms, deg = smooth_lam(s, lam, sd_rand); P = curve(root, q, lam_s); L = arclen(P)
    rng = np.random.default_rng(seed); Ls = []; Cs = []; lr = lam_s[0] if root is None else float((root - G.C) @ G.ray(*q[0]))
    rel = float(np.mean(sd_sys) / max(np.mean(np.abs(lr - lam_s)), 0.3))
    for _ in range(nmc):
        lp = lam + rng.normal(0, np.sqrt(sd_rand ** 2 + rms ** 2)); lsm, _, _ = smooth_lam(s, lp, sd_rand, deg)
        lsm = lr - (lr - lsm) * (1 + rng.normal(0, rel)); Pm = curve(root, q, lsm); Ls.append(arclen(Pm)); a = arc_curl(Pm); Cs.append(a["curl_deg"] if a else np.nan)
    ac = arc_curl(P); cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    i1 = min(np.searchsorted(cum, min(1.0 + ROOT_SKIP_MM, cum[-1])), len(P) - 1); i0 = min(np.searchsorted(cum, ROOT_SKIP_MM), i1 - 1) if i1 > 0 else 0
    t0 = P[i1] - P[max(i0, 0)]; t0 = t0 / (np.linalg.norm(t0) + 1e-9); t1 = P[-1] - P[max(np.searchsorted(cum, cum[-1] - 1.0), 0)]; t1 = t1 / (np.linalg.norm(t1) + 1e-9)
    ch = P[-1] - P[0]; nas = -np.array([1.0, 0, 0])
    out = dict(length_mm=L, length_sd_mm=float(np.std(Ls)), length_implausible=bool(L > CAP_MM), length_capped_mm=float(min(L, CAP_MM)),
               takeoff_sag_deg=sag(t0), tip_sag_deg=sag(t1), yaw_deg=float(np.degrees(np.arctan2(ch @ nas, np.hypot(ch @ UP, ch @ FWD)))),
               forward_reach_mm=float(((P - P[0]) @ FWD).max()), up_reach_mm=float(((P - P[0]) @ UP).max()),
               depth_fit_deg=deg, depth_fit_rms_mm=rms, raw_points_lam=lam.tolist())
    if ac: out.update(arc_curv_deg_per_mm=ac["curv_deg_per_mm"], arc_curl_deg=ac["curl_deg"], arc_radius_mm=ac["radius_mm"], arc_span_mm=ac["span_mm"], arc_curl_sd_deg=float(np.nanstd(Cs)))
    return out, P, lam_s
