"""Blur measurements on the LINEAR gray image (defocus acts on intensity, not log).
pupil_edge_sigma: radial ESF of the pupil edge fitted with lo + (hi-lo) Phi((r-r0)/sigma) + slope*(r-r0)+ (iris side ramp), on rays
  avoiding glints and the lids -> Gaussian-equivalent sigma per ray.
lash_profile: cross-section perpendicular to the lash (averaged over +-3 px along it) fitted with
  B0 + B1 u - a exp(-(u-u0)^2 / (2 s^2)); the dip's AREA a s sqrt(2 pi) / B is blur-invariant (projected width w for an opaque
  hair), its second moment s^2 = sigma0^2 + (c/4)^2 + w^2/12 (c = blur-disc diameter, a uniform disc has sigma = c/4)."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.special import erf
def _sample(gf, xs, ys): return cv2.remap(gf, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
def pupil_edge_sigma(g, cx, cy, rp, border_coef=None, angles=None):
    gf = g.astype(np.float32); out = []
    if angles is None: angles = np.radians(np.r_[np.arange(-70, 71, 5), np.arange(110, 251, 5)])
    for a in angles:
        r = np.arange(rp - 30, rp + 30, 0.25); xs = cx + r * np.cos(a); ys = cy + r * np.sin(a)
        if border_coef is not None and np.any(ys < np.polyval(border_coef, xs) + 15): continue
        v = _sample(gf, xs, ys)
        if v.max() > 180: continue
        def model(p): lo, hi, r0, s, k = p; return lo + (hi - lo) * 0.5 * (1 + erf((r - r0) / (np.sqrt(2) * s))) + k * np.clip(r - r0, 0, None)
        p0 = [np.median(v[:30]), np.median(v[-30:]), rp, 3.0, 0.0]
        try: f = least_squares(lambda p: model(p) - v, p0, bounds=([0, 0, rp - 15, 0.3, -2], [255, 255, rp + 15, 15, 2]))
        except Exception: continue
        J = f.jac; res = f.fun; dof = max(len(v) - 5, 1); s2 = (res @ res) / dof
        try: cov = np.linalg.inv(J.T @ J) * s2; es = float(np.sqrt(cov[3, 3]))
        except Exception: es = np.nan
        if f.x[1] - f.x[0] < 25: continue
        out.append((float(np.degrees(a)), float(f.x[3]), es, float(f.x[1] - f.x[0])))
    return out
def lash_profile(gf, p, t, half=22, along=3):
    """p point, t unit tangent (x, y). returns dict(s, es, a, B, u0, area_px, rms) or None"""
    nrm = np.array([-t[1], t[0]]); u = np.arange(-half, half + 0.01, 0.5); V = []
    for k in np.arange(-along, along + 0.01, 1.0):
        q = p + k * t; V.append(_sample(gf, q[0] + u * nrm[0], q[1] + u * nrm[1]))
    v = np.mean(V, 0)
    def model(q): b0, b1, a, u0, s = q; return b0 + b1 * u - a * np.exp(-(u - u0) ** 2 / (2 * s * s))
    b0 = np.median(np.r_[v[:8], v[-8:]]); q0 = [b0, 0, max(b0 - v[len(v) // 2], 1), 0, 3]
    try: f = least_squares(lambda q: model(q) - v, q0, bounds=([0, -5, 0, -4, 0.6], [300, 5, 300, 4, 14]))
    except Exception: return None
    b0, b1, a, u0, s = f.x; res = f.fun; dof = max(len(v) - 5, 1); s2 = (res @ res) / dof
    try: cov = np.linalg.inv(f.jac.T @ f.jac) * s2; es = float(np.sqrt(cov[4, 4]))
    except Exception: es = np.nan
    return dict(s=float(s), es=es, a=float(a), B=float(b0), u0=float(u0), area_px=float(a * s * np.sqrt(2 * np.pi) / max(b0, 1)), rms=float(np.sqrt(s2)), snr=float(a / np.sqrt(s2)))
