"""diameter of r(theta) on whole degrees: harmonics 0-4, robust (4 px). Same as in px_ride_diam.py"""
import numpy as np
T = np.radians(np.arange(360) + .5); A = np.stack([np.ones(360)] + [f(j * T) for j in range(1, 5) for f in (np.cos, np.sin)], 1)
def dia(p, robust=1):
    ok = np.isfinite(p)
    if ok.sum() < 150: return np.nan
    c = np.linalg.lstsq(A[ok], p[ok], rcond=None)[0]
    for _ in range(4 * robust): ok = np.isfinite(p) & (np.abs(np.nan_to_num(p - A @ c, nan=99)) < 4); c = np.linalg.lstsq(A[ok], p[ok], rcond=None)[0] if ok.sum() > 150 else c * np.nan
    return 2 * c[0]
