"""SHADOW-PROOF pupil edge (GUI switch, 2026-12-28): on every ray the edge is where the brightness crosses HALF WAY between the pupil just inside and the iris just outside AT THAT ANGLE. A shadow that
darkens iris and edge by the same factor does not move it. Same rule as eyemodel/goal95_physics/px_ride_local.local, repeated until the start ellipse no longer matters; no picture value is changed."""
import numpy as np, cv2
from scipy.ndimage import median_filter
O_ = np.arange(-14, 14.01, .5); T = np.radians(np.arange(360) + .5)
def _once(img, gl, c, ab, phi, min_contrast):
    r0 = ab[0] * ab[1] / np.hypot(ab[1] * np.cos(T - phi), ab[0] * np.sin(T - phi)); r = r0[:, None] + O_; X, Y = (c[0] + r * np.cos(T)[:, None]).astype(np.float32), (c[1] + r * np.sin(T)[:, None]).astype(np.float32); H, W = img.shape
    I = cv2.remap(img, X, Y, cv2.INTER_LINEAR); bad = ((X < 0) | (Y < 0) | (X > W - 1) | (Y > H - 1)).any(1) | (cv2.remap(gl, X, Y, cv2.INTER_LINEAR, borderValue=1) > .2).any(1); o = np.full(360, np.nan)
    if (~bad).sum() < 60: return o
    k = np.flatnonzero(~bad); d, b = (median_filter(np.interp(np.arange(360), k, v[k], period=360), 11, mode="wrap") for v in (np.median(I[:, O_ <= -9], 1), np.median(I[:, O_ >= 8], 1))); J = I - ((d + b) / 2)[:, None]
    for a in np.flatnonzero(~bad & (b - d >= min_contrast)):
        q = np.flatnonzero((J[a, :-1] < 0) & (J[a, 1:] >= 0))
        if len(q): x = O_[q] + .5 * J[a, q] / (J[a, q] - J[a, q + 1]); o[a] = r0[a] + x[np.argmin(np.abs(x))]
    return o
def edge(img, cx, cy, A, B, phi, glint_th=200, min_contrast=12, n=8):
    """-> (points 360 x 2 with NaN-free placeholders on the start ellipse, missing mask), like grad_edge_boundary"""
    u = img.astype(np.float32); gl = cv2.dilate((img > glint_th).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(np.float32); c, ab, ph = (cx, cy), (A, B), phi
    for _ in range(n):
        o = _once(u, gl, c, ab, ph, min_contrast); m = np.isfinite(o)
        if m.sum() < 150: break
        P = np.c_[c[0] + o * np.cos(T), c[1] + o * np.sin(T)][m]; q = np.ones(len(P), bool)
        for _ in range(3):                                                        # ellipse without the points that fall off it
            (ex, ey), (w, h), g = cv2.fitEllipse(P[q].astype(np.float32)); t = np.arctan2(P[:, 1] - ey, P[:, 0] - ex); f = np.radians(g); e = np.hypot(P[:, 0] - ex, P[:, 1] - ey) - (w * h / 4) / np.hypot(h / 2 * np.cos(t - f), w / 2 * np.sin(t - f)); q = np.abs(e) < max(2.5 * 1.4826 * np.median(np.abs(e)), 1.)
            if q.sum() < 100: break
        if q.sum() < 100: break
        s = max(abs(ex - c[0]), abs(ey - c[1]), abs(w / 2 + h / 2 - sum(ab)) / 2); c, ab, ph = (ex, ey), (w / 2, h / 2), f
        if s < .02: break
    o = _once(u, gl, c, ab, ph, min_contrast); m = ~np.isfinite(o); r0 = ab[0] * ab[1] / np.hypot(ab[1] * np.cos(T - ph), ab[0] * np.sin(T - ph)); r = np.where(m, r0, o); return np.c_[c[0] + r * np.cos(T), c[1] + r * np.sin(T)], m
