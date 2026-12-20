"""Predicted glint mask (Plan 2, Task 7): halo model, mask from predicted glints, pupil-edge crossing.

A glint's brightness excess above the local iris, as a function of the distance r (px) from its centre, is modelled
as peak * [(1 - b) exp(-r^2 / 2 sigma^2) + b exp(-r / lambda)]: optical blur (Gaussian) plus the H.264 bloom
(exponential tail). It is fitted per session on the observed main glints (a measured stand-in until the video-chain
simulation of Plan 4). The predicted mask disc of a glint reaches where its excess falls to `level` grey levels.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import brentq, least_squares

DEFAULT_HALO = dict(sigma_px=3.0, bloom_lambda_px=8.0, bloom_frac=0.2, level=3.0)


def halo_profile(r, peak, halo):
    b = halo["bloom_frac"]
    return peak * ((1 - b) * np.exp(-np.asarray(r) ** 2 / (2 * halo["sigma_px"] ** 2))
                   + b * np.exp(-np.asarray(r) / halo["bloom_lambda_px"]))


def fit_halo_profiles(profiles, level=3.0) -> dict:
    """profiles: [(r, excess, peak)] radial excess profiles of observed glints -> dict(sigma_px, bloom_lambda_px,
    bloom_frac, level). The peak of each profile is fitted with a per-profile scale."""
    def res(x):
        s, lam, b = x[:3]
        out = []
        for i, (r, e, pk) in enumerate(profiles):
            out.append(halo_profile(r, x[3 + i], dict(sigma_px=s, bloom_lambda_px=lam, bloom_frac=b)) - e)
        return np.concatenate(out)
    x0 = [2.5, 6.0, 0.15] + [float(p[2]) for p in profiles]
    lo = [0.3, 0.5, 0.0] + [1.0] * len(profiles); hi = [20, 60, 0.95] + [400.0] * len(profiles)
    r = least_squares(res, x0, bounds=(lo, hi), loss="soft_l1", f_scale=2.0)
    return dict(sigma_px=float(r.x[0]), bloom_lambda_px=float(r.x[1]), bloom_frac=float(r.x[2]), level=float(level),
                rms=float(np.sqrt(np.mean(r.fun ** 2))), n=len(profiles))


def radial_excess(gray, u, v, rmax=30, base_r=(36, 48)):
    """the observed excess profile of a glint: mean brightness in 1 px rings minus the median of a far ring."""
    g = np.asarray(gray, np.float32)
    H, W = g.shape
    x0, x1 = max(0, int(u) - base_r[1] - 1), min(W, int(u) + base_r[1] + 2)
    y0, y1 = max(0, int(v) - base_r[1] - 1), min(H, int(v) + base_r[1] + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(xx - u, yy - v); sub = g[y0:y1, x0:x1]
    base = float(np.median(sub[(r >= base_r[0]) & (r < base_r[1])]))
    rs = np.arange(0, rmax + 1.0)
    e = np.array([np.mean(sub[(r >= a - 0.5) & (r < a + 0.5)]) - base if ((r >= a - 0.5) & (r < a + 0.5)).any() else np.nan
                  for a in rs])
    ok = np.isfinite(e)
    return rs[ok], e[ok], float(np.nanmax(e))


def fit_halo(observations: dict, frames: dict, level=3.0) -> dict:
    """per-session halo from the observed main glints. frames: {(clip, frame): gray}."""
    prof = []
    for f in observations["frames"]:
        g = frames.get((f["clip"], f["frame"]))
        if g is None or not f.get("use", True):
            continue
        for side in ("nasal", "temporal"):
            gl = f["glints"].get(side)
            if gl and gl["peak"] < 255:                 # saturated glints have no measurable peak
                r, e, pk = radial_excess(g, gl["u"], gl["v"])
                prof.append((r, e, pk))
    return fit_halo_profiles(prof, level) if prof else dict(DEFAULT_HALO, n=0)


def halo_radius(peak, halo) -> float:
    """distance (px) where the glint's excess falls to halo['level'] grey levels (0 if the peak is below it)."""
    lvl = halo.get("level", 3.0)
    if peak <= lvl:
        return 0.0
    f = lambda r: halo_profile(r, peak, halo) - lvl
    hi = 1.0
    while f(hi) > 0 and hi < 1e4:
        hi *= 2
    return float(brentq(f, 0.0, hi))


def glint_peak(g, p1_peak):
    """the measured peak for a visible glint, else rel x the session's P1 peak."""
    pk = g.get("peak")
    return float(pk) if pk is not None and np.isfinite(pk) else float(g.get("rel", 1.0)) * float(p1_peak)


def glint_mask(shape, glints, halo, p1_peak) -> np.ndarray:
    """uint8 mask (255 = glint) of filled discs of halo_radius(peak) around each predicted glint."""
    m = np.zeros(shape[:2], np.uint8)
    for g in glints or []:
        if not (np.isfinite(g.get("u", np.nan)) and np.isfinite(g.get("v", np.nan))):
            continue
        rad = halo_radius(glint_peak(g, p1_peak), halo)
        if rad > 0:
            cv2.circle(m, (int(round(g["u"])), int(round(g["v"]))), int(np.ceil(rad)), 255, -1)
    return m


def edge_crossing(glints, halo, ellipse, band_px=6, p1_peak=255.0) -> list[float]:
    """frame angles (deg, 1 deg steps; 0 = image right, 90 = down) of the pupil edge where a predicted glint disc
    comes within band_px of the edge."""
    (cx, cy), (A, B), ang = ellipse
    t = np.radians(np.arange(0, 360, 1.0))
    a, b, ph = A / 2, B / 2, np.radians(ang)
    # boundary point at each POLAR angle t about the centre (ellipse in its own frame)
    ct, st = np.cos(t - ph), np.sin(t - ph)
    rr = 1 / np.sqrt((ct / a) ** 2 + (st / b) ** 2)
    ex, ey = cx + rr * np.cos(t), cy + rr * np.sin(t)
    flag = np.zeros(t.size, bool)
    for g in glints or []:
        rad = halo_radius(glint_peak(g, p1_peak), halo)
        flag |= np.hypot(ex - g["u"], ey - g["v"]) <= rad + band_px
    return [float(x) for x in np.degrees(t[flag])]
