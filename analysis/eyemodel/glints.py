"""Observed corneal glints in a frame (Plan 2, Task 3).

Main glints = blobs whose peak is >= glint_th (the GUI's glare threshold) ON THE CORNEA: within 0.95 limbus radii of
the limbus centre when the limbus is given, else within max_dist pupil radii of the pupil centre (bright lid / sclera
reflections lie outside: BN f531's largest blob is one); the brightest-and-largest one on each side of the pupil centre
is the nasal / temporal main glint. Every other blob with a peak >= small_th within extra_dist pupil radii is an
`extra` (baby-glint candidate). A dim blob
(small_th <= peak < glint_th) is never a main glint.

Sides (mirrored frames, image left = the subject's left): LEFT eye nasal = image RIGHT (u > cx); RIGHT eye nasal =
image left.
"""
from __future__ import annotations

import cv2
import numpy as np


def _blobs(gray, th, cx, cy, maxd):
    _, m = cv2.threshold(gray, th - 1, 255, cv2.THRESH_BINARY)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i) if st[i, cv2.CC_STAT_AREA] < 4000 else (None, None)
        if ys is None:
            continue
        w = gray[ys, xs].astype(np.float64)
        u = float((xs * w).sum() / w.sum()); v = float((ys * w).sum() / w.sum())
        if np.hypot(u - cx, v - cy) > maxd:
            continue
        out.append(dict(u=u, v=v, area=int(st[i, cv2.CC_STAT_AREA]), peak=int(w.max())))
    return out


MAX_DV = 0.8     # main glints lie within 0.8 pupil radii of the pupil centre's height (rim LEDs at eye level)


def detect_glints(gray, cx, cy, Rr, glint_th=200, small_th=150, eye="LEFT", max_dist=1.8, limbus=None,
                  extra_dist=3.0, max_dv=MAX_DV) -> dict:
    """{'nasal': {u,v,area,peak} | None, 'temporal': ... | None, 'extra': [...]} (frame pixels)."""
    gray = np.asarray(gray)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    # small_th components; each is "main-capable" if its peak reaches glint_th and it lies on the cornea
    allb = _blobs(gray, small_th, cx, cy, extra_dist * Rr)
    if limbus is not None and limbus[0] is not None and np.isfinite(limbus[0]):
        on_cornea = lambda b: np.hypot(b["u"] - limbus[0], b["v"] - limbus[1]) <= 0.95 * limbus[2]
    else:
        on_cornea = lambda b: np.hypot(b["u"] - cx, b["v"] - cy) <= max_dist * Rr
    main = [b for b in allb if b["peak"] >= glint_th and on_cornea(b) and abs(b["v"] - cy) <= max_dv * Rr]
    nasal_right = (eye.upper() == "LEFT")
    best = {"nasal": None, "temporal": None}
    for b in main:
        right = b["u"] > cx
        side = "nasal" if right == nasal_right else "temporal"
        cur = best[side]
        if cur is None or (b["area"] * b["peak"]) > (cur["area"] * cur["peak"]):
            best[side] = b
    chosen = {id(b) for b in best.values() if b is not None}
    extra = [b for b in allb if id(b) not in chosen]
    return dict(nasal=best["nasal"], temporal=best["temporal"], extra=extra)
