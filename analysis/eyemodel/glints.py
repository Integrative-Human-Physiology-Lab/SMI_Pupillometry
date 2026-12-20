"""Observed corneal glints in a frame (Plan 2, Task 3).

Main glints = blobs whose peak is >= glint_th (the GUI's glare threshold), within max_dist pupil radii of the pupil
centre; the brightest-and-largest one on each side of the pupil centre is the nasal / temporal main glint. Every
other blob with a peak >= small_th within the same distance is an `extra` (baby-glint candidate). A dim blob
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


def detect_glints(gray, cx, cy, Rr, glint_th=200, small_th=150, eye="LEFT", max_dist=3.0) -> dict:
    """{'nasal': {u,v,area,peak} | None, 'temporal': ... | None, 'extra': [...]} (frame pixels)."""
    gray = np.asarray(gray)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    maxd = max_dist * Rr
    # small_th components; each is "main-capable" if its peak reaches glint_th
    allb = _blobs(gray, small_th, cx, cy, maxd)
    main = [b for b in allb if b["peak"] >= glint_th]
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
