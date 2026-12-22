"""Lid-border guard (2026-12-22): lid_two_lines.two_lines sometimes returns a line INSIDE the lash band, 100-130 px above the real
border, on frames where the lid sits at its normal height (seen on BN L Scratch f95-f103, f130, f350, f1610 - the apparent
'wide-open' epochs of v4/v5 were this failure). Guard: when the detected border at the pupil column lies above the limbus top
(cy - 391 px) by more than 20 px, re-search with the same score map and Viterbi path in the band from 30 px below the detected
line down to 10 px above the pupil top (following the arch), and take the lower line when its mean score is >= 0.5 x the
original's. Returns (border callable, info)."""
import sys, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import lid_two_lines as LT
R_LIMBUS = 391.0
def border(g, p=None):
    p = p if p is not None else LT.pupil(g)
    if p is None: return None, dict(ok=False)
    D = LT.two_lines(g, p)
    if D["border"] is None: return None, dict(ok=False)
    b = D["border"]; cx, cy, r = p; info = dict(ok=True, fixed=False, orig_at_pupil=float(b(cx)))
    if b(cx) > cy - R_LIMBUS - 20: return b, info
    M, _ = LT.maps(g); xs = np.clip(np.linspace(cx - 1.3 * R_LIMBUS, cx + 1.3 * R_LIMBUS, 61), 0, g.shape[1] - 1)
    y0 = b(xs); arch = LT.A_ARCH * (xs - cx) ** 2; lo = y0 + 30; hi = np.maximum(np.minimum(cy - r - 10 + arch, y0 + 220), lo + 10)
    _, s0 = LT.viterbi(M, xs, y0 - 6, y0 + 6)
    # the band's top edge sits inside the lash band (dark lash crossings score there): walk the band top down in 20 px steps
    # until the best path is an INTERIOR line (median offset from the band top > 12 px), i.e. a real dark line below the lashes
    y1, s1 = LT.viterbi(M, xs, lo, hi); step = 0
    while np.median(y1 - lo) <= 12 and step < 8 and np.all(hi - (lo + 20) > 10):
        lo = lo + 20; y1, s1 = LT.viterbi(M, xs, lo, hi); step += 1
    info.update(score_orig=float(s0), score_lower=float(s1), band_steps=step)
    if s1 >= 0.5 * s0:
        c = np.polyfit(xs, y1, 2); info.update(fixed=True, new_at_pupil=float(np.polyval(c, cx))); return np.poly1d(c), info
    return b, info

def track(g, prev_y_of_x, p, band=25):
    """temporal continuation: the border as the best smooth dark line within +-band px of the previous frame's border (the
    same score map / Viterbi as lid_two_lines), quadratic fit. Use from a trusted frame onward when the lid moves slowly."""
    cx = p[0]; M, _ = LT.maps(g); xs = np.clip(np.linspace(cx - 1.3 * R_LIMBUS, cx + 1.3 * R_LIMBUS, 61), 0, g.shape[1] - 1)
    ref = prev_y_of_x(xs); y1, s1 = LT.viterbi(M, xs, ref - band, ref + band); return np.poly1d(np.polyfit(xs, y1, 2)), float(s1)
