"""Standalone per-frame TWO-LINE upper-lid detector (any clip, full video frame): LASH LINE (anterior lip edge) and LID BORDER
(posterior edge on the eyeball), same score and logic as blink_lids2.py, without needing a blink-window prior:
  pupil = largest dark blob (s92 method); fissure columns cx +- 1.3 R (R = 391 px limbus, same goggles/camera);
  line 1 = column-wise smooth path (offset-change penalty) over the dark-line score (vertical black-hat + bright skin above)
  inside an ARCH band above the pupil: ref(x) = cy - R + a (x - cx)^2 (a = median BN open-lid curvature 0.0009/px),
  offsets -0.55 R .. +0.75 R (from well above the limbus top to just above the pupil);
  line 2 = distinct (vertically non-max-suppressed) line 20-110 px above / below, accepted at >= 55 % of line 1's score,
  never one that follows the upper limbus arc (that band is also down-weighted x0.2 in the score map) or the upper pupil
  arc (BN R Scratch f664: the 'border' had run onto the pupil edge 80 px below the real border);
  upper = LASH, lower = BORDER; one line only -> BORDER (the dark line touching the eye); the lash line estimated at the BN
  median separation (66 px). Quadratic fits.
detect(gray) -> dict(border=coef, lash=coef, border_meas=bool, lash_meas=bool, pupil=(cx,cy,r))"""
import numpy as np, cv2
from scipy.interpolate import CubicSpline
R = 391.0; SEP = 66.0; A_ARCH = 0.0009
def pupil(g, min_area=2000):
    """largest dark blob (s92 method) -> (cx, cy, r), or None when there is no pupil (closed lid)"""
    m = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); cols = np.where(g.max(0) > 40)[0]
    if len(cols) < 100: return None
    m[:, :cols[0] + 20] = 0; m[:, cols[-1] - 20:] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + np.argmax(st[1:, 4]); return (cen[k][0], cen[k][1], np.sqrt(st[k, 4] / np.pi)) if st[k, 4] >= min_area else None
def maps(g):
    L = np.log(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0) + 12.0)
    bh = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((45, 1), np.uint8)) - L, (0, 0), 1.5)
    k = np.zeros((33, 1), np.float32); k[:13] = 1 / 13; k[-13:] = -1 / 13
    sk = np.clip(cv2.filter2D(L, -1, k, anchor=(0, 16)), 0, None)
    # capped robust normalisation: in a flat frame the 95th percentile is noise and a line's score explodes, so the smoothness
    # penalty no longer stops the path from jumping between two equal lines
    return np.minimum(bh / (np.percentile(bh, 99) + 1e-6), 1.5) + np.minimum(sk / (np.percentile(sk, 99) + 1e-6), 1.5), L
def viterbi(M, xs, lo, hi, step=2.0, lam=1 / 8.0):
    offs = np.arange(0, (hi - lo).max() + step, step); n = len(offs); T = len(xs); S = np.full((T, n), -1e3)
    for k, X in enumerate(xs):
        Y = lo[k] + offs; ok = (Y <= hi[k]) & (Y >= 0) & (Y < M.shape[0]); xi = int(np.clip(X, 0, M.shape[1] - 1)); S[k, ok] = M[Y[ok].astype(int), xi]
    acc = S[0].copy(); bp = np.zeros((T, n), int); pen = lam * np.abs(offs[:, None] - offs[None, :])
    for k in range(1, T): m = acc[None, :] - pen; bp[k] = m.argmax(1); acc = S[k] + m.max(1)
    j = int(acc.argmax()); path = [j]
    for k in range(T - 1, 0, -1): j = bp[k][j]; path.append(j)
    path = path[::-1]; y = np.array([lo[k] + offs[path[k]] for k in range(T)]); return y, float(np.mean([S[k, path[k]] for k in range(T)]))
def detect(g, pup=None):
    cx, cy, r = pup if pup is not None else pupil(g); M, L = maps(g)
    # f664 guard: the dark iris-top (limbus) arc must never be taken as the lid border -> down-weight a +-10 px band about the
    # upper limbus circle (a real lid crossing the limbus intersects the band only over a short span)
    Y, X = np.mgrid[0:M.shape[0], 0:M.shape[1]]; band = (np.abs(np.hypot(X - cx, Y - cy) - R) < 10) & (Y < cy); M = np.where(band, 0.2 * M, M)
    xs = np.clip(np.linspace(cx - 1.3 * R, cx + 1.3 * R, 61), 0, g.shape[1] - 1)
    ref = cy - R + A_ARCH * (xs - cx) ** 2; y1, s1 = viterbi(M, xs, ref - 0.55 * R, np.minimum(ref + 0.75 * R, cy - r - 5 + A_ARCH * (xs - cx) ** 2))
    P = np.where(M >= cv2.dilate(M, np.ones((9, 1), np.uint8)) - 1e-6, M, 0.3 * M)
    # the second line stays above the PUPIL top (-8 px): on BN R Scratch f664 it ran onto the pupil edge 80 px below the border
    ptop = np.where(np.abs(xs - cx) < r, cy - np.sqrt(np.maximum(r ** 2 - (xs - cx) ** 2, 0)) - 8, 1e9)
    ya, sa = viterbi(P, xs, y1 - 110, y1 - 20); yb, sb = viterbi(P, xs, y1 + 20, y1 + 110)   # no hard pupil-top limit: on half-open
    # frames (BN R Scratch f126) the real border lies below the pupil top; only a line FOLLOWING the pupil arc is rejected
    def on_limbus(y):   # follows the upper limbus arc over the central columns (f664)
        c = np.abs(xs - cx) < 0.6 * R; lt = cy - np.sqrt(np.maximum(R ** 2 - (xs[c] - cx) ** 2, 0)); return np.median(np.abs(y[c] - lt)) < 12
    def on_pupil(y):
        c = np.abs(xs - cx) < 0.6 * r; pt = cy - np.sqrt(np.maximum(r ** 2 - (xs[c] - cx) ** 2, 0)); return np.median(np.abs(y[c] - pt)) < 12
    if on_limbus(yb) or on_pupil(yb): sb = -1e9
    if on_limbus(ya): sa = -1e9
    s2, y2, side = max((sa, ya, "above"), (sb, yb, "below"), key=lambda t: t[0])
    if s2 >= 0.55 * s1:
        lash, border = (y2, y1) if side == "above" else (y1, y2); lm = bm = True
    else:
        mid = range(25, 36); dif = []; pu = []
        for k in mid:
            xi = int(xs[k]); yy = int(y1[k])
            if yy - 40 < 0 or yy + 40 >= L.shape[0]: continue
            dif.append(L[yy - 40:yy - 10, xi].mean() - L[yy + 10:yy + 40, xi].mean()); pu.append(g[yy + 5:yy + 25, xi].mean())
        # a single line is the BORDER (the dark line touching the eye); the brightness test (skin above vs eye below) failed in
        # NIR where the sclera is as bright as the skin (synthetic f664 case), so it no longer decides
        border, lash, bm, lm = y1, y1 - SEP, True, False
    return dict(border=np.polyfit(xs, border, 2), lash=np.polyfit(xs, lash, 2), border_meas=bm, lash_meas=lm, pupil=(cx, cy, r), xs=xs)


# ---------------- Task 1 API ----------------
def clean_clicks(P, max_back=30.0):
    """GUI clicks in CLICK ORDER; drop a click whose x reverses by more than max_back px from the last kept click (a back-turning
    stray click bends the spline into an S, e.g. BN R Scratch f138's last click). Returns (kept clicks, dropped indices)."""
    P = np.asarray(P, float).reshape(-1, 2); keep = [0]; dropped = []
    for k in range(1, len(P)):
        if P[k, 0] < P[keep[-1], 0] - max_back: dropped.append(k)
        else: keep.append(k)
    return P[keep], dropped

def gui_curve(P, max_slope=1.5):
    """exactly the GUI's LidCurve (iris_inspect_qt.py, f9093f8): clicks sorted by x (< 0.5 px apart averaged), 3 x -> not-a-knot,
    >= 4 natural cubic spline, 2 -> line; outside the span the end tangent, slope clamped +-1.5. Returns y(x)."""
    P = np.asarray(P, float); P = P[np.argsort(P[:, 0], kind="stable")]; gx, gy = [], []
    for x, y in P:
        if gx and x - gx[-1][-1] < 0.5: gx[-1].append(x); gy[-1].append(y)
        else: gx.append([x]); gy.append([y])
    X = np.array([np.mean(v) for v in gx]); Y = np.array([np.mean(v) for v in gy])
    if len(X) == 2: f = lambda u: np.interp(u, X, Y); m0 = m1 = (Y[1] - Y[0]) / (X[1] - X[0])
    else:
        cs = CubicSpline(X, Y, bc_type="not-a-knot" if len(X) == 3 else "natural"); f = cs; d = cs.derivative(); m0, m1 = float(d(X[0])), float(d(X[-1]))
    m0, m1 = np.clip(m0, -max_slope, max_slope), np.clip(m1, -max_slope, max_slope)
    return lambda u: np.where(np.asarray(u) < X[0], Y[0] + m0 * (np.asarray(u) - X[0]), np.where(np.asarray(u) > X[-1], Y[-1] + m1 * (np.asarray(u) - X[-1]), f(np.clip(u, X[0], X[-1]))))

def two_lines(frame_gray, pupil_xyr=None, prev=None):
    """-> {"lash": y(x)|None, "border": y(x)|None, "measured": {"lash": bool, "border": bool}, "conf": str, "pupil": (cx,cy,r)|None}
    CLOSED (no pupil blob >= 2000 px) -> both None. prev is accepted for the API (temporal prior; unused for open frames)."""
    g = frame_gray if frame_gray.ndim == 2 else cv2.cvtColor(frame_gray, cv2.COLOR_BGR2GRAY)
    p = pupil_xyr if pupil_xyr is not None else pupil(g)
    if p is None: return dict(lash=None, border=None, measured=dict(lash=False, border=False), conf="CLOSED", pupil=None)
    D = detect(g, p)
    conf = "HIGH" if (D["border_meas"] and D["lash_meas"]) else "MEDIUM"
    return dict(lash=np.poly1d(D["lash"]), border=np.poly1d(D["border"]), measured=dict(lash=D["lash_meas"], border=D["border_meas"]), conf=conf, pupil=p, xs=D["xs"])
