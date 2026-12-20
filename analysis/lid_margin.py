"""lid_margin.py -- upper-eyelid MARGIN detector + tracker (2026-12-19 night).

Target (from Valentin's hand-drawn lids, 34 frames): the LOWER edge of the upper lid, i.e. where the dark lid margin /
lash shadow band meets the brighter iris or sclera below it. Where the lid crosses the pupil the line continues across
it. The existing modes miss it: He's lid takes the strongest edge (the TOP of the dark band, ~10 px too high); the
'slit' lash-base walk wanders (median error 55 px on the benchmark).

Detector, per frame:
  1. region: columns cx +- 2.3 Rp, rows from 3.2 Rp above the pupil centre down to the pupil centre;
  2. vertical gradient of the smoothed image, + = getting brighter downward (dark band above, bright tissue below);
  3. per column, candidate rows = local maxima of that gradient, outside the pupil disc and away from glints, that
     have a DARK band above them (darker than the eyeball level) and brighter tissue below; the LOWEST such
     candidate is the margin for that column (the top of the band also has a strong edge, but it is higher);
  4. robust parabola (RANSAC with the anatomical curvature / tilt prior) through the column points.
Tracker: with the previous frame's lid, candidates are only searched within +-band px of it, and the coefficients are
smoothed; if too few columns support the fit (blink, occlusion) the previous lid is held and the frame is flagged.
"""
import numpy as np, cv2

def _ransac_parabola(xs, ys, cx, amax=0.004, smax=0.45, thr=5.0, n=300, seed=0):
    """vectorized (2026-12-19 night): the same samples in the same order, the same priors, the first sample with the
    most inliers wins (as the loop's strict '>' did)."""
    xs = np.asarray(xs, float); ys = np.asarray(ys, float); N = len(xs)
    if N < 12: return None, 0
    rng = np.random.default_rng(seed); idx = np.array([rng.choice(N, 3, replace=False) for _ in range(n)])
    X = xs[idx]; Y = ys[idx]
    okp = np.ptp(X, 1) >= 20
    V = np.stack([X * X, X, np.ones_like(X)], 2); C = np.zeros((n, 3))
    okd = okp & (np.abs(np.linalg.det(V)) > 1e-9)
    if okd.any(): C[okd] = np.linalg.solve(V[okd], Y[okd][..., None])[..., 0]
    good = okd & (C[:, 0] >= -0.0005) & (C[:, 0] <= amax) & (np.abs(2 * C[:, 0] * cx + C[:, 1]) <= smax)
    if not good.any(): return None, 0
    Cg = C[good]; R = np.abs(Cg[:, 0:1] * xs[None, :] ** 2 + Cg[:, 1:2] * xs[None, :] + Cg[:, 2:3] - ys[None, :]) < thr
    cnt = R.sum(1); k = int(np.argmax(cnt)); bc = int(cnt[k])
    if bc < 10: return None, bc
    best = R[k]; c = np.polyfit(xs[best], ys[best], 2)
    if c[0] < -0.0005 or c[0] > amax:
        c = np.r_[0.0, np.polyfit(xs[best], ys[best], 1)]
    return c, bc

def eyeball_level(g, cx, cy, Rr):
    H, W = g.shape
    L = g[max(0, int(cy - 25)):int(cy + 25), max(0, int(cx - 1.45 * Rr)):max(0, int(cx - 1.12 * Rr))]
    R = g[max(0, int(cy - 25)):int(cy + 25), min(W, int(cx + 1.12 * Rr)):min(W, int(cx + 1.45 * Rr))]
    v = np.concatenate([L.ravel(), R.ravel()])
    return float(np.median(v)) if v.size else float(np.median(g))

def margin_points(gray, cx, cy, Rr, prev=None, band=25, glint_th=200, sigma=2.0, step=2, dark_frac=0.85, min_grad=6.0):
    """column points of the lid margin. prev = previous lid coefficients (search only near it)."""
    H, W = gray.shape
    x0 = max(0, int(cx - 2.3 * Rr)); x1 = min(W, int(cx + 2.3 * Rr))
    y0 = max(0, int(cy - 3.2 * Rr)); y1 = max(y0 + 10, int(cy))
    sub = cv2.GaussianBlur(gray[y0:y1, x0:x1].astype(np.float32), (0, 0), sigma)
    gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=5) / 48.0          # ~ grey levels per px
    glint = cv2.dilate((gray[y0:y1, x0:x1] > glint_th).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    eb = eyeball_level(cv2.GaussianBlur(gray, (5, 5), 0), cx, cy, Rr)
    hh = sub.shape[0]; xs = []; ys = []
    for j in range(0, sub.shape[1], step):
        X = x0 + j; col = gy[:, j]
        dx = X - cx; inside = abs(dx) < 1.04 * Rr
        ytop = cy - np.sqrt(max(0.0, (1.04 * Rr) ** 2 - dx * dx)) if inside else 1e9   # pupil top at this column
        lo, hi = 3, hh - 3
        if prev is not None:
            yp = np.polyval(prev, X) - y0; lo = max(lo, int(yp - band)); hi = min(hi, int(yp + band))
            if hi <= lo: continue
        c = col[lo:hi]
        if c.size < 3: continue
        pk = np.where((c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:]) & (c[1:-1] > min_grad))[0] + 1 + lo
        best = None
        for r in pk[::-1]:                                          # lowest first
            Y = y0 + r
            if Y > ytop - 3: continue                               # not inside / on the pupil
            if glint[r, j]: continue
            above = sub[max(0, r - 10):max(1, r - 2), j].mean(); below = sub[r + 2:min(hh, r + 10), j].mean()
            if above < dark_frac * eb and below - above > 8:
                best = Y; break
        if best is not None: xs.append(X); ys.append(best)
    return np.array(xs, float), np.array(ys, float)

def detect(gray, cx, cy, Rr, prev=None, **kw):
    xs, ys = margin_points(gray, cx, cy, Rr, prev=prev, **kw)
    c, n = _ransac_parabola(xs, ys, cx)
    return c, n, (xs, ys)

class LidTracker:
    """frame-to-frame: search near the previous lid; smooth coefficients (EMA); hold + flag when support is weak."""
    def __init__(self, alpha=0.6, band=25, min_support=12):
        self.prev = None; self.alpha = alpha; self.band = band; self.min_support = min_support; self.lost = 0
    def update(self, gray, cx, cy, Rr):
        c, n, pts = detect(gray, cx, cy, Rr, prev=self.prev, band=self.band)
        if c is None or n < self.min_support:
            if self.prev is not None and self.lost < 10:             # hold through a brief loss (blink)
                c2, n2, _ = detect(gray, cx, cy, Rr, prev=None)       # try a fresh, unconstrained detection
                if c2 is not None and n2 >= 2 * self.min_support: self.prev = c2; self.lost = 0; return c2, False
                self.lost += 1; return self.prev, True
            c, n, pts = detect(gray, cx, cy, Rr, prev=None)
            if c is None: self.prev = None; return None, True
        if self.prev is not None:
            c = self.alpha * c + (1 - self.alpha) * self.prev
        self.prev = c; self.lost = 0
        return c, False

def refine_valley(gray, c0, cx, cy, Rr, up=8, down=40, glint_th=200, sigma=3.0, step=2, min_depth=5.0):
    """Valentin traces the dark lid-MARGIN LINE. Starting from a coarse lid c0 (e.g. He's strongest edge = top of the
    dark band), per column take the darkest row of the band just below it (a valley in smoothed intensity), then a
    robust parabola through those points. Returns (coeffs, support)."""
    if c0 is None: return None, 0
    H, W = gray.shape
    x0 = max(0, int(cx - 2.3 * Rr)); x1 = min(W, int(cx + 2.3 * Rr))
    sm = cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32)
    glint = cv2.dilate((gray > glint_th).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    xs = []; ys = []
    for X in range(x0, x1, step):
        yc = int(round(np.polyval(c0, X)))
        dx = X - cx; ytop = cy - np.sqrt(max(0.0, (1.04 * Rr) ** 2 - dx * dx)) if abs(dx) < 1.04 * Rr else 1e9
        a = max(0, yc - up); b = min(H - 1, yc + down, int(ytop) - 3)
        if b - a < 6: continue
        col = sm[a:b, X]; k = int(np.argmin(col)); Y = a + k
        if glint[Y, X]: continue
        ref = np.r_[sm[max(0, Y - 25):max(1, Y - 12), X], sm[min(H - 1, Y + 12):min(H, Y + 25), X]]
        if ref.size and ref.mean() - col[k] >= min_depth: xs.append(X); ys.append(Y)
    return _ransac_parabola(np.array(xs, float), np.array(ys, float), cx)

class ValleyTracker:
    """Track the dark lid-margin line frame to frame. Coarse start = previous tracked lid (search +-win px around it);
    if that has too little support, re-acquire from the frame's He lid (c_he). Coefficients smoothed (EMA); a brief
    loss (blink) holds the last lid and is flagged."""
    def __init__(self, alpha=0.6, win=15, min_support=15, hold=8):
        self.prev = None; self.alpha = alpha; self.win = win; self.min_support = min_support; self.hold = hold; self.lost = 0
    def update(self, gray, cx, cy, Rr, c_he=None):
        c = None; n = 0
        if self.prev is not None:
            c, n = refine_valley(gray, self.prev, cx, cy, Rr, up=self.win, down=self.win)
        if c is None or n < self.min_support:
            c2, n2 = refine_valley(gray, c_he, cx, cy, Rr) if c_he is not None else (None, 0)
            if c2 is not None and n2 >= self.min_support: c, n = c2, n2
            elif self.prev is not None and self.lost < self.hold:
                self.lost += 1; return self.prev, True
            else:
                self.prev = None; self.lost = 0; return None, True
        if self.prev is not None and n >= self.min_support:
            c = self.alpha * c + (1 - self.alpha) * self.prev
        self.prev = c; self.lost = 0
        return c, False

class LidFilter:
    """Per-frame measurement = refine_valley(He lid) (single frame, most accurate); temporal FILTER on top:
    a new measurement within `gate` px (at the pupil centre) of the current lid is blended in (EMA); an isolated jump
    is rejected (hold, flagged); a jump that persists for `confirm` frames is accepted (the lid really moved, e.g.
    blink / squint). No measurement: hold up to `hold` frames, flagged."""
    def __init__(self, alpha=0.6, gate=10.0, confirm=3, hold=8, min_support=15):
        self.cur = None; self.alpha = alpha; self.gate = gate; self.confirm = confirm; self.hold = hold
        self.min_support = min_support; self.pend = []; self.miss = 0
    def update(self, gray, cx, cy, Rr, c_he):
        m, n = refine_valley(gray, c_he, cx, cy, Rr) if c_he is not None else (None, 0)
        if m is None or n < self.min_support:
            self.miss += 1
            if self.cur is not None and self.miss <= self.hold: return self.cur, True
            self.cur = None; return None, True
        self.miss = 0
        if self.cur is None: self.cur = m; self.pend = []; return m, False
        d = abs(np.polyval(m, cx) - np.polyval(self.cur, cx))
        if d <= self.gate:
            self.cur = self.alpha * m + (1 - self.alpha) * self.cur; self.pend = []; return self.cur, False
        self.pend.append(m)
        if len(self.pend) >= self.confirm and np.ptp([np.polyval(p, cx) for p in self.pend[-self.confirm:]]) <= self.gate:
            self.cur = self.pend[-1]; self.pend = []; return self.cur, False
        return self.cur, True

def pupil_cut(pts, cx, cy, Rr, min_deficit=4.0, min_pts=15):
    """Second lid cue for a lid CROSSING the pupil: the pupil outline is cut flat on top. Fit a circle to the lower half
    of the boundary (the upper lid never reaches it), then boundary points in the upper half lying > min_deficit px
    inside that circle follow the lid edge; a robust line through them = the lid over the pupil. Returns (coeffs, n)
    as a degree-2 polynomial (a = 0), or (None, n). Caveat: a genuine pupil flattening > min_deficit would also be
    read as lid; real shape changes here are ~1-2 px."""
    P = np.asarray(pts, float)
    if len(P) < 40: return None, 0
    low = P[P[:, 1] > cy + 0.1 * Rr]
    if len(low) < 20: return None, 0
    A = np.c_[2 * low[:, 0], 2 * low[:, 1], np.ones(len(low))]
    (a, b, c), *_ = np.linalg.lstsq(A, (low ** 2).sum(1), rcond=None); R = np.sqrt(c + a * a + b * b)
    up = P[P[:, 1] < b - 0.3 * R]
    if len(up) < min_pts: return None, 0
    deficit = R - np.hypot(up[:, 0] - a, up[:, 1] - b)
    cut = up[deficit > min_deficit]
    if len(cut) < min_pts or np.ptp(cut[:, 0]) < 0.4 * R: return None, len(cut)
    best = None; bc = 0; rng = np.random.default_rng(0)
    for _ in range(200):
        i = rng.choice(len(cut), 2, replace=False)
        if abs(cut[i[0], 0] - cut[i[1], 0]) < 10: continue
        m = np.polyfit(cut[i, 0], cut[i, 1], 1)
        if abs(m[0]) > 0.45: continue
        inl = np.abs(np.polyval(m, cut[:, 0]) - cut[:, 1]) < 4
        if inl.sum() > bc: bc = int(inl.sum()); best = inl
    if best is None or bc < min_pts: return None, bc
    m = np.polyfit(cut[best, 0], cut[best, 1], 1)
    return np.r_[0.0, m], bc

def combine(c_margin, c_cut, cx, half_width=None):
    """the lid is the LOWER of the two cues at the pupil centre (larger y), when the pupil-cut cue exists.
    half_width (2026-12-20): instead of swapping in the straight cut line (it tilts and runs off across the whole eye;
    when the lid only grazes the pupil the cue flickers on/off and the line jumped ~45 px between frames, BN 07-06
    L Scratch f529-532), SHIFT the curved margin line down by the median gap to the cut line over cx +- half_width."""
    if c_cut is None: return c_margin
    if c_margin is None: return c_cut
    if half_width is None:
        return c_cut if np.polyval(c_cut, cx) > np.polyval(c_margin, cx) else c_margin
    xs = np.linspace(cx - half_width, cx + half_width, 21)
    d = float(np.median(np.polyval(c_cut, xs) - np.polyval(c_margin, xs)))
    if d <= 0: return c_margin
    c = np.array(c_margin, float).copy(); c[-1] += d; return c
