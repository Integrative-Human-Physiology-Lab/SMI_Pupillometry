"""Lash polylines on one real BN frame, ordered from the ROOT. Ridge detection as strands3.py v8 (log image, Sato dark ridges
sigma 1-8, 92nd percentile, skeleton pieces >= 10 px, glint / pupil masks), then: each junction-free piece is walked end to end
(curly lashes fold back, so no principal-axis ordering), a lash starts at a piece with an end within ROOT_TOL px of the
model LASH LINE (projection of the anterior lid-margin edge A = border on the globe + 1.36 mm along the outward normal,
LidMarginStrip.cs), and is extended greedily by the piece whose nearer end is <= 15 px from its free end with a turn <= 35 deg."""
import numpy as np, cv2
from skimage.filters import sato
from skimage.morphology import skeletonize
import geom_bn as G
ROOT_TOL = 45.0
class BorderFn:
    """lid border as a sampled contour (picture px), linear inside, end-slope extrapolation outside (as the lash job's contour)"""
    def __init__(self, X, Y): o = np.argsort(X); self.X = np.asarray(X, float)[o]; self.Y = np.asarray(Y, float)[o]
    def __call__(self, x):
        x = np.asarray(x, float); y = np.interp(x, self.X, self.Y); m0 = (self.Y[1] - self.Y[0]) / (self.X[1] - self.X[0]); m1 = (self.Y[-1] - self.Y[-2]) / (self.X[-1] - self.X[-2])
        return np.where(x < self.X[0], self.Y[0] + m0 * (x - self.X[0]), np.where(x > self.X[-1], self.Y[-1] + m1 * (x - self.X[-1]), y))
def bord(b, x): return b(x) if callable(b) else np.polyval(b, x)
def bord_slope(b, x): return (bord(b, np.asarray(x, float) + 1.0) - bord(b, np.asarray(x, float) - 1.0)) / 2.0
def logimg(g): return np.log(g.astype(np.float32) + 12.0)
def lash_line(border_coef, xs, gaze=(0, 0)):
    """model lash line (projected anterior margin edge) at columns xs from the border polynomial; returns y(xs), A (3D), P (3D)"""
    yb = bord(border_coef, xs); P, n = G.globe_hit(xs, yb, gaze); A = P + G.THICK * n; q, _ = G.proj(A)
    yl = np.interp(xs, q[:, 0], q[:, 1]) if np.all(np.diff(q[:, 0]) > 0) else q[:, 1]
    return yl, A, P
def walk(piece):
    """order a junction-free 8-connected pixel set from one end to the other"""
    S = {tuple(p) for p in piece}; nb = lambda p: [(p[0] + dx, p[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (p[0] + dx, p[1] + dy) in S]
    ends = [p for p in S if len(nb(p)) <= 1]; start = ends[0] if ends else next(iter(S)); path = [start]; seen = {start}
    while True:
        cand = [q for q in nb(path[-1]) if q not in seen]
        if not cand: break
        cand.sort(key=lambda q: abs(q[0] - path[-1][0]) + abs(q[1] - path[-1][1])); path.append(cand[0]); seen.add(cand[0])
    return np.array(path, float)
def detect(g, border_coef, pupil_xyr, R_limbus=391.0, xr=1.35, pct=89, below=0.5, root_tol=None, min_len=25):
    root_tol = ROOT_TOL if root_tol is None else root_tol
    H, W = g.shape; cx, cy, rp = pupil_xyr; Y, X = np.mgrid[0:H, 0:W]; rr = np.hypot(X - cx, Y - cy); xs = np.arange(W)
    yl, _, _ = lash_line(border_coef, xs.astype(float)); border = bord(border_coef, xs)
    gl = (g > 230) | (cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 35)
    mask = (cv2.dilate(gl.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) | (rr < rp + 14)
    region = (Y > yl[None, :] - 6.0 * 68.9) & (Y < border[None, :] + below * R_limbus) & (np.abs(X - cx) < xr * R_limbus)
    L = logimg(g); L = (L - L.min()) / (L.max() - L.min()); SIG = (1, 2, 3, 4, 6, 8)
    S = np.stack([sato(L, sigmas=[s], black_ridges=True) for s in SIG]); Sm = S.max(0); thr = np.percentile(Sm[region & ~mask], pct)
    dark = (Sm > thr) & region & ~mask; sk = skeletonize(dark).astype(np.uint8)
    nbc = (cv2.filter2D(sk, -1, np.ones((3, 3), np.float32)) - 1) * sk; core = sk.copy(); core[nbc >= 3] = 0
    n, lab = cv2.connectedComponents(core, connectivity=8); pcs = []
    for k in range(1, n):
        yy, xx = np.where(lab == k)
        if len(xx) >= 10: pcs.append(walk(np.c_[xx, yy]))
    used = np.zeros(len(pcs), bool); lashes = []
    def dist_ll(p): return abs(p[1] - np.interp(p[0], xs, yl))
    starts = sorted([(min(dist_ll(p[0]), dist_ll(p[-1])), k) for k, p in enumerate(pcs)])
    for dmin, k in starts:
        if dmin > root_tol or used[k]: continue
        p = pcs[k]
        if dist_ll(p[-1]) < dist_ll(p[0]): p = p[::-1]
        # the lash must leave the lash line upward (onto the lid) or hang down onto the eye: no along-line pieces
        if len(p) < 15: continue
        dvec = p[min(len(p) - 1, 14)] - p[0]
        if abs(dvec[1]) < 0.35 * np.hypot(*dvec): continue
        # never the lid border / margin lines: pieces running along the border within 25 px of it
        bd = np.abs(p[:, 1] - bord(border_coef, p[:, 0]))
        if np.median(bd) < 25: continue
        used[k] = True; chain = [p]
        while True:
            end = chain[-1][-1]; tdir = chain[-1][-1] - chain[-1][max(0, len(chain[-1]) - 8)]; tdir = tdir / (np.hypot(*tdir) + 1e-9); best = None
            for j, q in enumerate(pcs):
                if used[j]: continue
                for qq in (q, q[::-1]):
                    gap = np.hypot(*(qq[0] - end))
                    if gap > 20: continue
                    qd = qq[min(len(qq) - 1, 7)] - qq[0]; qd = qd / (np.hypot(*qd) + 1e-9)
                    if tdir @ qd < np.cos(np.radians(45)): continue
                    if best is None or gap < best[0]: best = (gap, j, qq)
            if best is None: break
            used[best[1]] = True; chain.append(best[2])
        P_ = np.vstack(chain)
        if len(P_) < min_len: continue
        # drop lid-margin / border lines: chain running along the border (tangent within 25 deg of the border's) near it
        tg = np.gradient(P_, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        bs = bord_slope(border_coef, P_[:, 0]); bt = np.c_[np.ones_like(bs), bs] / np.sqrt(1 + bs ** 2)[:, None]
        along = (np.abs((tg * bt).sum(1)) > np.cos(np.radians(25))) & (np.abs(P_[:, 1] - bord(border_coef, P_[:, 0])) < 70)
        if along.mean() > 0.5: continue
        lashes.append(P_)
    return lashes, yl, Sm, S.argmax(0)
def resample(P, step=4.0):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; s = np.arange(0, d[-1] + 1e-6, step)
    sm = np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])]
    k = cv2.getGaussianKernel(5, 1.0)[:, 0]
    if len(sm) >= 5: sm = np.c_[np.convolve(np.pad(sm[:, 0], 2, mode="edge"), k, "valid"), np.convolve(np.pad(sm[:, 1], 2, mode="edge"), k, "valid")]
    return sm, s
