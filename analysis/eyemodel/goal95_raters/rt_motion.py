"""Motion sheet for round 0c: the same clip held still on the lashes and held still on the eye, plus time slices across the line.
Both motions come from image flow near the mark (lashes) and over the open eye (eye). They know no label and are the same code for every item."""
import numpy as np
from rt_common import *
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); LK = dict(winSize=(25, 25), maxLevel=3, criteria=(3, 30, .01))
def flow(F, a, mask, part, n=300, need=10):
    """translation per frame of the features under `mask`; part 0 / 1 = two disjoint halves (one plants, the other steadies)"""
    out = {a: np.zeros(2)}; q = cv2.goodFeaturesToTrack(F[a], n, .005, 9, mask=mask)
    if q is None or len(q) < 2 * need: return out
    q = q[np.lexsort((q[:, 0, 0], q[:, 0, 1]))][part::2]
    for sg in (1, -1):
        c, i, s = q.copy(), a, np.zeros(2)
        while 0 <= i + sg < len(F):
            n_, st, _ = cv2.calcOpticalFlowPyrLK(F[i], F[i + sg], c, None, **LK); b, st2, _ = cv2.calcOpticalFlowPyrLK(F[i + sg], F[i], n_, None, **LK); k = (st[:, 0] > 0) & (st2[:, 0] > 0) & (np.linalg.norm(b - c, axis=2)[:, 0] < 1.5)
            if k.sum() < need: break
            v = (n_ - c)[k, 0]; d = np.median(v, 0); z = np.linalg.norm(v - d, axis=1) < 4
            if z.sum() < need: break
            d = np.median(v[z], 0); s = s + d; c = n_[k][z]; i += sg; out[i] = s.copy()
    return out
def dull(im): return cv2.dilate(im, np.ones((21, 21), np.uint8)) < 200
def lid_motion(F, a, y, x, part=1):
    """the lashes and lid edge within 80 px of the mark's column"""
    m = (YY > y[None] - 90) & (YY < y[None] + 6) & (np.abs(XX - x) < 80) & dull(F[a]); return flow(F, a, m.astype(np.uint8), part, need=8)
def eye_motion(F, a, y, part=1):
    """the eye well below the lid edge in every frame it is visible: pupil edge, iris, vessels"""
    m = (YY > y[None] + 45) & (YY < 900) & (XX > 150) & (XX < W - 200) & dull(F[a]); return flow(F, a, m.astype(np.uint8), part)
def rng2(D): D = np.array(D); return float(np.linalg.norm(D[:, None] - D[None], axis=2).max())
def moments(lid, eye, a, n=5):
    """five frames spread over the movement of the lid against the eye; the marked frame is one of them"""
    k = sorted(set(lid) & set(eye)); d = np.array([lid[i] - eye[i] for i in k]); ids = [a]
    while len(ids) < n: ids.append(max((i for i in k if i not in ids), key=lambda i: min(np.linalg.norm(d[k.index(i)] - d[k.index(j)]) + .5 * min(abs(i - j), 3) for j in ids)))
    return sorted(ids)
def shifted(im, d): return cv2.warpAffine(im, np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=25)
def ticks(v, g, P, col):
    """two short marks beyond the line's ends, fixed in the picture: whatever is held still stays between them"""
    v = v.copy(); T = tang(P)
    for e, t in ((P[0], -T[0]), (P[-1], T[-1])):
        q = [np.round((((e + t * r) - g[:2] + .5) * g[2] - .5) * 16).astype(int) for r in (5, 17)]; cv2.line(v, tuple(map(int, q[0])), tuple(map(int, q[1])), col, 2, cv2.LINE_AA, 4)
    return v
def kymo(F, M, P, half=46, rh=9, sc=4):
    """rows = frames in time order; columns = distance across the line; grey = mean along the line, after holding M still"""
    P = resample(P, 2.0); P = P[len(P) // 8: len(P) - len(P) // 8]; T = tang(P); N = np.c_[-T[:, 1], T[:, 0]]; x = np.arange(-half, half + .1, 1.0); R = []
    for i in sorted(M): q = (P + M[i])[:, None] + x[None, :, None] * N[:, None]; R.append(np.median(cv2.remap(F[i].astype(np.float32), q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), 1, borderValue=25), 0))
    R = np.array(R); lo, hi = np.percentile(R, [2, 98]); v = np.clip((R - lo) / max(hi - lo, 25) * 215 + 20, 0, 255).astype(np.uint8); v = cv2.resize(v, (len(x) * sc, len(R) * rh), interpolation=cv2.INTER_NEAREST); return cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
def sheet(path, it, colour, mirror):
    F, a, P, lid, eye, ids = it["F"], it["a"], it["tr"][it["a"]], it["lid"], it["eye"], it["ids"]; col = COL[colour]
    if mirror: F = {i: np.ascontiguousarray(f[:, ::-1]) for i, f in F.items()}; P = np.c_[W - 1 - P[:, 0], P[:, 1]]; fl = lambda D: {i: d * (-1, 1) for i, d in D.items()}; lid, eye = fl(lid), fl(eye)
    c = (P.min(0) + P.max(0)) / 2; A, g = crop(F[a], *c, 184, 138, 736); B = draw(A, g, P, col, 2); gap = lambda h, w=8: np.full((h, w, 3), 40, np.uint8); wd = 1480
    def row(M):
        r = []
        for i in ids: v, gg = crop(shifted(F[i], M[i]), *c, 184, 138, 288); r += [ticks(v, gg, P, col), gap(v.shape[0])]
        return np.hstack(r[:-1])
    k = sorted(set(lid) & set(eye)); K1, K2 = (kymo(F, {i: M[i] for i in k}, P) for M in (lid, eye))
    def frame(K):
        o = np.full((K.shape[0] + 24, K.shape[1] + 14, 3), 40, np.uint8); o[12:-12, 14:] = K; m = 14 + K.shape[1] // 2
        for y0, y1 in ((0, 10), (o.shape[0] - 10, o.shape[0])): cv2.line(o, (m, y0), (m, y1), col, 2)
        y = 12 + int((k.index(a) + .5) * 9); cv2.line(o, (0, y), (11, y), col, 2); return o
    K1, K2 = frame(K1), frame(K2); E, ge = crop(F[a], *c, 700, 380, 700); x0, y0 = (np.array([g[0], g[1]]) - ge[:2]).astype(int); cv2.rectangle(E, (x0, y0), (x0 + 184, y0 + 138), col, 1); hh = max(K1.shape[0], E.shape[0])
    pad = lambda v, w=None: np.vstack([v, np.full((hh - v.shape[0], v.shape[1], 3), 40, np.uint8)]); last = np.hstack([pad(K1), gap(hh), pad(K2), gap(hh), pad(E)])
    if last.shape[1] > wd: last = last[:, :wd]
    rows = []
    def lab(v, L):
        r = np.full((v.shape[0], wd, 3), 40, np.uint8); r[:, :v.shape[1]] = v[:, :wd]
        for t, x in L: cv2.putText(r, t, (x + 8, 26), 0, .8, (0, 0, 0), 5, cv2.LINE_AA); cv2.putText(r, t, (x + 8, 26), 0, .8, (255, 255, 255), 2, cv2.LINE_AA)
        rows.extend([r, np.full((8, wd, 3), 40, np.uint8)])
    lab(np.hstack([A, gap(A.shape[0]), B]), [("A", 0), ("B", 744)]); lab(row(lid), [("C", 0)]); lab(row(eye), [("D", 0)]); w1 = K1.shape[1] + 8; lab(last, [("E", 14), ("F", w1 + 14), ("G", 2 * w1)]); cv2.imwrite(path, np.vstack(rows[:-1]))
