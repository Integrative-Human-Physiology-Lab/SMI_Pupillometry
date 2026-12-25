"""Shared parts of the blinded rater test: paths, polyline geometry, the label-blind line tracker, the item sheet. CPU only."""
import os, json, numpy as np, cv2
cv2.setNumThreads(1)
ROOT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/raters/"; KEYDIR = ROOT + "_key_DO_NOT_GIVE/"; W, H = 1451, 1080
BANNED = [(66520, 66696)]          # closure C3: the closed-lid job scored and looked at it; in no rater round (PREREG 9 m)
def banned(g, half=12): return any(a - half <= g <= b + half for a, b in BANNED)      # any frame of the clip
GAIN = 1.4            # one fixed display gain for every sheet
COL = {"yellow": (0, 230, 255), "cyan": (255, 230, 0)}

def resample(P, step=2.0):
    P = np.asarray(P, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; keep = np.r_[True, np.diff(s) > 1e-6]; P, s = P[keep], s[keep]
    n = max(2, int(round(s[-1] / step)) + 1); t = np.linspace(0, s[-1], n); return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
def length(P): return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
def smooth(P):
    """same smooth look for every class of line (a jagged line would give its source away): the lowest polynomial that stays within 1 px"""
    P = resample(P); t = np.linspace(-1, 1, len(P))
    for d in (3, 5, 7):
        Q = np.c_[np.polyval(np.polyfit(t, P[:, 0], min(d, len(P) - 1)), t), np.polyval(np.polyfit(t, P[:, 1], min(d, len(P) - 1)), t)]
        if np.linalg.norm(Q - P, axis=1).max() < 1.0: break
    return Q
def window(P, L, rng):
    P = resample(P, 1.0); n = int(L)
    if len(P) <= n: return P
    i = rng.integers(0, len(P) - n); return P[i:i + n]
def tang(P): t = np.gradient(P, axis=0); return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
def move(P, dx=0, dy=0, rot=0):
    c = P.mean(0); a = np.radians(rot); return (P - c) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + c + (dx, dy)
def near_share(P, curves, dist, deg):
    """share of P's length lying within dist px AND deg degrees of any curve"""
    if not len(curves): return 0.0
    P = resample(P, 2.0); T = tang(P); hit = np.zeros(len(P), bool)
    for C in curves:
        C = np.asarray(C, float)
        if len(C) < 2 or (C.min(0) > P.max(0) + dist).any() or (C.max(0) < P.min(0) - dist).any(): continue
        C = resample(C, 2.0); Tc = tang(C); d = np.linalg.norm(P[:, None] - C[None], axis=2); j = d.argmin(1); hit |= (d.min(1) < dist) & (np.abs((T * Tc[j]).sum(1)) > np.cos(np.radians(deg)))
    return float(hit.mean())
def line_contrast(im, P, off=9):
    """darkness of the line against both flanks, grey (label-free)"""
    P = resample(P, 2.0); T = tang(P); N = np.c_[-T[:, 1], T[:, 0]]; m = int(off) + 12; x0, y0 = np.maximum(P.min(0).astype(int) - m, 0); x1, y1 = P.max(0).astype(int) + m; g = cv2.GaussianBlur(im[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.0); P = P - (x0, y0)
    f = lambda Q: cv2.remap(g, Q[:, 0].astype(np.float32)[None], Q[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    c = np.min([f(P + k * N) for k in (-1, 0, 1)], 0); return float(np.median(np.minimum(f(P + off * N), f(P - off * N)) - c))

def track(F, a, P, max_step=25, bands=(-5, -2, 0, 2, 5)):
    """Follow the marked line through the frames F (list of uint8) from anchor a by the IMAGE motion around it: Lucas-Kanade on points on the line
    and beside it, one similarity per step. It knows neither the label nor any model: it is the same for every item. -> {index: polyline}"""
    out = {a: P}; T = tang(P); N = np.c_[-T[:, 1], T[:, 0]]; base = np.vstack([P[::2] + k * N[::2] for k in bands])
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 30, .01))
    for sgn in (1, -1):
        Q, L, i = base.astype(np.float32), P.copy(), a
        while 0 <= i + sgn < len(F):
            A, B = F[i], F[i + sgn]; q, st, _ = cv2.calcOpticalFlowPyrLK(A, B, Q[:, None], None, **lk); r, st2, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, **lk); q, r = q[:, 0], r[:, 0]
            ok = (st[:, 0] > 0) & (st2[:, 0] > 0) & (np.linalg.norm(r - Q, axis=1) < 1.5) & (np.linalg.norm(q - Q, axis=1) < max_step)
            if ok.sum() < max(8, .35 * len(Q)): break
            M, _ = cv2.estimateAffinePartial2D(Q[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is None or not .85 < np.hypot(M[0, 0], M[1, 0]) < 1.18: d = np.median(q[ok] - Q[ok], 0); M = np.array([[1, 0, d[0]], [0, 1, d[1]]], float)
            Q = (Q @ M[:, :2].T + M[:, 2]).astype(np.float32); L = L @ M[:, :2].T + M[:, 2]; i += sgn
            if L.min() < 5 or L[:, 0].max() > F[0].shape[1] - 5 or L[:, 1].max() > F[0].shape[0] - 5: break
            out[i] = L.copy()
    return out
def pick_strip(tr, a, n=5):
    """n tracked frames, in time order, spread over the line's image motion (plus a little time); the anchor is always one of them"""
    k = sorted(tr)
    if len(k) < n: return None
    c = np.array([tr[i].mean(0) for i in k]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1) + .3)]; want = np.linspace(0, s[-1], n); ids = {a}
    for w in want[np.argsort(-np.abs(want - s[k.index(a)]))]:
        if len(ids) == n: break
        ids.add(min((x for x in k if x not in ids), key=lambda x: abs(s[k.index(x)] - w)))
    return sorted(ids)

def crop(im, cx, cy, w, h, outw):
    """display-gain crop centred on (cx, cy), shifted to stay inside the picture; returns image + (x0, y0, scale)"""
    x0 = int(np.clip(round(cx - w / 2), 0, im.shape[1] - w)); y0 = int(np.clip(round(cy - h / 2), 0, im.shape[0] - h)); s = outw / w
    v = np.clip(im[y0:y0 + h, x0:x0 + w].astype(np.float32) * GAIN, 0, 255).astype(np.uint8); v = cv2.resize(v, (outw, int(round(h * s))), interpolation=cv2.INTER_CUBIC); return cv2.cvtColor(v, cv2.COLOR_GRAY2BGR), (x0, y0, s)
def draw(v, g, P, col, th):
    q = np.round(((P - g[:2] + .5) * g[2] - .5) * 16).astype(np.int32); v = v.copy(); cv2.polylines(v, [q[:, None]], False, col, th, cv2.LINE_AA, 4)
    for e in (q[0], q[-1]): cv2.circle(v, (int(e[0]), int(e[1])), 5 * 16, col, 1, cv2.LINE_AA, 4)
    return v
def sheet(path, F, a, tr, ids, colour, mirror):
    """A plain, B marked (anchor frame, x4); C strip plain, D the same strip with the tracked line; E surroundings with a box. F: dict/list of uint8 frames"""
    col = COL[colour]; fw = F[a].shape[1]; F = {i: F[i][:, ::-1] if mirror else F[i] for i in ids}; T = {i: (np.c_[fw - 1 - tr[i][:, 0], tr[i][:, 1]] if mirror else tr[i]) for i in ids}
    c = (T[a].min(0) + T[a].max(0)) / 2; A, g = crop(F[a], *c, 184, 138, 736); B = draw(A, g, T[a], col, 2); gap = lambda h: np.full((h, 8, 3), 40, np.uint8); top = np.hstack([A, gap(A.shape[0]), B])
    al = np.vstack([T[i] for i in ids]); lo, hi = al.min(0), al.max(0); w = int(np.clip(max(hi[0] - lo[0] + 50, (hi[1] - lo[1] + 40) * 4 / 3, 150), 150, 440)); h = int(w * 3 / 4); cc = (lo + hi) / 2; C, D = [], []
    for i in ids: v, gg = crop(F[i], *cc, w, h, 288); C += [v, gap(v.shape[0])]; D += [draw(v, gg, T[i], col, 1), gap(v.shape[0])]
    C, D = np.hstack(C[:-1]), np.hstack(D[:-1]); E, ge = crop(F[a], *c, 700, 380, 700); x0, y0 = (np.array([g[0], g[1]]) - ge[:2]).astype(int); cv2.rectangle(E, (x0, y0), (x0 + 184, y0 + 138), col, 1)
    wd = top.shape[1]; rows = []
    for nm, v in zip("AB C D E".split(), (top, C, D, E)):
        r = np.full((v.shape[0], wd, 3), 40, np.uint8); r[:, :v.shape[1]] = v[:, :wd]; cv2.putText(r, nm[0], (8, 26), 0, .8, (255, 255, 255), 2, cv2.LINE_AA)
        if nm == "AB": cv2.putText(r, "B", (752, 26), 0, .8, (255, 255, 255), 2, cv2.LINE_AA)
        rows += [r, np.full((8, wd, 3), 40, np.uint8)]
    cv2.imwrite(path, np.vstack(rows[:-1]))
