"""D render: see px_fine_video.py. usage: px_fine_video2.py [check]  (check = contact sheets only)"""
from px_fine_video import *
BOX = (740, 470, 1400, 930); OPEN = json.load(open(OUT + "tmp/vid_open.json")); TK = {"clip1": ("b", "b2"), "clip2": ("d",), "clip3": ("e",)}
def lg(im): return (np.log(np.maximum(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.0), 15.) - 14 + .5) - np.log(241.)) / .45
def ok_(im): u = im; b = (u > 215) | (cv2.GaussianBlur(u.astype(np.float32), (0, 0), 3) < 36); return cv2.dilate(b.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
def mv(a, d, bv=0.): return cv2.warpAffine(a.astype(np.float32), np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderValue=bv)
def reg(L, m, T, mT, box, r=24):
    """shift d with T(x) ~ L(x + d), on high-passed pictures inside box"""
    x0, y0, x1, y1 = box; h = lambda a: cv2.GaussianBlur(a, (0, 0), 2) - cv2.GaussianBlur(a, (0, 0), 14); A = h(L); B = h(T)[y0:y1, x0:x1]; mB = mT[y0:y1, x0:x1]
    def c(d): a = mv(A, d)[y0:y1, x0:x1]; w = (mv(m, d)[y0:y1, x0:x1] > .9) & mB; return np.corrcoef(a[w], B[w])[0, 1] if w.sum() > 3000 else -1
    d = max(((x, y) for x in range(-r, r + 1, 6) for y in range(-r, r + 1, 6)), key=c)
    for s in (3, 1.5, .75): d = max(((d[0] + x, d[1] + y) for x in (-s, 0, s) for y in (-s, 0, s)), key=c)
    return d, c(d)
def pup(im):
    """pupil circle from its lower edge (the part no lid or lash reaches)"""
    g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2); b = cv2.morphologyEx((g < 30).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)); n, l, st, ce = cv2.connectedComponentsWithStats(b)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, 4])); q = l == k; xs = np.where(q.any(0))[0]
    if len(xs) < 150: return None
    ys = q.shape[0] - 1 - q[::-1].argmax(0); X = xs[(xs > xs[0] + 15) & (xs < xs[-1] - 15)]; P = np.stack([X, ys[X]], 1).astype(float); w = np.ones(len(P), bool)
    for _ in range(6): A_ = np.c_[2 * P[w], np.ones(w.sum())]; c = np.linalg.lstsq(A_, (P[w] ** 2).sum(1), rcond=None)[0]; r = np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2); e = np.abs(np.hypot(*(P - c[:2]).T) - r); w = e < max(1.5, 2.5 * np.median(e[w]))
    return (c[0], c[1], r) if 120 < r < 330 and w.sum() > 100 else None
def reg2(L, m, im, T, mT, p0, box):
    """pupil shift, then a small correction on the picture"""
    p = pup(im)
    if p is None: return (0, 0), -1
    s = np.round((np.array(p[:2]) - p0[:2]) * 4) / 4; L2, m2 = mv(L, s), mv(m, s) > .9; d, c = reg(L2, m2, T, mT, box, 6); return ((s[0] + d[0], s[1] + d[1]) if c > .35 else tuple(s)), max(c, 0)
def lash_track(A, g, key):
    """traced lashes K1-N5 in every frame: tracks where they exist, else moved with the lash patch"""
    out = {}; bl = lambda im: cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.5); G_ = g.tolist(); src = [(m, int(f)) for m in key for f in TR[m] if int(f) in G_]
    for q in G_:
        m = [s for s in src if s[1] == q]
        if m: out[q] = [im2(m[0][0], q, l) for l in ("K1", "K2", "K3", "N4", "N5")]; continue
        best = (0,)
        for m, f in src[::3]:
            t = im2(m, f, "K1")[-1]; X, Y = int(t[0]) - 60, int(t[1]) - 80; T = bl(A[G_.index(f)])[Y:Y + 90, X:X + 260]; y0 = max(0, Y - 260); w = bl(A[G_.index(q)])[y0:Y + 330, max(0, X - 60):X + 330]; _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(w, T, cv2.TM_CCOEFF_NORMED))
            if v > best[0]: best = (v, m, f, np.array([p[0] + max(0, X - 60) - X, p[1] + y0 - Y]))
        if best[0] > .75: out[q] = [im2(best[1], best[2], l) + best[3] for l in ("K1", "K2", "K3", "N4", "N5")]
    return out
if __name__ == "__main__":
    for n, (a, s, b) in CLIPS.items():
        A, g = grab(a, b + 12); G_ = g.tolist(); of = [q for q in OPEN[n[:5]]["open"] if q in G_]; box = OPEN[n[:5]].get("box", [860, 700, 1330, 880]); p0 = pup(A[G_.index(of[0])]); T = lg(A[G_.index(of[0])]); mT = ok_(A[G_.index(of[0])]); acc, w = np.where(mT, T, 0), mT.astype(np.float32)
        for q in of[1:]:
            L, m = lg(A[G_.index(q)]), ok_(A[G_.index(q)]); d, c = reg2(L, m, A[G_.index(q)], T, mT, p0, box)
            if c > .6: k = mv(m, d) > .95; acc = acc + np.where(k, mv(L, d), 0); w = w + k
        T = np.where(w > 0, acc / np.maximum(w, 1), 0).astype(np.float32); mT = w > 0; Lk = lash_track(A, g, TK[n[:5]]); x0, y0, x1, y1 = BOX; fr, R, S, D, C = [], [], [], [], []; vw = None; z = 1.25; cz = lambda i: cv2.resize(i, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); last = (0, 0)
        for q in range(s, b + 1):
            i = G_.index(q)
            if q not in Lk: continue                      # lid shut or lashes not found
            L, m = lg(A[i]), ok_(A[i]); d, c = reg2(L, m, A[i], T, mT, p0, box)
            if c < 0 or abs(d[0]) > 60: print(n, q, "eye not registered %.2f" % c); continue
            back = (-d[0], -d[1]); r = L - mv(T, back); v = m & (mv(mT, back) > .95); br, _ = nconv(np.clip(r, -.6, .6), (v & (np.arange(r.shape[0])[:, None] > min(p[-1][1] for p in Lk[q]) - 60)).astype(np.float32), 110.); r = r - br; p = np.where(v, 150 + 150 * cv2.GaussianBlur(r, (0, 0), 1.2), 90); rt = np.array(sorted([l[0].tolist() for l in Lk[q]])); line = np.interp(np.arange(W), rt[:, 0], rt[:, 1]) - 30 + .5 * np.maximum(np.arange(W) - rt[-1, 0], 0); p[np.arange(p.shape[0])[:, None] < line[None]] = 90
            raw = np.clip((A[i][y0:y1, x0:x1].astype(float) - 15) * 1.5, 0, 255).astype(np.uint8); pic = [cv2.cvtColor(cz(u), cv2.COLOR_GRAY2BGR) for u in (raw, np.clip(p[y0:y1, x0:x1], 0, 255).astype(np.uint8))]
            e = np.round((np.array([0, 0]), 0)[1]) if 0 else 0; pts = [np.round((l - [x0, y0]) * z * 8).astype(np.int32) for l in Lk[q]]; cv2.polylines(pic[1], pts, False, (0, 200, 255), 1, cv2.LINE_AA, 3); im = np.hstack([text(pic[0], f"raw, frame {q}"), np.zeros((pic[0].shape[0], 6, 3), np.uint8), text(pic[1], "shadow only: divided by open-lid eye; yellow = traced lashes")])
            if vw is None: h_, w_ = im.shape[0] // 2 * 2, im.shape[1] // 2 * 2; vw = cv2.VideoWriter(SO + n + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 5, (w_, h_))
            vw.write(im[:h_, :w_]); fr.append(q); R.append(A[i][y0:y1, x0:x1]); S.append((r * v)[y0:y1, x0:x1].astype(np.float16)); D.append([float(e) for e in d]); C.append(c)
        if vw is None: print(n, "no frames"); continue
        vw.release(); np.savez_compressed(SO + n + ".npz", frames=fr, raw=np.array(R), shadow_log_light=np.array(S), raw_px_offset=np.array([x0 + 235, y0]), eye_shift=np.array(D), eye_corr=np.array(C), open_frames=of, lashes=np.array([[l + [235, 0] for l in Lk[q]] for q in fr])); print(n, "frames", len(fr), fr[0], fr[-1], "eye corr %.2f" % np.median(C), "shift", np.abs(D).max(0), flush=True)
        cap = cv2.VideoCapture(SO + n + ".mp4"); N = int(cap.get(7)); o = []
        for k in range(N):
            f = cap.read()[1]
            if k in np.linspace(0, N - 1, 6).astype(int): o.append(f)
        cv2.imwrite(OUT + f"tmp/vidsheet_{n[:5]}.png", cv2.resize(np.vstack([np.hstack(o[k:k + 2]) for k in (0, 2, 4)]), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
