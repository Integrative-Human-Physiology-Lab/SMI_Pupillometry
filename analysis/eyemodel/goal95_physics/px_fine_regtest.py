"""is the open-lid eye texture really in register with the closing frames? correlation at the pupil-predicted shift against wrong shifts (12-40 px away), lower iris and clean sclera (below lashes, above lower lid)"""
from px_fine_video2 import *
hp2 = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5) - cv2.GaussianBlur(a, (0, 0), 10)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); LOW = 895 - .28 * (XX - 996); GRID = [(x, y) for x in range(-40, 41, 4) for y in range(-40, 41, 4)]; FINE = [(x, y) for x in range(-6, 7, 2) for y in range(-6, 7, 2)]
def regions(p, tip):
    r = np.hypot(XX - p[0], YY - p[1]); return dict(iris=(r > p[2] + 14) & (r < 365) & (YY > p[1] + 100) & (YY < LOW - 15), sclera=(r > 410) & (XX > p[0]) & (XX < 1330) & (YY > tip[1] + np.maximum(12, .55 * (XX - tip[0]) + 10)) & (YY < LOW - 15))
def surf(HL, mL, HT, mT, reg, s):
    """correlation at pupil shift s + every grid shift, over region reg (in the frame L)"""
    ys, xs = np.where(reg & mL); out = {}
    if len(ys) < 3000: return None
    k = np.linspace(0, len(ys) - 1, min(len(ys), 40000)).astype(int); ys, xs = ys[k], xs[k]; a = HL[ys, xs]
    for g in set(GRID + FINE):
        X, Y = np.round(xs - s[0] - g[0]).astype(int), np.round(ys - s[1] - g[1]).astype(int); ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); ok[ok] = mT[Y[ok], X[ok]]
        out[g] = np.corrcoef(a[ok], HT[Y[ok], X[ok]])[0, 1] if ok.sum() > 2000 else np.nan
    return out
def judge(o):
    n = {g: v for g, v in o.items() if np.hypot(*g) <= 8.5 and np.isfinite(v)}; f = np.array([v for g, v in o.items() if np.hypot(*g) >= 12 and np.isfinite(v)])
    if not n or len(f) < 50: return None
    b = max(n, key=n.get); return dict(best=round(n[b], 3), at=b, zero=round(float(o[(0, 0)]), 3), wrong_max=round(float(f.max()), 3), wrong_sd=round(float(f.std()), 3), wins=bool(n[b] > f.max()))
if __name__ == "__main__":
    R = {}
    for n, (a, s, b) in CLIPS.items():
        A, g = grab(a, b + 12); G_ = g.tolist(); of = [q for q in OPEN[n[:5]]["open"] if q in G_]; i0 = G_.index(of[0]); p0 = pup(A[i0]); T, mT = lg(A[i0]), ok_(A[i0]); HT = hp2(T); Lk = lash_track(A, g, TK[n[:5]]); rows = {"iris": [], "sclera": []}; st = {k: [] for k in rows}
        for q in of[1:]:                                   # positive control
            i = G_.index(q); p = pup(A[i])
            if p is None: print(n, 'OPEN', q, 'no pupil circle'); continue
            reg = regions(p, (900, 640)); L = hp2(lg(A[i])); sh = np.array(p[:2]) - p0[:2]; print(n, "OPEN", q, "shift", sh.round(1), {k: (lambda o: judge(o) if o else None)(surf(L, ok_(A[i]), HT, mT, reg[k], sh)) for k in reg}, flush=True)
        for q in [q for q in range(s, b + 1) if q in Lk and q not in of]:
            i = G_.index(q); p = pup(A[i])
            if p is None: continue
            sh = np.array(p[:2]) - p0[:2]; reg = regions(p, Lk[q][0][-1]); L = hp2(lg(A[i])); m = ok_(A[i])
            for k in reg:
                o = surf(L, m, HT, mT, reg[k], sh); j = judge(o) if o else None
                if j: rows[k].append(dict(g=q, shift=sh.round(1).tolist(), R=round(p[2]), **j)); st[k].append([o[c] for c in GRID])
        for k, v in rows.items():
            if not v: print(n, k, "no usable frame"); continue
            S = np.nanmean(np.array(st[k], float), 0); z = [abs(c[0]) + abs(c[1]) <= 8 for c in GRID]; w = [np.hypot(*c) >= 12 for c in GRID]; print(n, k, "frames", len(v), "wins", sum(e["wins"] for e in v), "| median best near pupil shift %.3f, median wrong-shift max %.3f" % (np.median([e["best"] for e in v]), np.median([e["wrong_max"] for e in v])), "| mean surface: near max %.3f wrong max %.3f, peak at %s" % (S[z].max(), S[w].max(), GRID[int(np.nanargmax(S))]), "| shift range", np.ptp([e["shift"] for e in v], 0).round(0), "R", p0[2].__round__(), "->", int(np.median([e["R"] for e in v])), flush=True)
        R[n] = rows
    json.dump(R, open(OUT + "fine_regtest.json", "w"), indent=1, default=float)
