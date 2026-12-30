"""v5 = v4 with a FLEXIBLE lash: every point finds its own sideways place, neighbours stay together (best path); one stretch of 8 points (24 px) with support is enough, and only the stretch seen is taken away from the others (support per short piece).
LASH MEMORY v4 (ideas 177, 178). Prediction = the lash carried from up to 5 earlier frames (2 nearest in time in the same opening, 3 most alike of other openings) by the dense movement field (carry_dense.py: .733 -> .810), median of them; then a small look around (3 px) in the finder's map, surest first, used lines are taken away; doubles merged; each lash has a trust = seen / looked for. Nothing seen 3 times is forgotten.
Three walks: forward, backward, clearest opening first (vote .50 -> .70 in v2). Tests: same pairing early and late (two walks; two finders), the OTHER finder at predicted places against pushed ones, planted lashes warped with the REAL movement fields.
Left out: clumps, lash or shadow per lash, depth, frames outside the 238."""
import sys, os; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from carry_dense import *
DC = "D:/Komisaruk_Lab/Iris Study/_cache_flow/"; os.makedirs(DC, exist_ok=True)
def field(a, b):       # flat move + dense rest from frame a to b, kept on disk (half size, 1/16 px)
    p = DC + f"{a}_{b}.npz"
    if os.path.exists(p):
        try: q = np.load(p); return q["H"], cv2.resize(q["F"].astype(np.float32) / 16, (960, 1080), interpolation=cv2.INTER_LINEAR)
        except Exception: pass
    H_, F = dense(a, b, (0,)); F = F[0]; t = p + f".{os.getpid()}.npz"; np.savez_compressed(t, H=H_, F=np.clip(cv2.resize(F, (480, 540), interpolation=cv2.INTER_AREA) * 16, -32000, 32000).astype(np.int16))
    try: os.replace(t, p)
    except OSError: pass
    return H_, F
LIM = .45      # mean support over the best 24 px
MAXN = 130      # longest lash, points of 3 px (390 px = 6.8 mm); guards against a curve that grows without end
def nrm_(x): t = tang(x); return np.c_[-t[:, 1], t[:, 0]]
def ram():
    import ctypes, ctypes.wintypes as w
    class P(ctypes.Structure): _fields_ = [("cb", w.DWORD), ("pf", w.DWORD)] + [(n, ctypes.c_size_t) for n in ("pw", "ws", "a", "b", "c", "d", "page", "ppage")]
    p = P(); p.cb = ctypes.sizeof(p); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = w.HANDLE; f = ctypes.windll.psapi.GetProcessMemoryInfo; f.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]; f(k.GetCurrentProcess(), ctypes.byref(p), p.cb); return p.page / 2 ** 30
class Hair:
    def __init__(s, i, f, x): s.id = i; s.at = {f: (x, True)}; s.n = 1; s.tries = 1; s.first = s.last = f; s.grow = {}; s.dbl = Counter()
def predict_(L, src):          # src: list of (frame, H, F, weight)
    c = [(carry(L.at[a][0], H_, F), L.at[a][1]) for a, H_, F in src if a in L.at]
    if not c: return None, 9.
    if any(s for _, s in c): c = [x for x, s in c if s]
    else: c = [x for x, _ in c]
    base = max(c, key=len); n = nrm_(base); O = []
    for x in c:
        d, k = cKDTree(x).query(base); o = ((x[k] - base) * n).sum(1); o[(k == 0) & (d > 4) | (k == len(x) - 1) & (d > 4)] = np.nan; O.append(o)
    O = np.array(O); m = np.nanmedian(O, 0); sp = np.nanmedian(np.abs(O - m)) if len(c) > 1 else 1.5; g = np.isfinite(m); m = np.interp(np.arange(len(m)), np.flatnonzero(g), m[g]) if g.any() else np.zeros(len(base)); z = base + np.clip(gaussian_filter1d_(m), -12, 12)[:, None] * n; ln = np.hypot(*np.diff(z, axis=0).T).sum(); return (None, 9.) if not np.isfinite(ln) or ln > 1.3 * 3 * len(base) + 20 or ln > 3 * MAXN else (rs(z), float(sp))
def gaussian_filter1d_(m): return g1(m, 3, mode="nearest") if len(m) > 3 else m
def look_at(E, x, reach=3., fine=True):
    n = nrm_(x); TL = np.array([-.06, -.03, 0, .03, .06]) if fine else np.array([-.04, 0, .04]); u = (np.arange(len(x)) - (len(x) - 1) / 2) * 3.; d = np.arange(-reach, reach + .1, .5 if fine else 1.); o = d[:, None, None] + TL[None, :, None] * u; P = x[None, None] + o[..., None] * n; v = look(E, P, np.broadcast_to(tang(x), P.shape)); S = v.mean(2) - .012 * d[:, None] ** 2 - 1.2 * np.abs(TL)[None]; i, j = np.unravel_index(S.argmax(), S.shape); return float(S[i, j]), P[i, j], v[i, j]
def snake(E, x, reach=5., bend=.35):       # best path of sideways offsets along the lash; at most half a pixel change per 3 px
    n = nrm_(x); d = np.arange(-reach, reach + .1, .5); P = x[None] + d[:, None, None] * n[None]; v = look(E, P, np.broadcast_to(tang(x), P.shape)); g = v - .012 * d[:, None] ** 2; N = len(x); K = len(d); S = np.empty((N, K)); B_ = np.zeros((N, K), int); S[0] = g[:, 0]; pad = np.full(1, -1e9)
    for i in range(1, N):
        p = S[i - 1]; c = np.stack([np.r_[pad, p[:-1]] - bend, p, np.r_[p[1:], pad] - bend]); b = c.argmax(0); B_[i] = np.arange(K) + b - 1; S[i] = c[b, np.arange(K)] + g[:, i]
    k = int(S[-1].argmax()); o = np.empty(N, int)
    for i in range(N - 1, -1, -1): o[i] = k; k = B_[i, k]
    w = v[o, np.arange(N)]; y = x + gaussian_filter1d_(d[o])[:, None] * n; c = np.convolve(w, np.ones(8) / 8, "valid"); return float(c.max()), y, w
def runs(w, lo=.2, m=5):     # stretches with support
    g = np.convolve(w, np.ones(5) / 5, "same") > lo; e = np.flatnonzero(np.diff(np.r_[0, g.astype(int), 0])); return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= m]
def same_line(a, b, r=2.2):
    if np.abs(a.mean(0) - b.mean(0)).max() > 110: return False
    A, B_ = (a, b) if len(a) <= len(b) else (b, a); d, k = cKDTree(B_).query(A); return ((d < r) & (np.abs((tang(A) * tang(B_)[k]).sum(1)) > .93)).mean() >= .7
def walk4(fr, get, lines, fld=field, need=3, lim=.33, keep=5):
    B = []; out = {}; nid = 0; done = []
    for st, f in enumerate(fr):
        E0 = get(f); E = E0.copy(); near = sorted((a for a in done if EP[a] == EP[f]), key=lambda a: abs(a - f))[:2]; far = []; u = set()
        for a in sorted((a for a in done if EP[a] != EP[f]), key=lambda a: abs(Z[a] - Z[f])):
            if EP[a] not in u: u.add(EP[a]); far.append(a)
            if len(far) == 5 - len(near): break
        src = [(a, *fld(a, f)) for a in near + far]; got = {}; pr = {}
        for L in B:
            x, sp = predict_(L, src); weak = L.tries > 20 and L.n < .2 * L.tries       # seldom seen: kept, but looked for only every 4th frame
            if x is None or len(x) < 7 or (x < 4).any() or (x[:, 0] > 950).any() or (x[:, 1] > 1070).any(): continue
            if weak and (st + L.id) % 4: L.at[f] = (x, False); continue
            a_ = snake(E, x) if len(x) >= 8 else (0., x, np.zeros(len(x))); pr[L.id] = (x, sp, a_)
        q = sorted((L for L in B if L.id in pr), key=lambda L: -(pr[L.id][2][0] + .15 * min(L.n / max(L.tries, 1), 1) * min(L.n, 10) / 10)); U = []
        for L in q:
            x, sp, _ = pr[L.id]; s, y, v = snake(E, x) if len(x) >= 8 else (0., x, np.zeros(len(x))); L.tries += 1; ok = s > LIM and sum(b - a for a, b in runs(v)) >= max(8, .25 * len(v))
            if not ok:
                for M_ in U:      # lies on a line another lash already took: maybe the same lash
                    if same_line(x, got[M_.id][0]): L.dbl[M_.id] += 1; break
                L.at[f] = (x, False); continue
            q_ = runs(v); [wipe(E, y[a:b]) for a, b in q_]; y = rs(y); L.at[f] = (y, True); L.n += 1; L.last = f; got[L.id] = (y, v); U.append(L)
        ids = {L.id: L for L in B}; dead = set()
        for L in B:               # doubles: three times on the line of another one
            for j, c in L.dbl.items():
                if c >= 3 and j in ids and j not in dead and c >= .5 * sum(1 for a, (x, s) in L.at.items() if s): dead.add(L.id); break
        tree = [(L, cKDTree(got[L.id][0]), tang(got[L.id][0])) for L in U]
        for l in sorted((rs(np.asarray(l, float)) for l in lines[f]), key=lambda l: -len(l)):
            if len(l) < 9 or len(l) > MAXN: continue
            t = tang(l); free = np.ones(len(l), bool); bst = None
            for L, tr, tg in tree:
                d, k = tr.query(l); c = (d < 3) & (np.abs((t * tg[k]).sum(1)) > .93); free &= ~c
                if c.sum() >= 5 and (bst is None or c.sum() > bst[1]): bst = (L, c.sum(), d, k)
            if bst and free.mean() < .6:
                L, _, d, k = bst; x = L.at[f][0]; fw = (t * tang(x)[np.minimum(k, len(x) - 1)]).sum(1).mean() > 0
                for e, front in (((k == 0) & (d > 3), True), ((k >= len(x) - 1) & (d > 3), False)):
                    if 3 <= e.sum() <= 25 and L.n >= need:
                        w = (l if fw else l[::-1])[e if fw else e[::-1]]; edge = x[0] if front else x[-1]
                        if np.hypot(*((w[-1] if front else w[0]) - edge)) < 9:
                            L.grow[front] = L.grow.get(front, 0) + 1
                            if L.grow[front] >= 3 and len(x) + len(w) <= MAXN: x = rs(np.vstack([w, x] if front else [x, w])); L.at[f] = (x, True); L.grow[front] = 0
                continue
            if free.mean() < .6 or look(E0, l, t).mean() < .4: continue
            L = Hair(nid, f, l); nid += 1; B.append(L); tree.append((L, cKDTree(l), t)); got[L.id] = (l, np.ones(len(l)))
        B = [L for L in B if L.id not in dead and (L.n >= need or L.tries < 8)]; done.append(f); out[f] = got
        if st % 20 == 0 and os.environ.get('SAY'): print(st, 'lashes', len(B), 'curves', sum(len(L.at) for L in B), 'longest', max(len(L.at[f][0]) if f in L.at else 0 for L in B), 'GB %.2f' % ram(), flush=True)
    good_ = {L.id: L.n / max(L.tries, 1) for L in B if L.n >= max(need, keep)}; return [(L.id, L.n, L.tries, L.first, L.last, len({EP[a] for a, (_, s) in L.at.items() if s}), {a: (x.astype(np.float32), s) for a, (x, s) in L.at.items()}) for L in B if L.id in good_], {f: {i: g for i, g in d.items() if i in good_} for f, d in out.items()}
EV["t2"] = "D:/Komisaruk_Lab/Iris Study/_cache_t2/"
def lines_of(src):
    if src in ("t1", "t2"): N = pickle.load(open(T + f"own_{src}.pkl", "rb"))
    else: N = {f: v[1] for f, v in pickle.load(open(T + "own_lines.pkl", "rb")).items()}
    o = {}
    for f in good: P = np.concatenate(G[f]); lo, hi = P.min(0) - 30, P.max(0) + 30; o[f] = [l for l in N[f] if (np.asarray(l).mean(0) > lo).all() and (np.asarray(l).mean(0) < hi).all() and np.asarray(l)[:, 0].max() < 950]
    return o
def go(a):
    k, src, o = a; p = T + f"memory6_{k}.pkl"
    if not os.path.exists(p): w = walk4([good[i] for i in o], lambda f: evid(src, f), lines_of(src)); pickle.dump(w, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print("walk", k, "saved, lashes", len(w[0]), flush=True); return w
    return pickle.load(open(p, "rb"))
def trust(R, t): return {f: {i: g for i, g in d.items() if i in t} for f, d in R.items()}
def other(a):           # other finder at the PREDICTED place of lashes in frames of a new opening, against pushed ones
    B, src, cut, order = a; f = good[order[cut]]; E = evid("d3" if src in ("t1", "t2") else "t2", f); r = []
    for i, n, tr, fi, la, no, at in B:
        if f in at and n >= 5 and n / tr >= .4: x = at[f][0]; N = nrm_(x); r.append([look(E, x + p * N, tang(x)).mean() for p in (0, -10, -6, 6, 10)])
    return np.mean(r, 0) if len(r) >= 4 else [np.nan] * 5
if __name__ == "__main__":
    D = [(f, float(Z[f]), []) for f in good]; import lash_memory as q; q.HZ = float(np.std([Z[f] for f in good])) / 3; q_ = q.orders(D)
    with ProcessPoolExecutor(5) as ex:
        W = list(ex.map(go, [(k, s, o) for k, (s, o) in enumerate((s, o) for s in ("t2", "d3") for o in q_)])); pickle.dump(dict(W=W, orders=q_), open(T + "memory6.pkl", "wb")); TR = []
        for n, (B, R) in zip([f"{s} {o}" for s in ("shadow finder,", "older finder,") for o in ("forward", "backward", "clearest first")], W):
            t = {b[0] for b in B if b[1] / b[2] >= .4}; TR.append(trust(R, t)); print("%-32s lashes %d, trusted (seen in 40 %% of looks) %d, of these in 5+ openings %d | trusted seen per frame %.0f" % (n, len(B), len(t), sum(b[5] >= 5 for b in B if b[0] in t), np.mean([len(d) for d in TR[-1].values()])), flush=True)
        P = [("shadow finder: forward against backward", 0, 1), ("shadow finder: forward against clearest first", 0, 2), ("older finder: forward against backward", 3, 4), ("shadow finder against older finder, forward", 0, 3), ("shadow against older finder, clearest first", 2, 5)]
        for nm, X in (("all lashes", [w[1] for w in W]), ("trusted", TR)):
            for (n, a, b), (k, s) in zip(P, ex.map(halves, [(X[a], X[b], good) for _, a, b in P])): print("SAME LASH EARLY AND LATE, %-10s %-46s %d of %d = %.2f" % (nm, n, s, k, s / max(k, 1)), flush=True)
        o = q_[0]; ct = [i for i in range(40, len(o)) if EP[good[o[i]]] != EP[good[o[i - 1]]]]; v = np.array(list(ex.map(other, [(W[0][0], "t2", c, o) for c in ct]))); print("OTHER FINDER at the lash places, first frame of a new opening: %.3f | pushed -10/-6/+6/+10 px %.3f %.3f %.3f %.3f (openings %d)" % (*np.nanmean(v, 0), np.isfinite(v[:, 0]).sum()))
    print("MEMORY5DONE")
