"""LASH MEMORY (idea 177, Valentin): start empty, walk through the video in time order, give each new lash a number, keep it when it is out of view, give it the SAME number when it returns.
Rows used: lines of both finders per single frame, movement/flat pose per frame, own small moves depending on the eye opening, neighbours move together, several frames before a lash counts. Left out so far: lash-or-shadow check, clumps, depth, frames outside the 238 good ones, order across the lid.
NOTE: the flat pose of a frame comes from the old average list (made from the whole video); the lashes themselves are learnt only from frames already passed.
Three walks (Valentin: forward and backward; Whisk: surest frames first): in time, against time, and from the clearest opening to the openings most alike. A line keeps a number only when 2 of 3 agree.
Tests: sim = planted lashes with known identity; hide = real lashes removed for a while; predict = memory made before a gap against the lines seen after it, control pushed sideways."""
import sys, os; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"); SRC = os.environ.get("LINES", "old")   # old = the two older finders, t1 = finder trained with lash shadows, all = all three
from track_out import *
from scipy.spatial import cKDTree
from collections import Counter, defaultdict
Z = np.load("../../../fullrec/frames.npz", allow_pickle=True)["openness"]; EP = dict(zip(good, np.cumsum(np.r_[0, np.diff(good) > 60])))
def rs(x, n=3.): d = np.r_[0, np.cumsum(np.hypot(*np.diff(x, axis=0).T))]; q = np.arange(0, d[-1] + 1e-6, n); return np.c_[np.interp(q, d, x[:, 0]), np.interp(q, d, x[:, 1])]
def tang(x): d = np.gradient(x, axis=0); return d / (np.hypot(*d.T)[:, None] + 1e-9)
REF = np.concatenate(G[good[len(good) // 2]]); H1 = lambda p: np.c_[p, np.ones(len(p))]
def pose(f): return np.linalg.lstsq(H1(REF), np.concatenate(G[f]), rcond=None)[0].T      # common coordinates -> frame
def inv(M): A = np.linalg.inv(M[:, :2]); return np.c_[A, -A @ M[:, 2]]
ap = lambda M, l: H1(l) @ M.T
class Lash:
    def __init__(s, i, f, x, z): s.id = i; s.x = x; s.obs = [(f, z, 0.)]; s.n = 1; s.first = s.last = f; s.set()
    def set(s): s.tree = cKDTree(s.x); s.t = tang(s.x); s.nv = np.c_[-s.t[:, 1], s.t[:, 0]]
    def off(s, f, z):       # own sideways move expected now: like the last frames, or like earlier frames with the same eye opening
        o = np.array(s.obs[-60:]); w = np.exp(-((o[:, 1] - z) / HZ) ** 2) * (1 + 4 * np.exp(-np.abs(f - o[:, 0]) / 15.)) + 1e-6; return float((w * o[:, 2]).sum() / (w.sum() + .3))
HZ = 1.
def fit(L, q, tq, shift):   # line q against lash L: (sideways distance, spread, overlap px, signed offset)
    d, k = L.tree.query(q); e = (k > 0) & (k < len(L.x) - 1); e |= d < 3
    if e.sum() < 6: return None
    k = k[e]
    if np.median(np.abs((tq[e] * L.t[k]).sum(1))) < .95: return None
    o = ((q[e] - L.x[k]) * L.nv[k]).sum(1); m = float(np.median(o)); return abs(m - shift), float(np.median(np.abs(o - m))), 3. * e.sum(), m
def walk(data, near=2.6, wide=6., need=3):
    """data: list of (frame, openness, [lines in common coordinates]). returns lashes and, per frame, the lash number of every line"""
    B = []; A = []; new_id = 0; step_ = 0
    for f, z, lines in data:
        step_ += 1; LO = np.array([L.x.min(0) for L in B]).reshape(-1, 2); HI = np.array([L.x.max(0) for L in B]).reshape(-1, 2)
        Q = [rs(np.asarray(l, float)) for l in lines]; Q = [q if len(q) >= 7 else None for q in Q]; TQ = [None if q is None else tang(q) for q in Q]; box = [None if q is None else (q.min(0) - 12, q.max(0) + 12) for q in Q]; C = {}
        for i, q in enumerate(Q):
            if q is None: continue
            for L in (B[k] for k in np.flatnonzero(((HI >= box[i][0]) & (LO <= box[i][1])).all(1))):
                if L.tree.query(q[::4])[0].min() > 14: continue
                r = fit(L, q, TQ[i], L.sh if hasattr(L, "sh") and L.shf == f else L.__dict__.update(sh=L.off(f, z), shf=f) or L.sh)
                if r and r[1] < 2.5: C[i, L.id] = r
        # what all lashes do together in this frame: a smooth sideways shift, from clear pairs only
        P = []; ids = {L.id: L for L in B}; by = defaultdict(list)
        for (i, j), c in C.items():
            if ids[j].n >= need: by[i].append((c[0], j))
        for (i, j), r in C.items():
            L = ids[j]
            if L.n < need or r[0] > wide: continue
            o = [c for c, b in by[i] if b != j]
            if not o or min(o) > r[0] + 3: c = Q[i].mean(0); n = L.nv[L.tree.query(c)[1]]; P.append((*((c - REF.mean(0)) / 200), *n, r[3] - L.sh, r[2]))
        g = np.zeros(6)
        if len(P) >= 5:
            P = np.array(P); M = np.c_[P[:, 2:3] * np.c_[P[:, :2], np.ones(len(P))], P[:, 3:4] * np.c_[P[:, :2], np.ones(len(P))]]; w = np.ones(len(P))
            for _ in range(8): W = M * w[:, None]; g = np.linalg.solve(W.T @ M + np.diag([2, 2, .5] * 2), W.T @ P[:, 4]); w = 1 / np.maximum(1, np.abs(P[:, 4] - M @ g))
        E = []
        for (i, j), r in C.items():
            L = ids[j]; c = Q[i].mean(0); n = L.nv[L.tree.query(c)[1]]; u = np.r_[(c - REF.mean(0)) / 200, 1]; common = n[0] * (u @ g[:3]) + n[1] * (u @ g[3:]); d = abs(r[3] - L.sh - common)
            if d < near + (0 if L.n >= need else -.6): E.append((d + .5 * r[1] - .004 * min(r[2], 150) - (.3 if L.n >= need else 0), i, j, common))
        lab = [-1] * len(Q); used = defaultdict(list); E.sort()
        for d, i, j, common in E:
            if lab[i] < 0: lab[i] = j; used[j].append((i, common))
        for j, v in used.items():
            L = ids[j]; i, common = max(v, key=lambda t: C[t[0], j][2]); m = C[i, j][3]; L.obs.append((f, z, m - common)); L.n += 1; L.last = f; L.step = step_
            for i, common in v:            # grow the lash where the line goes on past its end
                q = Q[i]; dd, k = L.tree.query(q); s = L.nv[k] * m; a = (k == 0) & (dd > 3); b = (k == len(L.x) - 1) & (dd > 3); fw = (TQ[i] * L.t[k]).sum(1).mean() > 0
                for e, front in ((a, True), (b, False)):
                    if 3 <= e.sum() <= 25 and L.n >= 2:
                        w = q[e] - s[e]; w = w if fw else w[::-1]; edge = L.x[0] if front else L.x[-1]; near_ = w[-1] if front else w[0]
                        if np.hypot(*(near_ - edge)) < 9: L.grow = getattr(L, "grow", {}); L.grow.setdefault(front, []).append(w)
            for front, w in list(getattr(L, "grow", {}).items()):
                if len(w) >= 3: x = sorted(w, key=len)[len(w) // 2]; L.x = rs(np.vstack([x, L.x] if front else [L.x, x])); L.grow[front] = []; L.set()
        fresh = []
        for i in sorted((i for i, q in enumerate(Q) if q is not None and lab[i] < 0), key=lambda i: -len(Q[i])):   # unknown line: a new lash, or a double of one just made
            for L in fresh:
                r = fit(L, Q[i], TQ[i], 0.)
                if r and r[0] < 2 and r[1] < 1.5: lab[i] = L.id; break
            else:
                if len(Q[i]) >= 9: L = Lash(new_id, f, Q[i], z); L.step = step_; new_id += 1; B.append(L); fresh.append(L); lab[i] = L.id
        B = [L for L in B if L.n >= need or step_ - L.step < 12]      # a lash seen fewer than 3 times is dropped, a real one never
        A.append((f, lab))
    return B, A
def orders(D):
    """time, against time, clearest opening first then the opening whose eye opening is most like one already used"""
    e = np.array([EP[f] for f, _, _ in D]); z = np.array([z for _, z, _ in D]); u = list(np.unique(e)); c = {k: z[e == k].mean() for k in u}; n = Counter(e.tolist()); done = [max(u, key=lambda k: n[k])]
    while len(done) < len(u): done.append(min((k for k in u if k not in done), key=lambda k: min(abs(c[k] - c[d]) for d in done) - .02 * HZ * min(n[k], 10)))
    o = list(range(len(D))); return [o, o[::-1], [i for k in done for i in np.flatnonzero(e == k)]]
def three(D):
    """the three walks and their vote: number of every line, -1 = not sure"""
    W = []
    for o in orders(D):
        B, A = walk([D[i] for i in o]); lab = [None] * len(D); live = {L.id for L in B if L.n >= 3}
        for i, (_, l) in zip(o, A): lab[i] = [b if b in live else -1 for b in l]
        W.append((B, lab))
    base = W[2][1]; M = [None, None, None]
    for w in (0, 1):
        c = Counter((x, y) for p, q in zip(W[w][1], base) for x, y in zip(p, q) if x >= 0 and y >= 0); r = Counter(); s_ = Counter()
        for (x, y), k in c.items(): r[x] += k; s_[y] += k
        M[w] = {x: y for (x, y), k in c.items() if k > .5 * r[x]}
    out = []
    for k in range(len(D)):
        v = []
        for a, b, c in zip(W[0][1][k], W[1][1][k], base[k]): t = [M[0].get(a, -1), M[1].get(b, -1), c]; m, n = Counter(q for q in t if q >= 0).most_common(1)[0] if max(t) >= 0 else (-1, 0); v.append(m if n >= 2 else -1)
        out.append(v)
    return W, out
def real():
    O = pickle.load(open(T + "own_lines.pkl", "rb")); N = pickle.load(open(T + "own_t1.pkl", "rb")) if SRC != "old" else {}; get = lambda f: (O[f][0] + O[f][1] if SRC != "t1" else []) + N.get(f, [])
    def ok(f, l): c = np.asarray(l, float); P = np.concatenate(G[f]); return SRC == "old" or (c[:, 0].max() < 955 and np.median(c[:, 1]) < P[:, 1].max() + 40)      # not the picture border, not the lower lid
    return [(f, float(Z[f]), [ap(inv(pose(f)), np.asarray(l, float)) for l in get(f) if ok(f, l)]) for f in good]
def same(true, lab, ep):
    """share of returns (absent for at least one whole opening) under the old number; share of lines with their lash's main number; lashes split over numbers"""
    H = defaultdict(list)
    for k, (t, l) in enumerate(zip(true, lab)):
        for a, b in zip(t, l):
            if a >= 0 and b >= 0: H[a].append((k, b))
    ret = []; main = []; n = []
    for a, v in H.items():
        if len(v) < 6: continue
        c = Counter(b for _, b in v); main.append(c.most_common(1)[0][1] / len(v)); n.append(sum(q >= 3 for q in c.values())); by = defaultdict(list); [by[ep[k]].append(b) for k, b in v]; es = sorted(by)
        for p, q in zip(es, es[1:]):
            if q > p + 1: ret.append(Counter(by[p]).most_common(1)[0][0] == Counter(by[q]).most_common(1)[0][0])
    return np.mean(ret) if ret else np.nan, len(ret), np.mean(main), np.mean(n)
def sim(B, D, seed, move, jit=.7, false=12, p=.6):
    r = np.random.default_rng(seed); X = [L.x for L in B if L.n >= 8 and len(L.x) >= 14]; k = [r.normal(0, 1) for _ in X]; zz = np.array([z for _, z, _ in D]); q = [r.uniform(0, .6) for _ in X]; lim = [np.quantile(zz, a) for a in q]; side = r.integers(0, 2, len(X)); out = []; tr = []; own = {}
    for f, z, _ in D:
        e = EP[f]; L = []; t = []
        for i, x in enumerate(X):
            if (z < lim[i]) != bool(side[i]) and q[i] > .15: continue          # out of view for a part of the openings
            if (e, i) not in own: own[e, i] = r.normal(0, .35 * move)
            s = move * k[i] * (z - zz.mean()) / zz.std() * .8 + own[e, i] + r.normal(0, jit); T_ = tang(x); N = np.c_[-T_[:, 1], T_[:, 0]]
            for _ in range(2):                                                      # two finders
                if r.random() > p: continue
                n = len(x); m = r.integers(max(8, n // 3), n + 1); a = r.integers(0, n - m + 1); L.append((x + s * N)[a:a + m] + r.normal(0, .3, 2)); t.append(i)
        for _ in range(r.poisson(false)): x = X[r.integers(len(X))]; a = r.integers(0, max(1, len(x) - 10)); L.append(x[a:a + 12] + r.uniform(-60, 60, 2)); t.append(-1)
        out.append((f, z, L)); tr.append(t)
    return out, tr, X
def job(a):
    B, D, seed, move, z = a; globals().update(HZ=z); o, t, X = sim(B, D, seed, move); W, V = three(o); e = [EP[f] for f, _, _ in o]; R = [same(t, l, e) for l in (W[0][1], W[1][1], W[2][1], V)]; sh = [list(np.random.default_rng(seed + k).permutation(l)) for k, l in enumerate(V)]
    tr = [x for u in t for x in u]; lv = [y for l in V for y in l]; pur = defaultdict(Counter); [pur[y].update([x]) for x, y in zip(tr, lv) if y >= 0]; pu = sum(c.most_common(1)[0][1] for y, c in pur.items() if c.most_common(1)[0][0] >= 0) / max(1, sum(sum(c.values()) for c in pur.values()))
    return move, R, same(t, sh, e)[0], len(X), len({y for y, c in pur.items() if sum(c.values()) >= 6}), pu, np.mean([y >= 0 for x, y in zip(tr, lv) if x >= 0]), np.mean([y >= 0 for x, y in zip(tr, lv) if x < 0])
def hide(a):
    D, lab, seed, z = a; globals().update(HZ=z); r = np.random.default_rng(seed); e = np.array([EP[f] for f, _, _ in D]); s = r.integers(5, 35); w = (e >= s) & (e < s + 12); no = lambda m: Counter(b for k in np.flatnonzero(m) for b in set(lab[k]) if b >= 0); p, q = no(e < s), no(e >= s + 12); big = [b for b in p if p[b] >= 5 and q[b] >= 5]
    if len(big) < 6: return 0, 0, 0
    H = set(r.choice(big, len(big) // 3, replace=False)); D2 = []; keep = []
    for k, (f, z_, L) in enumerate(D): i = [i for i in range(len(L)) if not (w[k] and lab[k][i] in H)]; D2.append((f, z_, [L[j] for j in i])); keep.append(i)
    _, V = three(D2); bf = defaultdict(Counter); af = defaultdict(Counter)
    for k, l in enumerate(V):
        for i, b in zip(keep[k], l):
            if lab[k][i] in H and b >= 0 and not w[k]: (bf if e[k] < s else af)[lab[k][i]][b] += 1
    h = [x for x in H if bf[x] and af[x]]; m = {x: (bf[x].most_common(1)[0][0], af[x].most_common(1)[0][0]) for x in h}; hh = list(m); return sum(m[x][0] == m[x][1] for x in hh), sum(m[x][0] == m[y][1] for x, y in zip(hh, hh[1:] + hh[:1])), len(H)
def predict(a):
    D, cut, z = a; globals().update(HZ=z); B, _ = walk(D[:cut]); f, z_, L = D[cut]; B = [b for b in B if b.n >= 5]; o = []
    if not B: return [np.nan] * 5 + [0]
    t = cKDTree(np.concatenate([rs(np.asarray(l), 1.) for l in L]))
    for p in (0, -20, -10, 10, 20): o.append(np.mean([(t.query(b.x + b.off(f, z_) * b.nv + [p, 0])[0] < 2).mean() >= .6 for b in B]))
    return o + [len(B)]
if __name__ == "__main__":
    HZ = float(np.std([Z[f] for f in good])) / 3; D = real(); W, V = three(D); B = W[2][0]; ids = {b for l in V for b in l if b >= 0}; K = [L for L in B if L.id in ids and L.n >= 5]; pickle.dump(dict(B=[(L.id, L.x, L.obs, L.n) for L in B], V=V, walks=[w[1] for w in W], HZ=HZ, frames=[d[0] for d in D]), open(T + ("memory.pkl" if SRC == "old" else f"memory_{SRC}.pkl"), "wb"))
    ne = defaultdict(set); [ne[b].add(EP[d[0]]) for d, l in zip(D, V) for b in l if b >= 0]; print("REAL: frames", len(D), "| lashes per walk", [len([L for L in w[0] if L.n >= 5]) for w in W], "| kept by the vote", len(K), "| in 5 or more openings", sum(len(ne[L.id]) >= 5 for L in K), "| lines with a sure number %.2f" % np.mean([b >= 0 for l in V for b in l]), flush=True)
    kn = set(); g = []
    for d, l in zip(D, V): now = {b for b in l if b >= 0}; back = {b for b in now if b in kn}; g.append((d[0], len(kn | now), len(now), len(now - kn))); kn |= now
    print("grows (frame, known, seen now, new):", [g[i] for i in np.linspace(0, len(g) - 1, 9).astype(int)], flush=True)
    with ProcessPoolExecutor(int(os.environ.get("NW", 10))) as ex:
        S = list(ex.map(job, [(B, D, s, m, HZ) for m in (1.5, 3, 5) for s in range(3)]))
        for m in (1.5, 3, 5):
            q = [s for s in S if s[0] == m]
            for i, n in enumerate(("forward", "backward", "clearest first", "vote 2 of 3")): print("PLANTED own moves %.1f px, %-14s: back under the same number %.2f | lines with their lash's main number %.2f | numbers per lash %.2f" % (m, n, *(np.mean([s[1][i][j] for s in q]) for j in (0, 2, 3))))
            print("      vote: numbers shuffled %.2f | planted %d, memory %d | right lash %.2f | lines given a number %.2f, false lines %.2f" % tuple(np.mean([s[j] for s in q]) for j in range(2, 8)), flush=True)
        h = np.array(list(ex.map(hide, [(D, V, s, HZ) for s in range(20)]))); print("REAL LASHES HIDDEN for 12 openings: same number %d, a neighbour's number (control) %d, of %d hidden = %.2f" % (*h.sum(0), h[:, 0].sum() / max(1, h[:, 2].sum())), flush=True)
        ct = [i for i in range(40, len(D)) if EP[D[i][0]] != EP[D[i - 1][0]]]; v = np.array(list(ex.map(predict, [(D, c, HZ) for c in ct]))); print("PREDICT first frame of a new opening, share of remembered lashes found within 2 px: %.2f | pushed -20/-10/+10/+20 px %.2f %.2f %.2f %.2f | lashes in memory %.0f" % tuple(np.nanmean(v, 0)), flush=True)
    print("MEMORYDONE")
