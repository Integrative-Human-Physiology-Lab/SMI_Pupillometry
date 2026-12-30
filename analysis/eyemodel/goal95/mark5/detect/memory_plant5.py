"""whole chain (memory v4 -> join -> vote -> merge) on the REAL maps with planted lashes of known identity. Planted: shape of a real lash, 10-22 px beside it, moves with the real movement field from one frame + own smooth sideways move (sd per opening), in view in 60 % of the openings, only a stretch of 55-100 %, line jitter .7 px. Limit: strength like the finder's answer on a clear lash (.6-1).
Scores: pairs of frames in different openings, planted lash in view in both: same number / different number / not found. usage: memory_plant.py own_move_px ..."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from memory_vote import *; import lash_memory5; from lash_memory5 import walk4; import lash_memory as q
NP = 12
def plant(seed, mv):
    r = np.random.default_rng(seed); ref = max(good, key=lambda f: Z[f]) if seed % 2 else good[len(good) // 2]; C = [rs(np.asarray(l, float)) for l in G[ref]]; C = [c for c in C if len(c) >= 12]; P = []; eps = sorted(set(EP.values())); allp = np.concatenate(C)
    while len(P) < NP:
        c = C[r.integers(len(C))]; n = nrm_(c); s = r.choice([-1, 1]) * r.uniform(10, 22); u = np.linspace(-1, 1, len(c)); x = c + (s + r.normal(0, 3) * u + r.normal(0, 3) * u ** 2)[:, None] * n
        if x.min() > 8 and x[:, 0].max() < 930 and all(np.median(cKDTree(p).query(x)[0]) > 9 for p in P): P.append(rs(x))
    out = defaultdict(list); own = {(k, e): r.normal(0, mv, 2) for k in range(NP) for e in eps}; vis = {(k, e): r.random() < .6 for k in range(NP) for e in eps}
    for f in good:
        H_, F = field(ref, f) if f != ref else (np.eye(3)[:2], np.zeros((1080, 960, 2), np.float32))
        for k, x in enumerate(P):
            y = carry(x, H_, F); y = rs(np.c_[g1(y[:, 0], 2), g1(y[:, 1], 2)]); a, b = own[k, EP[f]]; u = np.linspace(0, 1, len(y)); y = y + ((a * (1 - u) + (a + b) / 2 * u))[:, None] * nrm_(y)
            if len(y) < 9 or len(y) > MAXN or y.min() < 5 or y[:, 0].max() > 945 or y[:, 1].max() > 1065: continue
            L_ = max(8, int(len(y) * r.uniform(.55, 1))); i = r.integers(0, len(y) - L_ + 1); out[f].append((k, y, y[i:i + L_], vis[k, EP[f]] and r.random() < .85, r.uniform(.6, 1)))
    return dict(out)
def draw(E, x, v):
    p = (x + .5) * .6 - .5; t = tang(x); b = (np.arctan2(t[:, 1], t[:, 0]) % np.pi) / np.pi * 12
    for q_ in range(12):
        d = np.abs((b - q_ + 6) % 12 - 6); m = np.zeros(E.shape[1:], np.float32)
        for i in range(len(p) - 1):
            if d[i] < 1.2: cv2.line(m, *[tuple(int(round(c * 16)) for c in z) for z in (p[i], p[i + 1])], float(v * min(1, 1.2 - d[i])), 1, cv2.LINE_8, 4)
        E[q_] = np.maximum(E[q_], cv2.GaussianBlur(m, (0, 0), .6) * 1.3)
    return np.minimum(E, 1)
def run(a):
    k, o, seed, mv = a; S_ = plant(seed, mv); r = np.random.default_rng(seed + 99); LN = lines_of("t1"); LN = {f: list(LN[f]) + [x + r.normal(0, .7) * nrm_(x) for _, _, x, v, _ in S_.get(f, []) if v] for f in good}
    def get(f):
        E = evid("t1", f)
        for _, _, x, v, w in S_.get(f, []):
            if v: E = draw(E, x, w)
        return E
    B, R = walk4([good[i] for i in o], get, LN); return k, seed, mv, B, join(B)
def score(S_, num):       # num: frame -> {number: points seen}
    I = defaultdict(list)
    for f in good:
        t = [(n, cKDTree(p)) for n, p in num.get(f, {}).items()]
        for k, _, x, v, _ in S_.get(f, []):
            if v: c = [((tr.query(x)[0] < 2.5).mean(), n) for n, tr in t]; h = max(c, default=(0, None)); I[k].append((EP[f], h[1] if h[0] >= .5 else None))
    s = d = n = 0
    for v in I.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if v[i][0] != v[j][0]: a, b = v[i][1], v[j][1]; n += 1; s += a is not None and a == b; d += None not in (a, b) and a != b
    return s / n, d / n, 1 - (s + d) / n, np.mean([x[1] is not None for v in I.values() for x in v])
if __name__ == "__main__":
    q.HZ = float(np.std([Z[f] for f in good])) / 3; O = q.orders([(f, float(Z[f]), []) for f in good]); J = [(k, O[k], sd, mv) for mv in map(float, sys.argv[1:]) for sd in (1, 2) for k in range(3)]; H = defaultdict(dict)
    with ProcessPoolExecutor(6) as ex:
        for k, sd, mv, B, up in ex.map(run, J): H[mv, sd][k] = (B, up)
    A = defaultdict(list)
    for (mv, sd), h in H.items():
        S_ = plant(sd, mv); g = load3([h[k][0] for k in range(3)], [h[k][1] for k in range(3)])
        for k, n in enumerate(("forward", "backward", "clearest first")):
            A[mv, n + ", pieces"].append(score(S_, {f: {b[0]: b[6][f][0] for b in h[k][0] if f in b[6] and b[6][f][1]} for f in good})); A[mv, n + ", joined"].append(score(S_, {f: {i: np.concatenate([x for x, s in at[f] if s]) for i, at in g[k].items() if f in at and any(s for _, s in at[f])} for f in good}))
        L = final(g); A[mv, "vote + merge"].append(score(S_, {f: {i: np.concatenate(at[f][0]) for i, (_, at) in enumerate(L) if f in at and at[f][1]} for f in good}))
    for (mv, n), v in A.items(): print("PLANTED own move %.1f px, %-24s same number %.2f | wrong number %.2f | missed %.2f | found when in view %.2f" % (mv, n, *np.mean(v, 0)), flush=True)
    print("PLANTDONE")
