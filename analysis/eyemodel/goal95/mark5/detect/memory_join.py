"""join pieces of one lash: two numbers belong together when, over many frames, one lies on the other or continues it in a straight way (gap < 12 px, sideways < 3 px, direction < 15 deg), and they are not seen side by side. places at frames where a piece is out of view come from its prediction. Checks: same pairing early and late before / after; control = numbers joined at random with the same group sizes.
Rows used: WhiskEras stitching (cone), Vid2Curve (decide over many frames), Whisk (shared stretch)."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from lash_memory4 import *
def rel(a, b):        # 1 on one line or continuing, -1 side by side, 0 no say
    d, k = cKDTree(b).query(a); ta, tb = tang(a), tang(b); inn = (k > 0) & (k < len(b) - 1)
    if inn.sum() >= 4:
        s = np.median(d[inn]); par = np.median(np.abs((ta[inn] * tb[k[inn]]).sum(1))) > .95; return (1 if s < 2.2 else -1 if s > 3.5 else 0) if par else -1
    e = [(np.hypot(*(p - q)), p, q, u, v) for p, u in ((a[0], -ta[:4].mean(0)), (a[-1], ta[-4:].mean(0))) for q, v in ((b[0], -tb[:4].mean(0)), (b[-1], tb[-4:].mean(0)))]; g, p, q, u, v = min(e, key=lambda t: t[0])
    if g > 60: return 0
    u = u / (np.hypot(*u) + 1e-9); v = v / (np.hypot(*v) + 1e-9); w = q - p; al = w @ u; sd = abs(w[0] * u[1] - w[1] * u[0]); return 1 if u @ v < -.96 and -4 < al < 12 and sd < 3 else 0
def join(B, need=8, share=.7):
    K = {b[0]: b for b in B if b[1] >= 5 and b[1] / b[2] >= .25}; I = list(K); up = {i: i for i in I}; pr = []
    def root(i):
        while up[i] != i: i = up[i]
        return i
    for x, i in enumerate(I):
        for j in I[x + 1:]:
            fr = [f for f in K[i][6] if f in K[j][6]]; fr = [f for f in fr if K[i][6][f][1] or K[j][6][f][1]]
            if len(fr) < need: continue
            fr = fr[:: max(1, len(fr) // 40)]; r = []
            for f in fr:
                a, b = K[i][6][f][0].astype(float), K[j][6][f][0].astype(float)
                if (a.min(0) - 14 > b.max(0)).any() or (b.min(0) - 14 > a.max(0)).any(): r.append(0); continue
                r.append(rel(a, b) if len(a) <= len(b) else rel(b, a))
            r = np.array(r); p, m = (r == 1).mean(), (r == -1).mean()
            if p >= share and m < .12: pr.append((p - m, i, j))
    grp = {i: {i} for i in I}; no = Counter(); ok = {(i, j) for _, i, j in pr}
    for _, i, j in sorted(pr, reverse=True):
        a, b = root(i), root(j)
        if a != b: up[b] = a; grp[a] |= grp.pop(b)
    return {i: root(i) for i in I}
def merged(R, up):
    o = {}
    for f, d in R.items():
        g = defaultdict(list)
        for i, (x, v) in d.items():
            if i in up: g[up[i]].append(x)
        o[f] = {i: (np.concatenate(x), None) for i, x in g.items()}
    return o
def rnd(up, seed): r = np.random.default_rng(seed); I = list(up); p = r.permutation(len(I)); v = [up[i] for i in I]; return {I[k]: v[p[k]] for k in range(len(I))}
def close_(a, b): d = cKDTree(b).query(a)[0]; e = cKDTree(a).query(b)[0]; return max((d < 2.5).mean(), (e < 2.5).mean()) >= .6 and min((d < 2.5).sum(), (e < 2.5).sum()) >= 5
def go_(k): B, R = pickle.load(open(T + f"memory4_{k}.pkl", "rb")); up = join(B); return k, up, len(up), len(set(up.values()))
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        W = {}
        for k, up, a, b in ex.map(go_, range(6)): W[k] = up; print("pass", k, "pieces", a, "-> lashes", b, flush=True)
        pickle.dump(W, open(T + "memory4_join.pkl", "wb")); R = {k: pickle.load(open(T + f"memory4_{k}.pkl", "rb"))[1] for k in range(6)}; idn = {k: {i: i for i in W[k]} for k in W}
        P = [("shadow finder: forward against backward", 0, 1), ("shadow finder: forward against clearest first", 0, 2), ("older finder: forward against backward", 3, 4), ("shadow against older finder, clearest first", 2, 5)]
        for nm, U in (("pieces", idn), ("joined", W), ("joined at random", {k: rnd(W[k], k) for k in W})):
            for (n, a, b), (k, s) in zip(P, ex.map(halves, [(merged(R[a], U[a]), merged(R[b], U[b]), good) for _, a, b in P])): print("SAME LASH EARLY AND LATE %-17s %-46s %d of %d = %.2f" % (nm, n, s, k, s / max(k, 1)), flush=True)
    print("JOINDONE")
