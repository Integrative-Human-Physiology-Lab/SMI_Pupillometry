"""LASH MEMORY v3 (ideas 177, 178). A remembered lash looks for ITSELF in the finder's map near the place it should be (Whisk: predict and look; WhiskEras: predict, reject, rescue), surest lash first; what it uses is taken away from the others (no two lashes on one line). Lines nobody explains become new lashes. Out of view = kept.
Rows used: 12 directions (crossing lashes stay apart), flat pose, own sideways move remembered by eye opening, neighbours move alike, short pieces with their own support, surest first, forward and backward, nothing forgotten. Left out: clumps, depth, frames outside the 238.
Tests: planted (identity known); two finders = two separate memories must pair the same lashes early and late; next opening predicted, control pushed aside. Pose from the old average list."""
import sys, os; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from lash_memory import *
from scipy.ndimage import map_coordinates as mc
OF_ = np.arange(-8, 8.01, .5); TL = np.array([-.06, -.03, 0, .03, .06]); EV = {"t1": "D:/Komisaruk_Lab/Iris Study/_cache_t1/", "d3": "D:/Komisaruk_Lab/Iris Study/_cache_d3/"}
def evid(src, f): return np.load(EV[src] + f"{f}.npy").astype(np.float32) / 255
def look(E, P, T_):          # map value at points P (...,2) in frame px, in the direction T_
    H, W = E.shape[1:]; x = np.clip((P[..., 0] + .5) * .6 - .5, 0, W - 1.01); y = np.clip((P[..., 1] + .5) * .6 - .5, 0, H - 1.01); b = (np.arctan2(T_[..., 1], T_[..., 0]) % np.pi) / np.pi * 12 % 12; b0 = np.floor(b).astype(int); xi = x.astype(int); yi = y.astype(int); fx = x - xi; fy = y - yi
    g = lambda q: E[q, yi, xi] * (1 - fx) * (1 - fy) + E[q, yi, xi + 1] * fx * (1 - fy) + E[q, yi + 1, xi] * (1 - fx) * fy + E[q, yi + 1, xi + 1] * fx * fy
    return np.minimum(np.maximum(g((b0 - 1) % 12), g((b0 + 2) % 12)) + g(b0 % 12) + g((b0 + 1) % 12), 1.)
def place(E, M, L, s0, com, reach=8.):    # best sideways shift + tilt of lash L in this picture; returns score, shift, tilt, support per point
    n = len(L.x); u = (np.arange(n) - (n - 1) / 2) * 3.; o = s0 + com + OF_[np.abs(OF_) <= reach][:, None, None] + TL[None, :, None] * u; X = L.x[None, None] + o[..., None] * L.nv; P = X @ M[:, :2].T + M[:, 2]; T_ = L.t @ M[:, :2].T; v = look(E, P, np.broadcast_to(T_, P.shape)); w = np.minimum(1, np.abs(np.arange(n) - (n - 1) / 2) * 0 + 1)
    d = OF_[np.abs(OF_) <= reach]; S = (v * w).mean(2) - .0045 * d[:, None] ** 2 - 1.2 * np.abs(TL)[None]; i, j = np.unravel_index(S.argmax(), S.shape); return float(S[i, j]), float(s0 + com + d[i]), float(TL[j]), v[i, j]
def curve(L, s, t): n = len(L.x); return L.x + (s + t * (np.arange(n) - (n - 1) / 2) * 3.)[:, None] * L.nv
def wipe(E, P):              # take the used line away, only in its own direction
    Q = (P + .5) * .6 - .5; T_ = tang(P); k = int(round((np.median(np.arctan2(T_[:, 1], T_[:, 0]) % np.pi)) / np.pi * 12)) % 12; m = np.zeros(E.shape[1:], np.uint8); cv2.polylines(m, [(Q * 16).round().astype(np.int32)], False, 1, 3, cv2.LINE_8, 4); m = m > 0
    b = np.round((np.arctan2(T_[:, 1], T_[:, 0]) % np.pi) / np.pi * 12).astype(int) % 12
    for q in {(a + d) % 12 for a in set(b.tolist()) for d in (-1, 0, 1)} | {k}: E[q][m] *= .1
def walk3(D, get, need=3, lim=.33):
    """D: list of (frame, openness, lines); get(frame) -> map. returns lashes and per frame {number: (curve in common px, support)}"""
    B = []; out = []; nid = 0
    for st, (f, z, lines) in enumerate(D):
        E = get(f).copy(); M = pose(f) if f in G else np.array([[1, 0, 0], [0, 1, 0.]]); s0 = {L.id: L.off(f, z) for L in B}; com = np.zeros(6); got = {}
        cf = lambda L: 0. if not com.any() else float(L.nv[len(L.x) // 2] @ np.array([np.r_[(L.x.mean(0) - REF.mean(0)) / 200, 1] @ com[:3], np.r_[(L.x.mean(0) - REF.mean(0)) / 200, 1] @ com[3:]]))
        sure = [L for L in B if L.n >= need]
        if len(sure) >= 6:   # what all do together, from a first free look
            A = []; y = []; w0 = []
            for L in sure:
                r = place(E, M, L, s0[L.id], 0.); n = L.nv[len(L.x) // 2]; u = np.r_[(L.x.mean(0) - REF.mean(0)) / 200, 1]
                if r[0] > .45: A.append(np.r_[n[0] * u, n[1] * u]); y.append(r[1] - s0[L.id]); w0.append(r[0])
            if len(A) >= 6:
                A = np.array(A); y = np.array(y); w0 = np.array(w0); w = w0
                for _ in range(8): W = A * w[:, None]; com = np.linalg.solve(W.T @ A + np.diag([2, 2, .5] * 2), W.T @ y); w = w0 / np.maximum(1, np.abs(y - A @ com))
        q = sorted(((place(E, M, L, s0[L.id], cf(L), 5.)[0] + .02 * min(L.n, 10), L.id, L) for L in B), key=lambda t: -t[0])
        for sc, i, L in q:   # surest first; look again, because earlier ones took their lines
            if sc < lim: continue
            s, a, t, v = place(E, M, L, s0[i], cf(L), 5. if L.n >= need else 3.); good_ = v > .3
            if s < lim or good_.sum() < max(6, .35 * len(v)): continue
            x = curve(L, a, t); got[i] = (x, v); wipe(E, ap(M, x)); L.obs.append((f, z, a - cf(L))); L.n += 1; L.last = f; L.step = st
        # lines nobody explained; or the longer end of a lash
        U = [(L, cKDTree(got[L.id][0]), tang(got[L.id][0])) for L in B if L.id in got]
        for l in sorted((rs(np.asarray(l, float)) for l in lines), key=lambda l: -len(l)):
            if len(l) < 9: continue
            t = tang(l); free = np.ones(len(l), bool); best = None
            for L, tr, tg in U:
                d, k = tr.query(l); c = (d < 3) & (np.abs((t * tg[k]).sum(1)) > .93); free &= ~c
                if c.sum() >= 5 and (best is None or c.sum() > best[1]): best = (L, c.sum(), d, k)
            if best and free.mean() < .6:
                L, _, d, k = best
                if L.n >= need:
                    x = got[L.id][0]; fw = (t * tang(x)[k]).sum(1).mean() > 0
                    for e, front in (((k == 0) & (d > 3), True), ((k == len(x) - 1) & (d > 3), False)):
                        if 3 <= e.sum() <= 25:
                            w = (l if fw else l[::-1])[e if fw else e[::-1]]; edge = x[0] if front else x[-1]
                            if np.hypot(*((w[-1] if front else w[0]) - edge)) < 9: L.grow = getattr(L, "grow", {}); L.grow.setdefault(front, []).append(w - (edge - (L.x[0] if front else L.x[-1])))
                continue
            if free.mean() < .6 or look(evid_cache(get, f), ap(M, l), t @ M[:, :2].T).mean() < .4: continue
            L = Lash(nid, f, l, z); L.step = st; nid += 1; B.append(L); U.append((L, cKDTree(l), t)); got[L.id] = (l, np.ones(len(l)))
        for L in B:
            for front, w in list(getattr(L, "grow", {}).items()):
                if len(w) >= 3: x = sorted(w, key=len)[len(w) // 2]; L.x = rs(np.vstack([x, L.x] if front else [L.x, x])); L.grow[front] = []; L.set()
        B = [L for L in B if L.n >= need or st - L.step < 10]; out.append((f, got))
    keep = {L.id for L in B if L.n >= need}; return B, [(f, {i: g for i, g in d.items() if i in keep}) for f, d in out]
_ec = {}
def evid_cache(get, f):
    if f not in _ec: _ec.clear(); _ec[f] = get(f)
    return _ec[f]
def close(a, b): d = cKDTree(b).query(a)[0]; e = cKDTree(a).query(b)[0]; return max((d < 2.5).mean(), (e < 2.5).mean()) >= .6 and min((d < 2.5).sum(), (e < 2.5).sum()) >= 5
def pairs(A, B_, fr):        # how often lash i of memory A lies on lash j of memory B
    C = Counter()
    for f in fr:
        for i, (x, _) in A[f].items():
            for j, (y, _) in B_[f].items():
                if np.abs(x.mean(0) - y.mean(0)).max() < 120 and close(x, y): C[i, j] += 1
    return C
def best(C): r = defaultdict(Counter); [r[i].update({j: n}) for (i, j), n in C.items()]; return {i: c.most_common(1)[0] for i, c in r.items()}
def halves(a):
    A, B_, fr = a; h = len(fr) // 2; E1, E2 = best(pairs(A, B_, fr[:h])), best(pairs(A, B_, fr[h:])); K = [i for i in E1 if i in E2 and E1[i][1] >= 3 and E2[i][1] >= 3]; return len(K), sum(E1[i][0] == E2[i][0] for i in K)
def run(a):
    D, src, o, z = a; import lash_memory as q; q.HZ = z; B, R = walk3([D[i] for i in o], lambda f: evid(src, f)); return B, dict(R)
def plant(a):
    X, D, seed, move, z = a; import lash_memory as q; q.HZ = z; r = np.random.default_rng(seed); B = [Lash(i, 0, x, 0) for i, x in enumerate(X)]; o, tr, XX = simx(B, D, r, move); mp = {}
    for (f, _, L), pr in zip(o, tr[1]):
        E = np.zeros((12, 648, 576), np.float32); M = pose(f)
        for l, s in zip(L, pr):
            P = ap(M, l); b = np.median(np.arctan2(*(tang(P)[:, ::-1].T)) % np.pi) / np.pi * 12
            for k, w in ((int(b) % 12, 1 - b % 1), ((int(b) + 1) % 12, b % 1)): m = np.zeros((648, 576), np.float32); cv2.polylines(m, [(((P + .5) * .6 - .5) * 16).round().astype(np.int32)], False, 1., 2, cv2.LINE_AA, 4); E[k] = np.maximum(E[k], m * w * s)
        mp[f] = E
    B2, R = walk3(o, lambda f: mp[f]); lab = []
    for (f, _, L), t, (_, g) in zip(o, tr[0], R):      # which number sits on each planted line
        v = []
        for l in L: c = [(cKDTree(x).query(l)[0].mean(), i) for i, (x, _) in g.items() if np.abs(x.mean(0) - l.mean(0)).max() < 150]; m = min(c) if c else (9, -1); v.append(m[1] if m[0] < 2.5 else -1)
        lab.append(v)
    e = [EP[f] for f, _, _ in o]; S = same(tr[0], lab, e); sh = [list(r.permutation(l)) for l in lab]; seen = np.mean([y >= 0 for t, l in zip(tr[0], lab) for x, y in zip(t, l) if x >= 0]); return move, S, same(tr[0], sh, e)[0], len(XX), sum(L.n >= 5 for L in B2), seen
def simx(B, D, r, move):
    k = r.normal(0, 1, len(B)); zz = np.array([z for _, z, _ in D]); q = r.uniform(0, .6, len(B)); lim = np.array([np.quantile(zz, a) for a in q]); side = r.integers(0, 2, len(B)).astype(bool); own = {}; o = []; tr = []; pw = []
    for f, z, _ in D:
        L = []; t = []; p = []; e = EP[f]
        for i, b in enumerate(B):
            if (z < lim[i]) != side[i] and q[i] > .15: continue
            if (e, i) not in own: own[e, i] = r.normal(0, .35 * move)
            if r.random() > .75: continue
            n = len(b.x); m = r.integers(max(9, n // 2), n + 1) if n > 9 else n; a = r.integers(0, n - m + 1); L.append((b.x + (move * k[i] * (z - zz.mean()) / zz.std() * .8 + own[e, i] + r.normal(0, .5)) * b.nv)[a:a + m]); t.append(i); p.append(r.uniform(.5, 1))
        for _ in range(r.poisson(8)): x = B[r.integers(len(B))].x; a = r.integers(0, max(1, len(x) - 12)); L.append(x[a:a + 12] + r.uniform(-60, 60, 2)); t.append(-1); p.append(.7)
        o.append((f, z, L)); tr.append(t); pw.append(p)
    return o, (tr, pw), B
def ahead(a):
    D, src, cut, z = a; import lash_memory as q; q.HZ = z; get = lambda f: evid(src, f); B, _ = walk3(D[:cut], get); f, z_, _ = D[cut]; E = get(f); E2 = evid("d3" if src == "t1" else "t1", f); M = pose(f); B = [L for L in B if L.n >= 5]; o = []
    for p in (0, -25, -15, 15, 25):
        s = []; k = []
        for L in B: r = place(E, M, L, L.off(f, z_) + p, 0., 4.); s.append(r[0] > .33 and (r[3] > .3).mean() > .35); x = curve(L, r[1], r[2]); k.append((look(E2, ap(M, x), L.t @ M[:, :2].T) > .3).mean() if s[-1] else np.nan)
        o += [np.mean(s), np.nanmean(k) if any(s) else np.nan]
    return o + [len(B)]
if __name__ == "__main__":
    HZ = float(np.std([Z[f] for f in good])) / 3; import lash_memory as q; q.HZ = HZ; os.environ["LINES"] = "t1"; q.SRC = "t1"; D1 = real(); OL = pickle.load(open(T + "own_lines.pkl", "rb")); Dd = [(f, z, [ap(inv(pose(f)), np.asarray(l, float)) for l in OL[f][1]]) for f, z, _ in D1]; O = orders(D1); fr = [d[0] for d in D1]
    with ProcessPoolExecutor(6) as ex:
        W = list(ex.map(run, [(D1, "t1", o, HZ) for o in O] + [(Dd, "d3", o, HZ) for o in O])); pickle.dump(dict(W=[([(L.id, L.x, L.obs, L.n) for L in B], R) for B, R in W], HZ=HZ), open(T + "memory3.pkl", "wb"))
        for n, (B, R) in zip(("shadow finder, forward", "shadow finder, backward", "shadow finder, clearest first", "older finder, forward", "older finder, backward", "older finder, clearest first"), W):
            k = [L for L in B if L.n >= 5]; ops = [len({EP[f] for f, *_ in L.obs}) for L in k]; print("%-30s lashes %d, in 5+ openings %d | seen per frame %.0f" % (n, len(k), sum(o >= 5 for o in ops), np.mean([len(R[f]) for f in fr])), flush=True)
        P = [("shadow finder: forward against backward", 0, 1), ("shadow finder: forward against clearest first", 0, 2), ("shadow finder against older finder", 2, 5)]
        for (n, a, b), (k, s) in zip(P, ex.map(halves, [(W[a][1], W[b][1], fr) for _, a, b in P])): print("SAME LASH EARLY AND LATE, %-46s %d of %d = %.2f" % (n, s, k, s / max(k, 1)), flush=True)
        X = [L.x for L in W[2][0] if L.n >= 8 and len(L.x) >= 12]; S = list(ex.map(plant, [(X, D1, s, m, HZ) for m in (1.5, 3, 5) for s in range(3)]))
        for m in (1.5, 3, 5): v = [s for s in S if s[0] == m]; print("PLANTED own moves %.1f px: back under the same number %.2f (shuffled %.2f) | lines with their lash's main number %.2f, numbers per lash %.2f | planted %d, memory %d | planted lines with a number %.2f" % (m, *(np.mean([s[1][0] for s in v]), np.mean([s[2] for s in v]), np.mean([s[1][2] for s in v]), np.mean([s[1][3] for s in v])), np.mean([s[3] for s in v]), np.mean([s[4] for s in v]), np.mean([s[5] for s in v])), flush=True)
        ct = [i for i in range(40, len(D1)) if EP[fr[i]] != EP[fr[i - 1]]]; v = np.nanmean(np.array(list(ex.map(ahead, [(D1, "t1", c, HZ) for c in ct]))), 0); print("NEXT OPENING: remembered lashes seen %.2f, pushed -25/-15/+15/+25 px %.2f %.2f %.2f %.2f | the OTHER finder agrees there %.2f, pushed %.2f %.2f %.2f %.2f | in memory %.0f" % (v[0], v[2], v[4], v[6], v[8], v[1], v[3], v[5], v[7], v[9], v[10]))
    print("MEMORY3DONE")
