"""2-of-3 vote over the three joined passes of memory v4 (shadow finder): lashes of two passes are the same when they lie on each other in most frames where both see them; kept when at least 2 passes agree. Lines that do not ride on the upper lid (place against eye opening) are taken out. Writes track/memory_final.pkl and the block "memory" of lashview/lines.json.
state per frame: new (first opening), seen, back (seen again after an opening without it), remembered (predicted place only)."""
import sys, json, os; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from memory_join import *
def load3(BB=None, W=None):
    W = W or pickle.load(open(T + "memory4_join.pkl", "rb")); o = []
    for k in range(3):
        B = BB[k] if BB else pickle.load(open(T + f"memory4_{k}.pkl", "rb"))[0]; D = {b[0]: b for b in B}; g = defaultdict(dict)
        for i, r in W[k].items():
            for f, (x, s) in D[i][6].items(): g[r].setdefault(f, []).append((np.asarray(x, float), s))
        o.append(g)
    return o
def pairs(a):
    A, B, i, j = a; r = []
    for x, p in A.items():
        for y, q in B.items():
            fr = [f for f in p if f in q and any(s for _, s in p[f]) and any(s for _, s in q[f])]
            if len(fr) < 5: continue
            fr = fr[:: max(1, len(fr) // 30)]; h = np.mean([close_(np.concatenate([c for c, s in p[f] if s]), np.concatenate([c for c, s in q[f] if s])) for f in fr])
            if h >= .6: r.append((h, (i, x), (j, y)))
    return r
def final(G):
    E = sorted(sum(map(pairs, [(G[i], G[j], i, j) for i, j in ((0, 1), (0, 2), (1, 2))]), []), reverse=True)
    C = {(k, i): {(k, i)} for k in range(3) for i in G[k]}
    for h, a, b in E:         # one lash per pass in a group, surest first
        if C[a] is C[b] or {k for k, _ in C[a]} & {k for k, _ in C[b]}: continue
        u = C[a] | C[b]
        for m in u: C[m] = u
    U = list({id(c): c for c in C.values()}.values()); V = [c for c in U if len(c) >= 2]; print("lashes per pass", [len(g) for g in G], "| groups", len(U), "| agreed by 2 or 3 passes", len(V), "| by all 3", sum(len(c) == 3 for c in V)); L = []
    for c in V:
        at = {}
        for f in good:
            a = [G[k][i][f] for k, i in c if f in G[k][i]]
            if not a: continue
            s = [[x for x, z in q if z] for q in a]; s = [q for q in s if q]
            at[f] = (max(s, key=lambda q: sum(map(len, q))), True) if s else (max(([x for x, _ in q] for q in a), key=lambda q: sum(map(len, q))), False)
        L.append((c, at))
    def slope(at): fr = [f for f in at if at[f][1]]; z = np.array([Z[f] for f in fr]); y = np.array([np.concatenate(at[f][0])[:, 1].mean() for f in fr]); return np.polyfit(z, y, 1)[0] if len(fr) >= 8 and np.ptp(z) > 0 else np.nan
    sl = np.array([slope(at) for _, at in L]); md = np.nanmedian(sl); my = np.array([np.median([np.concatenate(x)[:, 1].mean() for x, s in at.values() if s]) for _, at in L]); print("movement with the lid, px per unit opening: median %.2f" % md); order = np.argsort(sl)
    print("slope / middle height:", " ".join("%.0f/%.0f" % (sl[i], my[i]) for i in order)); keep = [i for i in range(len(L)) if np.isfinite(sl[i]) and sl[i] / md > .3]; print("ride on the upper lid", len(keep), "| taken out", len(L) - len(keep))
    L2 = [L[i] for i in keep]; n0 = len(L2)
    while True:               # two numbers on one lash: on each other in 60 % of the frames where both are seen -> one lash
        best = max(((r[0], i, j) for i in range(len(L2)) for j in range(i + 1, len(L2)) for r in pairs(({0: {f: [(x, z) for x in xs] for f, (xs, z) in L2[i][1].items()}}, {0: {f: [(x, z) for x in xs] for f, (xs, z) in L2[j][1].items()}}, 0, 1))), default=None)
        if best is None: break
        _, i, j = best; a, b = L2[i][1], L2[j][1]; m = {}
        for f in set(a) | set(b): q = [d[f] for d in (a, b) if f in d]; q = [z for z in q if z[1]] or q; m[f] = max(q, key=lambda z: sum(map(len, z[0])))
        L2[i] = (L2[i][0] | L2[j][0], m); L2.pop(j)
    print("doubles merged:", n0, "->", len(L2)); return L2
if __name__ == "__main__":
    L = final(load3()); keep = range(len(L))
    K = sorted((L[i] for i in keep), key=lambda c: np.median([np.concatenate(x)[:, 0].mean() for x, _ in c[1].values()])); F = {}; eps = sorted(set(EP.values())); n = Counter()
    for m, (_, at) in enumerate(K):
        se = {EP[f] for f in at if at[f][1]}; first = min(se)
        for f, (xs, s) in at.items():
            st = "remembered" if not s else "new" if EP[f] == first else "seen" if EP[f] - 1 in se else "back"; n[st] += 1
            for x in xs: F.setdefault(str(f), []).append([f"M{m + 1}", st, np.round(x[::2] if len(x) > 12 else x, 1).tolist()])
    print("lash places by state", dict(n), "| lashes seen per frame, middle %.0f" % np.median([len({l[0] for l in F.get(str(f), []) if l[1] != "remembered"}) for f in good]), "| openings per lash, middle %.0f of %d" % (np.median([len({EP[f] for f in at if at[f][1]}) for _, at in K]), len(eps)))
    pickle.dump([at for _, at in K], open(T + "memory_final.pkl", "wb")); p = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/lashview/lines.json"; J = json.load(open(p)); J["memory"] = F; json.dump(J, open(p + ".t", "w")); os.replace(p + ".t", p); print("VOTEDONE")
