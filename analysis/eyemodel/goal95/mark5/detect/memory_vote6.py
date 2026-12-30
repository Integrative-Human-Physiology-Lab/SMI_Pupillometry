"""2-of-3 vote over the three joined passes of memory v4 (shadow finder): lashes of two passes are the same when they lie on each other in most frames where both see them; kept when at least 2 passes agree. Lines that do not ride on the upper lid (place against eye opening) are taken out. Writes track/memory6_final.pkl and the block "memory" of lashview/lines.json.
state per frame: new (first opening), seen, back (seen again after an opening without it), remembered (predicted place only)."""
import sys, json, os; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from memory_join import *
def load3(BB=None, W=None):
    W = W or pickle.load(open(T + "memory6_join.pkl", "rb")); o = []
    for k in range(3):
        B = BB[k] if BB else pickle.load(open(T + f"memory6_{k}.pkl", "rb"))[0]; D = {b[0]: b for b in B}; g = defaultdict(dict)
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
def trim(x, Es):      # cut hooks (turn > 50 deg within 5 points near an end) and ends without support of either finder
    x = rs(np.asarray(x, float)); n = len(x)
    if n < 8: return x
    t = tang(x); a = np.unwrap(np.arctan2(t[:, 1], t[:, 0])); h = n // 2; lo, hi = 0, n; q = np.abs(a[5:] - a[:-5]) > np.radians(50)
    L_ = np.flatnonzero(q[:max(h - 5, 0)]); R_ = np.flatnonzero(q[h:]) + h
    if len(L_): lo = L_[-1] + 5
    if len(R_): hi = R_[0] + 1
    v = np.max([look(E, x, t) for E in Es], 0); g = runs(v, .2, 5); g = [(max(p, lo), min(w, hi)) for p, w in g if min(w, hi) - max(p, lo) >= 5]
    if not g: return x[lo:hi]
    return x[max(lo, g[0][0] - 2):min(hi, g[-1][1] + 2)]
if __name__ == "__main__":
    from lash_memory5 import runs; import lash_memory6
    BB = [pickle.load(open(T + f"memory6_{k}.pkl", "rb"))[0] for k in range(3)]
    with ProcessPoolExecutor(3) as ex: UP = list(ex.map(join, BB))
    pickle.dump(dict(enumerate(UP)), open(T + "memory6_join.pkl", "wb")); L = final(load3(BB, UP)); keep = range(len(L))
    ec = {}; ref = {f: np.array([l[np.argmin(np.asarray(l)[:, 1])] for l in G[f]]) for f in good}      # tops of the 22 known lashes = where the lid border is
    above = []
    for i in keep:
        at = L[i][1]; hgt = []
        for f, (xs, s) in at.items():
            if not s: continue
            b = np.polyfit(ref[f][:, 0], ref[f][:, 1], 1); c = np.concatenate(xs); hgt.append(np.median(c[:, 1] - np.polyval(b, c[:, 0])))
        above.append(np.median(hgt))
    print("middle of each lash below (+) the line through the known roots, px:", np.sort(np.round(above)).astype(int)); keep = [i for i, h in zip(keep, above) if h > -45]; print("on the lid skin, taken out:", len(above) - len(keep))
    for f in good:
        Es = [evid("t2", f), evid("d3", f)]
        for i in keep:
            at = L[i][1]
            if f in at and at[f][1]: at[f] = ([y for y in (trim(x, Es) for x in at[f][0]) if len(y) >= 5] or at[f][0], True)
    K = sorted((L[i] for i in keep), key=lambda c: np.median([np.concatenate(x)[:, 0].mean() for x, _ in c[1].values()])); F = {}; eps = sorted(set(EP.values())); n = Counter()
    for m, (_, at) in enumerate(K):
        se = {EP[f] for f in at if at[f][1]}; first = min(se)
        for f, (xs, s) in at.items():
            st = "remembered" if not s else "new" if EP[f] == first else "seen" if EP[f] - 1 in se else "back"; n[st] += 1
            for x in xs: F.setdefault(str(f), []).append([f"M{m + 1}", st, np.round(x[::2] if len(x) > 12 else x, 1).tolist()])
    print("lash places by state", dict(n), "| lashes seen per frame, middle %.0f" % np.median([len({l[0] for l in F.get(str(f), []) if l[1] != "remembered"}) for f in good]), "| openings per lash, middle %.0f of %d" % (np.median([len({EP[f] for f in at if at[f][1]}) for _, at in K]), len(eps)))
    pickle.dump([at for _, at in K], open(T + "memory6_final.pkl", "wb")); p = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/lashview/lines.json"; J = json.load(open(p)); J["memory"] = F; json.dump(J, open(p + ".t", "w")); os.replace(p + ".t", p); print("VOTEDONE")
