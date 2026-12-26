"""amendment 1 checks of the fine map (closing data: REG=close). usage: px_fine_check.py [n draws]"""
import px_fine_test as T; from px_fine_test import *
LK = [(a, b) for a in (-.6, -.3, 0, .3, .6) for b in (-.6, -.3, 0, .3, .6)]
def deleak(Z):
    """remove per sample the regression on the stretch texture's x and y gradient (= small eye shift)"""
    V = Z["V"].astype(np.float32).copy(); M = Z["M"]; nx = len(np.unique(E_[:, 0])); ny = len(E_) // nx; sx = E_[1, 1] == E_[0, 1]; shp = (ny, nx) if sx else (nx, ny)
    for s in np.unique(Z["st"]):
        K = np.where(Z["st"] == s)[0]; n = M[K].sum(0); t = np.where(n > 1, (V[K] * M[K]).sum(0) / np.maximum(n, 1), np.nan).reshape(shp); ga, gb = np.gradient(t)
        for k in K:
            m = M[k] & np.isfinite(ga.ravel()) & np.isfinite(gb.ravel()) & np.isfinite(t.ravel()); A = np.c_[ga.ravel()[m], gb.ravel()[m]]
            if m.sum() > 200: V[k][m] -= A @ np.linalg.lstsq(A, V[k][m] - t.ravel()[m], rcond=None)[0]
    return V
def mir(F):
    c = np.where(np.isfinite(F).any((0, 2)))[0]; Q = F[:, c.min():c.max() + 1]; return float(np.nanmean([corr(Q[a], Q[b][::-1]) for a, b in ((0, 1), (0, 2), (1, 2))]))
def one(j):
    tag, seed, leak = j; c = ctx(); Z, G = c["Z"], c["G"]; ch = None if seed is None else chmap(Z, seed); P = parts(c["blk"])
    if leak and "VL" not in c: c["VL"] = deleak(Z)
    V = c["VL"] if leak else None; best = (-9, None, None); tab = []
    S0 = [system(Z, G, p, (0, 0), ch, V) for p in P]
    for law in LK:
        S = [(design(x[3][:, 0], x[3][:, 1], x[3][:, 2], law), x[1], x[2], x[3]) for x in S0]; F = []; g = e = 0
        for b in range(3):
            tr = [S[q] for q in range(3) if q != b]; o = np.cumsum([0] + [x[2].max() + 1 for x in tr]); f, _ = fit(sp.vstack([x[0] for x in tr]).tocsr(), np.concatenate([x[1] for x in tr]), np.concatenate([x[2] + o[i] for i, x in enumerate(tr)])); D, y, t, M = S[b]; n = np.bincount(t).astype(float); yd, p = dem(t, n, y), dem(t, n, D @ f); g += 2 * p @ yd - p @ p; e += yd @ yd
        tab.append(g / e)
        if g / e > best[0]: best = (g / e, law, S)
    F = np.array([hp(*fit(*x[:3])) for x in best[2]]); q = stats_(F); return tag, best[1], float(best[0]), {k: q[k] for k in ("all", "near", "far")}, mir(F), F.astype(np.float32), tab
if __name__ == "__main__":
    n = int(sys.argv[1]); J = [("real", None, 0), ("real_leakfree", None, 1)] + [(f"{a}{k}{'_leakfree' if l else ''}", b + k, l) for l in (0, 1) for a, b in (("shift", 500), ("perm", 1500)) for k in range(n)]; R = {}; t0 = time.time()
    with Pool(2) as p:
        for tag, law, g, q, m, F, tab in p.imap(one, J):
            R[tag] = dict(law=law, held_share=round(g, 4), mirror=round(m, 3), **{k: round(v, 3) for k, v in q.items()}); print(tag, R[tag], "%.0fs" % (time.time() - t0), flush=True)
            if tag.startswith("real"): np.savez(DAT + f"fine_map_{tag}{TG_}.npz", F=F, law=law, tab=tab)
    json.dump(R, open(OUT + f"fine_check{TG_}.json", "w"), indent=1)
