"""fit and tests of the fine lid-riding map (px_fine.py; rules PREREG_fine_shadow_map.md). modes: clips | synth | laws | halves"""
import px_fine; from px_fine import *
import scipy.sparse as sp
from multiprocessing import Pool
GX = np.arange(0, W + 7, 7.); GD = np.arange(5, 285, 7.); NX, NDD = len(GX), len(GD); NF_ = NX * NDD; CLOSE = os.environ.get("REG") == "close"; TG_ = "_close" if CLOSE else ""; import warnings; warnings.filterwarnings("ignore")
def load(): z = np.load(DAT + f"fine_prep{TG_}.npz"); return {k: z[k] for k in z.files}
def geom(Z):
    """per sample: rows (valid points), reference column, reference depth, lid height"""
    out = []; rl = Z["ref_lid"]
    for k in range(len(Z["g"])):
        p = np.where(Z["M"][k])[0]; X, Y = Z["XY"][k][p].T.astype(float); q = X
        for _ in range(3): dx, dy = lid_shift(Z["C"][k], q); q = X - dx
        d = Y - dy - np.interp(q, np.arange(363) * 4., rl); own = Y - np.interp(X, np.arange(363) * 4., Z["lid"][k]); ok = (d > 8) & (d < 280) & (own > (2 if CLOSE else 11)); out.append((p[ok], q[ok], d[ok]))
    return out
def ramp(d): return np.clip(d / 150, 0, 1.3)
def design(x, d, h, law):
    r = ramp(d) * h; x = x - law[0] * r; d = d - law[1] * r; a = np.clip(((x - GX[0]) / 7).astype(int), 0, NX - 2); b = np.clip(((d - GD[0]) / 7).astype(int), 0, NDD - 2); fx = np.clip((x - GX[a]) / 7, 0, 1); fd = np.clip((d - GD[b]) / 7, 0, 1); i = np.stack([a * NDD + b, a * NDD + b + 1, (a + 1) * NDD + b, (a + 1) * NDD + b + 1], 1); w = np.stack([(1 - fx) * (1 - fd), (1 - fx) * fd, fx * (1 - fd), fx * fd], 1).astype(np.float32); return sp.csr_matrix((w.ravel(), i.ravel(), np.arange(0, 4 * len(x) + 1, 4)), shape=(len(x), NF_))
HM = None
def system(Z, G, S, law, ch=None, V=None):
    """samples S (indices): rows, texture projector ids. ch = index map: whose lid is used"""
    st = Z["st"]; R, y, t, meta = [], [], [], []; off = 0
    for s in np.unique(st[S]):
        K = S[st[S] == s]; ids = []; ys = []; Rs = []; M_ = []
        for k in K:
            j = k if ch is None else ch[k]
            if j == k: p, x, d = G[k]
            else:
                p = np.where(Z["M"][k])[0]; X, Y = Z["XY"][k][p].T.astype(float); q = X
                for _ in range(3): dx, dy = lid_shift(Z["C"][j], q); q = X - dx
                d = Y - dy - np.interp(q, np.arange(363) * 4., Z["ref_lid"]); own = Y - np.interp(X, np.arange(363) * 4., Z["lid"][k]); ok = (d > 8) & (d < 280) & (own > (2 if CLOSE else 11)); p, x, d = p[ok], q[ok], d[ok]
            Rs.append(design(x, d, Z["C"][j][4] - HM, law)); ids.append(p); ys.append((Z["V"] if V is None else V)[k][p].astype(np.float32)); M_.append(np.c_[x, d, np.full(len(x), Z["C"][j][4] - HM)])
        ids, ys, D, M_ = np.concatenate(ids), np.concatenate(ys), sp.vstack(Rs).tocsr(), np.concatenate(M_); u, inv, n = np.unique(ids, return_inverse=True, return_counts=True); ok = n[inv] >= (3 if CLOSE else 4); ids, ys, D, M_ = ids[ok], ys[ok], D[ok], M_[ok]
        if len(ids) < 50: continue
        _ = 0; _, inv = np.unique(ids, return_inverse=True); R.append(D); y.append(ys); t.append(inv + off); off += inv.max() + 1; meta.append(M_)
    D = sp.vstack(R).tocsr(); y = np.clip(np.concatenate(y), -.35, .35); t = np.concatenate(t); return D, y, t, np.concatenate(meta)
def dem(t, n, v): return v - (np.bincount(t, v, len(n)) / n)[t]
def lap():
    a = sp.diags([1, -2, 1], [-1, 0, 1], shape=(NX, NX)); b = sp.diags([1, -2, 1], [-1, 0, 1], shape=(NDD, NDD)); return (sp.kron(a, sp.eye(NDD)) + sp.kron(sp.eye(NX), b)).tocsr()
LAP = lap(); LTL = (LAP.T @ LAP).tocsr()
def fit(D, y, t, ridge=4., lam=1., it=40):
    n = np.bincount(t).astype(float); yd = dem(t, n, y); b = D.T @ yd; sup = np.asarray(D.sum(0)).ravel(); dg = sup + ridge + 20 * lam; Dt = D.T.tocsr(); A = lambda f: Dt @ dem(t, n, D @ f) + ridge * f + lam * (LTL @ f); f = np.zeros(NF_); r = b.copy(); z = r / dg; p = z.copy(); rz = r @ z
    for _ in range(it): q = A(p); a = rz / (p @ q); f += a * p; r -= a * q; z = r / dg; rn = r @ z; p = z + rn / rz * p; rz = rn
    v = np.asarray(D.power(2).sum(0)).ravel(); return f, v
def region(M): return np.digitize(M[:, 0], [430, 800]) * 2 + (M[:, 1] > 100)
RN = ["temporal d<100", "temporal d>100", "central d<100", "central d>100", "nasal d<100", "nasal d>100"]
def skill(D, y, t, M, f):
    n = np.bincount(t).astype(float); yd = dem(t, n, y); p = dem(t, n, D @ f); r = region(M); return np.array([[(2 * p[r == q] @ yd[r == q] - p[r == q] @ p[r == q]), yd[r == q] @ yd[r == q]] for q in range(6)])
def hp(f, sup):
    """map with everything that is the same along the lid removed (mean over 90 px along the lid, support weighted)"""
    F = f.reshape(NX, NDD); m = (sup.reshape(NX, NDD) > (6 if CLOSE else 25)).astype(np.float32); a = cv2.GaussianBlur((F * m).astype(np.float32), (1, 0) if 0 else (1, 31), sigmaX=.01, sigmaY=6); b = cv2.GaussianBlur(m, (1, 31), sigmaX=.01, sigmaY=6); return np.where((m > 0) & (b > .3), F - a / np.maximum(b, 1e-3), np.nan)
def corr(A, B, sel=None):
    ok = np.isfinite(A) & np.isfinite(B)
    if sel is not None: ok &= sel
    return float(np.corrcoef(A[ok], B[ok])[0, 1]) if ok.sum() > (80 if CLOSE else 150) else np.nan
SEL = {n: np.outer((GX >= a) & (GX < b), (GD >= c) & (GD < e)) for n, (a, b, c, e) in dict(all=(0, 2000, 12, 280), near=(0, 2000, 12, 100), far=(0, 2000, 100, 280), nasal=(800, 2000, 12, 280), nasal_far=(800, 2000, 100, 280), temporal=(0, 430, 12, 280)).items()}
_S = {}
def ctx():
    global HM
    if not _S: Z = load(); HM = float(np.median(Z["C"][:, 4])); _S.update(Z=Z, G=geom(Z)); _S["blk"] = np.where((Z["g"] >= 48095) & (Z["g"] <= 50060), 4, Z["g"] // 9000)
    return _S
def chmap(Z, seed):
    """time-shifted lid: a cyclic shift of 25-75 % inside every stretch"""
    r = np.random.default_rng(seed); ch = np.arange(len(Z["g"]))
    if seed >= 1000:                                # second null: lids shuffled at random inside every stretch
        for s in np.unique(Z["st"]): K = np.where(Z["st"] == s)[0]; ch[K] = r.permutation(K)
        return ch
    for s in np.unique(Z["st"]): K = np.where(Z["st"] == s)[0]; n = len(K); ch[K] = np.roll(K, int(r.integers(max(1, int(.25 * n)), max(2, int(.75 * n)) + 1)))
    return ch
def parts(blk): return [np.where(blk == b)[0] for b in ((0, 4, 6) if CLOSE else (2, 4, 6))]
def strands(seed, s, law):
    """planted lash-shadow-like darkness as a function of (reference column, depth, height): random curved strands, 25-45 px apart, sd 5 px"""
    r = np.random.default_rng(seed); x0 = np.cumsum(r.uniform(25, 45, 45)) + 20; sl = r.normal(0, .35, 45); cu = r.normal(0, .0012, 45); L = r.uniform(110, 220, 45); amp = s * r.uniform(.6, 1.4, 45)
    def f(x, d, h):
        q = ramp(d) * h; x = x - law[0] * q; d = d - law[1] * q; o = np.zeros(len(x), np.float32)
        for a, b, c, l, m in zip(x0, sl, cu, L, amp): u = x - (a + b * d + c * d * d); o -= (m * np.exp(-u * u / 50) * (d < l) * np.clip((d - 8) / 10, 0, 1)).astype(np.float32)
        return o
    return f
def job_half(j):
    """j = (tag, law, null seed or None, plant or None) -> 3 block maps"""
    tag, law, ns, pl = j; c = ctx(); Z, G = c["Z"], c["G"]; ch = None if ns is None else chmap(Z, ns); V = None
    if pl is not None:
        f = strands(*pl); V = Z["V"].astype(np.float32).copy(); rl = Z["ref_lid"]
        for k in range(len(V)):                       # planted on the wrong-lid background: the lid of sample ch[k] carries it
            p = np.where(Z["M"][k])[0]; X, Y = Z["XY"][k][p].T.astype(float); q = X
            for _ in range(3): dx, dy = lid_shift(Z["C"][ch[k]], q); q = X - dx
            d = Y - dy - np.interp(q, np.arange(363) * 4., rl); e = f(q, d, Z["C"][ch[k]][4] - HM); V[k][p] += np.where((d > 8) & (d < 280), e, 0)
    F = []
    for S in parts(c["blk"]): D, y, t, M = system(Z, G, S, law, ch, V); F.append(hp(*fit(D, y, t)).astype(np.float32))
    return tag, np.array(F)
def stats_(F):
    o = {}
    for n, s in SEL.items(): o[n] = float(np.nanmean([corr(F[a], F[b], s) for a, b in ((0, 1), (0, 2), (1, 2))])); o[n + "|mirror"] = float(np.nanmean([corr(F[a], F[b][::-1], s if n in ("all", "near", "far") else None) for a, b in ((0, 1), (0, 2), (1, 2))]))
    return o
def run(J, name):
    t0 = time.time(); out = {}
    with Pool(2) as p:
        for tag, F in p.imap_unordered(job_half, J): out[tag] = F; print(len(out), len(J), tag, "%.0fs" % (time.time() - t0), {k: round(v, 3) for k, v in stats_(F).items() if "|" not in k}, flush=True)
    return out
def synth():
    """null draws (rigid law, shuffled lids) + planted shadows of known strength on that background; plant law (.3, .3), fitted with the right and the rigid law"""
    J = [(f"null{k}", (0, 0), 1000 + k, None) for k in range(12)] + [(f"s{s}_seed{q}_{n}", l, 1000 + q, (q, s, (.3, .3))) for s in (.01, .02, .04) for q in range(3) for n, l in (("right", (.3, .3)), ("rigid", (0, 0)))]
    O = run(J, "synth"); st = {k: stats_(v) for k, v in O.items()}; NS = ("all", "near", "far"); N = {n: np.array([st[f"null{k}"][n] for k in range(12)]) for n in NS}; r = dict(null={n: [round(float(v.mean()), 3), round(float(v.max()), 3)] for n, v in N.items()}, planted={}); x, d = np.meshgrid(GX, GD, indexing="ij")
    for k, v in O.items():
        if k[0] != "s": continue
        s, q = float(k.split("_")[0][1:]), int(k.split("_")[1][4:]); tr = strands(q, s, (.3, .3))(x.ravel(), d.ravel(), np.zeros(x.size)); m = np.nanmean(v, 0); t = hp(tr, np.where(np.isfinite(m), 1e3, 0).ravel()); ok = np.isfinite(m) & np.isfinite(t); c = np.corrcoef(m[ok], t[ok])[0, 1]; sl = (m[ok] @ t[ok]) / (t[ok] @ t[ok]); dark = t < np.nanpercentile(t[ok], 12); r["planted"][k] = dict(r={n: round(st[k][n], 3) for n in NS}, nulls_above={n: int((N[n] >= st[k][n]).sum()) for n in NS}, map_vs_truth=round(float(c), 3), recovered_share=round(float(sl), 2), contrast_over_noise=round(float(-t[ok & dark].mean() * sl / np.std((m - sl * t)[ok])), 2))
    json.dump(r, open(OUT + f"fine_synth{TG_}.json", "w"), indent=1); print(json.dumps(r["null"])); [print(k, json.dumps(v)) for k, v in r["planted"].items()]
def job_law(j):
    law, b = j; c = ctx(); P = parts(c["blk"]); tr = np.concatenate([P[q] for q in range(3) if q != b]); D, y, t, M = system(c["Z"], c["G"], tr, law); f, _ = fit(D, y, t); D, y, t, M = system(c["Z"], c["G"], P[b], law); return law, b, skill(D, y, t, M, f)
def laws():
    LK = [(a, b) for a in (-.6, -.3, 0, .3, .6) for b in (-.6, -.3, 0, .3, .6)]; J = [(l, b) for l in LK for b in range(3)]; t0 = time.time(); T = np.zeros((25, 3, 6, 2))
    with Pool(2) as p:
        for l, b, s in p.imap_unordered(job_law, J): T[LK.index(l), b] = s
    print("%.0fs" % (time.time() - t0)); K = T[..., 0] / T[..., 1]; o = {}
    for r in range(6):
        pick = [int(np.argmax(sum(T[:, q, r, 0] for q in range(3) if q != b))) for b in range(3)]; o[RN[r]] = dict(rigid=K[12, :, r].round(4).tolist(), chosen_on_other_blocks=[LK[q] for q in pick], held_skill_chosen=[round(float(K[pick[b], b, r]), 4) for b in range(3)], best_all=LK[int(T[:, :, r, 0].sum(1).argmax())], pooled=dict(rigid=round(float(T[12, :, r, 0].sum() / T[12, :, r, 1].sum()), 4), best=round(float(T[:, :, r, 0].sum(1).max() / T[0, :, r, 1].sum()), 4))); print(RN[r], json.dumps(o[RN[r]]))
    pl = LK[int(T[..., 0].sum((1, 2)).argmax())]; print("pooled law", pl, "held-out share pooled: rigid %.4f, best %.4f" % (T[12, ..., 0].sum() / T[12, ..., 1].sum(), T[..., 0].sum((1, 2)).max() / T[0, ..., 1].sum())); json.dump(dict(regions=o, pooled_law=pl, table=np.nan_to_num(K).tolist(), laws=LK), open(OUT + f"fine_laws{TG_}.json", "w"), indent=1)
def halves():
    """split-block repeatability of the fine map: rigid law (primary) and the one law with the most held-out gain over all regions (secondary); every law has its own nulls"""
    J_ = json.load(open(OUT + f"fine_laws{TG_}.json")); best = tuple(J_["pooled_law"]); LS = [("rigid", (0, 0))] + ([("best", best)] if best != (0, 0) else []); J = []
    for n, l in LS: J += [(f"{n}_real", l, None, None)] + [(f"{n}_null{k}", l, 500 + k, None) for k in range(40)] + [(f"{n}_perm{k}", l, 1500 + k, None) for k in range(20)]
    O = run(J, "halves"); st = {k: stats_(v) for k, v in O.items()}; r = {}; NS = [n for n in SEL if np.isfinite(st["rigid_real"][n])]
    for n, l in LS:
        v = st[f"{n}_real"]; N = {q: np.array([st[f"{n}_null{k}"][q] for k in range(40)]) for q in NS}; M = {q: np.array([st[f"{n}_perm{k}"][q] for k in range(20)]) for q in NS}; r[n] = dict(law=l, **{q: dict(r=round(v[q], 3), shift_mean=round(float(N[q].mean()), 3), shift_max=round(float(N[q].max()), 3), p_shift=round(float((1 + (N[q] >= v[q]).sum()) / 41), 3), perm_mean=round(float(M[q].mean()), 3), perm_max=round(float(M[q].max()), 3), mirror=round(v[q + "|mirror"], 3), snr=round(float(np.sqrt(max(v[q], 0) / max(1 - v[q], 1e-6))), 2)) for q in NS}); r[n]["PASS"] = bool(all(r[n]["all"]["r"] > r[n]["all"][m] for m in ("shift_max", "perm_max", "mirror")))
    json.dump(r, open(OUT + f"fine_halves{TG_}.json", "w"), indent=1); np.savez(DAT + f"fine_halves{TG_}.npz", **{k: v for k, v in O.items() if "real" in k or k.endswith(("null0", "null1", "perm0", "perm1"))}); [print(k, json.dumps(v)) for k, v in r.items()]
if __name__ == "__main__": globals()[sys.argv[1]]()
