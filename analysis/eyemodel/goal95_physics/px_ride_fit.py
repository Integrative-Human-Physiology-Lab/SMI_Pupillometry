"""fit / score of the lid-riding shading layer (px_ride.py). modes: test1 | test2 | test3 ; DEV=1 = smoke run on the exempt clip"""
import json, warnings; warnings.filterwarnings("ignore", category=RuntimeWarning); import px_ride; from px_ride import *
from multiprocessing import Pool
def _call(j): return j[0](*j[1])
def pmap(f, J):
    if len(J) < 6: return [f(*j) for j in J]
    with Pool(2) as p: return p.map(_call, [(f, j) for j in J], chunksize=2)
DEV = os.environ.get("DEV") == "1"; REC = os.environ.get("REC", ""); TAG = "_dev" if DEV else ("_" + REC if REC else ""); FROZEN = bool(REC); UG = np.arange(-650, 651, 50.); DG = np.array([0, 10, 20, 30, 42, 56, 74, 98, 128, 165, 210, 260, 310, 420, 700.]); NU, ND = len(UG), len(DG); NG = NU * ND; NIR = len(TI) * len(OFF); LAMS = (.3, 3., 30., 300.); NR = 3
def pic_of(Z, k):
    if REC in ("", "port"): return np.asarray(hour()[0][Z["i"][k]]).astype(np.float32) / 128
    return np.asarray(np.memmap(DAT + f"ride_hour_{REC}.dat", np.uint16, "r").reshape(-1, H, W)[Z["i"][k]]).astype(np.float32) / 128
def load():
    z = np.load(DAT + f"ride_prep{TAG}.npz"); Z = {k: z[k] for k in z.files}; k = Z["gap"] >= 15; Z = {n: v[k] for n, v in Z.items()}; st = stretches(Z["i"], Z["g"], Z["P"], Z["R"]); st = [s for s in st if np.ptp(np.percentile(Z["a"][s], [10, 90])) >= (1.5 if not DEV else .3)]
    if DEV: st = [q for s in st for q in np.array_split(s, 3) if len(q) >= 8]
    return Z, st
def basis(u, d):
    """bilinear weights on the (u, d) grid"""
    a = np.clip(np.searchsorted(UG, u) - 1, 0, NU - 2); b = np.clip(np.searchsorted(DG, d) - 1, 0, ND - 2); fu = np.clip((u - UG[a]) / (UG[a + 1] - UG[a]), 0, 1); fd = np.clip((d - DG[b]) / (DG[b + 1] - DG[b]), 0, 1)
    return np.stack([a * ND + b, a * ND + b + 1, (a + 1) * ND + b, (a + 1) * ND + b + 1], 1), np.stack([(1 - fu) * (1 - fd), (1 - fu) * fd, fu * (1 - fd), fu * fd], 1)
def zs(Z, k): return np.stack([np.ones(len(k)), Z["a"][k] / 4 - .4, Z["P"][k, 1] / 2], 1)
def rows(Z, s, lidk=None, mir=False):
    """observations of a stretch; lidk = whose lid line / height is used (time shift). -> y, D (sparse), point id, sample id, x, y scaled, ok index"""
    lidk = s if lidk is None else lidk; C = [];
    ok = Z["ok"][s].copy(); ok &= (ok.sum(0) >= max(4, len(s) // 3))[None]; v = Z["v"][s]; r = np.where(ok, v, np.nan); r = r - np.nanmedian(r, 1, keepdims=True); r = r - np.nanmedian(r, 0); ok &= np.abs(np.nan_to_num(r, nan=9)) < 1.; ok &= (ok.sum(0) >= 4)[None]; m, p = np.where(ok); X, Y = Z["X"][s][m, p], Z["Y"][s][m, p]
    lid = Z["lid"][lidk]; xi = np.clip(X / 4, 0, lid.shape[1] - 1.001); i0 = xi.astype(int); f = xi - i0; d = Y - (lid[m, i0] * (1 - f) + lid[m, i0 + 1] * f); u = X - Z["ox"][s][m]; u = -u if mir else u; idx, w = basis(u, np.maximum(d, 0)); idx = idx + NG * (p >= NIR)[:, None]; z = zs(Z, lidk)[m]
    D = sp.csr_matrix((np.concatenate([(w * z[:, j:j + 1]).ravel() for j in range(NR)]), (np.tile(np.repeat(np.arange(len(m)), 4), NR), np.concatenate([(idx + 2 * NG * j).ravel() for j in range(NR)]))), shape=(len(m), 2 * NG * NR)); return v[m, p].astype(float), D, p, m, X / 500 - 1.3, Y / 300 - 1.7
def nuis(p, m, x, y):
    n = len(p); _, q = np.unique(p, return_inverse=True); T = sp.csr_matrix((np.ones(n), (np.arange(n), q))); M = m.max() + 1; G = sp.csr_matrix((np.r_[np.ones(n), x, y], (np.tile(np.arange(n), 3), np.r_[m, m + M, m + 2 * M])), shape=(n, 3 * M)); return T, G
def projector(p, m, x, y):
    T, G = nuis(p, m, x, y); c = np.asarray(T.sum(0)).ravel(); TG = (T.T @ G).toarray(); S = (G.T @ G).toarray() - TG.T @ (TG / c[:, None]); Si = np.linalg.pinv(S, rcond=1e-9)
    def inner(A, B):
        """A' (I - proj) B, dense result"""
        TA, TB = T.T @ A, T.T @ B; tA = TA.toarray() if sp.issparse(TA) else TA; tB = TB.toarray() if sp.issparse(TB) else TB; gA, gB = G.T @ A, G.T @ B; gA = gA.toarray() if sp.issparse(gA) else gA; gB = gB.toarray() if sp.issparse(gB) else gB; gA = gA - TG.T @ (tA / c.reshape(-1, *[1] * (tA.ndim - 1))); gB = gB - TG.T @ (tB / c.reshape(-1, *[1] * (tB.ndim - 1))); AB = A.T @ B; AB = AB.toarray() if sp.issparse(AB) else AB; return AB - tA.T @ (tB / c.reshape(-1, *[1] * (tB.ndim - 1))) - gA.T @ Si @ gB
    def resid(r):
        g = Si @ (G.T @ r - TG.T @ ((T.T @ r) / c)); t = (T.T @ (r - G @ g)) / c; return r - G @ g - T @ t, g, t
    return inner, resid
def stats(Z, s, lidk=None, mir=False):
    y, D, p, m, a, b = rows(Z, s, lidk, mir); inner, _ = projector(p, m, a, b); return inner(D, D).astype(np.float32), inner(D, y), float(inner(y, y)), len(y)
def shifts(n): return np.unique(np.linspace(.25 * n, .75 * n, 5).round().astype(int))
def penalty():
    P = []
    for base in range(2):
        idx = np.arange(NG).reshape(NU, ND) + base * NG
        for a in range(NU):
            for b in range(ND):
                if 0 < a < NU - 1: P.append([(idx[a - 1, b], 1), (idx[a, b], -2), (idx[a + 1, b], 1)])
                if 0 < b < ND - 1: h1, h2 = DG[b] - DG[b - 1], DG[b + 1] - DG[b]; k = 2 * h1 * h2 / (h1 + h2) ; P.append([(idx[a, b - 1], k / h1), (idx[a, b], -k / h1 - k / h2), (idx[a, b + 1], k / h2)])
                if DG[b] >= 310: P.append([(idx[a, b], 10.)])
                P.append([(idx[a, b], .03)])
    r = np.repeat(np.arange(len(P)), [len(q) for q in P]); M = sp.csr_matrix(([v for q in P for _, v in q], (r, [i for q in P for i, _ in q])), shape=(len(P), 2 * NG)); return (M.T @ M).toarray()
PEN = penalty()
def solve(NN, bb, rank, lam):
    k = 2 * NG * rank; A = NN[:k, :k].astype(float).copy()
    for j in range(rank): A[2 * NG * j:2 * NG * (j + 1), 2 * NG * j:2 * NG * (j + 1)] += lam * (1 if j == 0 else 3) * PEN
    o = np.zeros(2 * NG * NR); o[:k] = np.linalg.solve(A, bb[:k]); return o
def gain(q, b): return (2 * q[1] @ b - b @ (q[0] @ b)) / q[2]
def pick(ST, tr, fold):
    """rank and smoothness on the training stretches only (two inner halves by fold)"""
    fs = sorted(set(fold[t] for t in tr)); H = [[t for t in tr if fold[t] in fs[k::2]] for k in range(2)]; best = None
    if FROZEN: return (3, .3), H
    for rank in (1, 2, 3):
        for lam in LAMS:
            s = 0
            for a, b in ((0, 1), (1, 0)): be = solve(sum(ST[t][0] for t in H[a]), sum(ST[t][1] for t in H[a]), rank, lam); s += sum(gain(ST[t], be) for t in H[b])
            if best is None or s > best[0]: best = (s, rank, lam)
    return best[1:], H
def flip(d, n=20000, seed=0): r = np.random.default_rng(seed).choice([-1, 1], (n, len(d))); return float((1 + ((r * d).mean(1) >= d.mean()).sum()) / (n + 1))
def Sfield(b, u, d, z, comp=0):
    i, w = basis(u, np.maximum(d, 0)); return sum(z[j] * (w * b[2 * NG * j + comp * NG + i]).sum(1) for j in range(NR))
def test1():
    Z, st = load(); print("samples", sum(map(len, st)), "stretches", len(st), "blocks", np.unique([Z["g"][s[0]] // 9000 for s in st], return_counts=True), flush=True); t0 = time.time(); ST = pmap(stats, [(Z, s) for s in st]); print("tables %.0fs" % (time.time() - t0), flush=True)
    fold = np.concatenate([np.full(len(q), k) for k, q in enumerate(np.array_split(np.arange(len(st)), min(8, len(st))))]); B, BH, ch = {}, {}, {}
    for f in np.unique(fold):
        tr = [t for t in range(len(st)) if fold[t] != f]; (rank, lam), H = pick(ST, tr, fold); B[f] = solve(sum(ST[t][0] for t in tr), sum(ST[t][1] for t in tr), rank, lam); BH[f] = [solve(sum(ST[t][0] for t in h), sum(ST[t][1] for t in h), rank, lam) for h in H]; ch[f] = (rank, lam)
    print("chosen rank, smoothness per fold", ch, "%.0fs" % (time.time() - t0), flush=True)
    def one(t):
        s = st[t]; b = B[fold[t]]; r = dict(skill=gain(ST[t], b), shift=float(np.mean([gain(stats(Z, s, np.roll(s, k)), b) for k in shifts(len(s))])), mirror=gain(stats(Z, s, None, True), b)); rank, lam = ch[fold[t]]; oth = [q for q in range(len(st)) if fold[q] != fold[t]]; r["other"] = float(np.mean([gain(ST[t], solve(ST[q][0], ST[q][1], 1, lam)) for q in oth[::max(1, len(oth) // 6)]]))
        y, D, p, m, a, c = rows(Z, s); _, res = projector(p, m, a, c); r0, r1 = res(y)[0], res(y - D @ b)[0]; th = np.degrees(TI)[np.minimum(p, NIR - 1) // len(OFF)]; o = OFF[np.minimum(p, NIR - 1) % len(OFF)]; ir = p < NIR; up = (th > 210) & (th < 330)
        for n, k in dict(sclera=~ir, iris=ir, edge=ir & (o < 25), edge_up=ir & (o < 25) & up).items(): r["sse_" + n] = [float((r0[k] ** 2).sum()), float((r1[k] ** 2).sum()), int(k.sum())]
        k = ir & (o < 25) & up; Sv = np.zeros(len(y)); [Sv.__setitem__(m == q_, Srel(Z, s[q_], b, Z['X'][s[q_]][p[m == q_]].astype(float), Z['Y'][s[q_]][p[m == q_]].astype(float))) for q_ in range(len(s))]; g = to_grey(np.exp(y)); r["edge_rows"] = [[float(Z["gap"][s[q]]), float(np.mean(Sv[k & (m == q)])), float(np.mean((g[k & (m == q)] - 14) * (1 - np.exp(-.45 * Sv[k & (m == q)]))))] for q in range(len(s)) if (k & (m == q)).sum() > 20]; r.update(g0=int(Z["g"][s[0]]), n=len(s), rangea=float(np.ptp(np.percentile(Z["a"][s], [10, 90])))); return r
    R = [one(t) for t in range(len(st))]; np.savez(DAT + f"ride_fit{TAG}.npz", fold=fold, B=np.array([B[f] for f in sorted(B)]), BH=np.array([BH[f] for f in sorted(B)])); A = {n: np.array([r[n] for r in R]) for n in ("skill", "shift", "mirror", "other")}; bl = np.array([r["g0"] // 9000 for r in R]); d = A["skill"] - A["shift"]
    out = dict(mean={n: float(v.mean()) for n, v in A.items()}, median={n: float(np.median(v)) for n, v in A.items()}, p_vs_none=flip(A["skill"]), p_vs_shift=flip(d), p_vs_mirror=flip(A["skill"] - A["mirror"]), p_vs_other=flip(A["skill"] - A["other"]), by_block={int(b): [float(A["skill"][bl == b].mean()), float(d[bl == b].mean()), int((bl == b).sum())] for b in np.unique(bl)}, region={n: float(1 - sum(r["sse_" + n][1] for r in R) / sum(r["sse_" + n][0] for r in R)) for n in ("sclera", "iris", "edge", "edge_up")}, rms_log={n: [float(np.sqrt(sum(r["sse_" + n][j] for r in R) / sum(r["sse_" + n][2] for r in R))) for j in (0, 1)] for n in ("sclera", "iris", "edge", "edge_up")}, chosen={int(k): v for k, v in ch.items()})
    E = np.array([e for r in R for e in r["edge_rows"]]); out["edge_by_gap"] = {f"{a}-{b}": [int(((E[:, 0] >= a) & (E[:, 0] < b)).sum()), *np.round(np.mean(E[(E[:, 0] >= a) & (E[:, 0] < b), 1:], 0), 3).tolist()] for a, b in ((15, 30), (30, 45), (45, 60), (60, 80), (80, 120), (120, 400)) if ((E[:, 0] >= a) & (E[:, 0] < b)).any()}
    out["PASS"] = bool(A["skill"].mean() > 0 and d.mean() > 0 and flip(d) < .05 and sum(v[0] > 0 and v[1] > 0 for v in out["by_block"].values()) >= max(2, np.ceil(2 / 3 * len(out["by_block"])))); json.dump(dict(out, rows=R), open(OUT + f"ride_test1{TAG}.json", "w")); print(json.dumps(out, indent=1)); print("%.0fs" % (time.time() - t0))
# ---------------------------------------------------------------- outlines
_SG = json.load(open(DAT + f"ride_sigma_{REC}.json")) if REC and os.path.exists(DAT + f"ride_sigma_{REC}.json") else None
def sigma_th(t):
    if _SG: return np.interp(np.degrees(t) % 360, _SG["deg"], _SG["sigma"], period=360)
    return np.interp(np.degrees(t) % 360, [0, 30, 90, 160, 210, 270, 330], [3.8, 3.8, 1.6, 1.25, 2., 3., 3.8], period=360)
def Srel(Z, k, b, x, y, lidk=None):
    """identified part of the iris shading: S with the lid of sample k (or lidk) minus S at the same eye point with the reference lid (sample at the 95th percentile of the lid gap)"""
    lidk = k if lidk is None else lidk; ref = int(np.argmin(np.abs(Z["gap"] - np.percentile(Z["gap"], 95)))); u = (x - Z["ox"][k]).ravel(); f = lambda j, dx: Sfield(b, u, (y - np.interp(x + dx, np.arange(Z["lid"].shape[1]) * 4., Z["lid"][j])).ravel(), zs(Z, np.array([j]))[0]).reshape(x.shape); return f(lidk, 0.) - f(ref, Z["ox"][ref] - Z["ox"][k])
def smap(Z, k, b, lidk=None):
    """the same over the whole picture (quarter res -> full)"""
    x, y = np.meshgrid(np.arange(0, W, 4.), np.arange(0, H, 4.)); return cv2.resize(Srel(Z, k, b, x, y, lidk).astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)[:H, :W]
def correct(im, S, fl): Lf = lum(np.float32(fl)); L = lum(im); return to_grey(Lf + (L - Lf) * np.exp(-S))
def lidfree(Z, k):
    t = TH + np.pi / 360; R = Z["R"][k]; x, y = Z["c"][k][0] + R * np.cos(t), Z["c"][k][1] + R * np.sin(t); return y - np.interp(x, np.arange(Z["lid"].shape[1]) * 4., Z["lid"][k]) > 15
def harm(r, w, n):
    """r(theta) -> mean, harmonics 1..4 (cos, sin) by least squares over the valid angles"""
    t = TH + np.pi / 360; ok = np.isfinite(r) & w; A = np.stack([np.ones(360)] + [f(j * t) for j in range(1, 5) for f in (np.cos, np.sin)], 1); c = np.linalg.lstsq(A[ok], r[ok], rcond=None)[0]; e = r - A @ c; ok &= np.abs(np.nan_to_num(e, nan=99)) < 4; return np.linalg.lstsq(A[ok], r[ok], rcond=None)[0]
def plant_one(Z, s, q, bs, seed, pics=False):
    """one real sample k = s[q]: picture with a known outline; bs = (planted field, correcting field)"""
    k = s[q]; rg = np.random.default_rng(seed); y, D, p, m, a, c_ = rows(Z, s); _, res = projector(p, m, a, c_); b0, b1 = bs; e, g, tx = res(y - D @ b0); up, inv = np.unique(p, return_inverse=True); T = np.full(NIR, np.nan); T[up[up < NIR]] = tx[up < NIR]; le = np.full(NIR, np.nan); w = (m == q) & (p < NIR); le[p[w]] = e[w]
    X_i, Y_i = Z["X"][k][:NIR].astype(float), Z["Y"][k][:NIR].astype(float); n_ = m.max() + 1; Sa = Sfield(b0, X_i - Z["ox"][k], Y_i - np.interp(X_i, np.arange(Z["lid"].shape[1]) * 4., Z["lid"][k]), zs(Z, np.array([k]))[0]); Lt = (T + g[q] + g[q + n_] * (X_i / 500 - 1.3) + g[q + 2 * n_] * (Y_i / 300 - 1.7) + Sa - Srel(Z, k, b0, X_i, Y_i)).reshape(len(TI), -1); le = np.nan_to_num(le).reshape(len(TI), -1)   # the sample as it would look with the reference lid
    for j_ in range(Lt.shape[1]): ok_ = np.isfinite(Lt[:, j_]); Lt[:, j_] = np.interp(TI, TI[ok_], Lt[ok_, j_], period=2 * np.pi)
    sl = np.median(np.diff(Lt, axis=1)[:, :3]) / 6
    t = np.linspace(0, 2 * np.pi, 1440, endpoint=False); R = Z["R"][k]; h = rg.uniform(-.0058, .0058, 6); rt = lambda t: R * (1 + sum(h[2 * j] * np.cos((j + 2) * t) + h[2 * j + 1] * np.sin((j + 2) * t) for j in range(3))); o = np.arange(-60, 130, .25); per = lambda F, st=OFF: np.stack([np.interp(t, TI, F[:, j], period=2 * np.pi) for j in range(F.shape[1])], 1)
    TT, LE = per(Lt), per(le); on = np.r_[0., OFF]; ex = lambda F, z: np.stack([np.interp(o, on, np.r_[a0, r]) for a0, r in zip(z, F)]); lt = ex(TT, TT[:, 0] - 12 * sl); lel = ex(LE, LE[:, 0]); r_ = rt(t)[:, None] + o; cx, cy = Z["c"][k]; x, yy = cx + r_ * np.cos(t)[:, None], cy + r_ * np.sin(t)[:, None]; S0 = smap(Z, k, b0); sh = sm(S0, x, yy, 0).reshape(x.shape); fl = float(np.mean(Z["inner"][k])); Lf = lum(np.float32(fl)); st = sigma_th(t); ker = lambda s_: np.exp(-.5 * (np.arange(-60, 61) * .25 / s_) ** 2); K = np.stack([ker(v) / ker(v).sum() for v in st]); noise = cv2.GaussianBlur(rg.normal(size=(H, W)).astype(np.float32), (0, 0), .6); noise *= 2 / noise.std(); X_, Y_ = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); tt = np.arctan2(Y_ - cy, X_ - cx) % (2 * np.pi); rr = np.hypot(X_ - cx, Y_ - cy) - rt(tt); my, mx = (tt / (2 * np.pi) * 1440).astype(np.float32), np.clip((rr + 60) * 4, 0, len(o) - 1).astype(np.float32); free = lidfree(Z, k); out = {}
    truth = rt(TH + np.pi / 360)
    def pic(sx):
        I = np.exp(lt + sx) * (o >= 0); I = np.fft.irfft(np.fft.rfft(np.pad(I, ((0, 0), (60, 60)), mode="edge"), axis=1) * np.fft.rfft(np.roll(np.pad(K, ((0, 0), (0, len(o) + 120 - 121))), -60, 1), axis=1), n=len(o) + 120, axis=1)[:, 60:-60]; I = np.vstack([I, I[:1]]).astype(np.float32); return to_grey(Lf + cv2.remap(I, mx, my, cv2.INTER_LINEAR))
    Q0 = pic(0); P0, P1, P2 = Q0 + noise, pic(sh) + noise, pic(sh + lel) + noise; S1 = smap(Z, k, b1); V = dict(none=P0, renoise=Q0 + noise[::-1, ::-1], field=P1, real=P2, field_corr=correct(P1, S1, fl), real_corr=correct(P2, S1, fl), overcorr=correct(P0, S1, fl)); st0 = ((cx + rg.normal(), cy + rg.normal()), (R * (1 + h[0]), R * (1 - h[0])), 0.)
    if pics: return dict(V, truth=truth)
    for n, P in V.items(): out[n] = detect(u8(np.round(P)), *st0)
    # outlines are measured about the jittered start centre: bring back to the true centre through points
    for n in out:
        for d in out[n]: r = out[n][d]; tc = TH + np.pi / 360; q_ = np.c_[st0[0][0] + r * np.cos(tc), st0[0][1] + r * np.sin(tc)]; ok = np.isfinite(r); out[n][d] = polar(q_[ok], np.array([cx, cy])) - truth
    return dict(k=int(k), gap=float(Z["gap"][k]), free=free, Sup=float(np.mean(sh[(np.degrees(t) > 240) & (np.degrees(t) < 300)][:, 240])), pics={n: u8(V[n]) for n in V} if seed == 0 else None, **{f"{n}|{d}": out[n][d] for n in out for d in out[n]})
def plant_pics(Z, s, q, bs, seed): return plant_one(Z, s, q, bs, seed, True)
def summ(R):
    """error relative to the same detector on the unshaded picture"""
    o = {}; up = (np.degrees(TH) >= 240) & (np.degrees(TH) < 300)
    for d in ("gradient", "intensity"):
        o[d] = dict(own_rms=float(np.median([np.sqrt(np.nanmean((r[f"none|{d}"][r["free"]] - np.nanmean(r[f"none|{d}"][r["free"]])) ** 2)) for r in R])), own_mean=float(np.median([np.nanmean(r[f"none|{d}"][r["free"]]) for r in R])))
        for n in ("renoise", "field", "field_corr", "real", "real_corr", "overcorr"):
            q = []
            for r in R:
                e = r[f"{n}|{d}"] - r[f"none|{d}"]; w = r["free"] & np.isfinite(e)
                if w.sum() < 150: continue
                es = nblur(np.where(w, e, np.nan)[None], 1)[0]; es = np.array([np.nanmean(np.where(w, e, np.nan)[np.arange(j - 5, j + 6) % 360]) if w[np.arange(j - 5, j + 6) % 360].sum() > 4 else np.nan for j in range(0, 360, 5)]); h = harm(e, w, 4); q.append([np.sqrt(np.nanmean(es ** 2)), np.nanmean(e[up & w]) if (up & w).sum() > 8 else np.nan, h[0], np.hypot(*h[3:5]), h[3], h[4], np.hypot(*h[5:7])])
            q = np.array(q); o[d][n] = dict(rms_rtheta=float(np.nanmedian(q[:, 0])), upper=float(np.nanmedian(q[:, 1])), mean_radius=float(np.nanmedian(q[:, 2])), ellipticity=float(np.nanmedian(q[:, 3])), c2=float(np.nanmedian(q[:, 4])), s2=float(np.nanmedian(q[:, 5])), harm3=float(np.nanmedian(q[:, 6])), p90_rms=float(np.nanpercentile(q[:, 0], 90)), n=len(q))
    return o
def test2():
    Z, st = load(); F = np.load(DAT + f"ride_fit{TAG}.npz"); J = []
    for t, s in enumerate(st):
        o = np.argsort(Z["gap"][s]); pk = np.unique(o[np.linspace(0, len(s) - 1, 5).round().astype(int)]); BH = F["BH"][F["fold"][t]]
        for q in pk[:2] if DEV else pk: J += [(s, int(q), (BH[e], BH[1 - e]), len(J) + e) for e in (0, 1)]
    t0 = time.time(); R = pmap(plant_one, [(Z, *j) for j in J]); print("planted", len(R), "%.0fs" % (time.time() - t0)); g = np.array([r["gap"] for r in R]); out = dict(all=summ(R), by_gap={f"{a}-{b}": dict(n=int(((g >= a) & (g < b)).sum()), S_upper_edge=float(np.mean([r["Sup"] for r in R if a <= r["gap"] < b])), **summ([r for r in R if a <= r["gap"] < b])) for a, b in ((15, 30), (30, 45), (45, 60), (60, 80), (80, 120), (120, 400)) if ((g >= a) & (g < b)).sum() >= 5}); json.dump(out, open(OUT + f"ride_test2{TAG}.json", "w"), indent=1); np.savez(DAT + f"ride_plant{TAG}.npz", R=np.array([{k: v for k, v in r.items() if k != "pics"} for r in R], object)); P = R[0]["pics"]; im = pic_of(Z, R[0]["k"])
    cv2.imwrite(OUT + f"tmp/ride_plant{TAG}.png", np.hstack([u8(a * 1.8)[::2, 100:1100:2] for a in (im, P["none"], P["field"], P["real"], P["real_corr"])]))
    show = lambda o: [print("  %-9s %-10s" % (d, n), " ".join("%s %.2f" % (k, v) for k, v in o[d][n].items())) for d in ("gradient", "intensity") for n in ("renoise", "field", "field_corr", "real", "real_corr", "overcorr")]
    print("own", {d: (round(out["all"][d]["own_rms"], 2), round(out["all"][d]["own_mean"], 2)) for d in ("gradient", "intensity")}); show(out["all"])
    for k, v in out["by_gap"].items(): print("gap", k, "n", v["n"], "S at upper edge %.2f" % v["S_upper_edge"]); show(v)
def real_one(Z, s, q, b):
    k = s[q]; n = len(s); im = pic_of(Z, k); fl = float(np.mean(Z["inner"][k])); k2 = s[(q + n // 2) % n]; S = smap(Z, k, b); St = smap(Z, k, b, k2); M = cv2.warpAffine(S, np.float32([[1, 0, 0], [0, -1, 2 * Z["c"][k][1]]]), (W, H), borderMode=cv2.BORDER_REPLICATE); a = (tuple(Z["c"][k]), tuple(Z["ab"][k]), float(Z["ang"][k])); o = {}
    for nm, P in dict(raw=im, corr=correct(im, S, fl), shift=correct(im, St, fl), upside=correct(im, M, fl)).items():
        d = detect(u8(np.round(P)), *a)
        for x in d: o[f"{nm}|{x}"] = d[x]
    return dict(k=int(k), free=lidfree(Z, k), **o)
def test3():
    Z, st = load(); F = np.load(DAT + f"ride_fit{TAG}.npz"); t0 = time.time(); J = [(s, q, F["B"][F["fold"][t]]) for t, s in enumerate(st) for q in range(len(s))]; R = pmap(real_one, [(Z, *j) for j in J]); print("frames", len(R), "%.0fs" % (time.time() - t0)); np.savez(DAT + f"ride_real{TAG}.npz", R=np.array(R, object)); score3(Z, st, R)
def score3(Z, st, R):
    by = {r["k"]: r for r in R}; t = TH + np.pi / 360; A1 = np.stack([np.ones(360), np.cos(t), np.sin(t)], 1); out = {}
    def slopes(s, key):
        V = []
        for k in s:
            r = by[k][key].copy(); r[~by[k]["free"]] = np.nan; ok = np.isfinite(r)
            if ok.sum() < 150: V.append(np.full(36, np.nan)); continue
            c = np.linalg.lstsq(A1[ok], r[ok], rcond=None)[0]; e = r - A1 @ c; ok &= np.abs(np.nan_to_num(e, nan=99)) < 8; c = np.linalg.lstsq(A1[ok], r[ok], rcond=None)[0]; e = np.where(ok, r - A1 @ c, np.nan).reshape(36, 10); V.append(np.where(np.isfinite(e).sum(1) > 4, np.nanmean(np.where(np.isfinite(e), e, np.nan), 1), np.nan))
        V = np.array(V); a = Z["a"][s] / 4; o = []
        for h in (slice(0, None, 2), slice(1, None, 2), slice(None)): x, v = a[h], V[h]; ok = np.isfinite(v); n = ok.sum(0); xm = np.where(ok, x[:, None], np.nan); xm = xm - np.nanmean(xm, 0); sl = np.nansum(xm * v, 0) / np.maximum(np.nansum(xm ** 2, 0), 1e-6); o.append(np.where((n >= 4) & (np.nansum(xm ** 2, 0) > .05), sl, np.nan))
        return o
    warnings = __import__("warnings"); warnings.filterwarnings("ignore")
    for d in ("gradient", "intensity"):
        Q = {n: [slopes(s, f"{n}|{d}") for s in st] for n in ("raw", "corr", "shift", "upside")}; ok = [np.isfinite([Q[n][i][h] for n in Q for h in (0, 1)]).all(0) for i in range(len(st))]; cp = {n: np.array([np.mean((Q[n][i][0] * Q[n][i][1])[ok[i]]) if ok[i].sum() > 8 else np.nan for i in range(len(st))]) for n in Q}; g = np.isfinite(cp["raw"]); cp = {n: v[g] for n, v in cp.items()}; drop = cp["raw"] - cp["corr"]; ds = cp["raw"] - cp["shift"]; du = cp["raw"] - cp["upside"]; ms = {n: np.nanmean([q[2] for q in Q[n]], 0) for n in Q}
        out[d] = dict(stretches=int(g.sum()), slope_rms_px_per_4deg={n: float(np.sign(v.mean()) * np.sqrt(abs(v.mean()))) for n, v in cp.items()}, cross={n: float(v.mean()) for n, v in cp.items()}, p_drop=flip(drop), p_vs_shift=flip(drop - ds), p_vs_upside=flip(drop - du), better_than_shift=int((drop > ds).sum()), mean_slope_by_angle={n: np.round(v, 2).tolist() for n, v in ms.items()}, PASS=bool(flip(drop - ds) < .05 and drop.mean() > 0))
    json.dump(out, open(OUT + f"ride_test3{TAG}.json", "w"), indent=1); print(json.dumps(out))
if __name__ == "__main__": globals()[sys.argv[1]]()
