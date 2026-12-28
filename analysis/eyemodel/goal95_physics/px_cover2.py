"""second version for PARTLY COVERED pupils: start from the LOWER arc only (the part a lid never hides first), size limited to +-25 % of the person's own median open size (one number per recording, not the neighbours). usage: dev | test  (even / odd moments)"""
from px_cover_outline import *; import px_cover_outline as CO
AL = np.radians(np.arange(25, 156, 5)); CL_, SL_ = np.cos(AL), np.sin(AL)
def start_low(u, Rm):
    v = clean(u); g = cv2.GaussianBlur(v, (0, 0), 3.); s = cv2.resize(g, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA).astype(np.float32); d0 = np.percentile(s, .5); q = np.log(np.maximum(s - d0 + 12, 6)); H, W = q.shape
    def score(cx, cy, r, q, k):
        P = lambda d: cv2.remap(q, (cx[:, None] + (r[:, None] + d) * CL_).astype(np.float32), (cy[:, None] + (r[:, None] + d) * SL_).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan)
        i, o = P(-k), P(k); e = o - i; n = np.isfinite(e).sum(1); e = np.nan_to_num(np.clip(e, -.5, 1.2)); dark = np.nanstd(np.nan_to_num(i, nan=3.), 1); return e.mean(1) * (e > .15).mean(1) - .3 * dark - 9. * (n < .8 * len(CL_))
    X, Y, R = (a.ravel() for a in np.meshgrid(np.arange(20, W - 20, 2.), np.arange(5, H - 5, 2.), np.linspace(.75, 1.25, 11) * Rm / 8)); f = np.concatenate([score(X[k:k + 30000], Y[k:k + 30000], R[k:k + 30000], q, 1.5) for k in range(0, len(X), 30000)]); C_ = []
    for _ in range(4): j = int(f.argmax()); C_.append((X[j], Y[j], R[j])); f = np.where(np.hypot(X - X[j], Y - Y[j]) < 8, -99, f)
    q4 = np.log(np.maximum(cv2.resize(cv2.GaussianBlur(v, (0, 0), 2.), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(np.float32) - d0 + 12, 6)); best = (-99, None)
    for x, y, r in C_:
        x, y, r = 2 * x + .5, 2 * y + .5, 2 * r
        for w, n in ((4, 9), (1.5, 7)):
            g_ = np.linspace(-w, w, n); a, b, c = (t.ravel() for t in np.meshgrid(x + g_, y + g_, np.clip(r + g_, .7 * Rm / 4, 1.3 * Rm / 4))); f = score(a, b, c, q4, 2.); j = int(f.argmax()); x, y, r = a[j], b[j], c[j]
        if f[j] > best[0]: best = (float(f[j]), (x, y, r))
    x, y, r = best[1]; return (4 * x + 1.5, 4 * y + 1.5), (4 * r, 4 * r), 0., best[0]
def edges2(q, c, R, sh, lv=None):
    P, r = profile(q, c, R, sh); a, b = (RAD > -.3) & (RAD < -.08), (RAD > .06) & (RAD < .16); i_, o_ = np.nanmedian(P[:, a], 1), np.nanmedian(P[:, b], 1); low = S2 > .6; lv = np.nanmedian(i_[low]), np.nanmedian(o_[low]); rise = lv[1] - lv[0]; h = .5 * (i_ + o_); ok = (np.abs(i_ - lv[0]) < .25 * rise) & (o_ - i_ > .6 * rise) & (o_ - i_ < 1.6 * rise) & (np.nanstd(P[:, a], 1) < .15 * rise); e = np.full(len(TH2), np.nan)
    lab = ok.copy(); k0 = int(np.argmax(S2)); run = np.zeros(len(TH2), bool)               # only the arc connected to the bottom, gaps up to 10 deg (glints) allowed
    for st in (1, -1):
        gap, k = 0, k0
        for _ in range(90):
            if lab[k % 180]: run[k % 180] = True; gap = 0
            else: gap += 1
            if gap > 5: break
            k += st
    for k in np.flatnonzero(run):
        p = P[k]; g = np.flatnonzero((p[:-1] < h[k]) & (p[1:] >= h[k]) & (np.abs(RAD[:-1]) < .22))
        if len(g): j = g[np.argmin(np.abs(RAD[g]))]; e[k] = r[k, j] + (h[k] - p[j]) / max(p[j + 1] - p[j], 1e-6) * (r[k, j + 1] - r[k, j])
    return e, None, lv
def cover2(u, sh, Rm):
    o = CO.edges; CO.edges = edges2
    try: n = cover_outline(u, sh, start_low(u, Rm))
    finally: CO.edges = o
    if "R" in n: n["ok"] = bool(n["span"] >= .25 and n["res"] < 2.5 and n["se"] < 2.5 and .7 * Rm < n["R"] < 1.35 * Rm)
    return n
def job(j):
    p, Rm = j; X = np.load(DAT + "cover_BNL.npy", mmap_mode="r"); W = np.load(DAT + "cover_BNL_meta.npz")["W"]; ix = {int(f): i for i, f in enumerate(W)}; U = lambda k: np.asarray(X[ix[k]]); r = dict(p); a, b, f = r["a"], r["b"], r["f"]; na, nb, n = cover2(U(a), r["sh"], Rm), cover2(U(b), r["sh"], Rm), cover2(U(f), r["sh"], Rm); w = (f - a) / (b - a); r.update(ta=na.get("R", np.nan) if na["ok"] else np.nan, tb=nb.get("R", np.nan) if nb["ok"] else np.nan); r["truth"] = (1 - w) * r["ta"] + w * r["tb"]; r.update(new=n.get("R", np.nan), nok=n["ok"], span=n.get("span", 0.), res=n.get("res", np.nan), se=n.get("se", np.nan), c=np.array(n.get("c", (np.nan,) * 2)), use=n.get("use"), hid=float(1 - np.mean(n["use"])) if n.get("use") is not None else 1.); return r
if __name__ == "__main__":
    D = [d for d in np.load(DAT + "cover_BNL_test.npy", allow_pickle=True) if "truth" in d]; Rm = float(np.median([d["oa"] for d in D])); D = sorted(D, key=lambda d: d["f"])[0 if sys.argv[1] == "dev" else 1::2]
    with Pool(12) as p: G = p.map(job, [(d, Rm) for d in D], chunksize=3)
    np.save(DAT + f"cover_BNL2_{sys.argv[1]}.npy", np.array(G, object), allow_pickle=True); n0 = len(G); G = [d for d in G if np.isfinite(d["truth"]) and abs(d["ta"] - d["tb"]) < 6]; print(sys.argv[1], n0, "moments, open frames fine in", len(G), "| Rm %.0f | open before-after |d| median %.2f" % (Rm, np.median([abs(d["ta"] - d["tb"]) for d in G])))
    print("open share | kept | radius error: median, mean, 90 %, bias | just using the person's median size: median")
    for lo, hi in ((.85, .93), (.7, .85), (.55, .7), (.4, .55), (.25, .4), (.25, .85)):
        g = [d for d in G if lo < d["s"] <= hi]; k = [d for d in g if d["nok"]]; e = np.array([d["new"] - d["truth"] for d in k]); b = np.array([Rm - d["truth"] for d in k]); print("%.2f-%.2f n %3d | %3.0f %% | %s" % (lo, hi, len(g), 100 * len(k) / max(len(g), 1), "%.2f %.2f %.2f %+.2f | %.1f" % (np.median(abs(e)), abs(e).mean(), np.percentile(abs(e), 90), np.median(e), np.median(abs(b))) if len(e) > 2 else "-"))
    X = np.load(DAT + "cover_BNL.npy", mmap_mode="r"); ix = {int(f): i for i, f in enumerate(np.load(DAT + "cover_BNL_meta.npz")["W"])}; S = []; rg = np.random.default_rng(3)
    for lo, hi in ((.85, .93), (.55, .7), (.4, .55), (.25, .55)):
        g = [d for d in G if lo < d["s"] <= hi]; g = [d for d in g if not d["nok"] or abs(d["new"] - d["truth"]) > 5] if hi == .55 and lo == .25 else g
        for j in rg.permutation(len(g))[:5]:
            d = g[j]; a = cv2.cvtColor(u8((np.asarray(X[ix[d["f"]]]).astype(np.float32) - 8) * 1.8), cv2.COLOR_GRAY2BGR)
            if np.isfinite(d["new"]) and d["use"] is not None: r = d["new"] * d["sh"]; P = np.c_[d["c"][0] + r * C2, d["c"][1] + r * S2]; cv2.polylines(a, [np.round(P).astype(np.int32)], True, (0, 220, 255) if d["nok"] else (80, 80, 255), 3); [cv2.circle(a, tuple(int(v) for v in P[t]), 7, (0, 230, 0), -1) for t in np.flatnonzero(d["use"])[::2]]
            a = cv2.resize(a, None, fx=.27, fy=.27, interpolation=cv2.INTER_AREA); cv2.putText(a, "%d %s err %+.1f" % (d["f"], "" if d["nok"] else "REJECTED", d["new"] - d["truth"]), (6, 18), 0, .5, (255, 255, 255), 1, 16); S.append(a)
    while len(S) % 5: S.append(S[-1] * 0)
    cv2.imwrite(f"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/nets/cover2_{sys.argv[1]}.png", np.vstack([np.hstack(S[k:k + 5]) for k in range(0, len(S), 5)]))
