"""repeated local outline: (1) planted outlines with known truth, (2) single raw frames against the averaged picture of the same moment (BN_070622 L, 498 samples)"""
import px_ride_fit as F; from px_ride_local_iter import *; from px_ride_fit import *
def P1(j):
    s, q, bs, seed = j; Z, _ = load(); V = plant_pics(Z, s, q, bs, seed); k = s[q]; a = (tuple(Z["c"][k]), tuple(Z["ab"][k]), float(Z["ang"][k])); o = dict(gap=float(Z["gap"][k]), truth=V["truth"])
    for n in ("none", "real"): u = u8(np.round(V[n])); d = detect(u, *a); l0 = lower(d["intensity"], a[0]); o[n] = dict(d, local=about(*local_iter(u, *(l0 or a)), a[0]))
    return o
def S1(j):
    k, i = j; Z, _ = load(); A = np.load(DAT + "ride_raw.npy", mmap_mode="r"); im = u8(np.round(pic_of(Z, k))); w = np.asarray(A[i][:, DA.OFF:DA.OFF + W]); a = (tuple(Z["c"][k]), tuple(Z["ab"][k]), float(Z["ang"][k])); o = dict(gap=float(Z["gap"][k]))
    for n, u in (("avg", im), ("one", w)): d = detect(u, *a); l0 = lower(d["intensity"], a[0]); o[n] = dict(d, local=about(*local_iter(u, *(l0 or a)), a[0]))
    return o
if __name__ == "__main__":
    Z, st = load(); F_ = np.load(DAT + "ride_fit.npz"); J = []
    for t, s in enumerate(st): o = np.argsort(Z["gap"][s]); BH = F_["BH"][F_["fold"][t]]; J += [(s, int(q), (BH[0], BH[1]), i) for i, q in enumerate(np.unique(o[np.linspace(0, len(s) - 1, 5).round().astype(int)]))]
    GG = {int(g): i for i, g in enumerate(np.load(DAT + "ride_raw_g.npy"))}; K = [(int(k), GG[int(Z["g"][k])]) for s in st for k in s]
    with Pool(3) as p: R = p.map(P1, J, chunksize=2); Q = p.map(S1, K, chunksize=6)
    rel = lambda v: v - np.nanmedian(v)
    for a, b in ((15, 60), (60, 80), (80, 400)):
        q = [r for r in R if a <= r["gap"] < b]; print("PLANTED gap", a, b, "n", len(q))
        for m in ("gradient", "intensity", "local"): e = [dia(r["real"][m], 1) - dia(r["none"][m], 1) for r in q]; T_ = [np.sqrt(np.nanmean(rel(r["real"][m] - r["truth"]) ** 2)) for r in q]; B = [dia(r["none"][m], 1) - dia(r["truth"], 1) for r in q]; print("   %-9s shadow moves diameter: median %+.2f, 90 %% within %.2f | shape error %.2f | constant offset from truth %+.2f px" % (m, np.nanmedian(e), np.nanpercentile(np.abs(e), 90), np.nanmedian(T_), np.nanmedian(B)))
    for a, b in ((15, 60), (60, 80), (80, 400)):
        q = [r for r in Q if a <= r["gap"] < b]; print("ONE RAW FRAME against the average, gap", a, b, "n", len(q))
        for m in ("gradient", "intensity", "local"): e = np.array([dia(r["one"][m], 1) - dia(r["avg"][m], 1) for r in q]); T_ = [np.sqrt(np.nanmean(rel(r["one"][m] - r["avg"][m]) ** 2)) for r in q]; print("   %-9s diameter median %+.2f, sd %.2f, 90 %% within %.2f | outline scatter %.2f px" % (m, np.nanmedian(e), np.nanstd(e), np.nanpercentile(np.abs(e - np.nanmedian(e)), 90), np.nanmedian(T_)))
