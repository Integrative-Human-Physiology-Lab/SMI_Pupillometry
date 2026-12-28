"""px_cover2, unchanged, on the other eyes: covered frame against the outline of the frames 1.5 s before / after (cached every 45 frames). FLOOR = the same comparison for uncovered frames (pupil really changes in 1.5 s)."""
from px_cover2 import *
def one(j):
    tag, i, Rm = j; A_ = np.load(DAT + f"local_cache_{tag}.npy", mmap_mode="r"); a, b = outline(np.asarray(A_[i - 1])), outline(np.asarray(A_[i + 1]))
    if not (a["ok"] and b["ok"]): return None
    n = cover2(np.asarray(A_[i]), shape_of(a), Rm); return dict(i=i, ok=n["ok"], R=n.get("R", np.nan), span=n.get("span", 0.), t=.5 * (a["R"] + b["R"]), d=abs(a["R"] - b["R"]))
def r0(j): o = outline(np.asarray(np.load(DAT + f"local_cache_{j[0]}.npy", mmap_mode="r")[j[1]])); return o["R"] if o["ok"] else np.nan
if __name__ == "__main__":
    f_ = lambda q: "n %4d, median %.2f px, 90 %% %.1f, bias %+.2f" % (len(q), np.median(abs(q)), np.percentile(abs(q), 90), np.median(q)) if len(q) > 4 else "n %d" % len(q)
    for tag in "BNR CLL CLR DBR KCR LUR MLL MLR NSR WTL".split():
        g = np.load(DAT + f"local_cache_{tag}_g.npy"); n = len(g); K = [i for i in range(1, n - 1) if g[i + 1] - g[i] <= 45 and g[i] - g[i - 1] <= 45]; K = [K[int(t)] for t in np.linspace(0, len(K) - 1, min(len(K), 1200))]
        with Pool(8) as p: Rm = float(np.nanmedian(p.map(r0, [(tag, int(i)) for i in np.linspace(0, n - 1, 60)]))); D = [d for d in p.map(one, [(tag, i, Rm) for i in K], chunksize=8) if d]
        np.save(DAT + f"cover_all_{tag}.npy", np.array(D, object), allow_pickle=True); D = [d for d in D if d["d"] < 6]; e = lambda lo, hi: np.array([d["R"] - d["t"] for d in D if d["ok"] and lo <= d["span"] < hi]); print("%s R %.0f | tried %d, kept %d | covered (arc < 60 %%): %s | uncovered floor: %s" % (tag, Rm, len(D), sum(d["ok"] for d in D), f_(e(0, .6)), f_(e(.75, 1.01))), flush=True)
    print("DONE")
