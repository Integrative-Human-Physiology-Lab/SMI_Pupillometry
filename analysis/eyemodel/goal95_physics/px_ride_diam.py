"""does the lid-riding shadow correction fix the pupil DIAMETER? real frames, truth-free: (intensity - gradient) diameter must not depend on the lid gap. raw / corrected / shams (lid of another moment, upside down). Reads ride_real.npz. usage: px_ride_diam.py PHYSICS_DIR [TAG]"""
import sys, json, numpy as np
P = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else ""; MM = 68.9
R = np.load(P + f"/data/ride_real{TAG}.npz", allow_pickle=True)["R"]; Z = np.load(P + f"/data/ride_prep{TAG}.npz"); gap = Z["gap"][Z["gap"] >= 15]; g = Z["g"][Z["gap"] >= 15]
SC = float(np.median(Z["LR"])) / 386 if "LR" in Z.files else 1.; MM *= SC; gap = gap / SC      # thresholds in BN pixels (same mm)
T = np.radians(np.arange(360) + .5); A = np.stack([np.ones(360)] + [f(j * T) for j in range(1, 5) for f in (np.cos, np.sin)], 1)
def dia(p, robust):
    ok = np.isfinite(p)
    if ok.sum() < 150: return np.nan
    c = np.linalg.lstsq(A[ok], p[ok], rcond=None)[0]
    for _ in range(4 * robust): ok = np.isfinite(p) & (np.abs(np.nan_to_num(p - A @ c, nan=99)) < 4); c = np.linalg.lstsq(A[ok], p[ok], rcond=None)[0] if ok.sum() > 150 else c * np.nan
    return 2 * c[0]
k = np.array([r["k"] for r in R]); G = gap[k]; F = g[k]; blk = F // 9000; out = {}; lo, hi = G < 60, G > 80
rng = np.random.default_rng(0); U = np.unique(blk)
for rb in (0, 1):
    grad = np.array([dia(r["raw|gradient"], 1) for r in R]); print("robust outline fit" if rb else "plain outline fit", "| frames", len(R), "low lid (<60 px)", int(lo.sum()), "open (>80 px)", int(hi.sum()), "| 5-min blocks", len(U))
    for n in ("raw", "corr", "shift", "upside"):
        e = np.array([dia(r[n + "|intensity"], rb) for r in R]) - grad; f = lambda w: np.nanmean(e[w & lo]) - np.nanmean(e[w & hi]); d = f(np.ones(len(e), bool)); bs = []
        for _ in range(2000):
            q = np.concatenate([np.flatnonzero(blk == u) for u in rng.choice(U, len(U))]); a, b = e[q][lo[q]], e[q][hi[q]]
            if len(a) and len(b): bs.append(np.nanmean(a) - np.nanmean(b))
        c = np.percentile(bs, [2.5, 97.5]); out[f"{n}_{rb}"] = [float(d), *map(float, c)]; print("  %-7s low minus open lid: %+.2f px [%+.2f, %+.2f] = %+.3f mm | spread of the difference, all frames: %.2f px | worst 10 %%: %.2f" % (n, d, *c, d / MM, np.nanstd(e), np.nanpercentile(np.abs(e - np.nanmedian(e)), 90)))
json.dump(out, open(P + f"/ride_diameter{TAG}.json", "w"), indent=1)
