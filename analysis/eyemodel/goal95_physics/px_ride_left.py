"""what is LEFT at the pupil edge after the smooth lid-riding correction: intensity minus gradient radius per 10 deg, low lid minus open lid. systematic (repeats between two halves of the low-lid samples, by time) vs scatter. usage: px_ride_left.py PHYSICS_DIR [TAG]"""
import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
P = sys.argv[1]; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
R = np.load(P + f"/data/ride_real{TAG}.npz", allow_pickle=True)["R"]; Z = np.load(P + f"/data/ride_prep{TAG}.npz"); w = Z["gap"] >= 15; k = np.array([r["k"] for r in R]); G = Z["gap"][w][k]; F = Z["g"][w][k]
for lo in ((15, 45), (45, 60), (60, 80)):
    L = np.flatnonzero((G >= lo[0]) & (G < lo[1])); L = L[np.argsort(F[L])]; O = np.flatnonzero(G > 80)
    if len(L) < 10: print(lo, "only", len(L), "samples"); continue
    for n in ("raw", "corr"):
        E = np.array([(r[n + "|intensity"] - r["raw|gradient"]).reshape(36, 10) for r in R]); E = np.where(np.isfinite(E).sum(2) >= 4, np.nanmedian(E, 2), np.nan); D = E[L] - np.nanmedian(E[O], 0); h = len(L) // 2; a, b = np.nanmedian(D[:h], 0), np.nanmedian(D[h:], 0); q = np.isfinite(a) & np.isfinite(b); m = np.nanmedian(D, 0); up = slice(21, 33)
        sysv = np.nanmean(a[q] * b[q]); fr = np.abs(D[:, up]); print(lo, "n", len(L), n, "| repeating error, all angles %.2f px rms | upper edge by angle 210-330:" % np.sqrt(max(sysv, 0)), np.round(m[up], 1).tolist(), "| halves agree r %.2f | single pictures, upper edge: median %.2f, 90th %.2f px" % (np.corrcoef(a[q], b[q])[0, 1], np.nanmedian(fr), np.nanpercentile(fr, 90)))
