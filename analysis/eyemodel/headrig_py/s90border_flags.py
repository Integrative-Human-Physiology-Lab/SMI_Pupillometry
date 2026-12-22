"""s90border pupil flags (in place, s90border only; s90lid untouched): the copied s90lid pupil (cx, cy, Rr) is stale on frames
the analysis rejected. Per block: pupil_rejected = FINAL_<eye>/gradient_gated C is NaN at that x (or s90lid conf = 0, or x not
found); pupil_frozen = (cx, cy, Rr) identical to the previous frame (runs >= 2, all members flagged). Where pupil_rejected:
open_px, open_rel, occl -> NaN (the border itself is kept). usage: python s90border_flags.py"""
import glob, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FG = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/results_2026-12-19_corrected_sync/FINAL_%s/gradient_gated/%s_windows.npy"
tot = rej = frz = 0
for f in sorted(glob.glob(os.path.join(HERE, "s90border", "*.npy"))):
    name = os.path.basename(f)[:-4]; sub, eye = name.rsplit("_", 1); B = np.load(f, allow_pickle=True).item()
    L = np.load(os.path.join(HERE, "s90lid", name + ".npy"), allow_pickle=True).item(); G = np.load(FG % (eye, sub), allow_pickle=True).item() if os.path.exists(FG % (eye, sub)) else {}
    for bl, v in B.items():
        M, C = v["M"], list(v["cols"])
        if "pupil_rejected" not in C: M = np.hstack([M, np.zeros((len(M), 2))]); C += ["pupil_rejected", "pupil_frozen"]
        x = v["x"]; gC = G.get(bl, {}).get("C"); gx = G.get(bl, {}).get("x")
        okC = np.zeros(len(x), bool)
        if gC is not None:
            idx = {round(float(xx), 4): k for k, xx in enumerate(gx)}
            for k, xx in enumerate(x):
                j = idx.get(round(float(xx), 4)); okC[k] = j is not None and np.all(np.isfinite(gC[j][:2]))
        lc = L[bl]["cols"]; conf = L[bl]["M"][:, lc.index("conf")] if bl in L else np.ones(len(x))
        rejected = ~okC | ~(np.nan_to_num(conf) > 0)
        P = M[:, 0:3]; same = np.r_[False, np.all(np.isfinite(P[1:]) & (P[1:] == P[:-1]), axis=1)]; frozen = same | np.r_[same[1:], False]
        M[:, C.index("pupil_rejected")] = rejected; M[:, C.index("pupil_frozen")] = frozen
        for col in ("open_px", "open_rel", "occl"): M[rejected, C.index(col)] = np.nan
        v["M"], v["cols"] = M, C; tot += len(x); rej += rejected.sum(); frz += frozen.sum()
    np.save(f, B, allow_pickle=True)
print("frames %d: pupil_rejected %d (%.1f %%), pupil_frozen %d (%.1f %%)" % (tot, rej, 100 * rej / tot, frz, 100 * frz / tot))
