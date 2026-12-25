"""Unbiased ceiling: MEAN (not best) of the two neighbours, affine only; the affine fitted (a) on the scored pixels, (b) on the other half of a 40-px checkerboard. CPU."""
import numpy as np, cv2, json, os, sys
os.environ["CL_CPU"] = "1"; sys.path.insert(0, r"D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code")
from c1data import *
D = C1(); Y = D.YC0; O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"
def aff(s, d, m):
    M = np.eye(2, 3, dtype=np.float32)
    try: _, M = cv2.findTransformECC(cv2.GaussianBlur(d, (0, 0), 1.5), cv2.GaussianBlur(s, (0, 0), 1.5), M, cv2.MOTION_AFFINE, (3, 200, 1e-6), m.astype(np.uint8), 5)
    except cv2.error: pass
    return cv2.warpAffine(s, M, (d.shape[1], d.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
R = []
for g in D.sets["closed_held"][::3]:
    im = D.frame(g); m = D.mask_closed(im); o = im[Y:].astype(np.float32); yy, xx = np.mgrid[0:o.shape[0], 0:o.shape[1]]; T = ((yy // 40 + xx // 40) % 2).astype(bool); r = dict(frame=int(g))
    for d in (1, 2, 4):
        S = [D.frame(k)[Y:].astype(np.float32) for k in (g - d, g + d)]
        r[f"raw_{d}"] = np.mean([hp_corr(s, o, m) for s in S]); r[f"aff_{d}"] = np.mean([hp_corr(aff(s, o, m), o, m) for s in S])
        r[f"aff_tile_{d}"] = np.mean([hp_corr(aff(s, o, m & (T == k)), o, m & (T != k)) for s in S for k in (0, 1)])
    R.append({k: float(v) if k != "frame" else v for k, v in r.items()})
md = {k: float(np.median([r[k] for r in R])) for k in R[0] if k != "frame"}; f = lambda r1, r2: dict(sqrt_r1=r1 ** .5, change_corrected=min(1.0, (r1 * r1 / r2)) ** .5)
rng = np.random.default_rng(0); bs = [np.median([R[i]["aff_1"] for i in rng.integers(0, len(R), len(R))]) ** .5 for _ in range(2000)]
out = dict(note=__doc__, median=md, ceiling_affine=f(md["aff_1"], md["aff_2"]), ceiling_tile=f(md["aff_tile_1"], md["aff_tile_2"]), boot95_sqrt_r1=[float(x) for x in np.percentile(bs, [2.5, 97.5])], frames=R); print(json.dumps({k: v for k, v in out.items() if k != "frames"}, indent=1)); json.dump(out, open(O + "ceiling_unbiased.json", "w"), indent=1)
