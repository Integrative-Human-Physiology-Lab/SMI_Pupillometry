"""Picture for the coordinator (2026-12-22): f305 light-decomposition table (goggleDark / + enclosure) + iris top/bottom vs gap
(camera gamma ~0.45 and linear) + pure-sclera profiles + under-border band. usage: lighting_summary.py dir"""
import sys, json, numpy as np, cv2
o = sys.argv[1]; D = json.load(open(o + "/light_decomp_dark.json")); E = json.load(open(o + "/light_decomp_enc.json"))
L = ["f305 light decomposition (path-traced, cornea out of PT light transport; goggleDark, last column + black goggle enclosure)",
     "ratio                    real8   real-blk  model8   lin    direct  indirect | +enclosure lin"]
for k, v in D["ratios"].items():
    L.append(f"{k:24s} {v['real 8-bit']:.3f}   {v['real - pupil black']:.3f}    {v['model full 8-bit']:.3f}   {v['model full linear']:.3f}  {v['direct linear']:.3f}   {v['indirect linear']:.3f}  |  {E['ratios'][k]['model full linear']:.3f}")
s = D["indirect_share"]; L.append(f"indirect share of the light: lid {s['lid']:.2f}, sclera {s['sclera_plateau']:.2f}, iris top {s['iris_top']:.2f}, iris bottom {s['iris_bot']:.2f}, under border {s['under_border']:.2f}")
L.append("before the cornea fix the iris received NO direct LED light in PT (iris regions 99.6-99.9 % indirect)")
img = np.full((30 * len(L) + 20, 1400, 3), 255, np.uint8)
for i, l in enumerate(L): cv2.putText(img, l, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
P = [cv2.imread(o + "/" + p) for p in ("feyn_e_gamma.png", "feyn_e_linear.png")]; h = min(p.shape[0] for p in P)
top = np.hstack([cv2.resize(p, (int(p.shape[1] * h / p.shape[0]), h)) for p in P]); W = 1400
rows = [img] + [cv2.resize(x, (W, int(x.shape[0] * W / x.shape[1]))) for x in (top, cv2.imread(o + "/scleral_e.png"), cv2.imread(o + "/band_e.png"))]
cv2.imwrite(o + "/lighting_summary.png", np.vstack(rows))
