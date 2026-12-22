"""Four ratios (lid/sclera, iris top/bottom, under border / mirror, scleral window) + margin/sclera for path-traced f305 VARIANTS,
compared with the real frame under the MEASURED camera response (coordinator's photon-transfer test 2026-12-22: compressive,
gamma 0.30-0.45, black offset ~ pupil grey): model ratio = (linear ratio)^gamma for gamma 0.30 and 0.45 (gain-free) vs real
(grey - pupil black). Regions = light_decomp.py; margin = the lid margin strip just above the border (d -18..-3 px) on the same
pure-sclera columns; 'margin lash shading' = full / no-lash at the margin (lash-root shadow at real density).
usage: ratios4.py input.json out.png label=job_dir [label=job_dir ...]"""
import sys, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ij, outp = sys.argv[1], sys.argv[2]; runs = [a.split("=", 1) for a in sys.argv[3:]]
J = json.load(open(ij)); fr = [f for f in J["frames"] if f["frame"] == 305][0]; W, H = J["width"], J["height"]; B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"; F0 = 305
src = open("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py/light_decomp.py").read()
ns = {"np": np, "cv2": cv2, "sys": sys, "json": json}; pre = src[src.index("def lin("):src.index("Fu, Di = lin(j4)")]
ns.update(F0=F0, fr=fr, W=W, H=H, B=B); exec(pre, ns)
Rg, mean, R0 = ns["Rg"], ns["mean"], ns["R0"]; bord, cx, cy = ns["bord"], ns["cx"], ns["cy"]
cols = sorted({x for _, x in Rg["lid"]}); Rg["margin"] = [(int(bord(x) + d), x) for x in cols for d in range(-18, -2, 2)]
RAT = {"lid/sclera": ("lid", "sclera_plateau"), "margin/sclera": ("margin", "sclera_plateau"), "iris top/bottom": ("iris_top", "iris_bot"),
       "under border / mirror": ("under_border", "under_mirror"), "scleral window": ("sclera_under", "sclera_plateau")}
blk = float(np.nanmedian(R0[int(cy) - 40:int(cy) + 40, int(cx) - 40:int(cx) + 40])); Rb = R0 - blk
def lin(jd, shot): a = np.fromfile(f"{jd}/seed00/f{F0:05d}_{shot}.f32", np.float32).reshape(H, W); return cv2.resize(a[::-1, ::-1].copy(), (1451, 1080), interpolation=cv2.INTER_CUBIC)
res = {"real (grey - black %.1f)" % blk: {k: mean(Rb, a) / mean(Rb, b) for k, (a, b) in RAT.items()}}
for lab, jd in runs:
    Fu, No = lin(jd, "full"), lin(jd, "nolash"); r = {k: mean(Fu, a) / mean(Fu, b) for k, (a, b) in RAT.items()}
    for g in (0.30, 0.45): res[f"{lab} g{g:.2f}"] = {k: v ** g for k, v in r.items()}
    res[f"{lab} g{0.30:.2f}"]["margin lash shading (lin)"] = mean(Fu, "margin") / mean(No, "margin")
json.dump(res, open(outp.replace(".png", ".json"), "w"), indent=1)
keys = list(RAT); print(f"{'':28s}" + "".join(f"{k:>22s}" for k in keys))
for lab, v in res.items(): print(f"{lab:28s}" + "".join(f"{v[k]:22.3f}" for k in keys) + (f"   margin full/nolash {v['margin lash shading (lin)']:.3f}" if "margin lash shading (lin)" in v else ""))
fig, ax = plt.subplots(figsize=(12, 4.8)); X = np.arange(len(keys)); labs = list(res); w = 0.8 / len(labs)
for i, lab in enumerate(labs): ax.bar(X + i * w, [res[lab][k] for k in keys], w, label=lab, color="k" if lab.startswith("real") else None)
ax.set_xticks(X + 0.4 - w / 2); ax.set_xticklabels(keys); ax.set_ylabel("ratio (gamma-encoded; real = grey - black)"); ax.legend(fontsize=6.5, ncol=2); ax.grid(axis="y", alpha=0.3)
ax.set_title("BN f305 path-traced variants vs real, camera gamma 0.30 / 0.45"); plt.tight_layout(); plt.savefig(outp, dpi=110)
