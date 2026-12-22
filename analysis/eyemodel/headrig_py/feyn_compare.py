"""Iris top/bottom vs lid gap (2026-12-22): EXACTLY feyn_pt.py's measure (dark blob < 45, per-angle max-gradient edge, grey 30 px
outside the edge, top 60-120 deg visible vs bottom 240-300 deg, gap = pupil top - border) on the path-traced FULL shots (linear
f32 -> one global exposure gain matched on the median iris-bottom grey, sRGB 8 bit) AND on the real frames (8-bit gray). The real
frames are measured here with the same code (the fixed-border reference LASH_MATCH/feynman/edge_vs_gap_fixedborder.json is printed
alongside where it has the frame). Plots both against the reference real curve (all its frames).
usage: feyn_compare.py input.json out.png label=job_dir [label=job_dir ...]"""
import sys, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
J = json.load(open(sys.argv[1])); outp = sys.argv[2]; runs = [a.split("=", 1) for a in sys.argv[3:]]; W, H = J["width"], J["height"]
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"; REF = {d["frame"]: d for d in json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/feynman/edge_vs_gap_fixedborder.json"))}
src = open("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py/feyn_pt.py").read(); ns = {"np": np, "cv2": cv2}
exec(src[src.index("def srgb"):src.index("L = {f[")], ns); measure, srgb = ns["measure"], ns["srgb"]
import os; LINEAR = os.environ.get("ENC", "") == "linear"; EXP = 1.0 if LINEAR else 2.2   # ENC=linear: the real camera taken as LINEAR (model luminance x gain -> 8 bit, no gamma); default sRGB-like gamma (CCTV ~0.45)
if LINEAR: srgb = lambda x: 255 * np.clip(x, 0, 1)
def real(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(float)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(float); x0, y0 = z["crop"][:2]
    full = np.full((1080, 1451), 128.0); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def lin(jd, f): a = np.fromfile(f"{jd}/seed00/f{f:05d}_full.f32", np.float32).reshape(H, W); return cv2.resize(a[::-1, ::-1].copy(), (1451, 1080), interpolation=cv2.INTER_CUBIC)
res = {"real": {}}
for fr in J["frames"]: m = measure(real(fr["frame"]), fr); res["real"][fr["frame"]] = m
rb = np.median([v["iris_bot"] for v in res["real"].values()])
for lab, jd in runs:
    L = {fr["frame"]: lin(jd, fr["frame"]) for fr in J["frames"]}; gain = 255 * 0.3 / np.median(np.concatenate([v.ravel() for v in L.values()]))
    for it in range(6):
        rows = {fr["frame"]: measure(srgb(L[fr["frame"]] * gain / 255), fr) for fr in J["frames"]}; mb = np.median([r["iris_bot"] for r in rows.values()]); gain *= (rb / mb) ** EXP
    res[lab] = rows
fig, ax = plt.subplots(figsize=(7, 4.6))
rg = np.array([[d["gap"], d["iris_top"] / d["iris_bot"]] for d in REF.values() if d.get("iris_top") and d.get("iris_bot")]); ax.plot(rg[:, 0], rg[:, 1], ".", color="0.75", ms=4, label="real reference curve (fixed border, all frames)")
for lab, mk in zip(res, ("ko", "s", "^", "v")):
    pts = [(v["gap"], v["iris_top"] / v["iris_bot"], f) for f, v in res[lab].items() if v.get("iris_top")]
    if pts: ax.plot([p[0] for p in pts], [p[1] for p in pts], mk, ms=7, mfc="none" if lab != "real" else None, label=lab)
    for p in pts: ax.annotate(str(p[2]), (p[0], p[1]), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("lid gap = pupil top - border (px)"); ax.set_ylabel("iris top / bottom (grey 30 px outside the edge)"); ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title("BN: iris top/bottom vs gap, real vs path-traced model (camera " + ("linear" if LINEAR else "gamma ~0.45") + ")")
plt.tight_layout(); plt.savefig(outp, dpi=110)
json.dump({k: {str(f): v for f, v in d.items()} for k, d in res.items()}, open(outp.replace(".png", ".json"), "w"), indent=1)
for fr in J["frames"]:
    f = fr["frame"]; s = f"f{f}: "
    for lab in res:
        v = res[lab][f]; s += f"{lab}: gap {v['gap']:.0f} ratio {(v['iris_top'] / v['iris_bot']) if v.get('iris_top') else float('nan'):.2f} | "
    if f in REF: s += f"ref gap {REF[f]['gap']:.0f} ratio {REF[f]['iris_top'] / REF[f]['iris_bot']:.2f}"
    print(s)
