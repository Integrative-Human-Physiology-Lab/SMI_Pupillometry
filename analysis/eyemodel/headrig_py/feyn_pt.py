"""Step 3 measure on PATH-TRACED renders (2026-12-22): the f32 linear luminance of each full shot (bottom-up rows, screen
orientation) -> picture (flip both), ONE global exposure gain for all frames (camera gain unknown: the gain that makes the
median model iris-bottom grey equal the median real iris-bottom grey of the same frames), sRGB-encoded to 8 bit as the
raster pipeline, then EXACTLY the feyn per-angle measure of feyn_render.py (dark blob < 45, max-gradient edge, grey 30 px
outside the edge; top 60-120 deg visible vs bottom 240-300 deg). usage: feyn_pt.py job_dir input.json real.json out.json"""
import sys, json, numpy as np, cv2
jd, ji, rj, out = sys.argv[1:5]; JI = json.load(open(ji)); REAL = {d["frame"]: d for d in json.load(open(rj))}; W, H = JI["width"], JI["height"]
def lin(f): a = np.fromfile(f"{jd}/seed00/f{f:05d}_full.f32", np.float32).reshape(H, W); return cv2.resize(a[::-1, ::-1].copy(), (1451, 1080), interpolation=cv2.INTER_CUBIC)
def srgb(x): x = np.clip(x, 0, 1); return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
def measure(g, f):
    m = (cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    k = 1 + np.argmax(st[1:, 4]); cx, cy = cen[k]; r = np.sqrt(st[k, 4] / np.pi); ys = lambda x: np.interp(x, f["lidX"], f["lidY"]); o_ = []
    for t in np.deg2rad(np.arange(0, 360, 3)):
        dx, dy = np.cos(t), -np.sin(t); rr = np.arange(r - 35, r + 35, 0.5); X = cx + rr * dx; Y = cy + rr * dy
        ok = (X > 1) & (X < g.shape[1] - 2) & (Y > 1) & (Y < g.shape[0] - 2)
        if ok.sum() < 100: o_.append((np.nan, np.nan, np.nan)); continue
        xi = X.astype(int); yi = Y.astype(int); fx = X - xi; fy = Y - yi
        pp = (g[yi, xi] * (1 - fx) * (1 - fy) + g[yi, xi + 1] * fx * (1 - fy) + g[yi + 1, xi] * (1 - fx) * fy + g[yi + 1, xi + 1] * fx * fy)
        pp = np.convolve(pp, np.ones(5) / 5, 'same'); dd = np.gradient(pp); kk = np.argmax(dd[5:-5]) + 5
        ex, ey = cx + rr[kk] * dx, cy + rr[kk] * dy; o_.append((rr[kk], pp[min(kk + 30, len(pp) - 1)], ey < ys(ex) + 5))
    o = np.array(o_, float); deg = np.arange(0, 360, 3); top = (deg >= 60) & (deg <= 120); bot = (deg >= 240) & (deg <= 300); vis = o[:, 2] == 0
    return dict(gap=float((cy - r) - ys(cx)), r=float(r), cx=float(cx), cy=float(cy), iris_top=float(np.nanmedian(o[top & vis, 1])) if (top & vis).sum() > 3 else None, iris_bot=float(np.nanmedian(o[bot, 1])), n_top_vis=int((top & vis).sum()))
L = {f["frame"]: lin(f["frame"]) for f in JI["frames"]}
# exposure: iterate (the blob depends on the gain): gain so that median model iris_bot = median real iris_bot
gain = 255 * 0.3 / np.median(np.concatenate([v.ravel() for v in L.values()]))
for it in range(6):
    rows = [measure(srgb(L[f["frame"]] * gain / 255), f) for f in JI["frames"]]
    mb = np.median([r["iris_bot"] for r in rows]); rb = np.median([REAL[f["frame"]]["iris_bot"] for f in JI["frames"]])
    # sRGB: grey ~ linear^(1/2.4): adjust the linear gain by the grey ratio^2.4
    gain *= (rb / mb) ** 2.2
res = []
for f, r in zip(JI["frames"], rows):
    R = REAL[f["frame"]]; r.update(frame=f["frame"], real_gap=R["gap"], real_r=R["r"], real_ratio=R["iris_top"] / R["iris_bot"], model_ratio=(r["iris_top"] / r["iris_bot"]) if r["iris_top"] else None, real_top=R["iris_top"], real_bot=R["iris_bot"]); res.append(r)
    print("f%d  model gap %5.1f r %5.1f top/bot %s (top %s bot %.1f)  | real gap %5.1f r %5.1f top/bot %.2f (top %.1f bot %.1f)" % (f["frame"], r["gap"], r["r"], "%.2f" % r["model_ratio"] if r["model_ratio"] else "-", "%.1f" % r["iris_top"] if r["iris_top"] else "-", r["iris_bot"], R["gap"], R["r"], R["iris_top"] / R["iris_bot"], R["iris_top"], R["iris_bot"]))
json.dump(dict(gain=float(gain), frames=res), open(out, "w"), indent=1); print("gain", gain)
for nm, g0 in (("model (its own gap)", "gap"), ("real", "real_gap")):
    for lo, hi in ((0, 40), (40, 60), (60, 90), (90, 300)):
        v = [r["model_ratio" if nm.startswith("model") else "real_ratio"] for r in res if lo <= r[g0] < hi and r["model_ratio" if nm.startswith("model") else "real_ratio"]]
        print(f"  {nm:20s} gap {lo:3d}-{hi:3d}: n {len(v)}  top/bot {np.median(v) if v else float('nan'):.2f}")
