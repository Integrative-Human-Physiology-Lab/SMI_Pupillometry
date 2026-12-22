"""The coordinator's edge-vs-gap measure (C:/Users/sider/.claude/jobs/84386611/tmp/feyn.py, same per-angle code) applied to MODEL
renders: render (screen) -> picture (mirror x, scale to 1451x1080); pupil = largest dark blob (< 45); border = the frame's
measured border from the job input (the strip puts the model's posterior lid edge there). usage: job_dir job_input.json out.json"""
import sys, json, numpy as np, cv2
jd, ji, out = sys.argv[1:4]; JI = json.load(open(ji)); rows = []
for f in JI["frames"]:
    p = f"{jd}/seed00/f{f['frame']:05d}_full.png"
    try: im = cv2.imread(p, 0)
    except Exception: continue
    if im is None: continue
    g = cv2.resize(cv2.flip(im, 1), (1451, 1080), interpolation=cv2.INTER_CUBIC).astype(float)
    m = (cv2.GaussianBlur(g.astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: continue
    k = 1 + np.argmax(st[1:, 4]); cx, cy = cen[k]; r = np.sqrt(st[k, 4] / np.pi)
    ys = lambda x: np.interp(x, f["lidX"], f["lidY"])
    out_ = []
    for t in np.deg2rad(np.arange(0, 360, 3)):
        dx, dy = np.cos(t), -np.sin(t); rr = np.arange(r - 35, r + 35, 0.5); X = cx + rr * dx; Y = cy + rr * dy
        ok = (X > 1) & (X < g.shape[1] - 2) & (Y > 1) & (Y < g.shape[0] - 2)
        if ok.sum() < 100: out_.append((np.nan, np.nan, np.nan)); continue
        xi = X.astype(int); yi = Y.astype(int); fx = X - xi; fy = Y - yi
        pp = (g[yi, xi] * (1 - fx) * (1 - fy) + g[yi, xi + 1] * fx * (1 - fy) + g[yi + 1, xi] * (1 - fx) * fy + g[yi + 1, xi + 1] * fx * fy)
        pp = np.convolve(pp, np.ones(5) / 5, 'same'); dd = np.gradient(pp); kk = np.argmax(dd[5:-5]) + 5
        ex, ey = cx + rr[kk] * dx, cy + rr[kk] * dy; occl = ey < ys(ex) + 5; out_.append((rr[kk], pp[min(kk + 30, len(pp) - 1)], occl))
    o = np.array(out_, float); deg = np.arange(0, 360, 3)
    top = (deg >= 60) & (deg <= 120); bot = (deg >= 240) & (deg <= 300); side = ((deg >= 330) | (deg <= 30)) | ((deg >= 150) & (deg <= 210)); vis = o[:, 2] == 0
    gap = (cy - r) - ys(cx)
    rows.append(dict(frame=f["frame"], gap=float(gap), r=float(r), dr_top=float(np.nanmedian(o[top & vis, 0]) - np.nanmedian(o[side, 0])) if (top & vis).sum() > 3 else None,
                     dr_bot=float(np.nanmedian(o[bot, 0]) - np.nanmedian(o[side, 0])), iris_top=float(np.nanmedian(o[top & vis, 1])) if (top & vis).sum() > 3 else None, iris_bot=float(np.nanmedian(o[bot, 1]))))
json.dump(rows, open(out, "w"), indent=1)
for r_ in rows: print(r_["frame"], "gap %.0f  r %.0f  iris top/bot %s  dr_top %s dr_bot %.1f" % (r_["gap"], r_["r"], "%.2f" % (r_["iris_top"] / r_["iris_bot"]) if r_["iris_top"] else "-", "%.1f" % r_["dr_top"] if r_["dr_top"] is not None else "-", r_["dr_bot"]))
