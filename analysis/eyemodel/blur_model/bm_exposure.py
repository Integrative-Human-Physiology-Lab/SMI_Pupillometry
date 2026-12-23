"""REJECTED METHOD (kept for the record, see LASH_MATCH/blur_model/RESULTS.md): specular highlights on a near-spherical surface rotating
about its centre barely move in the image, so glint streaks underestimate e (gave ~0.08). e is learned by K4 instead (0.32-0.42).
Exposure fraction e from the data: point-like SPECULAR GLINTS on the lid skin (lash band and above) become streaks in the fast
frames. Streak length along the motion = e x (per-frame image displacement of the skin at that point) + the glint's own extent.
  - glints: white top-hat peaks in the steady frame (> 25 grey, compact) inside the lid region above the steady border;
  - per fast frame t (lid speed >= 1.5 deg/frame), predicted position and per-frame displacement vector v (skin layer, tau t -+ 0.5)
    from the fullrec lid pose (bm_core forward model, no refinement);
  - observed: the brightest top-hat blob within 30 px of the predicted position; its extent along v = the span of top-hat > half
    of its peak along the line through the blob centroid in direction v; its extent across v likewise (the glint's own size,
    which motion blur does not lengthen);
  - e_i = (along - across) / |v|. Median over glints, frames, reopenings; bootstrap over glints.
CPU only. Writes LASH_MATCH/blur_model/exposure.json"""
import sys, json, numpy as np, cv2, torch
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import bm_core as BC
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"
def tophat(g): return cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32)
def extent(th, c, d, half, L=70):
    s = np.arange(-L, L + 0.5, 0.5); xs = c[0] + s * d[0]; ys = c[1] + s * d[1]
    v = cv2.remap(th, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR)[0]; above = v > half
    i0 = L * 2;
    if not above[i0]: return np.nan
    a = i0; b = i0
    while a > 0 and above[a - 1]: a -= 1
    while b < len(s) - 1 and above[b + 1]: b += 1
    return (b - a) * 0.5
res = []; per = {}
for rid in sys.argv[1:] or ["LS784", "R53", "R19"]:
    R = BC.Reo(rid); M = BC.BlurModel(R, [0.0], R.run, bg_mode="steady", use_alpha=False, blur=False)
    st = R.frame(R.il); th0 = tophat(st); yy, xx = np.mgrid[0:BC.HPIC, 0:BC.WPIC]
    lidm = (yy < R.border[None] - 15) & (xx > 10) & (xx < R.xmax + 50) & (yy > 5)
    pk = (th0 == cv2.dilate(th0, np.ones((15, 15), np.uint8))) & (th0 > 25) & lidm
    ys, xs = np.where(pk); G = []
    for x, y in zip(xs, ys):
        w = extent(th0, (x, y), (1, 0), th0[y, x] / 2); h = extent(th0, (x, y), (0, 1), th0[y, x] / 2)
        if np.isfinite(w) and np.isfinite(h) and max(w, h) <= 9: G.append((x, y))
    G = np.array(G, float); print(rid, "steady glints", len(G), flush=True); per[rid] = []
    pts = BC.T64(G)
    def disp(tau):
        with torch.no_grad():
            D = M.fwd_disp(tau)[0].permute(2, 0, 1)[None]
            return torch.nn.functional.grid_sample(D, M._norm_node(pts)[None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T.cpu().numpy()
    for t in R.run:
        if R.speed[t] < 1.5 or t == R.il: continue
        th = tophat(R.frame(t)); p = G + disp(float(t)); v = disp(t + 0.5) - disp(t - 0.5); vn = np.linalg.norm(v, axis=1)
        for i in range(len(G)):
            x, y = p[i]
            if not (35 <= x < BC.WPIC - 35 and 35 <= y < BC.HPIC - 35) or vn[i] < 8: continue
            win = th[int(y) - 30:int(y) + 31, int(x) - 30:int(x) + 31]
            if win.max() < 20: continue
            m = (win > win.max() / 2).astype(np.uint8); n, lab, stt, cen = cv2.connectedComponentsWithStats(m)
            k = 1 + np.argmax([win[lab == j].max() for j in range(1, n)]); c = cen[k] + [int(x) - 30, int(y) - 30]
            d = v[i] / vn[i]; half = th[int(round(c[1])), int(round(c[0]))] / 2
            al = extent(th, c, d, half); ac = extent(th, c, (-d[1], d[0]), half)
            if np.isfinite(al) and np.isfinite(ac) and ac <= 12:
                ei = (al - ac) / vn[i]; res.append(ei); per[rid].append(dict(t=int(t), x=float(c[0]), y=float(c[1]), along=al, across=ac, v=float(vn[i]), e=float(ei)))
    e = [q["e"] for q in per[rid]]; print(rid, "streaks", len(e), "median e %.3f IQR %.3f-%.3f" % (np.median(e), *np.percentile(e, [25, 75])) if e else "", flush=True)
res = np.array(res); rng = np.random.default_rng(0); bs = [np.median(rng.choice(res, len(res))) for _ in range(2000)]
J = dict(e_median=float(np.median(res)), e_iqr=np.percentile(res, [25, 75]).tolist(), e_boot95=np.percentile(bs, [2.5, 97.5]).tolist(), n=int(len(res)),
         per_reopening={k: dict(n=len(v), median=float(np.median([q["e"] for q in v])) if v else None) for k, v in per.items()}, streaks=per,
         method=__doc__)
json.dump(J, open(f"{OUT}/exposure.json", "w"), indent=1); print("e =", J["e_median"], J["e_boot95"], "n", J["n"])
