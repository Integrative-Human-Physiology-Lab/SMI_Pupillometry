"""Is the C3 failure misalignment? Per 200-px-wide column block, best hp correlation of the C1 model prediction with C3's frame over shifts of +-60 x +-40 px,
against a null: the same search with the prediction mirrored left-right (same texture statistics, wrong lashes). Sanity: the same on C1's official frames. CPU. usage: TAG"""
import numpy as np, cv2, json, sys
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; T = sys.argv[1]
hp = lambda a: a - cv2.GaussianBlur(a.astype(np.float32), (0, 0), 6)
def best(p, o, m, x0, dx=60, dy=40):
    ys, xs = np.nonzero(m[:, x0:x0 + 200]); xs = xs + x0; B = (-9, 0, 0); c0 = np.nan
    a = o[ys, xs] - o[ys, xs].mean()
    for sy in range(-dy, dy + 1, 2):
        for sx in range(-dx, dx + 1, 2):
            y, x = ys + sy, xs + sx; k = (y >= 0) & (y < p.shape[0]) & (x >= 0) & (x < p.shape[1])
            if k.mean() < 0.7: continue
            c = np.corrcoef(p[y[k], x[k]], a[k])[0, 1]
            if sx == 0 and sy == 0: c0 = c
            if c > B[0]: B = (c, sx, sy)
    return [c0, *B]
def run(I, M, P, nm):
    out = {}
    for x0 in range(0, 1400, 200):
        R, N = [], []
        for o, m, p in zip(I, M, P):
            if m[:, x0:x0 + 200].sum() < 1500: continue
            ho, q = hp(o), hp(p); R.append(best(q, ho, m, x0)); N.append(best(q[:, ::-1].copy(), ho, m, x0)[1])
        if R: R = np.array(R, float); out[x0] = dict(at0=round(np.nanmedian(R[:, 0]), 3), best=round(np.median(R[:, 1]), 3), null=round(np.median(N), 3), shift=np.median(R[:, 2:], 0).tolist(), shift_iqr=(np.percentile(R[:, 2:], 75, 0) - np.percentile(R[:, 2:], 25, 0)).tolist())
    print(nm); [print("  x", k, v) for k, v in out.items()]; return out
z = np.load(O + "frames_C3.npz"); pr = np.load(O + f"c3_{T}_pred.npz"); te = z["test"][::3]; g = z["g"]
P = [pr[f"strands_{g[k]}"] for k in te]; r = {"C3": run(z["I"][te], z["M"][te], P, "C3")}
z1 = np.load(O + "frames.npz"); p1 = np.load(O + f"str_{T}_std_pred.npz"); ii = [list(z1["g"]).index(h) for h in z1["he"][::4]]; r["C1"] = run(z1["I"][ii], z1["M"][ii], [p1[str(h)] for h in z1["he"][::4]], "C1 (sanity)")
json.dump(r, open(O + f"c3align_{T}.json", "w"), indent=1)
k = te[len(te) // 2]; o, p = z["I"][k], pr[f"strands_{g[k]}"]; c1 = z1["I"][list(z1["g"]).index(z1["he"][8])]
f = lambda a: np.clip(a * 1.6, 0, 255).astype(np.uint8); cv2.imwrite(O + "fig_c3.png", np.vstack([f(c1), f(o), f(p)]))
