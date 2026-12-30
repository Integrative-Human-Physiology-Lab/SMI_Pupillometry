"""lines per single frame from the finder trained WITH lash shadows (clip_t1), in frame coordinates, for the lash memory. its answers are low numbers (90 % of real lash points above ~.002), first try: stretched so that these became .3; that let lines run on through nothing (seen in the picture). now its own scale, only shifted: .15 -> .3.
usage: lines_t1.py maps [all] | lines.   output ../../track/own_t1.pkl {frame: [lines]}"""
import sys, os, pickle, numpy as np, cv2; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"); T = "../../track/"; NB = 12; OUT = "D:/Komisaruk_Lab/Iris Study/_cache_t1/"; cv2.setNumThreads(1)
def tr1(f):
    p = np.load(OUT + f"{f}.npy").astype(np.float32) / 255; _, H, W = p.shape; Pm = p.max(0); used = np.zeros((H, W), bool); o = []; yx = np.argwhere(Pm > .6); yx = yx[np.argsort(-Pm[yx[:, 0], yx[:, 1]])]
    def val(c, t):
        b = ((t % np.pi) / np.pi * NB) % NB; b0 = np.floor(b).astype(int); x = np.clip(c[:, 0], 0, W - 1.01); y = np.clip(c[:, 1], 0, H - 1.01); xi = x.astype(int); yi = y.astype(int); fx = x - xi; fy = y - yi; g = lambda q: p[q, yi, xi] * (1 - fx) * (1 - fy) + p[q, yi, xi + 1] * fx * (1 - fy) + p[q, yi + 1, xi] * (1 - fx) * fy + p[q, yi + 1, xi + 1] * fx * fy; return g(b0 % NB) + g((b0 + 1) % NB)
    tt = np.deg2rad(np.arange(-12, 12.1, 3))
    def go(q, th):
        R = [q]; gap = 0
        for _ in range(260):
            t = th + tt; c = q + 1.5 * np.stack([np.cos(t), np.sin(t)], 1); v = val(c, t) - .12 * np.abs(tt) / tt.max(); k = int(v.argmax())
            if v[k] < .3: gap += 1; q = q + 1.5 * np.array([np.cos(th), np.sin(th)])
            else: gap = 0; th = th + .6 * tt[k]; n = np.array([-np.sin(th), np.cos(th)]); e = np.arange(-1, 1.1, .5); w = val(c[k] + e[:, None] * n, np.full(5, th)); q = c[k] + n * (w * e).sum() / max(w.sum(), 1e-6) * .7
            R.append(q)
            if gap > 4 or not (4 < q[0] < W - 5 and 4 < q[1] < H - 5): break
        return R[:len(R) - gap] if gap else R
    for y, x in yx:
        if used[y, x]: continue
        th = int(p[:, y, x].argmax()) * np.pi / NB; q = np.array([x, y], float); X = np.array(go(q, th + np.pi)[::-1] + go(q, th)[1:]); m = np.zeros((H, W), np.uint8)
        if len(X) < 10: used[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 1; continue
        ins = used[X[:, 1].round().astype(int).clip(0, H - 1), X[:, 0].round().astype(int).clip(0, W - 1)].mean(); cv2.polylines(m, [X.round().astype(np.int32)], False, 1, 3); used |= m > 0
        if ins < .4: o.append((X + .5) / .6 - .5)
    return f, o
if __name__ == "__main__":
    from track_out import good, G
    if sys.argv[1] == "maps":
        sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"); W_ = "D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/"; sys.path.insert(0, W_); import mc2_gpu; mc2_gpu.acquire("lines from the shadow finder"); import torch, clipnet as c; from scipy.ndimage import map_coordinates as mc; os.makedirs(OUT, exist_ok=True)
        n = c.ClipNet().cuda(); n.load_state_dict(torch.load(W_ + "kaggle_clip_out/clip_t1.pt", map_location="cuda", weights_only=True)); n.eval()
        @torch.no_grad()
        def net(I):
            q = cv2.resize(I, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA); h, w = q.shape; h -= h % 8; w -= w % 8; x = c.norm(torch.from_numpy(q[:h, :w].copy()).cuda().float()[None, None] / 255)[0, 0]
            with torch.autocast("cuda", torch.float16): p = n(x[None, None].expand(1, 7, h, w))[0]
            return p.float()[:12]
        X = [np.asarray(x, float) for x in pickle.load(open("detect/strand_em.pkl", "rb"))["clip"]["X"]]; F = [int(f) for f in pickle.load(open("detect/strand_all.pkl", "rb"))["G0"]["F"]]; V = []
        for i in range(3, len(F) - 3, 2):
            m = net(cv2.imread(f"f/{F[i]}.png", 0)).amax(0).cpu().numpy()
            for a in X: l = (a[i][::3] + .5) * .6 - .5; V.append(np.max([mc(m, [l[:, 1] + dy, l[:, 0] + dx], order=1) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], 0))
        a, b = np.quantile(np.concatenate(V), [.1, .5]); L = lambda p: np.log(p / (1 - p)); a0, b0 = a, b; a = L(.15); k = 1.; print("raw answers on real lashes: 10 %% %.4f, half %.4f" % tuple(1 / (1 + np.exp(-np.array([a0, b0])))), flush=True)
        FS = good if len(sys.argv) < 3 else sorted(int(q[1:-4]) for q in os.listdir(T) if q.startswith('p') and q.endswith('.npy') and not os.path.exists(OUT + q[1:]))   # 'all' = every frame around the good ones
        for f in FS: np.save(OUT + f"{f}.npy", ((torch.sigmoid((net(np.load(T + f"p{f}.npy")) - float(a)) * float(k) + L(.3))) * 255).byte().cpu().numpy())
        mc2_gpu.release(); print("MAPSDONE")
    else:
        from concurrent.futures import ProcessPoolExecutor; O = pickle.load(open(T + "own_lines.pkl", "rb"))
        with ProcessPoolExecutor(6) as ex: R = dict(ex.map(tr1, good, chunksize=4))
        pickle.dump(R, open(T + "own_t1.pkl", "wb")); print("lines per frame: shadow finder", np.median([len(R[f]) for f in good]), "older two", [np.median([len(O[f][k]) for f in good]) for k in (0, 1)], "| length", np.median([len(x) * 2.5 for f in good for x in R[f]]))
        s = []
        for f in (good[60], good[150]):
            I = np.load(T + f"p{f}.npy"); P = np.concatenate(G[f]); x0, y0 = np.maximum(P.min(0) - 60, 0).astype(int); x1, y1 = np.minimum(P.max(0) + 60, [960, 1080]).astype(int); a = cv2.resize(cv2.cvtColor(cv2.createCLAHE(3, (8, 8)).apply(I), cv2.COLOR_GRAY2BGR)[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC); r = [a]
            for Q, c_ in ((O[f][0], (255, 190, 90)), (R[f], (60, 235, 255))):
                b = a.copy(); [cv2.polylines(b, [((np.asarray(l) - [x0, y0]) * 2).round().astype(np.int32)], False, c_, 1, cv2.LINE_AA) for l in Q]; r.append(b)
            r = np.hstack(r); s.append(cv2.resize(r, (1800, int(r.shape[0] * 1800 / r.shape[1])), interpolation=cv2.INTER_AREA))
        cv2.imwrite("nets/lines_t1.png", np.vstack(s)); print("LINESDONE")
