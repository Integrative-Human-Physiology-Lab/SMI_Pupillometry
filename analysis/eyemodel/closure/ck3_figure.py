"""Clump picture: held-out reopenings LS784 and R35 (anchored on the steady frame only), observed raw frames with the predicted
clump silhouette (3D clump: red; flat clump at the lid skin: cyan), plus the fitted 3D clump seen from the side and from above.
Writes clump/CLUMP_HELDOUT_PREDICTION.png."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["CL_CPU"] = "1"   # CPU worker: never touch the GPU
import sys, os, json, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ck2_fit as C
J = json.load(open(C.OUT + "clump/clump_fit.json")); M = np.load(C.OUT + "clump/clump_model.npz", allow_pickle=True); dfit = C.T(M["d"])
rows = []
for rid in ("LS784", "R35"):
    rp = C.Reop(rid); tiles = []
    ts = [t for t in range(rp.Tn) if rp.tv[t]]; pick = [ts[0], ts[len(ts) // 4], ts[len(ts) // 2], ts[3 * len(ts) // 4], rp.il]
    for t in pick:
        img = cv2.cvtColor(np.array(rp.Wn[t]), cv2.COLOR_GRAY2BGR); cs = []
        for nm, dd, col in (("clump3d", dfit, (0, 0, 255)), ("flat_skin", torch.zeros(C.NP, dtype=C.dt), (255, 255, 0))):
            pose = C.T(J["heldout_results"][rid][nm]["pose"])
            with torch.no_grad():
                Q = C.place(C.shell_points(dd), pose, rp.C); sp = C.frame_points(Q, rp, t, rp.C)
            P = sp[len(sp) // 2][0].numpy(); cs.append(P)
            m = np.zeros(img.shape[:2], np.uint8)
            for x, y in P:
                if 0 <= x < 1451 and 0 <= y < 1080: cv2.circle(m, (int(x), int(y)), 3, 255, -1)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cnt, -1, col, 2)
        c = np.concatenate(cs).mean(0).astype(int); x0, y0 = max(c[0] - 170, 0), max(c[1] - 150, 0)
        crop = img[y0:y0 + 300, x0:x0 + 340].copy(); ncc3 = J["heldout_results"][rid]["clump3d"]["ncc"].get(str(t)); nccf = J["heldout_results"][rid]["flat_skin"]["ncc"].get(str(t))
        lab = f"{rid} f{int(rp.Wn.shape[0]) and t} " + ("steady (anchor)" if t == rp.il else f"NCC 3D {ncc3:.2f} / skin {nccf:.2f}")
        crop = cv2.copyMakeBorder(crop, 0, 300 - crop.shape[0], 0, 340 - crop.shape[1], cv2.BORDER_CONSTANT); cv2.putText(crop, lab, (4, 16), 0, 0.42, (0, 255, 255), 1)
        tiles.append(crop)
    rows.append(np.hstack(tiles))
# side / top views of the 3D clump in the f531 lid frame
X = M["X_f531"]; d = M["d"]; P = np.zeros((300, 1700, 3), np.uint8) + 30
def panel(ax0, ax1, ox, title, sx, sy):
    for th in np.linspace(0, 2 * np.pi, 400):
        for r, col in ((12.0, (90, 90, 90)), (13.36, (60, 160, 60))):
            u, v = r * np.cos(th), r * np.sin(th); cv2.circle(P, (int(ox + 150 + u * sx), int(150 - v * sy)), 1, col, -1)
    for p, dd in zip(X, d):
        col = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[int(np.clip(dd / 8 * 255, 0, 255))]]), cv2.COLORMAP_JET)[0, 0])
        cv2.circle(P, (int(ox + 150 + p[ax0] * sx), int(150 - p[ax1] * sy)), 2, col, -1)
    cv2.putText(P, title, (ox + 5, 18), 0, 0.45, (255, 255, 255), 1)
panel(2, 1, 0, "side view (camera to the right)", -10, 10)
panel(0, 1, 360, "front view", 10, 10)
cv2.putText(P, "grey: globe r 12 mm; green: lid-skin shell r 13.36 mm; dots: clump points (f531 lid frame)", (720, 140), 0, 0.45, (255, 255, 255), 1)
cv2.putText(P, "clump depth in front of the lid skin d (mm): p10 %.2f  median %.2f  p90 %.2f;  colour = d (jet, 0-8 mm)" % tuple(np.percentile(d, [10, 50, 90])), (720, 60), 0, 0.5, (255, 255, 255), 1)
s = J["heldout_results"]; names = ["clump3d", "flat_skin", "flat_median", "static"]
agg = {n: np.median([v for r in s.values() for v in r[n]["ncc"].values() if v is not None]) for n in names}
cv2.putText(P, "held-out silhouette NCC (13 reopenings, 170 frames, median): 3D %.3f | flat at skin %.3f | flat at median d %.3f | static %.3f" % tuple(agg[n] for n in names), (720, 100), 0, 0.45, (255, 255, 255), 1)
W_ = max(r.shape[1] for r in rows); out = np.vstack([np.pad(r, ((0, 0), (0, W_ - r.shape[1]), (0, 0))) for r in rows] + [np.pad(P, ((0, 0), (0, max(0, W_ - P.shape[1])), (0, 0)))[:, :W_]])
cv2.imwrite(C.OUT + "clump/CLUMP_HELDOUT_PREDICTION.png", out); print("written", out.shape)
