"""Pictures checked by eye (CPU): (1) raw blurred held-out frames vs predictions (a, b0, K1, K4) and residuals;
(2) recovered latent lash layer (opacity composite + layers coloured by depth) next to the raw steady frame.
usage: bm_fig.py rid fold"""
import sys, glob, json, numpy as np, cv2
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; FR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"
rid, fold = sys.argv[1], sys.argv[2]; tag = f"{rid}_{fold}"; J = json.load(open(f"{OUT}/runs/{tag}.json"))
def lab(img, s):
    img = img.copy(); cv2.putText(img, s, (4, 16), 0, 0.5, (0, 0, 0), 3); cv2.putText(img, s, (4, 16), 0, 0.5, (0, 255, 255), 1); return img
def g3(a, lo=0, hi=255): a = np.clip((np.asarray(a, np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8); return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
preds = [p for p in ("s0", "a", "b0", "K1", "K4") if p in J.get("heldout", {})]
rows = []
test = sorted(J["test"], key=lambda t: -J["speed"][str(t)])[:3]
for t in test:
    tiles = []
    for p in preds:
        f = f"{OUT}/runs/{tag}_{p}_pred_t{t}.npz"; z = np.load(f, allow_pickle=False); pr = z["pred"].astype(np.float32); ob = z["obs"].astype(np.float32); m = z["mask"]
        if not tiles:
            o = g3(ob); e = cv2.Canny(m.astype(np.uint8) * 255, 50, 100) > 0; o[e] = (0, 0, 255)          # red: scored region (glints cut out)
            tiles.append(lab(o, f"RAW t{t} speed {J['speed'][str(t)]:.1f} deg/fr"))
        r = J["heldout"][p][str(t)]["refit"]["rmse"]; pi = g3(pr); pi[cv2.Canny(m.astype(np.uint8) * 255, 50, 100) > 0] = (0, 0, 255); tiles.append(lab(pi, f"{p} rmse {r:.1f}"))
    for p in preds[-1:]:
        z = np.load(f"{OUT}/runs/{tag}_{p}_pred_t{t}.npz", allow_pickle=False); d = (z["pred"].astype(np.float32) - z["obs"].astype(np.float32)) * z["mask"]
        tiles.append(lab(g3(d, -40, 40), f"{p} - raw (+-40)"))
    h = max(x.shape[0] for x in tiles); tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 4, cv2.BORDER_CONSTANT) for x in tiles]; rows.append(np.hstack(tiles))
wmax = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 4, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(f"{OUT}/PRED_{tag}.png", np.vstack(rows))
# latent
for p in ("K4", "K1"):
    f = f"{OUT}/runs/{tag}_{p}_latent.npz"
    if not glob.glob(f): continue
    z = np.load(f, allow_pickle=False); A = z["alpha"].astype(np.float32); x0, x1, y0, y1 = z["lat_box"]; W = np.load(f"{FR}/windows/{rid}.npy", mmap_mode="r")
    st = cv2.resize(np.array(W[-1][y0:y1, x0:x1]), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    comp = 1 - np.prod(1 - A, 0); cols = np.array([(80, 80, 255), (80, 255, 80), (255, 200, 60), (255, 60, 255)], np.float32)[:len(A)]
    col = np.zeros(A.shape[1:] + (3,), np.float32)
    for k in range(len(A)): col += A[k][..., None] * cols[k]
    col = np.clip(col / np.maximum(A.sum(0), 1e-3)[..., None] * np.clip(comp, 0, 1)[..., None] * 1.6, 0, 255).astype(np.uint8)
    tiles = [lab(g3(st), f"{rid} steady t18 (2x)"), lab(g3(255 - comp * 255), f"{p} opacity composite"), lab(col, "layers: red 0, green 2, blue 4, magenta 6 mm")]
    cv2.imwrite(f"{OUT}/LATENT_{tag}_{p}.png", np.hstack(tiles))
print("ok")
