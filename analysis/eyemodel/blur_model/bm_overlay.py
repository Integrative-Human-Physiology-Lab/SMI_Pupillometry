"""Overlay (CPU): detector strands (f531, mapped by fullrec's lashid affine into the steady frame) on the raw steady frame and on the
recovered latent composite, 2x, temporal third. usage: bm_overlay.py latent_npz rid out_png"""
import sys, json, numpy as np, cv2
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); import bm_strands_lib as SL
f, rid, out = sys.argv[1:4]
z = np.load(f, allow_pickle=False); A = z["alpha"].astype(np.float32); x0, x1, y0, y1 = z["lat_box"]; comp = 1 - np.prod(1 - A, 0)
W = np.load(f"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/windows/{rid}.npy", mmap_mode="r"); st = cv2.resize(np.array(W[-1][y0:y1, x0:x1]), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
S, Aff, ncc = SL.det_strands(rid)
a = cv2.cvtColor(st, cv2.COLOR_GRAY2BGR); b = cv2.cvtColor((255 - np.clip(comp, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); c = a.copy()
for q in (S or []):
    p = ((q - [x0, y0] + 0.25) * 2).astype(np.int32); cv2.polylines(c, [p], False, (0, 255, 0), 2); cv2.polylines(b, [p], False, (0, 200, 0), 1)
for im, s in ((a, f"{rid} raw steady (2x)"), (c, f"detector strands (lashid NCC {ncc:.2f})"), (b, "latent composite + detector")): cv2.putText(im, s, (6, 22), 0, 0.7, (0, 255, 255), 2)
cv2.imwrite(out, np.hstack([a, c, b])); print("ok", len(S or []))
