"""One sequential, read-only decode of the whole BN_070622 LEFT recording (both Cloner parts). Stores:
  - every STEP-th frame, columns X0..X1 of the full frame (the active area incl. its edges), uint8 memmap -> frames.u8
  - per frame: 16x12 grid of cell means over the active area, saturated-pixel count (>250), and percentiles of the
    central region (p1, p5, p50) -> perframe.npz
  - frames around clip f531 (raw part-0 48676..48696) in full -> f531_full.npz
Global frame index g = part-0 frame, then 49380 + part-1 frame (fullrec convention)."""
import cv2, numpy as np, time, json
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"
PARTS = [RAW + "LEFT_BN_070622V0215_20780207_165810.mp4", RAW + "LEFT_BN_070622_V0215_20780207_165810_1.mp4"]
OUT = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/bn/"
import os; os.makedirs(OUT, exist_ok=True)
STEP, X0, X1 = 15, 90, 1700; NTOT = 49380 + 24119
mm = np.lib.format.open_memmap(OUT + "frames.npy", mode="w+", dtype=np.uint8, shape=(NTOT // STEP + 2, 1080, X1 - X0))
grid = np.zeros((NTOT + 10, 12, 16), np.float32); sat = np.zeros(NTOT + 10, np.int32); pct = np.zeros((NTOT + 10, 3), np.float32)
idx = []; f531 = {}; t0 = time.time(); g = 0; k = 0
for p, path in enumerate(PARTS):
    cap = cv2.VideoCapture(path); i = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        gr = fr[:, :, 1]
        a = gr[:, X0:X1]
        grid[g] = cv2.resize(a, (16, 12), interpolation=cv2.INTER_AREA)
        sat[g] = int((a > 250).sum())
        c = a[200:880, 400:1200]; pct[g] = np.percentile(c[::4, ::4], [1, 5, 50])
        if g % STEP == 0: mm[k] = a; idx.append(g); k += 1
        if p == 0 and 48676 <= i <= 48696: f531[str(i)] = gr.copy()
        g += 1; i += 1
        if g % 5000 == 0: print(g, "%.0f s" % (time.time() - t0), flush=True)
    cap.release(); print("part", p, "frames", i, flush=True)
mm.flush()
np.savez_compressed(OUT + "perframe.npz", grid=grid[:g], sat=sat[:g], pct=pct[:g], idx=np.array(idx), n=g, X0=X0, X1=X1, step=STEP)
np.savez_compressed(OUT + "f531_full.npz", **f531)
print("done", g, k, "%.0f s" % (time.time() - t0), flush=True)
