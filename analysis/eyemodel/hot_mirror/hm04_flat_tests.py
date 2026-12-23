"""Item 4/6: fixed-pattern (pixel-fixed) images from the goggle-off TEST videos, which look at out-of-focus, near-uniform
scenes: the per-pixel MEAN over the whole video (sequential read) and a robust median of every 5th frame. The scene texture
moves (hand-held goggle) and averages out; anything fixed to the pixels (sensor, cover glass, lens, plate) stays.
Writes _scratch/flat_<video>.npz (mean, median, n) for the LEFT and RIGHT cameras."""
import cv2, numpy as np, sys, os
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/"
OUT = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/"
V = ["WT_05182022/LEFT_WT_051822_V0215_20780322_213326.mp4", "BN_070622/LEFT_BN_070622_TEST_V0215_20780207_161646.mp4",
     "BN_071622/TEST_LEFT_071622_V0216_20780217_111721.mp4", "WT_05182022/RIGHT_WT_051822_SyncTest_REC_0002.mp4",
     "DB_070922/TEST_DB_070922_REC_0001.mp4", "WT_05182022/LEFT_WT_051822_V0215_20780322_201441.mp4",
     "DB_070922/TEST_DB070922_V0215_20780210_125749.mp4", "WT_05182022/RIGHT_WT_051822_SyncTest2REC_0003.mp4",
     "BN_071622/TEST_RIGHT_071622_REC_0001.mp4"]
for v in V:
    cap = cv2.VideoCapture(RAW + v); S = None; n = 0; keep = []; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        g = f[:, :, 1].astype(np.float32)
        S = g if S is None else S + g; n += 1
        if i % 5 == 0 and len(keep) < 400: keep.append(f[:, :, 1].copy())
        i += 1
    med = np.median(np.array(keep), 0).astype(np.float32)
    name = os.path.basename(v).replace(".mp4", "")
    np.savez_compressed(OUT + "flat_" + name + ".npz", mean=(S / n).astype(np.float32), median=med, n=n)
    print(name, n, flush=True)
