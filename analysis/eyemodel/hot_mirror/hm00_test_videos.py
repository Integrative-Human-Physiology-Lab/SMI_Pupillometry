"""Survey the short TEST / sync-test videos (sequential reads, read-only): per-frame brightness stats and a montage of
sampled frames, to find periods with no eye, LEDs off, or room-light changes (items 5, 6)."""
import cv2, numpy as np, glob, os, json, sys
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/"
OUT = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/"
vids = sorted(set(glob.glob(RAW + "*/*TEST*.mp4") + glob.glob(RAW + "*/*SyncTest*.mp4") +
                  [RAW + "WT_05182022/LEFT_WT_051822_V0215_20780322_201441.mp4", RAW + "WT_05182022/LEFT_WT_051822_V0215_20780322_213326.mp4"]))
res = {}
for v in vids:
    cap = cv2.VideoCapture(v); n = int(cap.get(7)); step = max(n // 8, 1); stats = []; thumbs = []; i = 0
    while True:
        ok = cap.grab()
        if not ok: break
        if i % 5 == 0 or i % step == 0:
            ok, f = cap.retrieve(); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            stats.append([i, float(g.mean()), float(np.percentile(g, 1)), float(np.percentile(g, 99.9)), float((g > 235).mean())])
            if i % step == 0 and len(thumbs) < 8: thumbs.append(cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA))
        i += 1
    cap.release(); name = os.path.basename(v); res[name] = dict(n=i, stats=stats)
    while len(thumbs) < 8: thumbs.append(np.zeros((270, 480), np.uint8))
    m = np.vstack([np.hstack(thumbs[:4]), np.hstack(thumbs[4:])])
    cv2.putText(m, name, (5, 20), 0, 0.6, 255, 1); cv2.imwrite(OUT + "test_" + name.replace(".mp4", ".jpg"), m)
    s = np.array(stats); print(name, i, "mean %.1f-%.1f  p1 %.1f-%.1f  sat %.4f-%.4f" % (s[:, 1].min(), s[:, 1].max(), s[:, 2].min(), s[:, 2].max(), s[:, 4].min(), s[:, 4].max()), flush=True)
json.dump(res, open(OUT + "test_videos.json", "w"))
