"""Item 4: pixel-fixed pattern and session drift.
(a) Cross-subject median: for every LEFT-camera recording, the median of its 8 RIG_REFIT crops (eyes differ in position, so eye
    content decorrelates), band-passed at two scales (fine: frame - median5, sensor scale; coarse: DoG sigma 8 - sigma 60,
    the plate-dust scale ~100-170 px), then the median over recordings: what survives is fixed to the pixels.
(b) BN session drift (perframe.npz from hm01): pupil floor (p1 of the central region), median, saturated count, per 2 min.
Writes fixed_pattern.npz, FIXED_PATTERN.png, drift.json."""
import numpy as np, cv2, glob, json, os
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/crops/"; S = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/"
fine = []; coarse = []; names = []
for f in sorted(glob.glob(RR + "*_L.npz")):
    Z = np.load(f); A = np.median(np.array([Z[k] for k in Z.files]).astype(np.float32), 0)
    fine.append(A - cv2.medianBlur(A.astype(np.uint8), 5).astype(np.float32))
    lo = cv2.GaussianBlur(A, (0, 0), 60); coarse.append(cv2.GaussianBlur(A, (0, 0), 8) / np.maximum(lo, 5) - 1); names.append(os.path.basename(f))
fine = np.median(np.array(fine), 0); coarse = np.array(coarse); cm = np.median(coarse, 0)
# per-recording agreement of the coarse pattern with the cross-subject median (leave-one-out correlation)
loo = [float(np.corrcoef(coarse[i][100:-100, 100:-100].ravel(), np.median(np.delete(coarse, i, 0), 0)[100:-100, 100:-100].ravel())[0, 1]) for i in range(len(coarse))]
np.savez_compressed(S + "_scratch/fixed_pattern.npz", fine=fine, coarse=cm, names=names, loo=loo)
v1 = np.clip(128 + fine * 12, 0, 255).astype(np.uint8); v2 = np.clip(128 + cm * 400, 0, 255).astype(np.uint8)
cv2.putText(v1, "fine (x12): median over %d LEFT recordings of frame - median5" % len(names), (10, 30), 0, 0.8, 255, 2)
cv2.putText(v2, "coarse (x400): DoG s8/s60 relative, median over recordings", (10, 30), 0, 0.8, 255, 2)
cv2.imwrite(S + "FIXED_PATTERN.png", np.hstack([v1, v2]))
print("loo corr of coarse pattern", np.round(loo, 2), "fine |dev|>8 px:", int((np.abs(fine) > 8).sum()))
pf = np.load(S + "_scratch/bn/perframe.npz"); pct = pf["pct"]; sat = pf["sat"]; n = len(sat); B = 3600
rows = [dict(t_min=round(i / 1800, 1), p1=float(np.median(pct[i:i + B, 0])), p5=float(np.median(pct[i:i + B, 1])), p50=float(np.median(pct[i:i + B, 2])),
             sat=float(np.median(sat[i:i + B]))) for i in range(0, n, B)]
json.dump(rows, open(S + "_scratch/drift.json", "w"), indent=0)
for r in rows: print(r)
