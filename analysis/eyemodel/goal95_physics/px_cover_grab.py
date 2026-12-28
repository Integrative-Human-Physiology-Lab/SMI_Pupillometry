"""PARTLY COVERED PUPILS (lid / lashes / their shadow across the pupil), BN_070622 LEFT. Truth without drawing anything: the pupil's size in clean open frames just before and after (<= 45 frames). grab: covered frames spread over cover levels + the open neighbours -> D:/.../physics data cover_BNL.npy"""
import numpy as np, cv2, os, time; from px_common import DAT; from scipy.ndimage import percentile_filter, minimum_filter1d
V = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"; F1, F2, N1 = V + "LEFT_BN_070622V0215_20780207_165810.mp4", V + "LEFT_BN_070622_V0215_20780207_165810_1.mp4", 49380
z = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/frames.npz"); A = z["pupil_area_q4"].astype(float); r = A / np.maximum(percentile_filter(A, 80, 301), 1); op = minimum_filter1d((r > .965).astype(int), 5) > 0; rng = np.random.default_rng(5); PK = []
for lo, hi, m in ((.85, .93, 60), (.7, .85, 90), (.55, .7, 90), (.4, .55, 80), (.25, .4, 60)):
    c = np.flatnonzero((r > lo) & (r <= hi)); rng.shuffle(c); k = 0
    for f in c:
        a, b = np.flatnonzero(op[max(f - 45, 0):f]), np.flatnonzero(op[f:f + 46])
        if len(a) and len(b) and all(abs(f - q[1]) > 60 for q in PK): PK.append((r[f], f, max(f - 45, 0) + a[-1], f + b[0])); k += 1
        if k == m: break
    print("open share %.2f-%.2f: %d frames" % (lo, hi, k), flush=True)
W = sorted({int(q) for p in PK for q in p[1:]}); X = np.lib.format.open_memmap(DAT + "cover_BNL.npy", mode="w+", dtype=np.uint8, shape=(len(W), 1080, 1451)); ix = {f: i for i, f in enumerate(W)}; t = time.time()
for path, off, end in ((F1, 0, N1), (F2, N1, len(A))):
    cap = cv2.VideoCapture(path); f = off
    while f < end:
        if not cap.grab(): break
        if f in ix: X[ix[f]] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)[:, 235:1686]
        f += 1
    print(os.path.basename(path), "read to", f, "%.0f s" % (time.time() - t), flush=True)
np.savez(DAT + "cover_BNL_meta.npz", W=np.array(W), PK=np.array(PK)); print(len(PK), "covered moments,", len(W), "pictures")
