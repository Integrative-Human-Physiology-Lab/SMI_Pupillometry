"""Step 0: a lid-geometry closure detector over the whole hour (q4 cache of fullrec, 270 x 480 = full px / 4).
blinks.json used pupil area / running max, which calls pupil CONSTRICTION and dark (no-image) frames 'closure'. Here, per frame:
  valid    : frame mean grey >= 40 (the no-image frames are ~26)
  border   : upper-lid border row in 7 column strips over the eye (q4 x 120..330): scanning down from the top, the first row
             where the column profile (median 5, smoothed) falls below 0.72 x its running max for >= 8 rows (skin -> lashes/eye).
             Median over strips -> border_q4.
  pupil_vis: area (q4 px) of the largest compact very dark (< 38 grey after median 5) component ABOVE the border, i.e. pupil
             still visible under the lid. It does not depend on pupil size relative to a running max.
Writes closure_frames.npz."""
import numpy as np, cv2, sys
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0]); from cl_common import *
Q = np.load(FULLREC + "q4_gray.npy", mmap_mode="r"); N = Q.shape[0]
STR = [(a, a + 30) for a in range(120, 330, 30)]
def feats(im):
    m = cv2.medianBlur(im, 5)
    P = gaussian_filter1d(m[:, 120:330].reshape(270, 7, 30).mean(2).astype(float), 1.5, axis=0)  # 270 x 7
    run = np.maximum.accumulate(P, axis=0); dark = P < 0.72 * run
    # first y with 8 consecutive dark rows
    c = np.cumsum(np.vstack([np.zeros((1, 7)), dark]), 0); win = (c[8:] - c[:-8]) == 8   # win[y] = dark[y:y+8].all()
    win[:5] = False
    b = np.where(win.any(0), win.argmax(0), 270).astype(np.float32)
    bm = float(np.median(b))
    reg = m[:int(min(bm, 262)), 100:360]
    pv = 0.0
    if reg.size:
        d = (reg < 38).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(d)
        if n > 1:
            k = 1 + np.argmax(st[1:, 4]); w, h, a = st[k, 2], st[k, 3], st[k, 4]
            if a >= 15 and a >= 0.35 * w * h and w <= 4 * h + 4: pv = float(a)
    return b, bm, pv, float(im.mean())
B = np.zeros((N, 7), np.float32); BM = np.zeros(N, np.float32); PV = np.zeros(N, np.float32); MEAN = np.zeros(N, np.float32)
for g in range(N):
    B[g], BM[g], PV[g], MEAN[g] = feats(np.array(Q[g]))
    if g % 10000 == 0: print(g, flush=True)
np.savez_compressed(OUT + "closure_frames.npz", border_strips_q4=B, border_q4=BM, pupil_vis_q4=PV, mean=MEAN)
print("done")
