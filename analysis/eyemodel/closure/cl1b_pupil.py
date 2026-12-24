"""Step 0b: pupil visibility per frame (q4 cache), size-independent. Largest very dark (< 38 grey after median 5) component in
the eye box (q4 rows 10..265, cols 90..380) that is COMPACT (fill >= 0.5 of its bbox, area >= 20 q4 px, w <= 6 h + 4, bbox top < q4 row 220): a whole or
lid-truncated pupil. The closed-lid lash line is dark but sparse/elongated, and sits at q4 rows 236-242 (open-pupil centres: 1st-99th pct 85-198). Writes pupil_vis.npz
(area, bbox x, y, w, h, fill in q4 px)."""
import numpy as np, cv2, sys
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); from cl_common import *
Q = np.load(FULLREC + "q4_gray.npy", mmap_mode="r"); N = Q.shape[0]
R = np.zeros((N, 6), np.float32)
for g in range(N):
    m = cv2.medianBlur(np.array(Q[g][10:265, 90:380]), 5); d = (m < 38).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(d); best = None
    for k in np.argsort(-st[1:, 4])[:4] + 1:
        x, y, w, h, a = st[k]
        if a >= 20 and a >= 0.5 * w * h and w <= 6 * h + 4 and y + 10 < 220: best = (a, x + 90, y + 10, w, h, a / (w * h)); break
    if best: R[g] = best
    if g % 20000 == 0: print(g, flush=True)
np.savez_compressed(OUT + "pupil_vis.npz", pv=R)
