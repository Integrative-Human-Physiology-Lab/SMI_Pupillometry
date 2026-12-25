"""Held-out closure in an EVEN 5-minute block (42822-42942, part 0; blocks of 9000 frames, 42822 // 9000 = 4): never used by any model before. Extract + masks (same recipe as cs_c3data). Even decoded frames only to look at + save. CPU."""
import sys, os, numpy as np, cv2; os.environ["CL_CPU"] = "1"; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../../closure")
from cl_tomo import *; from cl_common import read_range; from cl_margin import margin
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; Y0 = 705; X = np.arange(WP); G, I, M, Y, S = [], [], [], [], []
for g, fr in read_range(42818, 42946, (slice(0, 1080), slice(PIC_X0, PIC_X0 + WP))):
    im = clean(fr, 0); xs, y, _, _ = margin(im.astype(np.uint8)); yi = np.interp(X, xs, np.nan_to_num(y, nan=-1)); ok = np.interp(X, xs, np.isfinite(y).astype(float)) > 0.5; yy = np.arange(Y0, HP)[:, None]
    m = (yy > yi[None] - 25) & (yy < HP - 2) & ok[None] & ~np.asarray(glint_mask(im[Y0:])); G.append(g); I.append(im[Y0:]); M.append(m); Y.append(np.where(ok, yi, np.nan)); S.append(float(np.median(np.abs(cv2.Laplacian(cv2.GaussianBlur(im[Y0:].astype(np.float32), (0, 0), 1), cv2.CV_32F))[m])) if m.sum() else 0)
Y = np.array(Y); np.savez(O + "frames_C4.npz", g=G, I=np.array(I, np.float32), M=np.array(M), Y=Y, S=S)
for k in range(0, len(G), 8): print(G[k], int(M[k].sum()), "margin y at x 200/700/1200", Y[k][[200, 700, 1200]].round(0), "sharp", round(S[k], 2))
cv2.imwrite(O + "look_C4.png", np.vstack([np.clip(I[k] * 1.6, 0, 255).astype(np.uint8) for k in (30, 64, 100)]))
