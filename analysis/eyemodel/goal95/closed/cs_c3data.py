"""C3 (the other closure): the 16 frames of cl15_c3eval (sharp, margin residual < 3 px, every 4th), masks and poses expressed relative to C1's closed reference. CPU."""
import sys, os, json, numpy as np; os.environ["CL_CPU"] = "1"; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../../closure")
from cl_tomo import *; from cl_margin import margin
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; Y0 = 705
W3 = np.load(OUT + "windows/C3.npy", mmap_mode="r"); w3 = int(np.load(OUT + "windows/C3_frames.npy")[0]); c3 = np.load(OUT + "pose/C3_closedM.npz"); f, P, r = c3["frames"], c3["pose"], c3["resid"]
rot = lambda T: Rz(T32(T["rz"]) * D2R) @ Ry(T32(T["ry"]) * D2R) @ Rx(T32(T["rx"]) * D2R); A = rot(json.load(open(OUT + "pose/C3_TCO.json"))["rot_deg"]) @ rot(json.load(open(OUT + "pose/C1_TCO.json"))["rot_deg"]).T
dp = np.abs(np.diff(P[:, 0])); sp = np.r_[np.inf, np.fmax(dp[:-1], dp[1:]), np.inf]; good = [i for i in range(len(f)) if r[i] < 3 and sp[i] < 0.5 and np.all(np.isfinite(P[i]))]; X = np.arange(WP); G, I, M, R, T = [], [], [], [], []
for i in good:
    im = clean(np.array(W3[int(f[i]) - w3]), 1); xs, y, _, _ = margin(im.astype(np.uint8)); yi = np.interp(X, xs, np.nan_to_num(y, nan=-1)); ok = np.interp(X, xs, np.isfinite(y).astype(float)) > 0.5; yy = np.arange(Y0, HP)[:, None]
    m = (yy > yi[None] - 25) & (yy < HP - 2) & ok[None] & ~glint_mask(im[Y0:])
    if m.sum() < 2000: continue
    G.append(int(f[i])); I.append(im[Y0:]); M.append(m); R.append((Rz(T32(P[i, 1]) * D2R) @ Rx(T32(P[i, 0]) * D2R) @ A).numpy()); T.append([P[i, 2], P[i, 3], 0.0])
print(len(good), len(G), "margin YC0 of C3", int(np.nanmin(c3["ref_margin"][:, 1]) - 60)); np.savez(O + "frames_C3.npz", g=G, I=np.array(I, np.float32), M=np.array(M), R=np.array(R, np.float32), t=np.array(T, np.float32), test=np.arange(len(G))[::4])
import cv2; k = 0; cv2.imwrite(O + "look_C3.png", np.vstack([np.clip(I[k] * 1.5, 0, 255).astype(np.uint8), np.clip(I[-1] * 1.5, 0, 255).astype(np.uint8)]))
