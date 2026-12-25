"""Lid angle (deg opened from the closed reference, rotation about the globe centre) of the partly closed frames: canonical closed margin points rotated until they project on the frame's own lid edge. CPU; frames: even block 4 + C1 reopening (exempt)."""
import os, sys, numpy as np, cv2; os.environ["CL_CPU"] = "1"; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../../closure"); sys.path.insert(0, H + "/../../montecarlo_v2/t9fix")
import gpu_lock; from cl_tomo import *; from cl_margin import margin; from scipy.optimize import least_squares
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/"; A = np.load(O + "physics/data/closing.npy", mmap_mode="r"); G_ = np.load(O + "physics/data/closing_g.npy"); m = np.load(OUT + "pose/C1_closedM.npz")["ref_margin"]; m = m[np.isfinite(m[:, 1])][::6]
d = ray(T32(m[:, 0]), T32(m[:, 1])).cpu().numpy().astype(float); C = C0.cpu().numpy().astype(float); b = d @ C; X = C + d * (-b - np.sqrt(b * b - C @ C + 13.36 ** 2))[:, None]; prev = None; R = []; vis = []
for g, im in zip(G_, A):
    if not (g < 43100 or g > 63440) or g % 4: continue
    im = np.array(im); xs, y, _, pth = margin(im, 330, 1066); ok = np.isfinite(y)
    if ok.sum() < 60: continue
    def res(p): q = proj(T32(X @ (Rz(T32(p[1] * D2R)) @ Ry(T32(p[2] * D2R)) @ Rx(T32(p[0] * D2R))).numpy().T.astype(float)))
    f = lambda p: (lambda q: np.nan_to_num(q[1].numpy() - np.interp(q[0].numpy(), xs[ok], y[ok], left=np.nan, right=np.nan)))(proj(T32(X @ (Rz(T32(p[1]) * D2R) @ Ry(T32(p[2]) * D2R) @ Rx(T32(p[0]) * D2R)).numpy().astype(float).T)))
    best = min((least_squares(lambda p: np.r_[f(p) / 5, p[1] / 5, (p[2] - .27 * p[0]) / 5], [a, 0, .27 * a], loss="soft_l1", diff_step=1e-2) for a in (0, -20, -40, -50)), key=lambda s: s.cost); e = float(np.median(np.abs(f(best.x)))); sh = float(cv2.Laplacian(cv2.GaussianBlur(im, (0, 0), 1), cv2.CV_32F)[300:900].std()); R.append((int(g), *best.x.round(1).tolist(), round(e, 1), round(sh, 2))); print(R[-1])
np.save(O + "closed/partpitch.npy", np.array(R))
