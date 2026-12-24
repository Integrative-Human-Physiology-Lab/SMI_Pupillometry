"""Where MonoHair's visual hull kept points (CPU): mh/<NAME>/optimize/surface.npy (MonoHair world) -> lid-frame mm, against the envelope
and fullrec lash3d_r3, projected on O and in side / top views. usage: hull_view.py NAME -> mh/NAME/HULL.png"""
import os, sys, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"; nm = sys.argv[1]; E = np.load(T9 + "mh/envelope.npz"); C, S = E["centre"], float(E["S"])
H = np.load(T9 + f"mh/{nm}/optimize/surface.npy") / S + C; P3 = np.concatenate([np.asarray(s, float) for s in np.load(T9 + "gh/lash3d_r3_in_O.npz", allow_pickle=True)["strands"]])
O = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/O_ref.npz")["O"]
def proj(P):
    v = P - G.C_REF; z = v @ G.Fw; sx = G.W / 2 + G.F * (v @ G.Rt) / z; sy = G.H / 2 + G.F * (v @ G.Up) / z; return np.stack([G.W - 1 - sx, G.H - sy], -1)
d = np.linalg.norm(H - E["roots"][np.argmin(np.linalg.norm(H[:, None, :] - E["roots"][None, ::4], axis=2), 1) * 4], axis=1)
fig = plt.figure(figsize=(22, 14)); ax = fig.add_subplot(2, 1, 1); ax.imshow(O[:700], cmap="gray"); q = proj(H); ax.plot(q[:, 0], q[:, 1], "r,", alpha=0.3)
ax.set_title(f"{nm}: {len(H)} visual-hull points (red) on O; distance from the root line median {np.median(d):.2f} mm, p90 {np.percentile(d, 90):.2f} mm")
for j, (i, k, lab) in enumerate(((2, 1, "z vs y (mm)"), (0, 2, "x vs z (mm)"))):
    a2 = fig.add_subplot(2, 2, 3 + j); a2.plot(H[:, i], H[:, k], "r,", alpha=0.3); a2.plot(P3[:, i], P3[:, k], "c.", ms=1); a2.plot(E["roots"][:, i], E["roots"][:, k], "b-"); a2.set_aspect("equal"); a2.set_title(lab + "  red hull, cyan lash3d_r3, blue roots"); a2.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(T9 + f"mh/{nm}/HULL.png", dpi=55); print("hull points", len(H), "dist from roots median %.2f p90 %.2f max %.2f" % (np.median(d), np.percentile(d, 90), d.max()))
