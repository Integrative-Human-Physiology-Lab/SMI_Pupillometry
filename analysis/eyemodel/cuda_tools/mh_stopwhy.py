"""Why did HairGrow stop? (CPU) For each root strand of mh/<NAME>/strands.npz: at its end, step one voxel further along its last
direction in MonoHair's Occ3D / Ori3D grid: 'occupancy gap' if that voxel (and its 26 neighbours) is empty, 'orientation turn' if
occupied but the voxel orientation differs from the strand direction by more than acos(0.85) = 32 deg (HairGrow's thrDot), else
'other'. Also: occupancy around fullrec lash3d_r3 points (is the field there at all?). usage: mh_stopwhy.py NAME"""
import os, sys, json, numpy as np, scipy.io
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"; nm = sys.argv[1]; E = np.load(T9 + "mh/envelope.npz"); C, S = E["centre"], float(E["S"])
occ = scipy.io.loadmat(T9 + f"mh/{nm}/refine/Occ3D.mat")["Occ"].astype(np.float32)            # (y, x, z) after MonoHair's transposes
ori = scipy.io.loadmat(T9 + f"mh/{nm}/refine/Ori3D.mat")["Ori"].astype(np.float32)
occ = np.transpose(occ, (1, 0, 2))                                                               # -> (x, y, z) as p2v indexes
ori = np.transpose(ori, (1, 0, 2)).reshape(256, 256, 3, 192).transpose(0, 1, 3, 2)              # undo refine's packing -> (x, y, z, 3)
vmin = np.array([-0.32, -0.32, -0.24]); vs = 0.0025
def vox(Pmm):
    w = (np.asarray(Pmm, float) - C) * S; w[..., 1:] *= -1; return np.round((w - vmin) / vs).astype(int)
Z = np.load(T9 + f"mh/{nm}/strands.npz", allow_pickle=True); why = {"occupancy gap": 0, "orientation turn": 0, "other": 0}; exact_empty = 0; L = []
for s in Z["strands"]:
    s = np.asarray(s, float); L.append(np.linalg.norm(np.diff(s, axis=0), axis=1).sum())
    if len(s) < 2: continue
    t = s[-1] - s[-2]; t /= max(np.linalg.norm(t), 1e-9); nx = vox(s[-1] + t * 0.147)
    exact_empty += int(occ[np.clip(nx[0], 0, 255), np.clip(nx[1], 0, 255), np.clip(nx[2], 0, 191)] == 0)
    nb = occ[max(0, nx[0] - 1):nx[0] + 2, max(0, nx[1] - 1):nx[1] + 2, max(0, nx[2] - 1):nx[2] + 2]
    if nb.sum() == 0: why["occupancy gap"] += 1; continue
    o = ori[np.clip(nx[0], 0, 255), np.clip(nx[1], 0, 255), np.clip(nx[2], 0, 191)]; tv = t.copy(); tv[1:] *= -1
    if np.linalg.norm(o) > 0.1 and abs(o @ tv) / np.linalg.norm(o) < 0.85: why["orientation turn"] += 1
    else: why["other"] += 1
P3 = np.concatenate([np.asarray(s, float) for s in np.load(T9 + "gh/lash3d_r3_in_O.npz", allow_pickle=True)["strands"]]); v3 = vox(P3)
ok = (v3 >= 0).all(1) & (v3[:, 0] < 256) & (v3[:, 1] < 256) & (v3[:, 2] < 192)
near = [occ[max(0, a - 1):a + 2, max(0, b - 1):b + 2, max(0, c - 1):c + 2].sum() > 0 for a, b, c in v3[ok]]
res = dict(strands=len(Z["strands"]), stop_reason_27_neighbourhood=why, next_voxel_exactly_empty=exact_empty, occupied_voxels=int(occ.sum()), occupancy_fraction_of_grid=float(occ.mean()),
           lash3d_points_with_occupancy_within_1_voxel=float(np.mean(near)), length_mm_median=float(np.median(L)), length_mm_max=float(np.max(L)))
json.dump(res, open(T9 + f"mh/{nm}/stop_why.json", "w"), indent=1); print(json.dumps(res))
