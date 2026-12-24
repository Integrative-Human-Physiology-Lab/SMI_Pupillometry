"""Step 3b: individual lashes FROM the volume, as 3D curves in the lid frame (O view of C1, eye frame of geom_bn, mm).
Voxel (k, v, u) = the point of shell r_k = 13.36 + d_k mm seen through O pixel (u, v) (near side). Candidate voxels: alpha_k > 0.3.
3D components: 26-connected in (k, v, u) after a 3 x 3 x 3 closing; each component = one lash candidate (two lashes that overlap
in the O image but sit at different depth are different components: 'depth-separated'). Per component: voxels -> 3D points;
curve = points ordered along the first principal axis, averaged in 0.25 mm bins; length = curve arc length.
Kept: >= 25 voxels and length >= 1.0 mm. Rooted: the curve end nearer the lash line lies within 0.8 mm (3D) of the O lash line
(O lid border on the globe moved radially to the 13.36 shell). Per third: the root's O x mapped into f531 x through the inverse cl8
registration and binned by the detector's own thirds (equal arc length of its f531 lash line, lash_detect.lash_line).
Depth comparison with fullrec r3 (lash3d_r3_model.npz): the radial distance |X| - 13.36 mm (rotation-invariant, so the different
lid poses of O and f531 do not matter). Writes tomo/lashes_<VOL>.json."""
import sys, os, json, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_common import *
sys.path.insert(0, LM + "depth/code"); import geom_bn as G
sys.path.append(DET + "code")
VN = sys.argv[1]; z = np.load(OUT + f"tomo/{VN}.npz"); A = z["alpha"].astype(np.float32); dk = z["depths"]; y0 = int(z["ybox"][0]); bo = z["border_O"]
K, H, Wd = A.shape
m = A > 0.3; m = ndi.binary_closing(m, np.ones((3, 3, 3), bool)) & (A > 0.15)
lab, n = ndi.label(m, np.ones((3, 3, 3), bool)); print("components", n, flush=True)
xs = np.arange(60, 1400, 4).astype(float); Pb, _ = G.globe_hit(xs, bo[xs.astype(int)]); ok = np.all(np.isfinite(Pb), 1); LL = Pb[ok] / np.linalg.norm(Pb[ok], axis=1, keepdims=True) * 13.36; LLx = xs[ok]
from scipy.spatial import cKDTree
tLL = cKDTree(LL)
Mf2o = np.load(OUT + "O_ref.npz")["M_f531_to_O"]; Mi = np.linalg.inv(np.vstack([Mf2o, [0, 0, 1]]))[:2]
import lash_detect as LD, common as DC
xsf = np.arange(1451, dtype=float); _, AL, _ = LD.lash_line(DC.border531(), xsf); okl = np.all(np.isfinite(AL), 1); seg = np.linalg.norm(np.diff(AL[okl], axis=0), axis=1)
Lmm = float(seg.sum()); cum = np.r_[0, np.cumsum(seg)]; thirds = np.interp(np.linspace(0, Lmm, 4), cum, xsf[okl])
objs = ndi.find_objects(lab); out = []
C = G.C
for i, sl in enumerate(objs):
    if sl is None: continue
    kk, vv, uu = np.nonzero(lab[sl] == i + 1)
    if len(kk) < 25: continue
    kk = kk + sl[0].start; vv = vv + sl[1].start; uu = uu + sl[2].start
    d = G.ray(uu.astype(float), (vv + y0).astype(float)); r = 13.36 + dk[kk]; b = d @ C; lam = -b - np.sqrt(np.maximum(b * b - (C @ C - r * r), 0)); X = C + d * lam[:, None]
    w = A[kk, vv, uu]; mu = np.average(X, 0, w); U_, S_, Vt = np.linalg.svd((X - mu) * np.sqrt(w)[:, None], full_matrices=False); t = (X - mu) @ Vt[0]
    bins = np.arange(t.min(), t.max() + 0.25, 0.25); idx = np.digitize(t, bins); cur = np.array([np.average(X[idx == j], 0, w[idx == j]) for j in np.unique(idx)])
    if len(cur) < 2: continue
    L = float(np.linalg.norm(np.diff(cur, axis=0), axis=1).sum())
    if L < 1.0: continue
    d0, _ = tLL.query(cur[0]); d1, _ = tLL.query(cur[-1])
    if d1 < d0: cur = cur[::-1]; d0 = d1
    q, _ = G.proj(cur[0]); rx_f531 = float(Mi @ np.array([q[0], q[1], 1.0]) @ np.array([1, 0]))
    out.append(dict(id=f"T{len(out):04d}", n_vox=int(len(kk)), length_mm=round(L, 2), root_to_lashline_mm=round(float(d0), 2), rooted=bool(d0 <= 0.8),
                    curve_mm=cur.round(3).tolist(), root_O_px=[round(float(q[0]), 1), round(float(q[1]), 1)], root_f531_x=round(rx_f531, 1),
                    radial_mm_median=round(float(np.median(np.linalg.norm(X, axis=1)) - 13.36), 2), mean_opacity=round(float(w.mean()), 3),
                    O_footprint_px=[int(uu.min()), int(vv.min() + y0), int(uu.max()), int(vv.max() + y0)]))
rooted = [o for o in out if o["rooted"]]
roots = np.array([o["root_f531_x"] for o in rooted]) if rooted else np.zeros(0)
inr = (roots >= xsf[okl].min()) & (roots <= xsf[okl].max())
per3 = [int(((roots >= a) & (roots < b_)).sum()) for a, b_ in zip(thirds[:-1], thirds[1:])]
# depth separation: pairs of rooted lashes whose O footprints overlap in 2D but whose radial depths differ by >= 1 mm
fp = [o["O_footprint_px"] for o in rooted]; sep = 0
for a in range(len(rooted)):
    for b_ in range(a + 1, len(rooted)):
        A_, B_ = fp[a], fp[b_]
        if A_[0] < B_[2] and B_[0] < A_[2] and A_[1] < B_[3] and B_[1] < A_[3] and abs(rooted[a]["radial_mm_median"] - rooted[b_]["radial_mm_median"]) >= 1.0: sep += 1
r3 = np.load(FULLREC + "lash3d_r3_model.npz"); rad3 = np.linalg.norm(r3["Q_ref_mm"], axis=1) - 13.36
pts = np.concatenate([np.array(o["curve_mm"]) for o in rooted]) if rooted else np.zeros((0, 3)); radT = np.linalg.norm(pts, axis=1) - 13.36 if len(pts) else np.zeros(0)
res = dict(note=__doc__, volume=VN, n_components=int(n), n_candidates=len(out), n_rooted=len(rooted), lash_line_mm=round(Lmm, 2),
           per_mm=round(float(inr.sum()) / Lmm, 2), per_third_counts_temporal_to_nasal=per3, per_mm_by_third=[round(c / (Lmm / 3), 2) for c in per3],
           detector_v6_1_per_mm_by_third=[1.16, 3.92, 2.23], anatomy_prior=dict(total_per_eye="~130", split_nasal_central_temporal=[0.23, 0.44, 0.33], source="Kerbiriou 2024"),
           depth_separated_overlapping_pairs=sep,
           radial_height_mm=dict(tomography=np.percentile(radT, [10, 50, 90]).round(2).tolist() if len(radT) else None, fullrec_r3=np.percentile(rad3, [10, 50, 90]).round(2).tolist()),
           lengths_mm=np.percentile([o["length_mm"] for o in rooted], [10, 50, 90]).round(2).tolist() if rooted else None,
           lashes=rooted, unrooted=[o for o in out if not o["rooted"]])
json.dump(res, open(OUT + f"tomo/lashes_{VN}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("note", "lashes", "unrooted")}, indent=1))
