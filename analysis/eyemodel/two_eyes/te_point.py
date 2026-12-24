"""TWO_EYES: fit ONE fixed point source per goggle unit to the N2 glints of all its N2 recordings (forward model: exact P1 glint on
the cornea sphere at each frame's pose; pose from limbus + both main glints, RIG_REFIT rig). Train = even 5-min blocks, scored on
the odd (held-out) blocks. Also a distance profile along the best source direction (how well does N2's parallax pin the distance).
Input: TWO_EYES/parts/rays_<tag>.pkl (te_rays.py). Output: parts/point_<tag>.json"""
import sys, json, pickle, numpy as np
from scipy.optimize import least_squares
import te_core as C
TAG = sys.argv[1] if len(sys.argv) > 1 else "shared"
EXCL = {"CL_060122b_R": "RIG_REFIT fit failure (35 px held-out; m at its bound)"}
R = pickle.load(open(C.OUT + "parts/rays_%s.pkl" % TAG, "rb"))
def fr_of(rid):
    d = R[rid]; return dict(P=d["P"], dz=d["dz"], pose=d["pose"], N2=d["n2"], t=d["t"])
def pred(rid, L, sel):
    fr = fr_of(rid); px, _, _ = C.glint_px(fr, L, sel); return px
def resid(rids, L, part):
    out = []
    for rid in rids:
        d = R[rid]; blk = (d["t"] // 300).astype(int); ok = np.isfinite(d["n2"][:, 0]) & ((blk % 2 == 0) if part == "train" else (blk % 2 == 1))
        if ok.sum() == 0: continue
        e = pred(rid, L, ok) - d["n2"][ok, :2]; w = 1 / np.sqrt(ok.sum())   # each recording weighs the same
        out.append((rid, e, w))
    return out
def cost_vec(rids, L): return np.concatenate([w * C.M.soft(e.ravel() / 1.5) for _, e, w in resid(rids, L, "train")])
def summary(rids, L):
    o = {}
    for part in ("train", "held"):
        for rid, e, w in resid(rids, L, part): o.setdefault(rid, {})[part] = dict(median_px=round(float(np.median(np.linalg.norm(e, axis=1))), 2), n=int(len(e)),
                                                                              mean_dxdy=np.round(e.mean(0), 2).tolist())
    return o
res = {}
for side in "LR":
    rids = [k for k in R if k.endswith("_" + side) and k not in EXCL and np.isfinite(R[k]["n2"][:, 0]).mean() >= 0.3]   # < 30 % = stray picks
    S = np.concatenate([R[k]["S"] for k in rids]); r = np.concatenate([R[k]["r"] for k in rids]); w = np.concatenate([np.full(len(R[k]["S"]), 1 / len(R[k]["S"])) for k in rids])
    X0, _, _ = C.triangulate(S, r, w)
    o = least_squares(lambda x: cost_vec(rids, x), X0, diff_step=1e-3, max_nfev=200); X = o.x
    J = o.jac; cov = np.linalg.pinv(J.T @ J) * (2 * o.cost / max(1, len(o.fun) - 3)); ev, evec = np.linalg.eigh(cov)
    az, el = C.azel_from(-X); dist = float(np.linalg.norm(X))
    # distance profile along the ray from the mean specular point through X
    Sm = S.mean(0); u = (X - Sm) / np.linalg.norm(X - Sm); prof = []
    for dd in (20, 30, 40, 50, 60, 80, 120, 200, 400):
        def c2(x): return cost_vec(rids, Sm + dd * (u + x[0] * np.cross(u, [0, 1, 0]) + x[1] * np.array([0, 1, 0])))
        oo = least_squares(c2, [0.0, 0.0], diff_step=1e-3, max_nfev=60); L2 = Sm + dd * (u + oo.x[0] * np.cross(u, [0, 1, 0]) + oo.x[1] * np.array([0, 1, 0]))
        sm = summary(rids, L2); prof.append(dict(dist_from_specular_mm=dd, point=L2.tolist(), cost=float(oo.cost), held_median={k: v["held"]["median_px"] for k, v in sm.items() if "held" in v}))
        print(side, "profile", dd, "cost %.2f" % oo.cost, prof[-1]["held_median"], flush=True)
    res[side] = dict(rids=rids, excluded=EXCL, triangulated_start=X0.tolist(), point=X.tolist(), cost=float(o.cost), sd_mm=np.sqrt(np.maximum(ev, 0)).tolist(), sd_axes=evec.T.tolist(),
                     dist_from_globe_mm=dist, azel_from_globe=[float(np.degrees(np.arctan2(-X[0], -X[2]))), float(np.degrees(np.arcsin(X[1] / dist)))],
                     dist_from_mean_specular_mm=float(np.linalg.norm(X - Sm)), mean_specular=Sm.tolist(), scores=summary(rids, X), profile=prof)
    print(side, "POINT", np.round(X, 2), "sd", np.round(np.sqrt(np.maximum(ev, 0)), 2), "cost %.2f" % o.cost, json.dumps(res[side]["scores"]), flush=True)
json.dump(res, open(C.OUT + "parts/point_%s.json" % TAG, "w"), indent=1)
