"""Joint vs separate fits on the SAME held-out frames (CPU). jointA vs the separate fold-A K4 (and a / b0 / s0); loro <rid> vs that
reopening's own-slow K4, b0, a and the separate fold-A/B K4 for reference. Pooled RMSE and high-pass correlation (bm_summary.hp_r2).
Writes joint_summary.json."""
import json, os, numpy as np, sys
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"
import cv2
def hp(f):
    if not os.path.exists(f): return None
    z = np.load(f, allow_pickle=False); m = z["mask"].astype(np.float32); out = []
    for im in (z["pred"].astype(np.float32), z["obs"].astype(np.float32)):
        lo = cv2.GaussianBlur(im * m, (0, 0), 6) / np.maximum(cv2.GaussianBlur(m, (0, 0), 6), 1e-3); out.append(im - lo)
    k = (m > 0) & (cv2.erode(m, np.ones((7, 7), np.uint8)) > 0); a, b = out[0][k], out[1][k]
    return dict(sp=float(np.sum(a * b)), spp=float(np.sum(a * a)), soo=float(np.sum(b * b)))
def pool(items):
    n = sum(i["n"] for i in items); r = np.sqrt(sum(i["n"] * i["rmse"] ** 2 for i in items) / n) if n else np.nan
    h = [i["hp"] for i in items if i["hp"]]; c = sum(x["sp"] for x in h) / np.sqrt(sum(x["spp"] for x in h) * sum(x["soo"] for x in h)) if h else np.nan
    return float(r), float(c), len(items)
R = {}
if os.path.exists(f"{OUT}/runs/jointA.json"):
    J = json.load(open(f"{OUT}/runs/jointA.json")); R["jointA"] = {}
    for rid, F in J["heldout"]["joint"].items():
        S = json.load(open(f"{OUT}/runs/{rid}_A.json"))["heldout"]
        for sel, nm in ((lambda s: s >= 1, "fast"), (lambda s: s < 1, "slow")):
            ts = [t for t, x in F.items() if sel(x["speed"])]; row = {}
            row["joint"] = pool([dict(F[t]["refit"], hp=hp(f"{OUT}/runs/jointA_joint_{rid}_pred_t{t}.npz")) for t in ts])
            for p in ("K4", "K1", "b0", "a", "s0"):
                if p in S: row[p] = pool([dict(S[p][t]["refit"], hp=hp(f"{OUT}/runs/{rid}_A_{p}_pred_t{t}.npz")) for t in ts])
            R["jointA"][f"{rid} {nm}"] = row; print("jointA", rid, nm, {k: (round(v[0], 2), round(v[1], 2), v[2]) for k, v in row.items()})
for rid in ("LS784", "R53", "R19"):
    f = f"{OUT}/runs/loro_{rid}.json"
    if not os.path.exists(f): continue
    J = json.load(open(f)); H = J["heldout"]; row = {}
    for p, key in (("joint", "joint"), ("own_slow_K4", "own_slow_K4"), ("b0", "b0"), ("a", "a")):
        F = H[key][rid]; row[p] = pool([dict(F[t]["refit"], hp=hp(f"{OUT}/runs/loro_{rid}_{key}_{rid}_pred_t{t}.npz")) for t in F])
    R[f"loro {rid}"] = row; print("loro", rid, "fast frames", {k: (round(v[0], 2), round(v[1], 2), v[2]) for k, v in row.items()})
json.dump(R, open(f"{OUT}/joint_summary.json", "w"), indent=1)
