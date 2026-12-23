"""Held-out pixel RMSE tables (grey levels, lash band, glints masked) from runs/*.json. Pooled RMSE = sqrt(sum n rmse^2 / sum n).
FAST = lid speed >= 1 deg/frame (max |angle change| to a neighbour frame). Writes summary.json and prints markdown tables."""
import json, glob, os, numpy as np, cv2
def hp_r2(f):
    """structure metric on the saved prediction: R2 of the HIGH-PASS image (minus a normalised Gaussian sigma 6 px inside the mask)"""
    if not os.path.exists(f): return None
    z = np.load(f, allow_pickle=False); m = z["mask"].astype(np.float32); out = []
    for im in (z["pred"].astype(np.float32), z["obs"].astype(np.float32)):
        lo = cv2.GaussianBlur(im * m, (0, 0), 6) / np.maximum(cv2.GaussianBlur(m, (0, 0), 6), 1e-3); out.append(im - lo)
    k = (m > 0) & (cv2.erode(m, np.ones((7, 7), np.uint8)) > 0); hp, ho = out[0][k], out[1][k]
    return dict(r2=float(1 - np.sum((hp - ho) ** 2) / np.sum(ho ** 2)), n=int(k.sum()), ss_res=float(np.sum((hp - ho) ** 2)), ss_obs=float(np.sum(ho ** 2)), sp=float(np.sum(hp * ho)), spp=float(np.sum(hp ** 2)))
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"
def pool(items, key="refit"):
    if key == "hpc":
        it = [x["hp"] for x in items if x["hp"]]; return (float(sum(h["sp"] for h in it) / np.sqrt(sum(h["spp"] for h in it) * sum(h["ss_obs"] for h in it))) if it else np.nan), len(items)
    if key == "hp":
        so = sum(x["hp"]["ss_obs"] for x in items if x["hp"]); return (float(1 - sum(x["hp"]["ss_res"] for x in items if x["hp"]) / so) if so else np.nan), len(items)
    n = sum(x[key]["n"] for x in items); return (float(np.sqrt(sum(x[key]["n"] * x[key]["rmse"] ** 2 for x in items) / n)), len(items)) if n else (np.nan, 0)
S = {"separate": {}, "joint": {}}; rows = []
for f in sorted(glob.glob(f"{OUT}/runs/*_[AB].json")):
    J = json.load(open(f)); rid, fold = J["rid"], J["fold"]
    for p, H in J.get("heldout", {}).items():
        for t, x in H.items(): rows.append(dict(rid=rid, fold=fold, pred=p, t=int(t), speed=x["speed"], refit=x["refit"], no_refit=x["no_refit"], hp=hp_r2(f"{OUT}/runs/{rid}_{fold}_{p}_pred_t{t}.npz")))
import sys
MAIN = ("s0", "a", "b0", "K1", "K4"); EXTRA = ("a", "b0", "K1", "K4", "K4tv", "K4rs")     # extras: LS784 fold A only
preds = [p for p in (EXTRA if "extra" in sys.argv else MAIN) if any(r["pred"] == p for r in rows)]
def table(sel, title, key="refit"):
    print(f"\n{title} ({key})\n| reopening | frames | " + " | ".join(preds) + " |\n|---|---|" + "---|" * len(preds))
    out = {}
    for rid in ("LS784", "R53", "R19", "ALL"):
        line = []; nfr = None
        for p in preds:
            it = [r for r in rows if r["pred"] == p and (rid == "ALL" or r["rid"] == rid) and sel(r)]
            # only frames scored by EVERY predictor in the table (same pixels)
            common = {(r["rid"], r["fold"], r["t"]) for r in rows if sel(r) and (rid == "ALL" or r["rid"] == rid)}
            for q in preds: common &= {(r["rid"], r["fold"], r["t"]) for r in rows if r["pred"] == q}
            it = [r for r in it if (r["rid"], r["fold"], r["t"]) in common]; v, n = pool(it, key); line.append(v); nfr = n
        out[rid] = dict(zip(preds, line), frames=nfr); print(f"| {rid} | {nfr} | " + " | ".join(f"{v:.2f}" for v in line) + " |")
    return out
S["separate"]["fast_refit"] = table(lambda r: r["speed"] >= 1.0, "FAST held-out frames (>= 1 deg/frame)")
S["separate"]["slow_refit"] = table(lambda r: r["speed"] < 1.0, "SLOW held-out frames")
S["separate"]["fast_norefit"] = table(lambda r: r["speed"] >= 1.0, "FAST held-out frames", key="no_refit")
S["separate"]["fast_hp_r2"] = table(lambda r: r["speed"] >= 1.0, "FAST held-out frames: high-pass R2 (structure; flat prediction = 0)", key="hp")
S["separate"]["slow_hp_r2"] = table(lambda r: r["speed"] < 1.0, "SLOW held-out frames: high-pass R2", key="hp")
S["separate"]["fast_hp_corr"] = table(lambda r: r["speed"] >= 1.0, "FAST held-out frames: high-pass CORRELATION (scale-free structure)", key="hpc")
S["separate"]["slow_hp_corr"] = table(lambda r: r["speed"] < 1.0, "SLOW held-out frames: high-pass CORRELATION", key="hpc")
S["separate"]["veryfast_hp_corr"] = table(lambda r: r["speed"] >= 3.5, "VERY FAST held-out frames (>= 3.5 deg/frame): high-pass CORRELATION", key="hpc")
S["separate"]["mid_hp_corr"] = table(lambda r: 1.0 <= r["speed"] < 3.5, "1-3.5 deg/frame held-out frames: high-pass CORRELATION", key="hpc")
S["separate"]["per_frame"] = rows
for f in sorted(glob.glob(f"{OUT}/runs/jointA.json")) + sorted(glob.glob(f"{OUT}/runs/loro_*.json")):
    J = json.load(open(f)); S["joint"][f.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]] = J.get("heldout", {})
    print("\n", f)
    for p, H in J.get("heldout", {}).items():
        for rid, F in H.items():
            fast = [x for x in F.values() if x["speed"] >= 1.0]; slow = [x for x in F.values() if x["speed"] < 1.0]
            print(f"  {p} {rid}: fast {pool(fast)[0]:.2f} ({len(fast)} fr), slow {pool(slow)[0]:.2f} ({len(slow)} fr)")
json.dump(S, open(f"{OUT}/summary{'_extra' if 'extra' in sys.argv else ''}.json", "w"), indent=1)
