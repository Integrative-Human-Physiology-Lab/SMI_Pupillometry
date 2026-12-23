"""Compare the re-implemented hair methods with detector v4 (snapshot of BN_f531_lashes.json taken at T8 start, 2026-12-23 11:0x):
recall of v4 lashes per third, NEW lashes (no v4 strand of any class within the persistence criterion), and export of the new
strands in the detector's JSON schema with new ids (T8C### chai2012, T8L### luo2013) -> hair/BN_f531_lashes_T8_new.json.
Picture: hair/HAIR_vs_v4_f531.png (main f531 stack). (repo .venv; my code only)"""
import os, sys, json, pickle, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import hair as H, d5_classify as D5
from scipy.spatial import cKDTree
SNAP = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T8_reimpl/baseline_snapshot/BN_f531_lashes.json"; X0 = 235
def tang(P): t = np.gradient(P, axis=0); return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
def overlap(P, Q, tol=5.0, ang=30):
    """fraction of P's points within tol px of Q and parallel (the detector's persistence criterion, 5 px instead of 4)"""
    tr = cKDTree(Q); TQ = tang(Q); TP = tang(P); dd, ii = tr.query(P, distance_upper_bound=tol); ok = np.isfinite(dd)
    par = np.zeros(len(P), bool); par[ok] = np.abs((TQ[ii[ok]] * TP[ok]).sum(1)) > np.cos(np.radians(ang)); return par.mean()
def load_v4():
    d = json.load(open(SNAP)); out = []
    for cls in ("lashes", "lash_shadows", "lash_unrooted"):
        for s in d[cls]:
            P = np.array(json.loads(s["points_picture_px"]) if isinstance(s["points_picture_px"], str) else s["points_picture_px"], float); out.append(dict(id=s["id"], cls=s["cls"], P=P))
    rj = json.load(open(SNAP.replace("BN_f531_lashes.json", "../../../LASH_MATCH/detector/BN_f531_rejected.json"))) if False else None
    return out, d
def main():
    v4, raw = load_v4(); v4l = [s for s in v4 if s["cls"] == "lash"]; thirds = [0.0, 443.7, 986.6, 1270.0]
    res = {}; new_all = {}
    for tag, pre in (("detector_v2_clip", None), ("chai2012", "T8C"), ("luo2013", "T8L"), ("chai_literal", "T8X"), ("chai2012_hairstep", "T8H")):
        p = f"{H.OUT}/_cache/final_{tag}.pkl"
        if not os.path.exists(p): continue
        d = pickle.load(open(p, "rb")); L = [s for s, c in zip(d["reps"], d["cls"]) if c == "lash"]
        rec = [any(max(overlap(s["P"], m["P"]), overlap(m["P"], s["P"])) >= 0.5 for m in L) for s in v4l]
        root = np.array([s["P"][0][0] for s in v4l]); third = np.digitize(root, thirds[1:3])
        new = []
        for i, m in enumerate(L):
            hit = [s for s in v4 if max(overlap(m["P"], s["P"]), overlap(s["P"], m["P"])) >= 0.5]
            if not hit: new.append(i)
        res[tag] = dict(n_lashes=len(L), recall_of_v4_lashes=round(float(np.mean(rec)), 3), recall_by_third_T_C_N=[round(float(np.mean(np.array(rec)[third == k])), 3) for k in range(3)],
                        n_new_vs_v4_any_class=len(new), new_root_x_px=[round(float(L[i]["P"][0][0]), 1) for i in new])
        if pre: new_all[tag] = (pre, [L[i] for i in new], d)
        print(tag, json.dumps(res[tag]), flush=True)
    # export new strands in the detector schema
    exp = dict(header=dict(raw["header"]) | dict(note_T8="NEW strands from the T8 re-implementations (Chai 2012 / Luo 2013 orientation + tracing), classified by the detector's own d5 rules (clip stacks only, no motion test); "
                                                       "only strands with NO v4 strand of any class within 5 px over >= 50 % of their length. Ids are new (T8C = chai2012, T8L = luo2013). For Valentin to check by eye before ingesting."),
               lashes=[], lash_shadows=[], lash_unrooted=[], curated_drawn=[])
    for tag, (pre, S, d) in new_all.items():
        if tag in ("chai_literal", "chai2012_hairstep"): continue
        for j, s in enumerate(S):
            P = np.asarray(s["P"], float); tg = tang(P)
            exp["lashes"].append(dict(id=f"{pre}{j + 1:03d}", cls="lash", detector_cls="lash", curated="False", reason=f"T8 {tag} rooted", defocused="False", rooted="True",
                                      support_clip_blocks=str(s["support_clip"]), support_raw_blocks="0", source_block=s.get("rep_block"), method=tag,
                                      points_full_px=np.round(P + [X0, 0], 2).tolist(), points_picture_px=np.round(P, 2).tolist(), width_px=np.round(s["width"], 1).tolist(),
                                      darkness_grey=np.round(s["dark"], 2).tolist(), strength=np.round(s["strength"], 2).tolist(), length_px=round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 1),
                                      width_med_px=float(np.median(s["width"])), darkness_med_grey=float(np.median(s["dark"]))))
    json.dump(exp, open(f"{H.OUT}/BN_f531_lashes_T8_new.json", "w"), indent=0); json.dump(res, open(f"{H.OUT}/compare_v4.json", "w"), indent=1)
    # picture
    img = H.fill(np.load(f"{H.CACHE}/{D5.MAIN}.npz")["median"]); vis = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); big = cv2.resize(vis, None, fx=2, fy=2)
    for s in v4l: cv2.polylines(big, [np.round(s["P"] * 2).astype(np.int32)], False, (0, 200, 0), 1, cv2.LINE_AA)
    col = {"chai2012": (0, 0, 255), "luo2013": (255, 0, 255)}
    for tag, (pre, S, d) in new_all.items():
        if tag not in col: continue
        for j, s in enumerate(S):
            P = np.round(np.asarray(s["P"]) * 2).astype(np.int32); cv2.polylines(big, [P], False, col[tag], 2, cv2.LINE_AA); cv2.putText(big, f"{pre}{j + 1:03d}", tuple(int(v) for v in P[-1]), 0, 0.6, col[tag], 1)
    cv2.putText(big, "green: detector v4 lashes (snapshot); red: NEW chai2012 lashes; magenta: NEW luo2013 lashes  (f531 stack, picture px x2)", (10, 30), 0, 0.9, (0, 255, 255), 2)
    cv2.imwrite(f"{H.OUT}/HAIR_vs_v4_f531.png", big[:1000, :2600])
if __name__ == "__main__": main()
