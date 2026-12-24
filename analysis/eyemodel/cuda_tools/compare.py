"""Compare strand models (repo .venv, CPU): per-third counts / per mm (detector thirds: f531 picture x 0..1270 in equal thirds,
temporal = image-left; lash-line lengths 8.6 / 9.1 / 15.7 mm, fullrec README), 3D heights in the f531 eye frame (up = +y,
forward = -z; O lid frame mapped by Rx(rx0) as cl12), lengths, and the held-out prediction scores (gh_eval / closure cl12 eval).
usage: compare.py  -> BENCHMARK/T9_cuda_tools/compare.json"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"; LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"
M = np.load(LM + "closure/O_ref.npz")["M_f531_to_O"]; Minv = np.linalg.inv(np.r_[M, [[0, 0, 1]]])
rx0 = np.radians(-float(M[1, 2]) / 15.5); c, s = np.cos(rx0), np.sin(rx0); Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
THIRD_MM = np.array([8.6, 9.1, 15.7])
def proj(P):
    v = P - G.C_REF; z = v @ G.Fw; sx = G.W / 2 + G.F * (v @ G.Rt) / z; sy = G.H / 2 + G.F * (v @ G.Up) / z; return np.stack([G.W - 1 - sx, G.H - sy], -1)
def stats(strands, frame="O"):
    """strands: list of (n,3) mm; frame 'O' (lid frame of O) or 'f531' (eye frame at f531)"""
    S = [np.asarray(q, float) for q in strands if len(q) >= 2]
    if not S: return dict(n_strands=0, per_mm=0.0, per_mm_by_third=[0, 0, 0], up_mm_median=float("nan"), forward_mm_median=float("nan"), length_mm_median=float("nan"), length_mm_p10_p90=[])
    Sf = [q @ Rx.T for q in S] if frame == "O" else S
    roots = np.array([q[0] for q in Sf]); rp = proj(roots)                                   # f531 picture px of the root (pose of f531)
    th = np.digitize(rp[:, 0], [0, 1270 / 3, 2 * 1270 / 3, 1270]) - 1; n = np.array([(th == k).sum() for k in range(3)])
    allp = np.concatenate(Sf); L = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in Sf])
    return dict(n_strands=len(S), n_rooted_in_range=int(n.sum()), per_third=n.tolist(), per_mm_by_third=(n / THIRD_MM).round(2).tolist(), per_mm=round(float(n.sum() / THIRD_MM.sum()), 2),
                up_mm_median=float(np.median(allp[:, 1])), frac_points_above_eye=float((allp[:, 1] > 0).mean()), root_up_mm_median=float(np.median(roots[:, 1])),
                tip_up_mm_median=float(np.median([q[-1, 1] for q in Sf])), forward_mm_median=float(np.median(-allp[:, 2])), length_mm_median=float(np.median(L)),
                length_mm_p10_p90=np.percentile(L, [10, 90]).round(2).tolist(), frac_inside_globe=float((np.linalg.norm(allp, axis=1) < 12.0).mean()))
out = {}
for f in sorted(glob.glob(T9 + "gh/*.npz")):
    if f.endswith("_pred.npz") or "lash3d_r3_in_O" in f: continue
    z = np.load(f, allow_pickle=True)
    if "pts" not in z.files: continue
    keep = z["opac"] > 0.3; nm = os.path.basename(f)[:-4]
    out[nm] = dict(model=f, all=stats(list(z["pts"])), opacity_gt_0p3=stats(list(z["pts"][keep])), n_opac=int(keep.sum()), args=json.loads(str(z["args"])) if "args" in z.files else None)
    ev = f[:-4] + "_eval.json"
    if os.path.exists(ev): e = json.load(open(ev)); out[nm]["heldout"] = dict(summary=e["summary"], f531=e["f531"])
for f in sorted(glob.glob(T9 + "mh/*/strands.npz")):
    z = np.load(f, allow_pickle=True); nm = "MH_" + os.path.basename(os.path.dirname(f))
    S = [np.asarray(q, float) for q in z["strands"]]; S = [q for q in S if len(q) >= 3]
    out[nm] = dict(model=f, all=stats(S), n_root=int(z["n_root"]))
z = np.load(T9 + "gh/lash3d_r3_in_O.npz", allow_pickle=True); out["fullrec_lash3d_r3"] = dict(all=stats(list(z["strands"])), dropped=z["dropped"].tolist())
v = json.load(open(LM + "detector/validation.json")); out["detector_v6.1"] = dict(count=v["count"])
ev = sorted(glob.glob(LM + "closure/tomo/eval_*.json"))
out["closure_evals"] = {os.path.basename(e): dict(summary=json.load(open(e)).get("summary"), f531=json.load(open(e)).get("f531")) for e in ev}
mc = LM + "montecarlo/"; out["montecarlo_files"] = sorted(os.path.basename(p) for p in glob.glob(mc + "*.json") + glob.glob(mc + "*.npz"))
er = T9 + "eval_reopen.json"; out["eval_reopen"] = {k: {kk: vv for kk, vv in v.items() if kk != "frames"} for k, v in json.load(open(er)).items() if k != "note"} if os.path.exists(er) else {}
json.dump(out, open(T9 + "compare.json", "w"), indent=1)
for k, v_ in out.items():
    if isinstance(v_, dict) and "all" in v_:
        a = v_.get("opacity_gt_0p3", v_["all"]); print(k, "n", a["n_strands"], "per mm", a["per_mm"], a["per_mm_by_third"], "up", round(a["up_mm_median"], 2), "len", round(a["length_mm_median"], 2), "held", json.dumps(v_.get("heldout", {}).get("summary", ""))[:200])
print("closure evals", json.dumps(out["closure_evals"])[:1500])
