"""Ensemble post-processing (CPU): per-lash CONFIDENCE = the fraction of seeds that found it (projected f531 polylines matched within
a mean distance of 5 px, greedy one-to-one), the CONSENSUS model (lashes found in >= 2 of the seeds, taken from the seed with the best
held-out score), the per-generator table across seeds, and the phone-page data (3D curves coloured by confidence + 2D overlay).
usage: mc2_ens_post.py ens_s0 ens_s1 ens_s2 ...  -> step4/consensus/joint.npz (+ json), views/lash3d/{lash3d_data.js, lash2d_data.js}"""
import os, sys, json
import numpy as np
LM = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/"; tags = sys.argv[1:]
R = {t: np.load(LM + f"step4/{t}/joint.npz", allow_pickle=True) for t in tags if os.path.exists(LM + f"step4/{t}/joint.npz")}
J = {t: json.load(open(LM + f"step4/{t}/joint.json")) for t in R}
tags = list(R); print("seeds", tags, {t: len(R[t]["P3"]) for t in tags})
def dist(a, b):
    n = min(len(a), len(b)); a = a[np.linspace(0, len(a) - 1, n).round().astype(int)]; b = b[np.linspace(0, len(b) - 1, n).round().astype(int)]
    return float(np.linalg.norm(a - b, axis=1).mean())
held = {t: float(np.mean(J[t]["results"]["joint"]["held"])) for t in tags}; best = min(tags, key=lambda t: held[t]); print("held-out mean rms", held, "best", best)
ref = R[best]["px"]; conf = np.ones(len(ref))
for t in tags:
    if t == best: continue
    other = R[t]["px"]; used = set()
    for i, q in enumerate(ref):
        d = [(dist(q, o), j) for j, o in enumerate(other) if j not in used]
        if d:
            dm, j = min(d)
            if dm < 5.0: used.add(j); conf[i] += 1
conf /= len(tags)
keep = conf >= (2 / len(tags) if len(tags) >= 2 else 1.0)
out = LM + "step4/consensus/"; os.makedirs(out, exist_ok=True)
z = R[best]; np.savez_compressed(out + "joint.npz", **{k: (z[k][keep] if k in ("P3", "rho", "w", "marks", "src", "px", "origin") else z[k]) for k in z.files}, confidence=conf[keep])
gens = sorted(set(k for t in tags for k in J[t]["proposed_by_generator"]))
table = {g: dict(proposed=[J[t]["proposed_by_generator"].get(g, 0) for t in tags], kept=[J[t]["kept_by_generator"].get(g, 0) for t in tags],
                 heldout_gain_grey=[J[t]["heldout_gain_by_generator"].get(g, {}).get("heldout_gain_grey") for t in tags]) for g in gens}
src_k = z["src"][keep]
summary = dict(seeds=tags, best_seed=best, heldout_mean_rms=held, n_best=int(len(ref)), n_consensus=int(keep.sum()), confidence_hist=np.histogram(conf, bins=[0, 0.34, 0.67, 1.01])[0].tolist(),
               consensus_by_generator={g: int((src_k == g).sum()) for g in sorted(set(src_k))}, per_generator=table,
               none_heldout=J[best]["results"]["none"]["held"], best_joint_heldout=J[best]["results"]["joint"]["held"], alpha_coverage_best=J[best]["results"].get("alpha_coverage"))
json.dump(summary, open(out + "consensus.json", "w"), indent=1); print(json.dumps(summary, indent=1)[:2500])
# phone page data: 3D (three.js z toward the viewer) coloured by confidence, 2D overlay
P = z["P3"]; px = z["px"]; c = conf                           # the BEST seed's full set, coloured by confidence (white 3/3, orange 2/3, blue 1/3)
L3 = [[[round(float(p[0]), 2), round(float(p[1]), 2), round(float(-p[2]), 2)] for p in l] for l in P]; grp = [0 if ci > 0.99 else (1 if ci > 0.6 else 2) for ci in c]
V = LM + "views/lash3d/"; root = json.load(open(LM + "views/lash3d_clump_main.json"))["root"]
open(V + "lash3d_data.js", "w").write("const LASHES=" + json.dumps(L3, separators=(",", ":")) + ";\nconst GROUP=" + json.dumps(grp) + ";\nconst ROOT=" + json.dumps([[round(p[0], 2), round(p[1], 2), round(-p[2], 2)] for p in root], separators=(",", ":")) + ";\n")
open(V + "lash2d_data.js", "w").write("const PX=" + json.dumps(np.round(px, 1).tolist(), separators=(",", ":")) + ";\nconst IMW=1451,IMH=575;\n")
print("phone data written:", len(L3), "lashes")
