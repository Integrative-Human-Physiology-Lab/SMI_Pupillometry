"""TWO_EYES: nose occlusion of the cross-eye LED ray, per frame. The ray from the predicted cross-glint point on the cornea to the
other unit's nasal LED (parts/geometry.json), in EYE-centred coordinates (the face moves with the eye: subtract the globe centre
T + dz FW), against the Gawain nose height field (te_nose) with the subject's midline at -IOD/2 (IOD = SEP + T_L,x + T_R,x for
subjects with both eyes recorded, else 63 mm). Right eyes: their (mirrored, anatomical) frame is the left-eye convention, and the
nose is mirror-symmetric, so the same height field applies.
margin > 0: Gawain's nose blocks the ray by that many mm. Tests: (1) across recordings, presence vs the seat-driven margin;
(2) within recordings with drop-outs (KC_L, NS_L), presence vs margin frame by frame (the goggle slipping on the face).
Writes parts/occl.json, fig/OCCLUSION.png"""
import sys, json, pickle, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import te_core as C, te_nose as N
TAG = sys.argv[1] if len(sys.argv) > 1 else "shared"
G = json.load(open(C.OUT + "parts/geometry.json")); R = pickle.load(open(C.OUT + "parts/rays_%s.pkl" % TAG, "rb")); SEP = G["S_mm"]
SRC = {k: np.array(v) for k, v in G["sources"].items()}
seat = {rid: np.median(d["P"][:, 2]) for rid, d in R.items()}
def iod(rid):
    s = [p for p in C.PAIRS.values() if p and rid in p]
    if s and s[0][0] in R and s[0][1] in R: return SEP + seat[s[0][0]] + seat[s[0][1]], True
    return 63.0, False
out = {}; fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for rid, d in R.items():
    side = rid[-1]; n = len(d["P"]); px, Sp, _ = C.glint_px(dict(P=d["P"], dz=d["dz"], pose=d["pose"]), SRC[side])
    T, ax, cc = C.eye_geom(d["P"], d["dz"]); I, both = iod(rid)
    m, q = N.margin(Sp - T, SRC[side][None] - T, mid=-I / 2)
    pres = np.isfinite(d["n2"][:, 0]); blk = (d["t"] // 300).astype(int)
    o = dict(IOD=round(float(I), 1), IOD_from_both_eyes=both, present=float(pres.mean()), margin_median=float(np.median(m)), margin_p10_p90=np.percentile(m, [10, 90]).tolist(),
             worst_point_median=np.median(q, 0).tolist(), Ty_median=float(np.median(d["P"][:, 3])), dz_median=float(np.median(d["dz"])))
    if 0.05 < pres.mean() < 0.98:
        # within-recording: presence vs margin (Spearman-like rank correlation) and per-block
        from scipy.stats import spearmanr, mannwhitneyu
        o["within_spearman_present_vs_margin"] = float(spearmanr(pres, m)[0]); o["within_margin_present_vs_absent"] = [float(np.median(m[pres])), float(np.median(m[~pres]))]
        o["within_mannwhitney_p"] = float(mannwhitneyu(m[pres], m[~pres]).pvalue)
        o["per_block"] = [[int(b), round(float(pres[blk == b].mean()), 2), round(float(np.median(m[blk == b])), 2)] for b in np.unique(blk)]
    out[rid] = o; print(rid, json.dumps({k: v for k, v in o.items() if k != "per_block"}), flush=True)
    axs[0].plot(o["margin_median"], o["present"], "o", color="tab:red" if side == "R" else "tab:blue"); axs[0].annotate(rid, (o["margin_median"], o["present"]), fontsize=7)
    if "per_block" in o:
        pb = np.array(o["per_block"]); axs[1].plot(pb[:, 2], pb[:, 1], "o-", label=rid)
axs[0].set_xlabel("nose margin with Gawain's nose (mm; > 0 = blocked)"); axs[0].set_ylabel("N2 present (fraction of frames, > 220 grey)"); axs[0].grid(alpha=.3)
axs[0].set_title("across recordings (blue left, red right eyes)", fontsize=9)
axs[1].set_xlabel("median margin in the 5-min block (mm)"); axs[1].set_ylabel("N2 present in the block"); axs[1].legend(fontsize=7); axs[1].grid(alpha=.3)
axs[1].set_title("within recordings with drop-outs", fontsize=9); fig.tight_layout(); fig.savefig(C.OUT + "fig/OCCLUSION.png", dpi=120)
json.dump(out, open(C.OUT + "parts/occl.json", "w"), indent=1)
