"""Puzzle 9: why the RIG_REFIT shared rig fails on CL_060122_L (19 px), CL_060122b_R (35 px) and NS_071322_L (11 px).
Per frame (RIG_REFIT's own model, shared LEDs and per-recording pose from parts/<side>_shared.json; read-only): cross-prediction
error of each glint (limbus + the other glint), gaze, glint position on the cornea rho = |glint - limbus centre| / limbus R, and the
v6 cache limbus R (constant within a calibration segment). Per 5-min block: median error, gaze, rho, cache R and how many distinct
cache R values the block mixes. Then rank correlations of the per-frame error with |gaze y|, rho, and the cache-R deviation from
the recording median. References: KC_070222_L, BN_071622_L. -> PUZZLES/p9/failures.json"""
import sys, os, json, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import fit as F, rrmodel as M
OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p9/"; os.makedirs(OUT, exist_ok=True); res = {}
for rid in (sys.argv[1:] or ["CL_060122_L", "NS_071322_L", "CL_060122b_R", "KC_070222_L", "BN_071622_L"]):
    side = "R" if rid.endswith("_R") else "L"; S = F.load_part(side + "_shared"); pose = S["poses"][rid]; Lt, Ln = np.array(S["LED_temporal"]), np.array(S["LED_nasal"])
    d = F.data(rid); rows = []
    for part in ("train_full", "held"):
        D = d[part]; en, et, Pa, Pb = F.evalrec(rid, pose, Lt, Ln, D)
        rt = np.linalg.norm(D["GT"] - D["LIM"], axis=1) / D["LR"]; rn = np.linalg.norm(D["GN"] - D["LIM"], axis=1) / D["LR"]
        for i in range(len(D["g"])):
            rows.append([part == "held", D["t"][i] / 60, D["block"][i], np.linalg.norm(en[i]), np.linalg.norm(et[i]), Pb[i, 0], Pb[i, 1], rt[i], rn[i], D["LR"][i], D["sclT"][i], D["sclN"][i]])
    A = np.array(rows, float); held = A[:, 0] > 0; err = np.maximum(A[:, 3], A[:, 4]); Rmed = np.median(A[:, 9])
    blocks = []
    for b in np.unique(A[:, 2]).astype(int):
        m = A[:, 2] == b
        blocks.append(dict(block=b, held=bool(held[m].mean() > 0.5), n=int(m.sum()), t_min=round(float(A[m, 1].mean()), 1), err_nasal=round(float(np.median(A[m, 3])), 1),
                           err_temporal=round(float(np.median(A[m, 4])), 1), gaze_x=round(float(np.median(A[m, 5])), 1), gaze_y=round(float(np.median(A[m, 6])), 1),
                           rho_t=round(float(np.median(A[m, 7])), 2), rho_n=round(float(np.median(A[m, 8])), 2), cacheR=round(float(np.median(A[m, 9])), 1),
                           cacheR_values=int(len(np.unique(np.round(A[m, 9], 2)))), sclera_T=round(float(A[m, 10].mean()), 2)))
    cor = {}
    for nm, x in (("abs_gaze_y", np.abs(A[:, 6])), ("gaze_y", A[:, 6]), ("rho_t", A[:, 7]), ("rho_n", A[:, 8]), ("cacheR_dev", np.abs(A[:, 9] - Rmed))):
        rr, p = spearmanr(err[held], x[held]); cor[nm] = (round(float(rr), 2), float(p))
    res[rid] = dict(held_median=round(float(np.median(err[held])), 1), train_median=round(float(np.median(err[~held])), 1), cache_R_values=int(len(np.unique(np.round(A[:, 9], 2)))),
                    cache_R_range=[round(float(A[:, 9].min()), 1), round(float(A[:, 9].max()), 1)], spearman_err_held=cor, blocks=blocks)
    print(rid, "held %.1f train %.1f; cache R values %d range %s; corr %s" % (res[rid]["held_median"], res[rid]["train_median"], res[rid]["cache_R_values"], res[rid]["cache_R_range"], cor), flush=True)
    for bb in blocks: print("   ", bb, flush=True)
json.dump(res, open(OUT + "failures_%s.json" % "_".join(sys.argv[1:] or ["all"]), "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
