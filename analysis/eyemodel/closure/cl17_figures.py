"""Pictures for RESULTS.md (checked by eye):
  CLOSED_STACK_C1_LASHES.png  : closed-view stack (C1) with the detector's closed-view lashes (red: kept, cyan: rejected), the
                                margin (green), and the volume's lash opacity rendered at the closed reference pose (yellow, right);
  TOMO_HELDOUT_PREDICTION.png : held-out frames (closing creep, held-out closed frame, f531, a C3 closed frame) observed vs the
                                volume and the baselines after the identical test-time fit, high-passed (sigma 6) so lash structure is
                                compared, hp_r printed;
  COUNTS_PER_THIRD.png        : lashes per mm per third, temporal -> nasal, vs the anatomy prior.
usage: cl17_figures.py VOL"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["CL_CPU"] = "1"   # CPU worker: never touch the GPU
import os, sys, json, numpy as np, cv2
os.environ["CL_CPU"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_tomo import *
import torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
VN = sys.argv[1]; z = np.load(OUT + f"tomo/{VN}.npz")
# ---------------- A
S = np.load(OUT + "closed_stack_C1.npz"); st = np.nan_to_num(S["stack"], nan=0); y0 = int(S["y0"]); J = json.load(open(OUT + "closed_lashes_C1.json"))
v = cv2.cvtColor(np.clip(st, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); a1 = v.copy(); a2 = v.copy()
for l in J["rejected"]: cv2.polylines(a1, [(np.array(l["points_picture_px"]) - [0, y0]).astype(np.int32)], False, (255, 200, 0), 1)
for l in J["lashes"]: cv2.polylines(a1, [(np.array(l["points_picture_px"]) - [0, y0]).astype(np.int32)], False, (0, 0, 255), 2)
cv2.polylines(a1, [np.c_[np.arange(1451), S["margin_y"] - y0].astype(np.int32)], False, (0, 255, 0), 1)
vol = Volume(list(z["depths"]), ybox=tuple(z["ybox"]))
with torch.no_grad():
    al = np.clip(z["alpha"].astype(np.float32), 1e-6, 1 - 1e-6); vol.theta.copy_(T32(np.log(al / (1 - al)))[None])
    cp = np.load(OUT + "pose/C1_closedM.npz"); i = int(np.where(cp["frames"] == 63000)[0][0]); p = cp["pose"][i]; t = z["tco"]
    Rt = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0]) * D2R); Rco = Rz(T32(t[2]) * D2R) @ Ry(T32(t[1]) * D2R) @ Rx(T32(t[0]) * D2R)
    _, Tr = render(vol, Rt @ Rco, Rt @ T32(t[3:6]) + T32([p[2], p[3], 0]), (0, WP, y0, HP), torch.ones(HP - y0, WP) * 0.3, torch.zeros(3, 3))
op = 1 - Tr.numpy(); a2[..., 2] = np.clip(a2[..., 2] * (1 - op) + 255 * op, 0, 255); a2[..., 1] = np.clip(a2[..., 1] * (1 - op) + 255 * op, 0, 255)
for im, lab in ((v, "closed-view stack C1 (%d sharp frames, lid-registered at 4 mm)" % J["n_frames"]), (a1, "detector (same core, closed-view rules): red kept %d, cyan rejected" % J["n_lashes"]), (a2, "volume %s rendered at the closed reference pose (yellow = opacity)" % VN)):
    cv2.putText(im, lab, (8, 26), 0, 0.8, (0, 255, 255), 2)
cv2.imwrite(OUT + "CLOSED_STACK_C1_LASHES.png", cv2.resize(np.vstack([v, a1, a2]), None, fx=0.7, fy=0.7))
# ---------------- B
def hp(x, m, s=6.0):
    mm = m.astype(np.float32); a = cv2.GaussianBlur(x * mm, (0, 0), s); w = cv2.GaussianBlur(mm, (0, 0), s); return (x - a / np.maximum(w, 1e-3)) * mm
def show(x, m):
    h = hp(x.astype(np.float32), m); return cv2.cvtColor(np.clip(128 + 6 * h, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
E = json.load(open(OUT + f"tomo/eval_{VN}.json")); P = np.load(OUT + f"tomo/eval_{VN}_pred.npz")
rows = []
for key in [k[:-4] for k in P.files if k.endswith("_obs") and not k.startswith("f531") and k[:-4] + "_V" in P.files]:
    g = int(key); r = [f for f in E["frames"] if f["frame"] == g][0]; obs = P[f"{key}_obs"]; m = np.ones(obs.shape, bool)
    tiles = [show(obs, m)]; labs = ["%s %d observed" % (r["set"], g)]
    for nm in ("V", "V1", "strands"):
        if f"{key}_{nm}" in P.files: tiles.append(show(P[f"{key}_{nm}"], m)); labs.append("%s hp_r %.3f" % (nm, r[nm]["hp_r"]))
    tiles = [t_[:, 600:] for t_ in tiles]
    for t_, l_ in zip(tiles, labs): cv2.putText(t_, l_, (8, 28), 0, 0.9, (0, 255, 255), 2)
    rows.append(np.hstack(tiles))
F5 = np.load(OUT + f"tomo/eval_f531_{VN}_pred.npz"); E5 = json.load(open(OUT + f"tomo/eval_f531_{VN}.json"))["results"]   # the corrected f531 test (cl12c)
obs = F5["obs"]; m = np.ones(obs.shape, bool); tiles = [show(obs, m)]; labs = ["f531 stack observed (held out)"]
for nm in ("V", "bg_only", "rigid_bg"):
    if nm in F5.files: tiles.append(show(F5[nm], m)); labs.append("%s hp_r %.3f" % (nm, E5[nm]["hp_r"]))
for t_, l_ in zip(tiles, labs): cv2.putText(t_, l_, (8, 28), 0, 0.9, (0, 255, 255), 2)
rows.append(np.hstack(tiles))
if os.path.exists(OUT + f"tomo/eval_C3_{VN}_pred.npz"):
    P3 = np.load(OUT + f"tomo/eval_C3_{VN}_pred.npz"); E3 = json.load(open(OUT + f"tomo/eval_C3_{VN}.json")); key = [k[:-4] for k in P3.files if k.endswith("_obs")][0]
    r = [f for f in E3["frames"] if f["frame"] == int(key)][0]; obs = P3[f"{key}_obs"]; m = np.ones(obs.shape, bool); tiles = [show(obs, m)]; labs = ["C3 closed %s observed (other closure)" % key]
    for nm in ("V", "V1", "rigid"):
        if f"{key}_{nm}" in P3.files: tiles.append(show(P3[f"{key}_{nm}"], m)); labs.append("%s hp_r %.3f" % (nm, r[nm]["hp_r"]))
    for t_, l_ in zip(tiles, labs): cv2.putText(t_, l_, (8, 28), 0, 0.9, (0, 255, 255), 2)
    rows.append(np.hstack(tiles))
Wd = max(r_.shape[1] for r_ in rows); rows = [np.pad(r_, ((0, 6), (0, Wd - r_.shape[1]), (0, 0))) for r_ in rows]
cv2.imwrite(OUT + "TOMO_HELDOUT_PREDICTION.png", cv2.resize(np.vstack(rows), None, fx=0.4, fy=0.4))
# ---------------- C
L = json.load(open(OUT + f"tomo/lashes_{VN}.json")); Lmm = L["lash_line_mm"]
anat = [130 * f / (Lmm / 3) for f in (0.33, 0.44, 0.23)]
series = {"anatomy prior (130/eye; 33/44/23 %, Kerbiriou 2024)": anat, "detector v6.1, open f531": [1.16, 3.92, 2.23],
          "closed-view detector C1": [c / (Lmm / 3) for c in json.load(open(OUT + "closed_lashes_C1.json"))["per_third_counts_temporal_to_nasal"]],
          "closed-view detector C3": [c / (Lmm / 3) for c in json.load(open(OUT + "closed_lashes_C3.json"))["per_third_counts_temporal_to_nasal"]],
          f"volume {VN}, rooted 3D lashes": L["per_mm_by_third"]}
fig, ax = plt.subplots(figsize=(8, 4.2)); w = 0.16
for k, (nm, vals) in enumerate(series.items()): ax.bar(np.arange(3) + (k - 2) * w, vals, w, label=nm)
ax.set_xticks(range(3)); ax.set_xticklabels(["temporal", "central", "nasal"]); ax.set_ylabel("upper lashes per mm of lash line"); ax.legend(fontsize=7, frameon=False)
ax.set_title("BN_070622 LEFT upper lashes per third (lash line %.1f mm, detector thirds)" % Lmm, fontsize=9); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT + "COUNTS_PER_THIRD.png", dpi=120); print("figures written")
