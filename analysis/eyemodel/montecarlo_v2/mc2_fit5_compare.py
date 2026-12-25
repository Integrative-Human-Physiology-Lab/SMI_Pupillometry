"""x4 comparison at f531 (CPU): RAW | <run> lashes alone | fit3f alone | ensemble v2 best (ens2_s2) alone | <run> render | raw - <run>,
for the SHADER_RENDER temporal / central / nasal crops. Camera pixels, nearest-neighbour x4, no smoothing; difference = 128 + 2 (raw - model).
'Lashes alone' = the lashes' transmission composited on a flat grey (0.5 linear), the same rendering for every model.
usage: mc2_fit5_compare.py <step3 tag> [out.png]"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA
from mc2_figs import u8, diff, zoom, bgr, label, hstack_pad, vstack_pad, REV
tag = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else REV + f"Z_{tag}_vs_fit3f_ens2s2_f531_x4.png"
z = np.load(DA.OUT + f"step3/{tag}/closed.npz"); J = json.load(open(DA.OUT + f"step3/{tag}/closed.json"))
zf = np.load(DA.OUT + "step3/fit3f/closed.npz"); ze = np.load(DA.OUT + "step4/ens2_s2/joint.npz")
def alone(T, l): return u8(14 + 241 * (0.5 * np.nan_to_num(T, nan=1) + l * (1 - np.nan_to_num(T, nan=1))) ** 0.45)
fo = z["f531_obs"]; CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; rows = []
H = lambda v: " / ".join(f"{x:.2f}" for x in v)
S = J["stage_scores"]; hm = lambda k: H(list(np.mean(S[k]["held"], 0)))
for nm in ("temporal", "central", "nasal"):
    c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"]))
    rows.append(label(hstack_pad([label(bgr(zoom(u8(fo[sl]), 4)), ["RAW f531 (48686)"]),
                                  label(bgr(zoom(alone(z["f531_T"], float(z["l_m"]))[sl], 4)), [f"{tag}: lashes alone ({J['n_strands']})"]),
                                  label(bgr(zoom(alone(zf["f531_T"], float(zf["l_m"]))[sl], 4)), [f"fit3f alone ({len(zf['P3'])})"]),
                                  label(bgr(zoom(alone(ze["T"], float(ze["l_m"]))[sl], 4)), [f"ens2_s2 alone ({len(ze['P3'])})"]),
                                  label(bgr(zoom(u8(z["f531_pred"][sl]), 4)), [f"{tag}: render"]),
                                  label(bgr(zoom(diff(fo[sl], z["f531_pred"][sl]), 4)), [f"raw - {tag} (128 + 2x)"])]),
                      [f"{nm.upper()} crop x{c['x0']} y{c['y0']} {c['w']}x{c['h']} px, x4 nearest"], col=(120, 255, 120)))
head = [f"{tag} vs the previous fits at f531, x4 nearest, camera pixels. {tag}: closed views scored only in a {J['rootband'].get('mm', '-')} mm root band; shape priors, lid bend, per-frame pose, calibrated rule (TAU {J['tau']:.0f})" if J.get("rootband") else tag,
        f"held-out 48683 / 48689 rms T / C / N: no lashes {hm('no_lashes_f531')} | {tag} {hm('C_joint_f531')} | fit3f 4.09 / 4.43 / 3.92 | ens2_s2 4.24 / 4.22 / 4.22"]
cv2.imwrite(out, label(vstack_pad(rows), head)); print("wrote", out)
