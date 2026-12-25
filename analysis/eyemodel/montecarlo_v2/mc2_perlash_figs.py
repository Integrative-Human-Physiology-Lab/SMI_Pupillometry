"""Figures for the per-lash camouflage stage (mc2_perlash.py), CPU: REVIEW/X_<tag>_x4.png = for V01's crop and the SHADER temporal / central /
nasal crops, x4 nearest: RAW | render BEFORE | render AFTER | raw - before | raw - after; plus the tip-fade profile (darkening along the
strand, root -> tip, median over strands, raw vs model, before / after) and the fitted width / taper / transmission distributions vs biology.
usage: mc2_perlash_figs.py <tag>"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA
from mc2_figs import SANITY, u8, diff, zoom, bgr, label, hstack_pad, vstack_pad, REV
tag = sys.argv[1] if len(sys.argv) > 1 else "ens2_s2_perlash"; d = DA.OUT + f"step4/{tag}/"; z = np.load(d + "closed.npz"); J = json.load(open(d + "perlash.json"))
ob, pb, pa = z["f531_obs"], z["f531_pred_before"], z["f531_pred"]
F = next(f for f in json.load(open(SANITY))["features"] if f["id"].startswith("V01")); Pf = np.array(F["polyline_picture_px"])
CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]
crops = [("V01 (Valentin's sanity feature)", 1065, 228, 120, 90)] + [(nm, CR[nm]["x0"], CR[nm]["y0"], CR[nm]["w"], CR[nm]["h"]) for nm in ("temporal", "central", "nasal")]
rows = []
for nm, x0, y0, w, h in crops:
    sl = (slice(y0, y0 + h), slice(x0, x0 + w)); m = np.isfinite(pb[sl]) & np.isfinite(ob[sl])
    rb = float(np.sqrt(np.nanmean((ob[sl] - pb[sl])[m] ** 2))); ra = float(np.sqrt(np.nanmean((ob[sl] - pa[sl])[m] ** 2)))
    raw = bgr(zoom(u8(ob[sl]), 4))
    if nm.startswith("V01"):
        raw = raw.copy(); cv2.polylines(raw, [np.round((Pf - [x0, y0]) * 4 + 2).astype(np.int32)], False, (255, 0, 255), 1, cv2.LINE_AA)
    rows.append(label(hstack_pad([label(raw, ["RAW f531" + (" + V01 (magenta)" if nm.startswith("V01") else "")]), label(bgr(zoom(u8(pb[sl]), 4)), ["render BEFORE (as fitted)"]),
                                  label(bgr(zoom(u8(pa[sl]), 4)), ["render AFTER (per-lash camouflage)"]), label(bgr(zoom(diff(ob[sl], pb[sl]), 4)), [f"raw - before (rms {rb:.2f})"]),
                                  label(bgr(zoom(diff(ob[sl], pa[sl]), 4)), [f"raw - after (rms {ra:.2f})"])]), [f"{nm} crop x {x0} y {y0} {w}x{h} px, x4 nearest"], col=(120, 255, 120)))
# tip-fade profile plot (drawn with OpenCV: 21 points root -> tip)
tp = J["tip_fade_profile_21pt"]; Wp, Hp = 900, 300; pl = np.full((Hp, Wp, 3), 255, np.uint8)
def curve(v, col, thick=2):
    v = np.array(v, float); xs = np.linspace(60, Wp - 20, len(v)); ys = Hp - 40 - np.clip(v, 0, 1.4) / 1.4 * (Hp - 70)
    cv2.polylines(pl, [np.stack([xs, ys], 1).round().astype(np.int32)], False, col, thick, cv2.LINE_AA)
for yv in (0, 0.5, 1.0): y = int(Hp - 40 - yv / 1.4 * (Hp - 70)); cv2.line(pl, (60, y), (Wp - 20, y), (220, 220, 220), 1); cv2.putText(pl, f"{yv:.1f}", (10, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
curve(tp["after"]["raw"], (0, 0, 0), 3); curve(tp["before"]["model"], (0, 0, 255)); curve(tp["after"]["model"], (0, 160, 0))
cv2.putText(pl, "darkening along the strand / root-half mean (median over strands); root (left) -> tip (right)", (60, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.putText(pl, f"black = RAW, red = model BEFORE, green = model AFTER (n = {tp['after']['n']})", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
pct = lambda k: " / ".join(f"{x:g}" for x in J[k])
head = [f"PER-LASH CAMOUFLAGE on {J['input'].split('montecarlo_v2/')[-1]} ({len(z['P3'])} strands): per lash root width 50-110 um, uniform to fk then a smoothstep taper to a 5-15 um tip, Beer-Lambert darkness (root transmission 0.20-0.80), small shape / depth; BCD {J['sweeps']} sweeps x {len(J['blocks'])} blocks x {J['its_per_block']} steps",
        f"train = f531 + neighbours {J['train_frames']}; HELD-OUT {J['held_out']} untouched: rms T / C / N held-out no lashes {pct('rms_held_nolash')} | before {pct('rms_held_before')} | after {pct('rms_held_after')};  train before {pct('rms_train_before')} -> after {pct('rms_train_after')}",
        f"fitted (p10 / 50 / 90): root width mm {pct('width_mm_root_after')} (biology root ~0.078 x 0.064), uniform fraction {pct('uniform_fraction_after')} (biology ~0.60-0.70), tip width mm {pct('tip_width_mm_after')} (biology 0.005-0.010), root transmission {pct('root_transmission_after')} (biology 0.33-0.45)",
        f"tube residual |raw - render| within 3 px of each strand: before {pct('tube_abs_residual_before_p10_50_90')} -> after {pct('tube_abs_residual_after_p10_50_90')} grey; centre-line shift mm {pct('centre_line_shift_mm')}"]
cv2.imwrite(REV + f"X_{tag.replace('_perlash', '_refined')}_x4.png", label(vstack_pad(rows + [label(pl, ["TIP FADE"])]), head)); print("wrote", REV + f"X_{tag.replace('_perlash', '_refined')}_x4.png")
