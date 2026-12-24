"""Acceptance-rule calibration report (CPU): reads step2c/calib/calib_<cond><seed>.json, writes calib_report.json and
REVIEW/U_acceptance_calibration.png.
Rule family: accept a proposal of N strands if gain > tau * N  (gain in Huber units, sigma 4, crop around the proposal)
  current rule (mc2_clump, NOCOUNT): gain / 4 + log 0.5 > 0  <=>  gain > 2.77 for the whole proposal, unrefined ('raw')
Rates: true acceptance = accepted / all TRUE (TRUE1, FAN, DET with truth under it); false acceptance = accepted / all FALSE (FALSE1,
NOISE, FALSEFAN, DET with no truth under it). Lift failures (lift error > 3 px, rejected before scoring in mc2_clump) count as rejected."""
import os, sys, json, glob
import numpy as np, cv2
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/step2c/calib/"; REV = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/REVIEW/"
TAUS = [0, 1, 2, 5, 10, 20, 40, 80]
def rates(recs, key, tau, per_strand=True, lift_gate=True, gate=3.0):
    """returns (true acc, false acc, n_true, n_false, migrated):
       true acc  = accepted AND ended on a truth lash, over proposals that STARTED on truth (TRUE1, FAN, DET with truth under it)
       false acc = accepted AND did NOT end on a truth lash, over all proposals that started off truth (FALSE1, NOISE, FALSEFAN, DET)
       migrated  = started off truth, accepted, but the refinement moved it ONTO a truth lash (a real find, not a false accept)
       'ended on truth' = mean truth coverage along the final strands >= 0.5 (hit_<variant>); without hit fields, the start label"""
    var = key[2:]; hk = "hit_" + var
    T = [r for r in recs if r["label"] == 1 and "skip" not in r]; F = [r for r in recs if r["label"] == 0 and "skip" not in r]
    def acc(r):
        if lift_gate and r["lift_err_px"] > gate: return False
        g = r.get(key, r.get(key.rstrip("1"))); n = 1 if key.endswith("1") else r["N"]
        return g is not None and g > (tau * n if per_strand else tau)
    def on_truth(r, default):
        h = r.get(hk, r.get(hk.rstrip("1"))); return default if h is None else h >= 0.5
    ta = sum(acc(r) and on_truth(r, True) for r in T); fa = sum(acc(r) and not on_truth(r, False) for r in F); mig = sum(acc(r) and on_truth(r, False) for r in F)
    return (ta / max(1, len(T)), fa / max(1, len(F)), len(T), len(F), mig)
rep = {}; lines = []
for f in sorted(glob.glob(OUT + "calib_*.json")):
    if f.endswith("report.json"): continue
    D = json.load(open(f)); recs = D["records"]; tag = os.path.basename(f)[6:-5]; R = {}
    R["counts"] = {k: [sum(1 for r in recs if r["kind"] == k and r["label"] == l) for l in (1, 0)] for k in ("TRUE1", "FALSE1", "NOISE", "FAN", "FALSEFAN", "DET")}
    R["lift_fail_true"] = float(np.mean([r["lift_err_px"] > 3 for r in recs if r["label"] == 1])); R["lift_fail_false"] = float(np.mean([r["lift_err_px"] > 3 for r in recs if r["label"] == 0]))
    R["current_rule_raw"] = rates(recs, "g_raw", 2.77, per_strand=False)
    for key in ("g_raw", "g_ref", "g_refbg", "g_raw1", "g_ref1", "g_refbg1"):
        if not any(key in r or key.rstrip("1") in r for r in recs): continue
        R[key] = {tau: rates(recs, key, tau) for tau in TAUS}
        R[key + "_gate8"] = {tau: rates(recs, key, tau, gate=8.0) for tau in TAUS}
    for k in ("TRUE1", "FALSE1", "NOISE", "FAN", "FALSEFAN", "DET"):
        for key in ("g_raw", "g_ref", "g_refbg"):
            g = [r[key] for r in recs if r["kind"] == k and key in r]
            if g: R[f"median_{key}_{k}"] = float(np.median(g))
    rep[tag] = R
    lines.append(f"== condition {tag}: truth strands {D['n_truth_strands']}; proposals {R['counts']}")
    lines.append(f"   lift failures (> 3 px): true {R['lift_fail_true']:.2f}, false {R['lift_fail_false']:.2f}")
    lines.append(f"   CURRENT rule (raw gain / 4 + log 0.5 > 0): true acc {R['current_rule_raw'][0]:.2f}, false acc {R['current_rule_raw'][1]:.2f} (n {R['current_rule_raw'][2]} true / {R['current_rule_raw'][3]} false starts)")
    for k in ("TRUE1", "FALSE1", "NOISE", "FAN", "FALSEFAN", "DET"):
        lines.append(f"   median gain {k:8s}: raw {R.get(f'median_g_raw_{k}', float('nan')):9.1f}   refined {R.get(f'median_g_ref_{k}', float('nan')):9.1f}   refined+local bg {R.get(f'median_g_refbg_{k}', float('nan')):9.1f}")
    for key in ("g_raw", "g_ref", "g_refbg", "g_ref_gate8", "g_refbg_gate8"):
        if key not in R: continue
        lines.append(f"   {key} per-strand tau: " + "  ".join(f"{tau}:{R[key][tau][0]:.2f}/{R[key][tau][1]:.2f}(+{R[key][tau][4]})" for tau in TAUS) + "   (true acc / false acc (+ migrated onto truth))")
json.dump(rep, open(OUT + "calib_report.json", "w"), indent=1); print("\n".join(lines))
# figure: rates vs tau, raw vs refined, per condition
H, Wd = 360, 520; panels = []
for tag, R in rep.items():
    img = np.full((H, Wd, 3), 255, np.uint8); x = lambda i: 50 + int(i * (Wd - 80) / (len(TAUS) - 1)); y = lambda v: H - 40 - int(v * (H - 90))
    cv2.line(img, (50, y(0)), (Wd - 30, y(0)), (0, 0, 0), 1); cv2.line(img, (50, y(0)), (50, y(1)), (0, 0, 0), 1)
    for i, tau in enumerate(TAUS): cv2.putText(img, str(tau), (x(i) - 6, H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for v in (0, 0.5, 1): cv2.putText(img, f"{v:.1f}", (12, y(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for key, col in (("g_raw", (0, 0, 200)), ("g_ref", (0, 140, 0)), ("g_refbg", (200, 90, 0))):
        if key not in R: continue
        for j, st in ((0, 0), (1, 1)):
            pts = [(x(i), y(R[key][tau][j])) for i, tau in enumerate(TAUS)]
            for a, b in zip(pts[:-1], pts[1:]): cv2.line(img, a, b, col, 2 if j == 0 else 1, cv2.LINE_AA if j == 0 else cv2.LINE_4)
            for p in pts: cv2.circle(img, p, 3 if j == 0 else 2, col, -1)
    cv2.putText(img, f"condition {tag}: thick = TRUE accepted, thin = FALSE accepted", (55, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.putText(img, "red = right after the lift (current), green = refined, blue = refined + local background re-adapted", (55, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.putText(img, "x: per-strand threshold tau (Huber units); accept if gain > tau * N", (55, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cr = R["current_rule_raw"]; cv2.putText(img, f"current rule: true {cr[0]:.2f}, false {cr[1]:.2f}", (300, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1)
    panels.append(img)
if panels:
    head = np.full((70, Wd * len(panels), 3), 255, np.uint8)
    for i, t in enumerate(["ACCEPTANCE-RULE CALIBRATION on synthetic f531 (known 3D truth planted in the Unity-rig renderer over the real no-lash background)",
                           "A = sensor noise 0.75 grey, B = lash-scale clutter 4.4 grey. Proposals: truth strands / fans (TRUE) vs shifted copies, random lines,",
                           "and the residual-ridge proposer's own output labelled by the truth under it. Scoring: crop gain vs the background refit with no lashes."]):
        cv2.putText(head, t, (8, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(REV + "U_acceptance_calibration.png", np.vstack([head, np.hstack(panels)])); print("figure", REV + "U_acceptance_calibration.png")
