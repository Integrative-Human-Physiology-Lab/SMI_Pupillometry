"""RIGHT_EYE_FIX step 6: every lidcov effect cell, FINALFIX -> GUI (corrected GUI, v1 index) -> FIX2 (corrected GUI, v2 index).
Per eye the models are independent, so the two steps separate the sources of change:
  LEFT : FINALFIX -> GUI  = the GUI sampling fix (aacaa26 + 5ae54a4 vs FINALFIX's bilinear patch)
         GUI -> FIX2      = the 1-frame index fix in half-frame windows (blink flag + SAM lower lid)
  RIGHT: FINALFIX -> GUI  = the GUI sampling fix
         GUI -> FIX2      = the right-eye frame fix (blink flag 4-16 frames)
The 'FINALFIX2' requested (FINALFIX2_LEFT = run_all2's left, FINALFIX2_RIGHT = v2) = GUI column for LEFT, FIX2 column for RIGHT;
FIX2 is the corrected record for both eyes.
-> FINALFIX/RIGHT_EYE_FIX/effects_FINALFIX_vs_FINALFIX2.csv, EFFECTS_TABLE.md; summary printed."""
import csv, numpy as np
F = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; X = F + "/RIGHT_EYE_FIX"
def rd(p):
    with open(p) as fh: return {(r["analysis"], r["eye"], r["method"], r["cond"], r["measure"], r["model"]): r for r in csv.DictReader(fh)}
S = {"FINALFIX": rd(F + "/models/lidcov_effects.csv"), "GUI": rd(X + "/models_GUI/lidcov_effects.csv"), "FIX2": rd(X + "/models_FIX2/lidcov_effects.csv")}
num = lambda r, k: float(r[k]) if r is not None and r.get(k) not in (None, "", "nan") else np.nan
CONDS = ["R Pupil", "L Pupil", "R Scratch", "L Scratch", "Deep Breath", "R Nipple", "L Nipple", "Harp", "Horn"]
keys = sorted(set().union(*[set(s) for s in S.values()]), key=lambda k: (k[0], k[4], k[2], k[1], k[5], CONDS.index(k[3]) if k[3] in CONDS else 99))
rows = []
for k in keys:
    r = dict(analysis=k[0], measure=k[4], method=k[2], eye=k[1], cond=k[3], model=k[5])
    for s in S:
        o = S[s].get(k); r.update({s + "_n": o["n"] if o else "", s + "_mean": num(o, "mean"), s + "_lo": num(o, "lo"), s + "_hi": num(o, "hi"), s + "_p": num(o, "p")})
    r["d_gui"] = r["GUI_mean"] - r["FINALFIX_mean"]; r["d_frame"] = r["FIX2_mean"] - r["GUI_mean"]; r["d_total"] = r["FIX2_mean"] - r["FINALFIX_mean"]
    sig = lambda s: np.isfinite(r[s + "_p"]) and r[s + "_p"] < .05
    fl = []
    if sig("FINALFIX") != sig("GUI"): fl.append("GUI: %s->%s" % ("sig" if sig("FINALFIX") else "ns", "sig" if sig("GUI") else "ns"))
    if sig("GUI") != sig("FIX2"): fl.append("%s: %s->%s" % ("frame" if k[1] == "RIGHT" else "index", "sig" if sig("GUI") else "ns", "sig" if sig("FIX2") else "ns"))
    r["sig_changes"] = "; ".join(fl); r["n_change"] = "" if r["FINALFIX_n"] == r["GUI_n"] == r["FIX2_n"] else "%s/%s/%s" % (r["FINALFIX_n"], r["GUI_n"], r["FIX2_n"])
    rows.append(r)
with open(X + "/effects_FINALFIX_vs_FINALFIX2.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
cell = lambda r, s: "–" if not np.isfinite(r[s + "_mean"]) else "%+.2f [%+.2f, %+.2f] p=%.3f%s" % (r[s + "_mean"], r[s + "_lo"], r[s + "_hi"], r[s + "_p"], "*" if r[s + "_p"] < .05 else "")
f3 = lambda v: "–" if not np.isfinite(v) else "%+.3f" % v
L = ["# Every lidcov effect cell: FINALFIX -> FINALFIX2 (RIGHT_EYE_FIX, 2026-12-23)", "",
     "mean [95 % CI] p (* p < .05), px. Columns: FINALFIX (record before); GUI = corrected GUI with the v1 cache index (LEFT = run_all2's FINALFIX2_LEFT);",
     "FIX2 = corrected GUI + v2 decoded-frame index (RIGHT = FINALFIX2_RIGHT; LEFT = FINALFIX2v2_LEFT). ΔGUI = GUI − FINALFIX (GUI sampling fix, both eyes);",
     "Δframe = FIX2 − GUI (RIGHT: the right-eye frame fix; LEFT: the 1-frame half-frame-window index fix). n = trials or subject-eyes as in FINALFIX.", ""]
for an, me in (("onset", "excess_0_2s_px"), ("rest_control", "LRasym_stim_minus_null_px"), ("rest_control", "localRMS_stim_minus_null_px")):
    for meth in ("gradient", "intensity", "loggrad"):
        L += ["## %s / %s / %s" % (an, me, meth), "", "| eye | condition | model | n F/G/X | FINALFIX | GUI | FIX2 | ΔGUI | Δframe | sig. change |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["analysis"] == an and r["measure"] == me and r["method"] == meth:
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["eye"], r["cond"], r["model"], "%s/%s/%s" % (r["FINALFIX_n"], r["GUI_n"], r["FIX2_n"]),
                         cell(r, "FINALFIX"), cell(r, "GUI"), cell(r, "FIX2"), f3(r["d_gui"]), f3(r["d_frame"]), r["sig_changes"]))
        L.append("")
open(X + "/EFFECTS_TABLE.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
# summary
P = []
for eye in ("LEFT", "RIGHT"):
    for meth in ("gradient", "intensity", "loggrad"):
        g = np.array([r["d_gui"] for r in rows if r["eye"] == eye and r["method"] == meth and np.isfinite(r["d_gui"])])
        f = np.array([r["d_frame"] for r in rows if r["eye"] == eye and r["method"] == meth and np.isfinite(r["d_frame"])])
        P.append("| %s | %s | %d | %.3f | %.3f | %.3f | %.3f |" % (eye, meth, len(g), np.median(np.abs(g)), np.max(np.abs(g)), np.median(np.abs(f)) if len(f) else np.nan, np.max(np.abs(f)) if len(f) else np.nan))
print("| eye | method | cells | ΔGUI median abs | ΔGUI max abs | Δframe median abs | Δframe max abs |\n|---|---|---|---|---|---|---|\n" + "\n".join(P))
print("\nSignificance changes:")
for r in rows:
    if r["sig_changes"]: print("- %s %s %s %s %s %s: FINALFIX %s | GUI %s | FIX2 %s (%s)" % (r["eye"], r["method"], r["analysis"], r["measure"].split("_")[0], r["cond"], r["model"], cell(r, "FINALFIX"), cell(r, "GUI"), cell(r, "FIX2"), r["sig_changes"]))
print("\nn changes:", sum(1 for r in rows if r["n_change"]), [("%s %s %s %s %s" % (r["eye"], r["method"], r["analysis"], r["cond"], r["model"]), r["n_change"]) for r in rows if r["n_change"]][:30])
