"""RIGHT_EYE_FIX step 8: s57 condition statistics (stats_all.txt: dSize_pct, localRMS-rel, LRasym x 9 conditions, across subjects)
FINALFIX -> GUI (corrected GUI, v1 index) -> FIX2 (v2 index), both eyes, gradient (s90) and log-gradient (s91).
-> FINALFIX/RIGHT_EYE_FIX/S57_TABLE.md; prints the rows whose p crosses .05 and the largest changes."""
import os, numpy as np
F = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; X = F + "/RIGHT_EYE_FIX"
SETS = {"gradient": {"FINALFIX": "FINALFIX_%s/R_gradient_gated", "GUI": {"LEFT": "FINALFIX2_LEFT", "RIGHT": "FINALFIX2_RIGHT_v1index"}, "FIX2": {"LEFT": "FINALFIX2v2_LEFT", "RIGHT": "FINALFIX2_RIGHT"}, "sub": "R_gradient_gated"},
        "loggrad": {"FINALFIX": "LOGGRADFIX_%s/R_loggrad_gated", "GUI": {"LEFT": "LOGGRADFIX2_LEFT", "RIGHT": "LOGGRADFIX2_RIGHT_v1derived"}, "FIX2": {"LEFT": "LOGGRADFIX2v2_LEFT", "RIGHT": "LOGGRADFIX2_RIGHT"}, "sub": "R_loggrad_gated"}}
def rd(p):
    out = {}
    if not os.path.exists(p): return out
    for l in open(p):
        s = l.split()
        if len(s) < 7 or s[0] == "measure": continue
        try: out[(s[0], " ".join(s[1:-5]))] = (int(s[-5]), float(s[-4]), float(s[-2]))
        except ValueError: pass
    return out
L = ["# s57 condition statistics: FINALFIX -> GUI (corrected GUI, v1 index) -> FIX2 (v2 index) (RIGHT_EYE_FIX, 2026-12-23)", "",
     "n, mean, p(t) across subjects (stats_all.txt of each set). ΔGUI = GUI − FINALFIX, Δframe = FIX2 − GUI.", "",
     "| eye | method | measure | condition | FINALFIX | GUI | FIX2 | ΔGUI | Δframe | p crosses .05 |", "|---|---|---|---|---|---|---|---|---|---|"]
flips = []; big = []
for meth, S in SETS.items():
    for eye in ("LEFT", "RIGHT"):
        A = rd("%s/%s/stats_all.txt" % (F, S["FINALFIX"] % eye)); G = rd("%s/%s/%s/stats_all.txt" % (F, S["GUI"][eye], S["sub"])); B = rd("%s/%s/%s/stats_all.txt" % (F, S["FIX2"][eye], S["sub"]))
        for k in A:
            a, g, b = A.get(k), G.get(k), B.get(k)
            c = lambda v: "%d, %+.2f, %.4f" % v if v else "–"
            dg = g[1] - a[1] if g else np.nan; df = b[1] - g[1] if (g and b) else np.nan
            fl = []
            if g and (a[2] < .05) != (g[2] < .05): fl.append("GUI")
            if g and b and (g[2] < .05) != (b[2] < .05): fl.append("frame" if eye == "RIGHT" else "index")
            L.append("| %s | %s | %s | %s | %s | %s | %s | %+.2f | %+.2f | %s |" % (eye, meth, k[0], k[1], c(a), c(g), c(b), dg, df, ", ".join(fl)))
            if fl: flips.append("%s %s %s %s: FINALFIX %s | GUI %s | FIX2 %s (%s)" % (eye, meth, k[0], k[1], c(a), c(g), c(b), ", ".join(fl)))
            big.append((abs(df) if np.isfinite(df) else 0, "%s %s %s %s Δframe %+.2f (GUI %s -> FIX2 %s)" % (eye, meth, k[0], k[1], df, c(g), c(b))))
open(X + "/S57_TABLE.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("p crosses .05:"); [print("-", f) for f in flips] if flips else print("- none")
print("largest |Δframe|:"); [print("-", s) for _, s in sorted(big, reverse=True)[:10]]
