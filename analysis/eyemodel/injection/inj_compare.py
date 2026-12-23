"""INJECTION step 4: the reported effects (FINALFIX models/lidcov_effects.csv: no-lid = s82/'before', and + lid + blink)
against the measured detection limits.
For every reported cell: SE = CI half-width / t(.975, n-1); MDE80 = (t(.975, n-1) + t(.80, n-1)) x SE (the effect the
model detects with 80 % power at that cell's own n and between-subject spread, in the measure's own units).
The injection supplies, per eye x method (L Pupil effect runs, paired increments vs E_zero, mean over subjects):
  response per px of a 45-deg sector pull (onset: On_sec90_A; rest: St_sec135_A; slope through 0 over A = 0.5..2 (onset
  up to 8)), and the negative-control responses (2 px size, 2 px translation in the stimulus window).
-> pull equivalent of the reported mean and of the MDE80 (px of true local boundary pull needed), and the verdict:
  ABOVE   = p < .05 and |mean| >= MDE80
  NEAR    = p < .05 but |mean| < MDE80 (significant, but below the 80 %-power limit: fragile at this n), or .05 <= p < .10
  BELOW   = p >= .10
usage: python inj_compare.py  -> compare.md, compare.csv"""
import csv, numpy as np, pandas as pd
from scipy import stats as st
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"
E = pd.read_csv("D:/Komisaruk_Lab/Iris Study/FINALFIX/models/lidcov_effects.csv")
X = pd.read_csv(I + "/effect_results.csv")
def slope(eye, meth, meas, variant, prefix, amps):
    pts = []
    for A in amps:
        n = ("%g" % A).replace(".", "p"); z = X[(X.eye == eye) & (X.method == meth) & (X.measure == meas) & (X.variant == variant) & (X.config == "%s_%s" % (prefix, n))]
        if len(z) and np.isfinite(z.inc_mean.iloc[0]): pts.append((A, z.inc_mean.iloc[0]))
    if len(pts) < 2: return np.nan
    a, y = np.array(pts).T; return float(np.sum(a * y) / np.sum(a * a))
def ctrl(eye, meth, meas, variant, cfg):
    z = X[(X.eye == eye) & (X.method == meth) & (X.measure == meas) & (X.variant == variant) & (X.config == cfg)]
    return float(z.inc_mean.iloc[0]) if len(z) else np.nan
rows = []
MM = {("onset", "excess_0_2s_px"): ("onset", "On_sec90", (0.5, 1, 2, 4, 8)), ("rest_control", "LRasym_stim_minus_null_px"): ("LRasym", "St_sec135", (0.5, 1, 2)),
      ("rest_control", "localRMS_stim_minus_null_px"): ("localRMS", "St_sec135", (0.5, 1, 2))}
for _, r in E.iterrows():
    if r.model not in ("s82", "before", "+lid+blink") or (r.analysis, r.measure) not in MM: continue
    if not np.isfinite(r["mean"]) or r.n < 3: continue
    meas, pref, amps = MM[(r.analysis, r.measure)]
    t = st.t.ppf(.975, r.n - 1); se = (r.hi - r.lo) / (2 * t); mde = (t + st.t.ppf(.80, r.n - 1)) * se
    g = slope(r.eye, r.method, meas, "orig", pref, amps)
    cs = ctrl(r.eye, r.method, meas, "orig", "St_scale_2"); ct = ctrl(r.eye, r.method, meas, "orig", "St_trans0_2")
    p = r.p
    verdict = "ABOVE" if (p < .05 and abs(r["mean"]) >= mde) else "NEAR" if (p < .10) else "BELOW"
    rows.append(dict(analysis=r.analysis, measure=meas, eye=r.eye, method=r.method, cond=r.cond, model="no lid" if r.model in ("s82", "before") else "+ lid + blink",
                     n=int(r.n), mean=r["mean"], lo=r.lo, hi=r.hi, p=p, se=se, mde80=mde, resp_per_px=g,
                     pull_equiv=r["mean"] / g if g and np.isfinite(g) and abs(g) > 1e-3 else np.nan, mde_pull_equiv=mde / abs(g) if g and np.isfinite(g) and abs(g) > 1e-3 else np.nan,
                     size2=cs, trans2=ct, verdict=verdict))
C = pd.DataFrame(rows); C.to_csv(I + "/compare.csv", index=False)
OUT = []
def P(s=""): OUT.append(s)
P("| effect | eye | condition | method | model | n | reported mean [95% CI] p | MDE80 | |mean| / MDE80 | injected 2-px pure size / pure translation in the stimulus window: change of this measure (L Pupil runs) | verdict |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in C.sort_values(["measure", "eye", "cond", "method", "model"]).iterrows():
    if not (r.p < .10): continue
    P("| %s | %s | %s | %s | %s | %d | %+.2f [%+.2f, %+.2f] p=%.3f | %.2f | %.2f | %+.2f / %+.2f | **%s** |" % (
        r.measure, r.eye[0], r.cond, r.method, r.model, r.n, r["mean"], r.lo, r.hi, r.p, r.mde80, abs(r["mean"]) / r.mde80, r.size2, r.trans2, r.verdict))
P("\nCounts over all reported cells (no-lid and + lid + blink, 3 methods x 2 eyes):\n")
P("| measure | cells | ABOVE | NEAR | BELOW | median MDE80 px |"); P("|---|---|---|---|---|---|")
for me in ("onset", "LRasym", "localRMS"):
    z = C[C.measure == me]
    P("| %s | %d | %d | %d | %d | %.2f |" % (me, len(z), (z.verdict == "ABOVE").sum(), (z.verdict == "NEAR").sum(), (z.verdict == "BELOW").sum(), z.mde80.median()))
open(I + "/compare.md", "w").write("\n".join(OUT) + "\n"); print("\n".join(OUT))
