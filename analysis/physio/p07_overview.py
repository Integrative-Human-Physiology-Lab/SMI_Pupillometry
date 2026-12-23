"""p07: per-session overview figure (beat-to-beat HR, SBP / DBP / MAP across the stimulus record, trials shaded) and the
leave-one-session-out robustness of family C1 (dSize ~ dMAP + condition).
usage: python -I p07_overview.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, warnings
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import OUT, FINALFIX, SUBJECTS, trial_windows
from p03_trials import load
warnings.filterwarnings("ignore")

subs = [s for s in SUBJECTS if os.path.exists(os.path.join(OUT, "beats", s + "_summary.json"))]
fig, ax = plt.subplots(len(subs), 1, figsize=(20, 2.6 * len(subs)))
for i, s in enumerate(subs):
    T = trial_windows(s); recs = sorted(set(t['record'] for t in T.values()))
    A = ax[i]; B2 = A.twinx(); off = 0; ticks = []
    for rec in recs:
        D = load(s, rec); tr = [(c, t) for c, t in T.items() if t['record'] == rec]
        a = min(t['on'] for _, t in tr) - 60; b = max(t['off'] for _, t in tr) + 60
        m = (D['bp_t'] >= a) & (D['bp_t'] <= b)
        A.plot(D['bp_t'][m] - a + off, D['sbp'][m], 'r.', ms=1.2); A.plot(D['bp_t'][m] - a + off, D['dbp'][m], 'b.', ms=1.2)
        A.plot(D['bp_t'][m] - a + off, D['map'][m], '.', color='purple', ms=1.0)
        m = (D['rr_t'] >= a) & (D['rr_t'] <= b); B2.plot(D['rr_t'][m] - a + off, D['hr'][m], 'k-', lw=0.5)
        for c, t in tr:
            A.axvspan(t['on'] - a + off, t['off'] - a + off, color='orange', alpha=0.25)
            A.axvspan(t['on'] - 15 - a + off, t['on'] - 1 - a + off, color='green', alpha=0.12)
            A.text(t['on'] - a + off, 1.01, c, transform=A.get_xaxis_transform(), fontsize=7)
        A.axvline(off, color='grey', lw=1); off += b - a
    A.set_ylabel("%s\nmmHg (SBP red, MAP purple, DBP blue)" % s, fontsize=8); B2.set_ylabel("HR (bpm, black)", fontsize=8)
    A.set_ylim(40, 220); B2.set_ylim(40, 140)
ax[-1].set_xlabel("s (stimulus records concatenated; grey line = record boundary); orange = stimulus, green = rest window")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig", "F4_session_overview_BP_HR.png"), dpi=80); plt.close(fig)

# leave-one-session-out for C1
TR = pd.read_csv(os.path.join(OUT, "trials.csv"))
P = pd.read_csv(os.path.join(FINALFIX, "FINALFIX_LEFT/R_gradient_gated/conditions_all.csv"))[['subject', 'cond', 'dSize_pct']]
J = TR.merge(P, on=['subject', 'cond']); J = J[~J.cond.str.contains('Pupil')].dropna(subset=['d_map', 'dSize_pct'])
J['x'] = (J.d_map - J.d_map.mean()) / J.d_map.std()
out = []
for s in [None] + sorted(J.subject.unique()):
    d = J if s is None else J[J.subject != s]
    m = smf.mixedlm("dSize_pct ~ x + C(cond)", d, groups=d['subject']).fit(reml=True)
    out.append("%-12s beta %+.2f  p %.4f  n %d" % (s or "all", m.params['x'], m.pvalues['x'], len(d)))
for c in sorted(J.cond.unique()):
    d = J[J.cond != c]; m = smf.mixedlm("dSize_pct ~ x + C(cond)", d, groups=d['subject']).fit(reml=True)
    out.append("drop %-10s beta %+.2f  p %.4f  n %d" % (c, m.params['x'], m.pvalues['x'], len(d)))
# without the most extreme |dMAP| trial
k = J.d_map.abs().idxmax(); d = J.drop(k); m = smf.mixedlm("dSize_pct ~ x + C(cond)", d, groups=d['subject']).fit(reml=True)
out.append("drop extreme dMAP trial (%s %s %.1f): beta %+.2f p %.4f" % (J.loc[k, 'subject'], J.loc[k, 'cond'], J.loc[k, 'd_map'], m.params['x'], m.pvalues['x']))
open(os.path.join(OUT, "familyC1_loo.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
