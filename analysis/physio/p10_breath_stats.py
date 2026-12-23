"""p10: group statistics and figures for the breathing section (PRESPEC_BREATHING.md) + the MAP-baseline tables.
usage: python -I p10_breath_stats.py -> PHYSIO/breathing_out.md, PHYSIO/map_baseline_table.csv, fig/FB*.png"""
import sys, os, glob, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.stats as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import OUT, FINALFIX, LABELS, trial_windows
from statsmodels.stats.multitest import multipletests


def onesample(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 3: return dict(n=n, mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    m = x.mean(); se = x.std(ddof=1) / np.sqrt(n); tq = st.t.ppf(0.975, n - 1)
    return dict(n=n, mean=m, lo=m - tq * se, hi=m + tq * se, p=st.ttest_1samp(x, 0).pvalue)


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); m = np.isfinite(p)
    if m.any(): q[m] = multipletests(p[m], method='fdr_bh')[1]
    return q


def fmt(r, d=2):
    return "%+.*f [%+.*f, %+.*f]" % (d, r['mean'], d, r['lo'], d, r['hi']) if np.isfinite(r['mean']) else "n/a"
warnings.filterwarnings("ignore")
L = []
def P(s=""): L.append(s); print(s)
FIG = os.path.join(OUT, "fig")


def rayleigh(ang):
    ang = np.asarray(ang); n = len(ang); R = np.abs(np.mean(np.exp(1j * ang))); z = n * R ** 2
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n))
    return R, float(np.angle(np.mean(np.exp(1j * ang)))), float(min(1, p))


def stouffer(p):
    z = st.norm.isf(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)); Z = z.sum() / np.sqrt(len(z)); return Z, st.norm.sf(Z)


# ======================= MAP baseline clarification =======================
TR = pd.read_csv(os.path.join(OUT, "trials.csv")); BL = pd.read_csv(os.path.join(OUT, "baseline_blocks.csv"))
rows = []
for s in TR.subject.unique():
    T = trial_windows(s); bmap = BL[(BL.subject == s) & (BL.block == 'Start Baseline')]['map']
    for c, t in T.items():
        r = TR[(TR.subject == s) & (TR.cond == c)].iloc[0]
        rows.append(dict(subject=s, cond=c, record=t['record'], label_s=t['label'], on_s=t['on'], on_imputed=t['on_imputed'],
                         protocol_rest_s=t['on'] - t['label'], rest_window="%.1f-%.1f" % (t['on'] - 15, t['on'] - 1),
                         rest_inside_protocol_rest=bool(t['on'] - 15 >= t['label'] - 1e-6), map_rest=r.map_rest, map_stim=r.map_stim,
                         d_map=r.d_map, map_startbaseline=float(bmap.iloc[0]) if len(bmap) else np.nan,
                         d_map_vs_startbaseline=r.map_stim - float(bmap.iloc[0]) if len(bmap) else np.nan))
MB = pd.DataFrame(rows); MB.to_csv(os.path.join(OUT, "map_baseline_table.csv"), index=False)
P("## MAP baseline check\n")
P("Rest window inside the protocol's own pre-stimulus rest (label .. Start Stimulus): %d of %d trials. Protocol rest length: median %.1f s (range %.1f-%.1f)."
  % (MB.rest_inside_protocol_rest.sum(), len(MB), MB.protocol_rest_s.median(), MB.protocol_rest_s.min(), MB.protocol_rest_s.max()))
bad = MB[~MB.rest_inside_protocol_rest]
P("Trials whose rest window starts before the block label:\n"); P(bad[['subject', 'cond', 'label_s', 'on_s', 'on_imputed', 'protocol_rest_s', 'rest_window']].to_markdown(index=False))
P("\nPer-condition MAP response (mmHg), two baselines:\n")
P("| condition | n | MAP rest (on-15..on-1) | MAP stimulus | dMAP vs rest window [95 % CI], p | dMAP vs 300-s Start Baseline [95 % CI], p |"); P("|---|---|---|---|---|---|")
for c in LABELS:
    d = MB[MB.cond == c]; r1 = onesample(d.d_map); r2 = onesample(d.d_map_vs_startbaseline)
    P("| %s | %d | %.1f | %.1f | %s, %.3f | %s, %.3f |" % (c, r1['n'], d.map_rest.mean(), d.map_stim.mean(), fmt(r1), r1['p'], fmt(r2), r2['p']))
P("\nPer session and condition, dMAP vs rest window (mmHg):\n")
P(MB.pivot_table(index='subject', columns='cond', values='d_map')[LABELS].round(1).to_markdown())

# ======================= B0 =======================
J = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "breathing", "*.json")))}
P("\n## B0: respiration estimators\n")
P("| session | reference (phase) | agreement compared with | breathing rate Hz (/min) [IQR Hz] | windows | RSA | SBP | PP | video cy | video cx | video eye dy | video lid |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
EST = ['RSA', 'SBP', 'PP', 'vid_cy', 'vid_cx', 'vid_eyedy', 'vid_lid']
agg = {k: [] for k in EST}
for s, d in J.items():
    cells = []
    for k in EST:
        a = d['agreement'].get(k); co = d['coherence_vs_' + d['agreement_vs']].get(k)
        if a is None or k == d['agreement_vs']: cells.append("ref" if k == d['agreement_vs'] else "-"); continue
        cells.append("%.0f %% / %.3f / C %.2f" % (100 * a['within_003'], a['med_absdiff'], co['coh'] if co else np.nan))
        agg[k].append((a['within_003'], a['med_absdiff'], co['coh'] if co else np.nan, co['bias_1_over_n'] if co else np.nan))
    iq = d['rate_iqr_hz'] or [np.nan, np.nan]
    P("| %s | %s | %s | %.3f (%.1f) [%.3f-%.3f] | %d | %s |" % (s, d['ref'], d['agreement_vs'], d['rate_hz'], d['rate_bpm'], iq[0], iq[1],
      sum(v['n_win'] for v in d['agreement'].values()) // max(len(d['agreement']), 1), " | ".join(cells)))
P("\nCells: %% of 30-s windows within +-0.03 Hz of the comparator / median |delta f| (Hz) / respiratory-band coherence with the comparator "
  "(30-s segments; chance level ~ 1/n_segments, 0.01-0.05 here).\n")
P("| estimator | sessions | mean % within 0.03 Hz | median abs. delta f | mean coherence |"); P("|---|---|---|---|---|")
for k, v in agg.items():
    if not v: continue
    v = np.array(v); P("| %s | %d | %.0f | %.3f | %.2f |" % (k, len(v), 100 * np.nanmean(v[:, 0]), np.nanmedian(v[:, 1]), np.nanmean(v[:, 2])))
P("\nPolarity (RSA rule) and the independent Deep-Breath check (oriented reference change in on+1..+4 vs on-4..on, in SD; "
  "positive = agrees that the reference rises in inspiration):\n")
P("| session | ref | corr(ref, HR) at lag | lag s | flipped | Deep-Breath check (SD) |"); P("|---|---|---|---|---|---|")
for s, d in J.items():
    P("| %s | %s | %+.2f | %.1f | %s | %+.2f |" % (s, d['ref'], d['polarity']['corr_ref_hr'], d['polarity']['lag_s'], d['polarity']['flipped'],
      d.get('deepbreath_polarity', {}).get('delta_sd', np.nan)))

# ======================= B-a =======================
def lockfamily(JJ, title):
    P("\n## B-a: respiratory-phase-locked pupil SIZE, normal breathing (%s)\n" % title)
    P("| session | normal breathing min (phase valid) | pupil amp % (p) | pupil Insp-Exp % (p) | pupil pref. phase rad | HR amp bpm (p) | SBP amp mmHg (p) |"); P("|---|---|---|---|---|---|---|")
    ie, ph, pa = [], [], []
    for s, d in JJ.items():
        lp = d['lock']['pupil']; lh = d['lock']['HR']; ls = d['lock']['SBP']
        P("| %s | %.1f (%.1f) | %.3f (%.3f) | %+.3f (%.3f) | %+.2f | %.2f (%.3f) | %.2f (%.3f) |" % (s, d['normal_min'], d['phase_valid_min'], lp['amp'], lp['p_amp'], lp['ie'], lp['p_ie'],
          lp['phase'], lh['amp'], lh['p_amp'], ls['amp'], ls['p_amp']))
        ie.append(lp['ie']); ph.append(lp['phase']); pa.append(lp['p_amp'])
    r1 = onesample(ie); R, mu, p2 = rayleigh(ph); Z, p3 = stouffer(pa); q = bh([r1['p'], p2, p3])
    P("\nGroup (family B-a, BH over 3): Insp-Exp %s %%, t p = %.3f, q = %.3f; preferred-phase consistency Rayleigh R = %.2f (mean %.2f rad), p = %.3f, q = %.3f; "
      "amplitude Stouffer z = %.2f, p = %.3f, q = %.3f." % (fmt(r1, 3), r1['p'], q[0], R, mu, p2, q[1], Z, p3, q[2]))
    for k in ('HR', 'SBP'):
        Zk, pk = stouffer([d['lock'][k]['p_amp'] for d in JJ.values()]); Rk, muk, prk = rayleigh([d['lock'][k]['phase'] for d in JJ.values()])
        P("Positive control %s: Stouffer z = %.2f (p = %.2g), %d/%d sessions p < .05; phase Rayleigh R = %.2f, p = %.3f." % (k, Zk, pk, sum(d['lock'][k]['p_amp'] < 0.05 for d in JJ.values()), len(JJ), Rk, prk))
    return ie
lockfamily(J, "reference EDR, PP for KC/ML (pre-declared)")
JH = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "breathing_refHR", "*.json")))}
if JH: lockfamily(JH, "SENSITIVITY: reference = RSA (band-passed HR) for every session")

# ======================= B-b =======================
P("\n## B-b: Deep Breath and slow breathing as respiratory stimuli\n")
EV = np.load(os.path.join(OUT, "evlocked.npy"), allow_pickle=True).item(); g = EV['grid']
PU = pd.read_csv(os.path.join(FINALFIX, "FINALFIX_LEFT/R_gradient_gated/conditions_all.csv"))
rows = []
for s, d in J.items():
    if 'Deep Breath' not in EV['ev'].get(s, {}): continue
    e = EV['ev'][s]['Deep Breath']; off = e['off']
    sm = lambda y: pd.Series(y).rolling(10, center=True, min_periods=8).mean().values
    m_in = (g >= 0) & (g <= off); m_af = (g > off) & (g <= off + 15)
    r = dict(subject=s, map_fall=np.nanmin(sm(e['map'])[m_in]), hr_fall=np.nanmin(sm(e['hr'])[m_in]),
             map_rebound=np.nanmax(sm(e['map'])[m_af]), hr_reflex=np.nanmin(sm(e['hr'])[m_af]))
    pp = PU[(PU.subject == s) & (PU.cond == 'Deep Breath')]['dSize_pct']; r['dSize_pct'] = float(pp.iloc[0]) if len(pp) else np.nan
    rows.append(r)
DB = pd.DataFrame(rows); DB.to_csv(os.path.join(OUT, "breathing", "deepbreath_table.csv"), index=False)
P(DB.round(2).to_markdown(index=False))
ps = []; res = []
for k, lab in (('map_fall', 'MAP fall during'), ('hr_fall', 'HR fall during'), ('map_rebound', 'MAP rebound after release'), ('hr_reflex', 'HR reflex fall after release')):
    m = DB[[k, 'dSize_pct']].dropna(); rho, p = st.spearmanr(m[k], m['dSize_pct']); ps.append(p); res.append((lab, rho, p, len(m)))
q = bh(ps)
P("\nSpearman, pupil dSize (Deep Breath, FINALFIX) vs physiology across sessions (BH over 4):\n")
for (lab, rho, p, n), qq in zip(res, q): P("- %s: rho = %+.2f, p = %.3f, q = %.3f (n = %d)" % (lab, rho, p, qq, n))
P("\nGroup event means (5-s smoothed peaks): MAP fall %s, HR fall %s, MAP rebound %s, HR reflex %s." % tuple(fmt(onesample(DB[k])) for k in ('map_fall', 'hr_fall', 'map_rebound', 'hr_reflex')))
P("\nSlow breathing (0.07-0.13 Hz):\n")
SB = pd.DataFrame([dict(subject=s, **{k: v for k, v in d['slowbreathing'].items() if not isinstance(v, list)}) for s, d in J.items()])
P(SB.round(3).to_markdown(index=False))
r1 = onesample(SB['ln_pow_ratio'].dropna()) if 'ln_pow_ratio' in SB else None
R1, mu1, p1 = rayleigh(np.radians(SB['lag_deg_SBP'].dropna())); R2, mu2, p2 = rayleigh(np.radians(SB['lag_deg_RSA'].dropna()))
q = bh([r1['p'], p1, p2])
P("\nPupil 0.1-Hz power, slow breathing vs baseline: ln ratio %s, p = %.3f, q = %.3f (n = %d). Pupil phase re SBP: Rayleigh R = %.2f, mean %+.0f deg, p = %.3f, q = %.3f; "
  "re RR: R = %.2f, mean %+.0f deg, p = %.3f, q = %.3f. Coherence median: SBP %.2f, RR %.2f."
  % (fmt(r1), r1['p'], q[0], r1['n'], R1, np.degrees(mu1), p1, q[1], R2, np.degrees(mu2), p2, q[2], SB.coh_SBP.median(), SB.coh_RSA.median()))

# ======================= B-c =======================
SH = pd.read_csv(os.path.join(OUT, "breathing", "shape_lock.csv"))
P("\n## B-c: respiratory-phase-locked SHAPE (k >= 2, rest windows) - EXPLORATORY\n")
P(SH.round(3).to_markdown(index=False))
fam = ['p_k2c', 'p_k2s', 'p_k3c', 'p_k3s', 'p_M']; Zs = [stouffer(SH[c]) for c in fam]; q = bh([z[1] for z in Zs])
P("\n| measure | mean amplitude (% radius) | sessions p < .05 | Stouffer z | p | BH q |"); P("|---|---|---|---|---|---|")
for c, (Z, p), qq in zip(fam, Zs, q):
    a = SH[c[2:] + '_amp_pct'].mean() if c != 'p_M' else SH['M_pct'].mean()
    P("| %s | %.3f | %d/%d | %.2f | %.4f | %.4f |" % (c[2:], a, (SH[c] < .05).sum(), len(SH), Z, p, qq))
Zs_, ps_ = stouffer(SH.p_size); P("\nReference (not in family): frame mean radius, mean amplitude %.2f %%, %d/%d p < .05, Stouffer z = %.2f, p = %.4f." % (SH.size_amp_pct.mean(), (SH.p_size < .05).sum(), len(SH), Zs_, ps_))
Zx, px = stouffer(SH[SH.subject != 'ML_070222'].p_M); P("Without ML: M Stouffer z = %.2f, p = %.4f." % (Zx, px))
open(os.path.join(OUT, "breathing_out.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

# ======================= figures =======================
cen = -np.pi + np.pi / 12 + np.arange(12) * np.pi / 6
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for j, k in enumerate(('pupil', 'HR', 'SBP')):
    H = []
    for s, d in J.items():
        h = np.array(d['lock'][k]['hist']); h = h - h.mean(); H.append(h)
        lo = np.array(d['lock'][k]['null_hist_lo']); hi = np.array(d['lock'][k]['null_hist_hi'])
        ax[j].plot(cen, h, '-', color='C3' if d['lock'][k]['p_amp'] < 0.05 else '0.7', lw=0.8)
    H = np.array(H); ax[j].plot(cen, H.mean(0), 'k-o', lw=2, label='mean of sessions')
    ax[j].axvline(0, color='g'); ax[j].axhline(0, color='k', lw=0.5)
    ax[j].set_title("%s vs respiratory phase (red = session p < .05 vs circular-shift null)" % k, fontsize=9)
    ax[j].set_xlabel("phase (rad): < 0 inspiration, > 0 expiration (RSA-referenced)"); ax[j].set_ylabel({'pupil': '% size (bin mean - session mean)', 'HR': 'bpm', 'SBP': 'mmHg'}[k])
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "FB1_phase_locking.png"), dpi=90); plt.close(fig)

gl = np.arange(-20, 45.01, 0.5)
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
for k, col, lab in (('pupil', 'k', 'pupil size (%, calib pass, 1-s median)'), ('SBP', 'C0', 'SBP (mmHg)'), ('HR', 'C3', 'HR (bpm)')):
    Y = np.array([d['deepbreath_ev'][k] for d in J.values() if d['deepbreath_ev']], float)
    i = ['pupil', 'SBP', 'HR'].index(k)
    for y in Y: ax[i].plot(gl, y, color='0.75', lw=0.6)
    ax[i].plot(gl, np.nanmean(Y, 0), col, lw=2); ax[i].axvline(0, color='k', lw=0.6); ax[i].axhline(0, color='k', lw=0.4)
    ax[i].axvline(np.median([d['deepbreath_ev']['off'] for d in J.values() if d['deepbreath_ev']]), color='k', ls='--', lw=0.6)
    ax[i].set_title("Deep Breath: " + lab, fontsize=9); ax[i].set_xlabel("s from stimulus on (deep inspiration + hold)")
ax[0].set_ylim(-30, 40); ax[1].set_ylim(-40, 40); ax[2].set_ylim(-25, 25)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "FB2_deepbreath_pupil_bp_hr.png"), dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(len(SH)); w = 0.15
for i, c in enumerate(['k2c', 'k2s', 'k3c', 'k3s']):
    ax[0].bar(x + (i - 1.5) * w, SH[c + '_amp_pct'], w, label=c, color='C%d' % i, edgecolor=['k' if p < .05 else 'none' for p in SH['p_' + c]])
ax[0].set_xticks(x); ax[0].set_xticklabels(SH.subject, rotation=45, ha='right', fontsize=8); ax[0].set_ylabel("respiratory modulation (% radius)")
ax[0].legend(fontsize=8); ax[0].set_title("k>=2 shape locked to breathing (black edge = p < .05 vs null)", fontsize=9)
ax[1].bar(x, SH.M_pct, color=['C3' if p < .05 else '0.6' for p in SH.p_M]); ax[1].set_xticks(x); ax[1].set_xticklabels(SH.subject, rotation=45, ha='right', fontsize=8)
ax[1].set_ylabel("M (% radius)"); ax[1].set_title("scalar M (red = p < .05)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "FB3_shape_phase_locking.png"), dpi=90); plt.close(fig)
print("done")
