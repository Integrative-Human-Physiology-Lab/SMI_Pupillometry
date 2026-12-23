"""p04: statistics and figures for PHYSIO/RESULTS.md (families A-E of PRESPEC.md).
usage: python -I p04_stats.py  -> PHYSIO/stats_out.md, PHYSIO/fig/*.png, PHYSIO/stats_*.csv"""
import sys, os, glob, json, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.stats as st
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import OUT, FINALFIX, LABELS
warnings.filterwarnings("ignore")
FIG = os.path.join(OUT, "fig"); os.makedirs(FIG, exist_ok=True)
LINES = []
def P(s=""): LINES.append(s); print(s)


def signflip(x):
    x = np.asarray(x); n = len(x)
    if n > 16:
        rng = np.random.default_rng(0); s = rng.choice([-1, 1], (20000, n))
    else:
        s = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = np.abs((s * x).mean(1)); return float((null >= abs(x.mean()) - 1e-12).mean())


def onesample(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 3: return dict(n=n, mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan, p_exact=np.nan, n_pos=np.nan)
    m = x.mean(); se = x.std(ddof=1) / np.sqrt(n); tq = st.t.ppf(0.975, n - 1)
    return dict(n=n, mean=m, lo=m - tq * se, hi=m + tq * se, p=st.ttest_1samp(x, 0).pvalue, p_exact=signflip(x), n_pos=int((x > 0).sum()))


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); m = np.isfinite(p)
    if m.any(): q[m] = multipletests(p[m], method='fdr_bh')[1]
    return q


def fmt(r, d=2):
    return "%+.*f [%+.*f, %+.*f]" % (d, r['mean'], d, r['lo'], d, r['hi']) if np.isfinite(r['mean']) else "n/a"


TR = pd.read_csv(os.path.join(OUT, "trials.csv"))
TR['session'] = TR['subject']; TR['person'] = TR['subject'].replace({'BN_071622': 'BN_070622'})
VIDEO = sorted(s for s in TR.subject.unique() if s != 'ON_071622_noeyes')

# ---------------- Family A ----------------
P("## Family A: manipulation check (stim on..off minus rest on-15..on-1; one trial per session)\n")
A = []
for c in LABELS:
    d = TR[TR.cond == c]
    for k, lab in (('d_hr', 'dHR (bpm)'), ('d_sbp', 'dSBP (mmHg)'), ('d_map', 'dMAP (mmHg)')):
        r = onesample(d[k]); r.update(cond=c, measure=lab); A.append(r)
    r = onesample(d['d_hrrange']); r.update(cond=c, measure='dHR range (bpm)')
    if c == 'Deep Breath': A.append(r)
A = pd.DataFrame(A); A['q_BH'] = bh(A.p); A.to_csv(os.path.join(OUT, "stats_familyA.csv"), index=False)
P("| condition | measure | n | mean [95 % CI] | t p | exact p | n>0 | BH q |"); P("|---|---|---|---|---|---|---|---|")
for _, r in A.iterrows():
    P("| %s | %s | %d | %s | %.3f | %.3f | %d/%d | %.3f |" % (r.cond, r.measure, r.n, fmt(r), r.p, r.p_exact, r.n_pos, r.n, r.q_BH))
P("\nSensitivity (same tests): (i) the 9 video sessions only, (ii) BN sessions averaged into one person (n = 9 persons):\n")
P("| condition | measure | video-only mean, p | per-person mean, p |"); P("|---|---|---|---|")
for c in LABELS:
    d = TR[TR.cond == c]
    for k, lab in (('d_hr', 'dHR'), ('d_map', 'dMAP')):
        r1 = onesample(d[d.subject.isin(VIDEO)][k]); r2 = onesample(d.groupby('person')[k].mean())
        P("| %s | %s | %+.2f, p = %.3f | %+.2f, p = %.3f |" % (c, lab, r1['mean'], r1['p'], r2['mean'], r2['p']))

P("\n### Per session (dHR bpm / dSBP mmHg / dMAP mmHg)\n")
piv = TR.pivot_table(index='subject', columns='cond', values=['d_hr', 'd_sbp', 'd_map'], dropna=False)
P("| session | " + " | ".join(LABELS) + " |"); P("|---|" + "---|" * len(LABELS))
for s in piv.index:
    cells = []
    for c in LABELS:
        try: cells.append("%+.1f / %+.1f / %+.1f" % (piv.loc[s, ('d_hr', c)], piv.loc[s, ('d_sbp', c)], piv.loc[s, ('d_map', c)]))
        except KeyError: cells.append("-")
    P("| %s | %s |" % (s, " | ".join(cells).replace("nan", "na")))

# ---------------- Family B ----------------
P("\n## Family B: secondary physiology (exploratory; BH over the whole family)\n")
B = []
for c in LABELS:
    d = TR[TR.cond == c]
    for k, lab in (('d_dbp', 'dDBP (mmHg)'), ('peakup_hr', 'peak 5-s HR rise (bpm)'), ('peakdown_hr', 'peak 5-s HR fall (bpm)'),
                   ('peakup_map', 'peak 5-s MAP rise'), ('peakdown_map', 'peak 5-s MAP fall'), ('d_rmssd', 'dRMSSD (ms, ultra-short)'),
                   ('d_lnhf', 'd ln HF (40 s)'), ('d_lnmayer_rr', 'd ln Mayer RR (40 s)'), ('d_lnmayer_sbp', 'd ln Mayer SBP (40 s)'),
                   ('d_resp_hz', 'd EDR resp. rate (Hz)'), ('d_brs', 'd BRS (ms/mmHg)')):
        r = onesample(d[k]); r.update(cond=c, measure=lab); B.append(r)
B = pd.DataFrame(B); B['q_BH'] = bh(B.p); B.to_csv(os.path.join(OUT, "stats_familyB.csv"), index=False)
P("Note: peak rise/fall are max/min of a 5-s running mean minus the rest mean; they are biased away from 0 by construction "
  "(compare with the light conditions as a reference), so only between-condition contrasts of them are meaningful.\n")
P("| condition | measure | n | mean [95 % CI] | t p | BH q |"); P("|---|---|---|---|---|---|")
for _, r in B.iterrows():
    P("| %s | %s | %d | %s | %.3f | %.3f |" % (r.cond, r.measure, r.n, fmt(r, 3 if 'Hz' in r.measure else 2), r.p, r.q_BH))
P("\nAdded after PRESPEC.md, before results were seen: peak 5-s changes relative to the same session's light trials "
  "(mean of R/L Pupil), which removes the max/min bias:\n")
P("| condition | HR rise - light | HR fall - light | MAP rise - light | MAP fall - light |"); P("|---|---|---|---|---|")
KK = ['peakup_hr', 'peakdown_hr', 'peakup_map', 'peakdown_map']
lt = TR[TR.cond.isin(['R Pupil', 'L Pupil'])].groupby('subject')[KK].mean()
for c in LABELS[2:]:
    j = TR[TR.cond == c].set_index('subject')[KK].join(lt, rsuffix='_l', how='inner'); cells = []
    for k in KK:
        r = onesample(j[k] - j[k + '_l']); cells.append("%s, p = %.3f" % (fmt(r), r['p']))
    P("| %s | %s |" % (c, " | ".join(cells)))

# ---------------- Slow breathing positive control ----------------
BL = pd.read_csv(os.path.join(OUT, "baseline_blocks.csv"))
P("\n## Spectral-chain positive control: Slow Breathing (0.1 Hz) vs Start Baseline (paired)\n")
w = BL.pivot_table(index='subject', columns='block', values=['hr', 'sbp', 'rmssd', 'lnlf_rr', 'lnhf_rr', 'lnlf_sbp', 'edr_peak_f', 'rr_peak_f', 'brs', 'brs_n', 'dur'])
P("| measure | baseline mean | slow breathing mean | paired diff [95 % CI] | p | n |"); P("|---|---|---|---|---|---|")
for k in ('hr', 'sbp', 'rmssd', 'lnlf_rr', 'lnhf_rr', 'lnlf_sbp', 'rr_peak_f', 'edr_peak_f', 'brs'):
    try:
        a = w[(k, 'Start Baseline')]; b = w[(k, 'Slow Breathing')]
    except KeyError: continue
    m = a.notna() & b.notna(); r = onesample((b - a)[m])
    P("| %s | %.3f | %.3f | %s | %.4f | %d |" % (k, a[m].mean(), b[m].mean(), fmt(r, 3), r['p'], r['n']))
P("\nPer session baseline block values:\n"); P(BL.round(3).to_markdown(index=False))

# ---------------- Family C: pupil size vs physiology ----------------
P("\n## Family C: pupil SIZE vs physiological response (7 non-light conditions)\n")
def pupil_table(path):
    d = pd.read_csv(path); return d[['subject', 'cond', 'dSize_pct']]
PUP = {'L grad': os.path.join(FINALFIX, "FINALFIX_LEFT/R_gradient_gated/conditions_all.csv"),
       'L int': os.path.join(FINALFIX, "FINALFIX_LEFT/R_intensity_gated/conditions_all.csv"),
       'R grad': os.path.join(FINALFIX, "FINALFIX_RIGHT/R_gradient_gated/conditions_all.csv")}
NL = [c for c in LABELS if 'Pupil' not in c]
def zs(x): return (x - x.mean()) / x.std()
Crows = []
for tag, path in PUP.items():
    if not os.path.exists(path): P("(missing %s)" % path); continue
    J = TR.merge(pupil_table(path), on=['subject', 'cond'])
    J = J[J.cond.isin(NL)].dropna(subset=['dSize_pct'])
    for k in ('d_map', 'd_hr'):
        Jk = J.dropna(subset=[k]).copy(); Jk['x'] = zs(Jk[k])
        for withcond in (True, False):
            f = "dSize_pct ~ x" + (" + C(cond)" if withcond else "")
            try:
                m = smf.mixedlm(f, Jk, groups=Jk['subject']).fit(reml=True)
                b, p, ci = m.params['x'], m.pvalues['x'], m.conf_int().loc['x'].values
            except Exception:
                b = p = np.nan; ci = [np.nan, np.nan]
            cc = Jk.copy()
            for col in ('dSize_pct', k): cc[col] = cc[col] - cc.groupby('subject')[col].transform('mean')
            if withcond:
                for col in ('dSize_pct', k): cc[col] = cc[col] - cc.groupby('cond')[col].transform('mean')
            rho, prho = st.spearmanr(cc['dSize_pct'], cc[k])
            Crows.append(dict(pupil=tag, physio=k, condition_term=withcond, n=len(Jk), n_sess=Jk.subject.nunique(),
                              beta_pct_per_SD=b, lo=ci[0], hi=ci[1], p=p, rho_centred=rho, p_rho=prho))
C = pd.DataFrame(Crows)
prim = (C.pupil == 'L grad'); C.loc[prim, 'q_BH'] = bh(C.loc[prim, 'p'])
C.to_csv(os.path.join(OUT, "stats_familyC.csv"), index=False)
P("Mixed model dSize_pct ~ z(physio) [+ condition] + (1|session). beta = % pupil-size change per SD of the physiological response. "
  "Family C = the 4 'L grad' rows (BH); 'L int' and 'R grad' are robustness checks.\n")
P("| pupil | physio | condition term | n trials (sessions) | beta [95 % CI] | p | BH q | Spearman rho (centred), p |"); P("|---|---|---|---|---|---|---|---|")
for _, r in C.iterrows():
    P("| %s | %s | %s | %d (%d) | %+.2f [%+.2f, %+.2f] | %.3f | %s | %+.2f, %.3f |" % (r.pupil, r.physio, 'yes' if r.condition_term else 'no', r.n, r.n_sess,
      r.beta_pct_per_SD, r.lo, r.hi, r.p, ("%.3f" % r.q_BH) if np.isfinite(r.get('q_BH', np.nan)) else "-", r.rho_centred, r.p_rho))
JL = TR.merge(pupil_table(PUP['L grad']), on=['subject', 'cond'])

# ---------------- Family D: shape (exploratory) ----------------
P("\n## Family D: pupil SHAPE (k >= 2, size-normalised, common angles, gaze-corrected) - EXPLORATORY\n")
Drows = []
for meth in ('gradient', 'intensity'):
    fp = os.path.join(OUT, "shape_%s.csv" % meth)
    if not os.path.exists(fp): continue
    SH = pd.read_csv(fp)
    for c in LABELS:
        r = onesample(SH[SH.cond == c]['excess_gaze']); r.update(method=meth, test='excess S-N, ' + c); Drows.append(r)
    J = SH.merge(TR, on=['subject', 'cond']).merge(pupil_table(PUP['L grad']), on=['subject', 'cond'])
    J = J[J.cond.isin(NL)]
    for k, lab in (('d_map', 'excess ~ dMAP_z + |dcen|'), ('d_hr', 'excess ~ dHR_z + |dcen|'), ('dSize_pct', 'excess ~ dSize_z + |dcen|')):
        Jk = J.dropna(subset=[k, 'excess_gaze', 'dcen_abs']).copy(); Jk['x'] = zs(Jk[k]); Jk['g'] = zs(Jk['dcen_abs'])
        try:
            m = smf.mixedlm("excess_gaze ~ x + g", Jk, groups=Jk['subject']).fit(reml=True)
            r = dict(n=len(Jk), mean=m.params['x'], lo=m.conf_int().loc['x', 0], hi=m.conf_int().loc['x', 1], p=m.pvalues['x'], p_exact=np.nan, n_pos=np.nan)
        except Exception: r = dict(n=len(Jk), mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan, p_exact=np.nan, n_pos=np.nan)
        r.update(method=meth, test=lab); Drows.append(r)
D = pd.DataFrame(Drows)
for meth in D.method.unique(): D.loc[D.method == meth, 'q_BH'] = bh(D.loc[D.method == meth, 'p'])
D.to_csv(os.path.join(OUT, "stats_familyD.csv"), index=False)
P("Excess = S(rest->stim) - S(null), % of radius. Model rows: beta = change in excess per SD. "
  "Family D proper = gradient rows (12 tests, BH); intensity rows are a robustness check (own BH).\n")
P("| method | test | n | estimate [95 % CI] | p | exact p | BH q |"); P("|---|---|---|---|---|---|---|")
for _, r in D.iterrows():
    P("| %s | %s | %d | %s | %.3f | %s | %.3f |" % (r.method, r.test, r.n, fmt(r, 3), r.p, ("%.3f" % r.p_exact) if np.isfinite(r.p_exact) else "-", r.q_BH))
SHg = pd.read_csv(os.path.join(OUT, "shape_gradient.csv"))
P("\nSensitivity, gradient, gaze-extrapolated trials dropped (%d of %d trials flagged):\n" % (SHg.gaze_extrap.sum(), len(SHg)))
for c in LABELS:
    r = onesample(SHg[(SHg.cond == c) & ~SHg.gaze_extrap]['excess_gaze']); r0 = onesample(SHg[SHg.cond == c]['excess_raw'])
    P("- %s: gaze-corrected, unflagged %s (p = %.3f, n = %d); without gaze correction %s (p = %.3f)" % (c, fmt(r, 3), r['p'], r['n'], fmt(r0, 3), r0['p']))

# ---------------- Family E: coherence ----------------
for sub_dir, title in (("coherence", "whole recordings"), ("coherence_restonly", "SENSITIVITY: slow breathing and every stimulus block (label-5 .. off+30 s) removed")):
    P("\n## Family E: coherence of pupil SIZE with RR / SBP / BP waveform, %s - EXPLORATORY\n" % title)
    E = []
    for fp in sorted(glob.glob(os.path.join(OUT, sub_dir, "*.json"))):
        j = json.load(open(fp))
        for pair, v in j['pairs'].items():
            for band, b in v.items():
                if band == 'n_seg': continue
                E.append(dict(subject=j['subject'], pair=pair, band=band, n_seg=v['n_seg'], resp_hz=j['resp_hz'], hr_hz=j['hr_hz'], **b))
    if not E: continue
    E = pd.DataFrame(E); E.to_csv(os.path.join(OUT, "stats_%s_sessions.csv" % sub_dir), index=False)
    G = []
    for (pair, band), d in E.groupby(['pair', 'band']):
        zz = st.norm.isf(d.p.clip(1e-6, 1 - 1e-6)); Z = zz.sum() / np.sqrt(len(zz))
        G.append(dict(pair=pair, band=band, n=len(d), coh_mean=d.coh.mean(), null_mean=d.null_mean.mean(), n_sig=int((d.p < 0.05).sum()),
                      stouffer_z=Z, p=st.norm.sf(Z)))
    G = pd.DataFrame(G); G['q_BH'] = bh(G.p); G.to_csv(os.path.join(OUT, "stats_familyE_%s.csv" % sub_dir), index=False)
    P("| pair | band | sessions | mean coherence | mean null | sessions p < .05 | Stouffer z | p (one-sided) | BH q |"); P("|---|---|---|---|---|---|---|---|---|")
    for _, r in G.iterrows():
        P("| %s | %s | %d | %.3f | %.3f | %d | %.2f | %.4f | %.4f |" % (r.pair, r.band, r.n, r.coh_mean, r.null_mean, r.n_sig, r.stouffer_z, r.p, r.q_BH))
    P("\nPer session:\n"); P(E[['subject', 'pair', 'band', 'n_seg', 'resp_hz', 'hr_hz', 'coh', 'null_mean', 'null_95', 'p']].round(3).to_markdown(index=False))

open(os.path.join(OUT, "stats_out.md"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")

# ---------------- figures ----------------
EV = np.load(os.path.join(OUT, "evlocked.npy"), allow_pickle=True).item(); g = EV['grid']
fig, ax = plt.subplots(3, 9, figsize=(24, 9), sharex=True, sharey='row')
for j, c in enumerate(LABELS):
    for i, (k, lab) in enumerate((('hr', 'HR (bpm)'), ('sbp', 'SBP (mmHg)'), ('map', 'MAP (mmHg)'))):
        Y = np.array([EV['ev'][s][c][k] for s in EV['ev'] if c in EV['ev'][s]]); offs = [EV['ev'][s][c]['off'] for s in EV['ev'] if c in EV['ev'][s]]
        A_ = ax[i, j]
        for y in Y: A_.plot(g, y, color='0.75', lw=0.6)
        n = np.isfinite(Y).sum(0); mu = np.nanmean(Y, 0); se = np.nanstd(Y, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
        mu[n < 5] = np.nan
        A_.plot(g, mu, 'C3' if i == 0 else 'C0', lw=2); A_.fill_between(g, mu - se, mu + se, color='C3' if i == 0 else 'C0', alpha=0.3)
        A_.axvline(0, color='k', lw=0.8); A_.axvline(np.median(offs), color='k', ls='--', lw=0.8); A_.axhline(0, color='k', lw=0.5)
        A_.axvspan(-15, -1, color='g', alpha=0.08)
        if i == 0: A_.set_title(c)
        if j == 0: A_.set_ylabel("Δ" + lab)
        if i == 2: A_.set_xlabel("s from stimulus on")
ax[0, 0].set_ylim(-15, 20); ax[1, 0].set_ylim(-25, 35); ax[2, 0].set_ylim(-20, 30)
fig.suptitle("Event-locked HR / SBP / MAP minus rest mean (green = rest window, dashed = median stimulus off); grey = sessions, colour = mean ± SEM (n ≥ 5)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F1_event_locked_HR_BP.png"), dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for i, (k, lab) in enumerate((('d_hr', 'ΔHR (bpm)'), ('d_sbp', 'ΔSBP (mmHg)'), ('d_map', 'ΔMAP (mmHg)'))):
    for j, c in enumerate(LABELS):
        x = TR[TR.cond == c][k].dropna(); ax[i].plot(np.full(len(x), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(x)), x, 'o', color='0.6', ms=4)
        r = onesample(x); ax[i].errorbar(j, r['mean'], yerr=[[r['mean'] - r['lo']], [r['hi'] - r['mean']]], fmt='s', color='C3', capsize=4)
    ax[i].axhline(0, color='k', lw=0.6); ax[i].set_xticks(range(9)); ax[i].set_xticklabels(LABELS, rotation=45, ha='right'); ax[i].set_ylabel(lab)
fig.suptitle("Stimulus minus rest, per session (grey) and mean with 95 % CI (red)"); fig.tight_layout()
fig.savefig(os.path.join(FIG, "F2_condition_effects.png"), dpi=90); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
J = JL[JL.cond.isin(NL)]
for i, (k, lab) in enumerate((('d_map', 'ΔMAP (mmHg)'), ('d_hr', 'ΔHR (bpm)'))):
    for j, c in enumerate(NL):
        d = J[J.cond == c]; ax[i].plot(d[k], d.dSize_pct, 'o', color='C%d' % j, label=c)
    ax[i].set_xlabel(lab); ax[i].set_ylabel("pupil size change (%), left eye, gradient"); ax[i].axhline(0, color='k', lw=0.5); ax[i].axvline(0, color='k', lw=0.5)
ax[0].legend(fontsize=8); fig.suptitle("Pupil dilation vs physiological response, per trial (non-light conditions)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "F3_pupil_size_vs_physio.png"), dpi=90); plt.close(fig)

fl = sorted(glob.glob(os.path.join(OUT, "coherence", "*_spectra.npy")))
if fl:
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    for i, pair in enumerate(("pupil-RR", "pupil-SBP", "pupil-BPwave")):
        Cs, Ns = [], []
        for f_ in fl:
            sp = np.load(f_, allow_pickle=True).item()
            if pair in sp: Cs.append(sp[pair]['C']); Ns.append(sp[pair]['null_95']); fq = sp[pair]['f']
        if not Cs: continue
        Cs = np.array(Cs); Ns = np.array(Ns)
        for cc in Cs: ax[i].plot(fq, cc, color='0.75', lw=0.6)
        ax[i].plot(fq, Cs.mean(0), 'C3', lw=2, label='mean coherence'); ax[i].plot(fq, Ns.mean(0), 'k--', label='mean surrogate 95th pct')
        ax[i].axvspan(0.07, 0.13, color='g', alpha=0.1); ax[i].set_xlim(0, 2.0 if pair == 'pupil-BPwave' else 0.6)
        ax[i].set_title(pair); ax[i].set_xlabel('Hz'); ax[i].set_ylabel('magnitude-squared coherence'); ax[i].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F5_coherence_spectra.png"), dpi=90); plt.close(fig)
print("done")
