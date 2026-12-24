"""Puzzle 7 summary: Stouffer z of every channel under every variant (group_*.csv), phase relations, and the figure.
Phase relations (per session, preferred phase = angle of A; for shape the dominant coefficient): circular difference pupil-shape vs
HR, MAP, nasal-glint y, pupil centre y; Rayleigh test of the differences across sessions (consistent lag -> common drive).
-> PUZZLES/p7/summary.md, fig/P7_channels.png"""
import os, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/"; P = OUT + "p7/"
def rayleigh(a):
    a = np.radians(np.asarray(a)); n = len(a); R = np.abs(np.mean(np.exp(1j * a))); z = n * R ** 2
    p = np.exp(-z) * (1 + (2 * z - z ** 2) / (4 * n) - (24 * z - 132 * z ** 2 + 76 * z ** 3 - 9 * z ** 4) / (288 * n ** 2)); return R, float(np.degrees(np.angle(np.mean(np.exp(1j * a))))), float(min(max(p, 0), 1))
rows = []
for f in sorted(glob.glob(P + "group_*.csv")) + sorted(glob.glob(P + "groupSB_*.csv")):
    g = pd.read_csv(f); tag = os.path.basename(f)[:-4]
    for _, r in g.iterrows(): rows.append(dict(variant=tag, block=r.get('block', 'rest windows'), channel=r['channel'], n=int(r['n']), n_p05=int(r['n_p05']), z=r['stouffer_z'], amp=r['mean_stat'], null=r['mean_null_med']))
T = pd.DataFrame(rows); T.to_csv(P + "summary_all.csv", index=False)
KEY = ['pupil_shape', 'pupilLAT_shape', 'limbus_shape', 'pupil_size', 'pupil_cy', 'gN_y', 'gT_y', 'glint_sep', 'limbus_R', 'defect_x', 'defect_y', 'HR', 'MAP']
piv = T[T.channel.isin(KEY)].pivot_table(index=['variant', 'block'], columns='channel', values='z').reindex(columns=KEY)
md = ["# Puzzle 7 channel summary (Stouffer z; one-sided, surrogate p per session)", "", piv.round(2).to_markdown(), ""]
# phases
L = pd.read_csv(P + "lock_LEFT_gradient.csv"); ph = L.pivot_table(index='subject', columns='channel', values='phase_deg')
md.append("## Phase of the pupil-shape lock relative to other channels (LEFT gradient, p09; per-session differences, Rayleigh)")
for c in ['HR', 'MAP', 'gN_y', 'gT_y', 'pupil_cy', 'pupil_size']:
    if c in ph and 'pupil_shape' in ph:
        d = (ph['pupil_shape'] - ph[c]).dropna(); R, mu, p = rayleigh(d); md.append("- shape - %s: mean %+.0f deg, R %.2f, p %.3f (n %d)" % (c, mu, R, p, len(d)))
for c in ['HR', 'MAP', 'gN_y', 'pupil_size']:
    if c in ph: R, mu, p = rayleigh(ph[c].dropna()); md.append("- %s preferred phase across sessions: %+.0f deg, R %.2f, p %.3f" % (c, mu, R, p))
open(P + "summary.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
# figure
fig = plt.figure(figsize=(16, 9)); ax = fig.add_subplot(1, 3, 1)
m = T[(T.variant == 'group_LEFT_gradient') & T.channel.isin(KEY)].set_index('channel').reindex(KEY[::-1])
ax.barh(range(len(m)), m.z, color=['C3' if c.endswith('shape') else ('0.5' if c.startswith('defect') else 'C0') for c in m.index]); ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index)
ax.axvline(1.645, ls='--', c='k', lw=0.8); ax.axvline(0, c='k', lw=0.5); ax.set_xlabel('Stouffer z (9 sessions, LEFT, gradient, rest windows)'); ax.set_title('Which channels lock to breathing?')
ax = fig.add_subplot(1, 3, 2)
for i, c in enumerate(['pupil_shape', 'pupilLAT_shape', 'limbus_shape', 'glint_sep', 'gN_y', 'defect_y']):
    d = L[L.channel == c]; x = i + np.linspace(-0.25, 0.25, len(d))
    ax.scatter(x, d.stat / d.null_med, c=np.where(d.p < .05, 'C3', 'C0'), s=25); ax.plot([i - .3, i + .3], [1, 1], 'k-', lw=0.6)
    ax.scatter(x, d.null_95 / d.null_med, marker='_', c='0.5', s=60)
ax.set_xticks(range(6)); ax.set_xticklabels(['pupil k>=2', 'pupil lateral', 'limbus k>=2', 'glint sep', 'nasal glint y', 'defect y'], rotation=30, fontsize=8)
ax.set_ylabel('amplitude / null median (grey: null 95 %; red: session p < .05)'); ax.set_title('Per session, against its own surrogate null')
ax = fig.add_subplot(1, 3, 3, projection='polar')
for c, col in (('pupil_shape', 'C3'), ('gN_y', 'C0'), ('HR', 'C2'), ('MAP', 'C1')):
    if c in ph: a = np.radians(ph[c].dropna().values); ax.scatter(a, np.ones(len(a)) * {'pupil_shape': 1, 'gN_y': 0.8, 'HR': 0.6, 'MAP': 0.4}[c], c=col, label=c, s=30)
ax.set_rticks([]); ax.legend(fontsize=8, loc='lower left', bbox_to_anchor=(-0.1, -0.15)); ax.set_title('preferred respiratory phase per session\n(0 = end-inspiration, PHYSIO convention)', fontsize=9)
fig.text(0.01, 0.005, 'HR from R-R intervals (ECG; Finometer pulse intervals in KC rec0 and ML rec6-7, where the ECG was unusable). MAP = per-beat mean arterial pressure from the Finometer finger-pressure waveform: the mean of the waveform from one beat\'s foot to the next beat\'s foot (PHYSIO p02_beats.bp_beats; not the empty LabChart MAP channel), interpolated to the video frame times. Both are positive controls for the breathing phase.', fontsize=8, wrap=True)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT + "fig/P7_channels.png", dpi=110); print("fig ok")
