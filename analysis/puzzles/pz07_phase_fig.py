"""P7_PHASE figures from phase.npy (pz07_phase.py) and schaefer_fig1B.json (pz07_schaefer_digitise.py).
fig_size_schaefer.png   per session and pooled: breathing-locked pupil size in Schaefer's format (mm of diameter vs phase, 0 = inhalation
                        onset under OUR labels), 18 x 20-deg bins +-SEM, shuffled-phase 95 % band, PHYSIO whole-recording curve, and
                        Schaefer's Fig. 1B mean scaled to mm (as labelled, and flipped)
fig_polarity.png        per session: the evidence for the labels (size projection, rest and whole recording, vs what a Schaefer-average
                        effect would give; RSA coupling; deep-breath check)
fig_shape_phase.png     when each pupil is most elliptical (along its own resting ellipse), phi_S, P7 measure and size-residual
fig_controls.png        shape lock after each covariate set (with the same-frames baseline), size-predicted vs observed k2, cardiac lock
usage: python -I pz07_phase_fig.py"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/P7_PHASE/"
D = np.load(OUT + "phase.npy", allow_pickle=True).item(); S = D['S']; SCH = json.load(open(OUT + "schaefer_fig1B.json"))
TPH = np.array(SCH['phase_deg']); TZ = np.array(SCH['weighted_mean']); MMZ = SCH['mm_per_z_exp4']['normal']
BC = np.arange(18) * 20 + 10
def short(s): return s.split('_')[0] + ('_' + s.split('_')[1][:4] if s.startswith('BN') else '')
def fig_size():
    fig, axs = plt.subplots(3, 4, figsize=(22, 13)); axs = axs.ravel()
    pool = []
    for i, (sub, o) in enumerate(S.items()):
        ax = axs[i]; b = o['size_bins']; k = o['diam_mm'] / 100
        ax.fill_between(BC, b['null_lo'] * k, b['null_hi'] * k, color='0.88', label='shuffled phase 95 %')
        ax.errorbar(BC, b['mean'] * k, b['sem'] * k, fmt='o-', color='C0', ms=4, label='rest windows (P7 frames)')
        w = o['whole']; wc = (np.degrees(-np.pi + np.pi / 12 + np.arange(12) * np.pi / 6) + 180) % 360; srt = np.argsort(wc)
        hw = np.array(w['hist']) - np.mean(w['hist']); ax.plot(wc[srt], hw[srt] * k, 's-', color='C2', ms=4, lw=1, label='whole recording (%.0f min)' % w['minutes'])
        ax.plot(TPH, TZ * MMZ, 'k--', lw=1.6, label='Schaefer Fig. 1B mean (mm)'); ax.plot(TPH, -TZ * MMZ, ':', color='0.5', lw=1.2, label='Schaefer, flipped')
        ax.axhline(0, color='k', lw=0.5)
        for x in (90, 180, 270): ax.axvline(x, color='0.8', lw=0.6)
        s = o['scalar']['size']
        ax.set_title("%s (%s ref, %.1f mm): rest p %.3f, whole p %.3f\nP(labels right) %.2f -> %s" % (sub, w['ref'], o['diam_mm'], s['p'], w['p'], o['P_comb'], o['verdict_size']), fontsize=9)
        ax.set_xlim(0, 360); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(['0\ninh', '90', '180\nexh', '270', '360'], fontsize=8)
        if i % 4 == 0: ax.set_ylabel("pupil diameter change (mm)")
        if i == 0: ax.legend(fontsize=7, loc='upper left')
        pool.append(b['mean'] * k)
    ax = axs[9]; Pz = np.array([o['size_bins']['mean'] / o['size_bins']['sd_frames'] for o in S.values()]); m = np.nanmean(Pz, 0); se = np.nanstd(Pz, 0) / np.sqrt(len(Pz))
    P8 = np.array([o['size_bins']['mean'] / o['size_bins']['sd_frames'] for s_, o in S.items() if not s_.startswith('ML')])
    ax.errorbar(BC, m, se, fmt='o-', color='C0', label='rest, mean of 9 sessions (z per session), +-SEM'); ax.plot(BC, P8.mean(0), '^-', color='C9', ms=4, lw=1, label='rest, without ML (8)')
    ax.plot(TPH, TZ, 'k--', lw=1.6, label='Schaefer Fig. 1B mean (z)')
    ax.axhline(0, color='k', lw=0.5); ax.set_title("POOLED (z: each session's size / its rest-frame SD), labels as they are\n(our SD is within 15-s windows, Schaefer's over 5-45 min: compare shape and timing, not height)", fontsize=8); ax.legend(fontsize=7); ax.set_xlim(0, 360)
    ax.set_ylabel("normalised size (z)")
    ax.set_xticks([0, 90, 180, 270, 360])
    ax = axs[10]; Pm = np.array([o['diam_mm'] / 100 * (np.array(o['whole']['hist']) - np.mean(o['whole']['hist'])) for o in S.values()]); wc = (np.degrees(-np.pi + np.pi / 12 + np.arange(12) * np.pi / 6) + 180) % 360; srt = np.argsort(wc)
    ax.errorbar(wc[srt], Pm.mean(0)[srt], (Pm.std(0) / 3)[srt], fmt='s-', color='C2', label='whole recordings, mean of 9 (mm)'); P8 = np.array([r for s_, r in zip(S, Pm) if not s_.startswith('ML')]); ax.plot(wc[srt], P8.mean(0)[srt], '^-', color='C8', lw=1, ms=4, label='without ML (8)'); ax.plot(TPH, TZ * MMZ, 'k--', lw=1.6, label='Schaefer')
    ax.axhline(0, color='k', lw=0.5); ax.set_title("POOLED whole recordings (PHYSIO p08, calibration pass)", fontsize=9); ax.legend(fontsize=7); ax.set_xlim(0, 360); ax.set_xticks([0, 90, 180, 270, 360])
    ax = axs[11]; ax.axis('off')
    ax.text(0, 1, "Phase 0 = inhalation onset under OUR labels (phi_S = phi + 180;\nPHYSIO's 'inspiration onset' = reference trough).\n90 = peak inspiratory flow, 180 = exhalation onset,\n270 = peak expiratory flow (Schaefer's convention).\n\n"
            "Schaefer 2025 Fig. 1B (digitised, n-weighted mean of the 5\nexperiments) converted to mm with 0.55 mm/z (their Exp. 4,\nnormal breathing: 0.11 mm range = 0.20 z).\n\n"
            "Our size: k = 0 term of the K3 fit on the trial's common\nangles, % of the trial's rest mean, x this pupil's diameter\n(limbus radius -> px/mm with HVID 11.7 mm; DB: 66 px/mm assumed).\n\n"
            "If the labels are right and Schaefer's average effect is\npresent, the blue points follow the black dashed curve;\nif the labels are flipped, the grey dotted one.", va='top', fontsize=9, family='monospace')
    fig.suptitle("Breathing-locked pupil SIZE in Schaefer's format (LEFT eye; rest windows = puzzle-7 frames, 18 x 20-deg bins; whole = PHYSIO B-a)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT + "fig_size_schaefer.png", dpi=80); plt.close(fig)
def fig_pol():
    subs = list(S); y = np.arange(len(subs))[::-1]
    fig, axs = plt.subplots(1, 4, figsize=(20, 6.5), sharey=True)
    ax = axs[0]
    for yy, s in zip(y, subs):
        o = S[s]; ax.plot([o['pol']['z']], [yy + 0.12], 'o', color='C0'); ax.plot([o['whole']['z']], [yy - 0.12], 's', color='C2')
        ax.plot([o['pol']['expected_z'], -o['pol']['expected_z']], [yy + 0.12] * 2, '|', color='C0', ms=10, alpha=0.6)
        ax.plot([o['whole']['expected_z'], -o['whole']['expected_z']], [yy - 0.12] * 2, '|', color='C2', ms=10, alpha=0.6)
    ax.axvline(0, color='k', lw=0.6); ax.axvspan(-1.96, 1.96, color='0.92')
    ax.set_title("size projection on Schaefer's phase (z)\nright = labels agree; ticks = +-z a Schaefer-average effect would give\no rest windows, s whole recording; grey = |z| < 1.96", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(subs)
    ax = axs[1]; ax.barh(y, [S[s]['P_comb'] for s in subs], color=['C3' if S[s]['P_comb'] < 0.5 else 'C0' for s in subs]); ax.axvline(0.5, color='k', lw=0.6)
    for xv in (0.1, 0.9): ax.axvline(xv, color='0.6', ls='--', lw=0.6)
    ax.set_xlim(0, 1); ax.set_title("P(labels right) from size, rest + whole combined\n(individual amplitude ~ half-normal, Schaefer average as scale)", fontsize=9)
    ax = axs[2]; ax.barh(y, [abs(S[s]['whole']['corr_ref_hr']) for s in subs], color='C1'); ax.set_xlim(0, 1)
    for yy, s in zip(y, subs): ax.text(abs(S[s]['whole']['corr_ref_hr']) + 0.02, yy, "HR lock p %.3f" % S[s]['scalar']['HR']['p'], va='center', fontsize=8)
    ax.set_title("RSA polarity (the labels' own basis):\n|corr(reference, HR)| at the best lag 0-1.5 s (PHYSIO p08)", fontsize=9)
    ax = axs[3]; ax.barh(y, [S[s]['whole']['deep'] for s in subs], color=['C0' if S[s]['whole']['deep'] > 0 else 'C3' for s in subs]); ax.axvline(0, color='k', lw=0.6)
    ax.set_title("deep-breath check (PHYSIO B0): oriented reference\n1-4 s after the cue minus 4-0 s before, in SD (> 0 agrees)", fontsize=9)
    fig.suptitle("Inspiration polarity: three lines of evidence per session", fontsize=12); fig.tight_layout(); fig.savefig(OUT + "fig_polarity.png", dpi=80); plt.close(fig)
def fig_phase():
    ph3 = D['ph3']; fig = plt.figure(figsize=(16, 7.5))
    for j, (lab, ttl) in enumerate((('p09', 'P7 measure (p09 gaze correction)'), ('size_resid', 'after removing the size-predicted part (stimulus-frame slope)'))):
        ax = fig.add_subplot(1, 2, j + 1, projection='polar'); r = ph3[lab]['rows']; ray = ph3[lab]['ray']['phS_old']
        for i, s in enumerate(r['sub']):
            a = r['phS_old'][i]; w = r['w'][i]; p = r['p'][i]
            ax.plot([a], [w], 'o', ms=9, color='C3' if p < .05 else 'C0', mfc='C3' if p < .05 else 'none'); ax.text(a, w + 0.25, short(s), fontsize=8, ha='center')
        m = np.radians(ray['mean_deg']); ax.annotate('', xy=(m, ray['R'] * 4), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='k', lw=2))
        ax.set_theta_zero_location('E'); ax.set_theta_direction(1)
        ax.set_xticks(np.radians([0, 90, 180, 270])); ax.set_xticklabels(['0 inh onset', '90 peak inh', '180 exh onset', '270 peak exh'])
        ax.set_title("%s\nmost-elliptical phase (phi_S, labels as they are); radius = e amplitude / null SD\nfilled red = p < .05; arrow = mean vector x4 (R %.2f, Rayleigh p %.3f, mean %.0f deg)" % (ttl, ray['R'], ray['p'], ray['mean_deg']), fontsize=9)
    fig.tight_layout(); fig.savefig(OUT + "fig_shape_phase.png", dpi=80); plt.close(fig)
def fig_ctrl():
    from scipy.stats import norm
    def st(ps): ps = np.clip(np.array(ps, float), 1e-12, 1 - 1e-6); return norm.isf(ps).sum() / np.sqrt(len(ps))
    names = ['none', 'p09', 'lid', 'size', 'size_nb', 'size_p09_nb', 'all_nolimbus_nb', 'eye', 'eye_nb', 'eye_size_nb', 'eye_size_lid_nb']
    fig, axs = plt.subplots(1, 3, figsize=(22, 7))
    ax = axs[0]; z = []; zb = []; ns = []
    for n in names:
        ss = [o['shape'][n] for o in S.values() if n in o['shape']]; z.append(st([s['k23']['p'] for s in ss])); ns.append(len(ss))
        zb.append(st([s['same_frames_p09']['p'] for s in ss]) if all('same_frames_p09' in s for s in ss) else np.nan)
    x = np.arange(len(names)); ax.bar(x - 0.2, z, 0.4, color='C0', label='after the covariates'); ax.bar(x + 0.2, zb, 0.4, color='0.7', label='P7 (p09) on the same frames / sessions')
    ax.axhline(1.645, color='k', ls='--', lw=0.6); ax.set_xticks(x); ax.set_xticklabels(["%s\n(%d)" % (n, k) for n, k in zip(names, ns)], rotation=60, fontsize=8)
    ax.set_ylabel("Stouffer z, k>=2 shape lock"); ax.legend(fontsize=8); ax.set_title("Shape lock after covariates (_nb = slope from non-breathing variation)\n'eye' = limbus centre + glint midpoint (no pupil centre)", fontsize=9)
    ax = axs[1]; subs = list(S)
    pa = [S[s]['size_pred']['stim_all']['M_pred'] for s in subs]; pl = [S[s]['size_pred']['stim_local8']['M_pred'] for s in subs]; ob = [S[s]['size_pred']['stim_all']['M_obs'] for s in subs]
    x = np.arange(len(subs)); ax.bar(x - 0.27, ob, 0.27, color='k', label='observed k2 lock (p09)'); ax.bar(x, pa, 0.27, color='C1', label='size-predicted, stimulus slope (all)'); ax.bar(x + 0.27, pl, 0.27, color='C3', label='size-predicted, local slope (|size| <= 8 %)')
    for i, s in enumerate(subs): ax.text(i, ob[i] + 0.005, "cos %+.2f" % S[s]['size_pred']['stim_all']['cos'], ha='center', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([short(s) for s in subs], rotation=45); ax.set_ylabel("M_k2 (% radius)"); ax.legend(fontsize=8)
    ax.set_title("Size -> shape (Wyatt/Aguirre): breathing-locked k2 predicted from the breathing-locked size\nx the k2-per-size slope of the light/stimulus responses", fontsize=9)
    ax = axs[2]; cs = [S[s]['cardiac']['k23']['M'] / S[s]['cardiac']['k23']['null_med'] for s in subs]; cy = [S[s]['cardiac']['pos']['cy']['amp'] / S[s]['cardiac']['pos']['cy']['null_med'] for s in subs]
    br = [S[s]['shape']['p09']['k23']['M'] / S[s]['shape']['p09']['k23']['null_med'] for s in subs]
    ax.bar(x - 0.27, br, 0.27, color='C0', label='shape, breathing phase'); ax.bar(x, cs, 0.27, color='C4', label='shape, cardiac phase'); ax.bar(x + 0.27, cy, 0.27, color='C8', label='pupil-centre y, cardiac phase (positive control)')
    ax.axhline(1, color='k', lw=0.6); ax.set_xticks(x); ax.set_xticklabels([short(s) for s in subs], rotation=45); ax.set_ylabel("lock amplitude / null median"); ax.legend(fontsize=8)
    ax.set_title("Heartbeat band: the shape does not lock to the cardiac cycle\n(an IOP / ocular-pulse route predicts a dominant cardiac term)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT + "fig_controls.png", dpi=80); plt.close(fig)
if __name__ == "__main__":
    fig_size(); fig_pol(); fig_phase(); fig_ctrl()
