"""Puzzle 7 morph: figures, videos and contact sheets from pz07_morph (morph.npy) drawn on pz07_morph_frame's raw frame.
Outline at breathing phase phi: base + delta r(theta, phi), base = the representative frame's own k <= 3 fit of its FINALFIX profile (it
sits on that frame's raw pupil edge), delta r = r_px x delta rho, delta rho = first-harmonic fit 2 Re(A(theta) e^{-i phi}) (videos) or the
12 phase-bin means (contact sheets: solid; fit dashed). Limbus: the frame's registered outline (k <= 3 fit), deformation drawn on the
lateral arcs only (the only arcs measured; top/bottom dotted = not measured, under the lids). Pooled patterns are drawn on ML's frame.
TRUE SCALE = delta r as measured; EXAGGERATED = delta r x F, F printed on every frame.
usage: python -I pz07_morph_fig.py -> PUZZLES/P7_MORPH/fig_*.png, video_*.mp4, contact_*.png"""
import os, sys, subprocess, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pz07_morph import H3, TH, DEG, LAT, BC, anat, describe
O = "D:/Komisaruk_Lab/Iris Study/PUZZLES/P7_MORPH/"
D = np.load(O + "morph.npy", allow_pickle=True).item(); S, POOL = D['S'], D['pool']; HK = H3[:, 3:]
FR = np.load(O + "frame_ML_070222.npz"); G = FR['G']; C = FR['C']
def k3fit(r):
    m = np.isfinite(r); c, *_ = np.linalg.lstsq(H3[m], r[m], rcond=None); return H3 @ c
RB = k3fit(FR['R']); RPX = float(np.mean(RB))                                 # pupil base outline (px) about C
LCEN = FR['limb_cal'][:2]; LB = k3fit(FR['limb_reg']); LPX = float(np.mean(LB))
SECT = [(0, 'N'), (90, 'I'), (180, 'T'), (270, 'S')]
def fit(A, phi): return 2 * np.real((A @ HK.T) * np.exp(-1j * phi))       # delta rho(theta) at phase phi (fraction of radius)
def binv(B, b): return B[b] @ HK.T
def target(name):
    if name == 'ML':
        o = S['ML_070222']; return dict(label='ML_070222 (strongest session)', P=o['pupil'], L=o['limbus'], cyc=o['cycle'], F=20,
                                        n="%d trials, %d frames" % (o['pupil']['n_trials'], o['pupil']['n_frames']))
    return dict(label='POOLED, 9 sessions (drawn on ML\'s pupil)', P=POOL['pupil'], L=POOL['limbus'], cyc=POOL['cycle'], F=50,
                n="equal-weight mean of 9 sessions (limbus 8)")
def null_band(An, rpx):           # pointwise 95 % of |shuffled-phase deformation| (phase-independent)
    return np.percentile(np.abs(2 * np.real(An @ HK.T)), 95, axis=0) * rpx
def phase_deg(b): return ((np.degrees(BC[b]) + 180) % 360) - 180
def xy(cen, r): return cen[0] + r * np.cos(TH), cen[1] + r * np.sin(TH)
def amp_px(A, rpx): return float(np.max(np.abs(2 * (A @ HK.T)))) * rpx   # true amplitude of the most-moving angle (sinusoid amplitude)
# ---------------------------------------------------------------- figure (a): every session + pooled
def fig_sessions():
    keys = list(S) + ['POOLED']; fig = plt.figure(figsize=(26, 17))
    for i, k in enumerate(keys):
        o = POOL['pupil'] if k == 'POOLED' else S[k]['pupil']; rpx = POOL['pupil']['r_px'] if k == 'POOLED' else S[k]['r_px']
        row, col = 2 * (i // 5), i % 5
        hy = 0.80 - (row // 2) * 0.47; ax = fig.add_axes([0.035 + col * 0.195, hy, 0.165, 0.11])
        M = np.array([binv(o['bins'], b) for b in range(12)]) * rpx; order = np.argsort([phase_deg(b) for b in range(12)]); v = np.nanmax(np.abs(M))
        ax.imshow(M[order], aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, extent=(0, 360, 195, -165), interpolation='nearest')
        ax.set_yticks([-150, -90, 0, 90, 180]); ax.set_yticklabels(['-150', 'insp -90', 'end-insp 0', 'exp 90', 'end-exp 180'], fontsize=7)
        ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(['N 0', 'I 90', 'T 180', 'S 270', 'N'], fontsize=7)
        ax.set_title("%s  M %.3f%% (null %.3f) p %.4f\nradial change, px (+ = out); max |%.2f| px" % (k, o['M'], o['M_null_med'], o['p'], v), fontsize=8)
        ax2 = fig.add_axes([0.035 + col * 0.195, hy - 0.285, 0.165, 0.21], projection='polar')
        ax2.set_theta_direction(-1); ax2.set_theta_zero_location('E')
        d_fit = 4 * np.real(o['A'] @ HK.T) * rpx; d_bin = (binv(o['bins'], 0) - binv(o['bins'], 6)) * rpx; nb = 2 * null_band(o['An'], rpx)
        lim = max(np.nanmax(np.abs(d_bin)), np.nanmax(nb), 0.1) * 1.15
        ax2.set_rorigin(-lim); ax2.set_ylim(-lim, lim)
        ax2.fill_between(TH, -nb, nb, color='0.85', zorder=0); ax2.plot(TH, np.zeros(360), 'k-', lw=0.6)
        ax2.plot(TH, d_fit, 'C3-', lw=1.6); ax2.plot(TH[::10], d_bin[::10], 'C3.', ms=4)
        ax2.set_xticks(np.radians([0, 90, 180, 270])); ax2.set_xticklabels(['nasal', 'inferior', 'temporal', 'superior'], fontsize=7); ax2.tick_params(axis='y', labelsize=6)
        ax2.set_yticks(np.round([-lim / 1.15, 0, lim / 1.15], 2)); ax2.set_rlabel_position(135)
        ax2.set_title("end-insp minus end-exp (px): line fit, dots bins 0 - 180;\ngrey: shuffled-phase 95 %%; radial axis %.2f..%.2f px" % (-lim, lim), fontsize=7)
    fig.suptitle("Puzzle 7: breathing-locked k >= 2 pupil deformation, LEFT eye, per session and pooled (12 phase bins x 360 angles; size-normalised, k = 0, 1 removed, "
                 "gaze-corrected p09, common angles; px = %% of radius x the session's median pupil radius). Image angles: 0 = image-right = NASAL, 90 = INFERIOR, 180 = TEMPORAL, "
                 "270 = SUPERIOR. Phase 0 = end-inspiration (RSA-oriented breathing reference; absolute polarity uncertain in 5/9 sessions, PHYSIO B0)." , fontsize=10, wrap=True)
    fig.savefig(O + "fig_sessions.png", dpi=80); plt.close(fig)
# ---------------------------------------------------------------- figure (b): static end-insp vs end-exp, true scale, + polar diff
def fig_static(name):
    t = target(name); o = t['P']; ins = binv(o['bins'], 0) * RPX; exp_ = binv(o['bins'], 6) * RPX; d = ins - exp_; d_fit = 4 * np.real(o['A'] @ HK.T) * RPX
    fig = plt.figure(figsize=(22, 8.5)); ax = fig.add_axes([0.01, 0.06, 0.33, 0.84]); h = 1.3 * RPX
    x0, x1, y0, y1 = int(C[0] - h), int(C[0] + h), int(C[1] - h), int(C[1] + h)
    ax.imshow(G[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=255, extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5), interpolation='nearest')
    ax.plot(*xy(C, RB + ins), '-', c='r', lw=0.8, label='end-inspiration (bin 0)'); ax.plot(*xy(C, RB + exp_), '-', c='c', lw=0.8, label='end-expiration (bin 180)')
    for s_, l_ in SECT: ax.text(C[0] + 1.18 * RPX * np.cos(np.radians(s_)), C[1] + 1.18 * RPX * np.sin(np.radians(s_)), {'N': 'nasal', 'I': 'inferior', 'T': 'temporal', 'S': 'superior'}[l_], color='y', ha='center', va='center', fontsize=11)
    lg = ax.legend(loc='lower left', fontsize=9); [l_.set_linewidth(2.5) for l_ in lg.get_lines()]; ax.set_axis_off(); ax.set_title("TRUE SCALE: mean outline at end-inspiration (red) vs end-expiration (cyan)\n%s; the two lines overlap: the difference is <= %.2f px" % (t['label'], np.max(np.abs(d))), fontsize=10)
    # zoom insets at the largest outward and inward difference
    for j, ang in enumerate([int(np.argmax(d)), int(np.argmin(d))]):
        az = fig.add_axes([0.345, 0.52 - j * 0.45, 0.14, 0.38]); px, py = C[0] + RB[ang] * np.cos(TH[ang]), C[1] + RB[ang] * np.sin(TH[ang]); w = 6
        az.imshow(G, cmap='gray', vmin=0, vmax=255, interpolation='nearest'); az.set_xlim(px - w, px + w); az.set_ylim(py + w, py - w)
        a0 = max(ang - 15, 0); a1 = min(ang + 16, 360); sl = slice(a0, a1)
        az.plot(*[q[sl] for q in xy(C, RB + ins)], 'r-', lw=1.5); az.plot(*[q[sl] for q in xy(C, RB + exp_)], 'c-', lw=1.5)
        az.set_xticks(np.arange(int(px - w), int(px + w) + 1)); az.set_yticks(np.arange(int(py - w), int(py + w) + 1)); az.set_xticklabels([]); az.set_yticklabels([]); az.grid(c='0.5', lw=0.3)
        az.set_title("zoom 12 x 12 px at %d deg (%s): diff %+.2f px\n(grid = 1 image pixel)" % (DEG[ang], anat(DEG[ang]), d[ang]), fontsize=8)
    ax2 = fig.add_axes([0.52, 0.08, 0.22, 0.78], projection='polar'); ax2.set_theta_direction(-1); ax2.set_theta_zero_location('E')
    nb = 2 * null_band(o['An'], RPX); lim = max(np.nanmax(np.abs(d)), np.nanmax(nb)) * 1.15; ax2.set_rorigin(-lim); ax2.set_ylim(-lim, lim)
    ax2.fill_between(TH, -nb, nb, color='0.85'); ax2.plot(TH, 0 * TH, 'k-', lw=0.6); ax2.plot(TH, d_fit, 'C3-', lw=2, label='first-harmonic fit (4 Re A)'); ax2.plot(TH[::6], d[::6], 'C3o', ms=3, label='bin 0 - bin 180 means')
    ax2.set_xticks(np.radians([0, 90, 180, 270])); ax2.set_xticklabels(['nasal 0', 'inferior 90', 'temporal 180', 'superior 270']); ax2.set_yticks(np.round([-lim / 1.15, 0, lim / 1.15], 2)); ax2.set_rlabel_position(135)
    ax2.legend(loc='lower left', bbox_to_anchor=(-0.15, -0.12), fontsize=8); ax2.set_title("end-inspiration minus end-expiration, px (+ = outward)\ngrey: shuffled-phase null 95 %%; radial axis %.2f..%.2f px" % (-lim, lim), fontsize=10)
    sec, mx, mn = describe(d_fit); ax3 = fig.add_axes([0.77, 0.08, 0.22, 0.8]); ax3.set_axis_off()
    k2 = 2 * np.real(o['A'][:2]); axis = 0.5 * np.degrees(np.arctan2(k2[1], k2[0])) % 180
    txt = ["%s" % t['label'], t['n'], "", "k>=2 morph M %.3f %% of radius (shuffled null %.3f), p %.4f" % (o['M'], o['M_null_med'], o['p']),
           "true amplitude at the most-moving angle: +-%.2f px" % amp_px(o['A'], RPX), "", "end-insp minus end-exp (fit), sector means:",
           *["  %-9s %+.2f px" % (s_, v_) for s_, v_ in sec.items()], "  largest outward %+.2f px at %.0f deg (%s)" % (mx[1], mx[0], anat(mx[0])),
           "  largest inward  %+.2f px at %.0f deg (%s)" % (mn[1], mn[0], anat(mn[0])), "",
           "k = 2 part at end-inspiration: longer along %.0f deg" % axis, "(0 = nasal-temporal horizontal, 90 = vertical)", "",
           "pupil radius here %.0f px; px = %% of radius x %.0f" % (RPX, RPX), "base outline = this frame's own k<=3 fit,", "bin means added (12 bins, 30 deg wide)", "",
           "phase 0 = end-inspiration of the RSA-oriented", "breathing reference (EDR / pulse pressure);", "absolute polarity uncertain (PHYSIO B0)"]
    ax3.text(0, 1, "\n".join(txt), va='top', family='monospace', fontsize=9.5)
    fig.savefig(O + "fig_static_%s.png" % name, dpi=90); plt.close(fig)
# ---------------------------------------------------------------- figure (d): controls
def fig_controls():
    fig = plt.figure(figsize=(22, 13)); rows = [('ML', S['ML_070222'], S['ML_070222']['r_px'], S['ML_070222']['limbR_px']), ('POOLED', POOL, POOL['pupil']['r_px'], np.mean([o['limbR_px'] for o in S.values() if 'limbus' in o]))]
    for i, (nm, o, rp, rl) in enumerate(rows):
        P_, L_ = (o['pupil'], o['limbus'])
        for j, (lab, A, An, r_, msk, Mv, Mn, p) in enumerate([('pupil (real phase)', P_['A'], P_['An'], rp, np.ones(360, bool), P_['M'], P_['M_null_med'], P_['p']),
                                                            ('limbus, lateral arcs (real phase)', L_['A'], L_['An'], rl, LAT, L_['M'], L_['M_null_med'], L_['p']),
                                                            ('pupil, SHUFFLED phase (median-amplitude shuffle)', P_['A_null_rep'], P_['An'], rp, np.ones(360, bool), None, P_['M_null_med'], None)]):
            ax = fig.add_axes([0.03 + j * 0.25, 0.53 - i * 0.48, 0.2, 0.38], projection='polar'); ax.set_theta_direction(-1); ax.set_theta_zero_location('E')
            d = np.where(msk, 4 * np.real(A @ HK.T) * r_, np.nan); nb = np.where(msk, 2 * null_band(An, r_), np.nan); lim = max(np.nanmax(np.abs(d)), np.nanmax(nb)) * 1.15
            ax.set_rorigin(-lim); ax.set_ylim(-lim, lim); ax.fill_between(TH, -np.nan_to_num(nb), np.nan_to_num(nb), color='0.85'); ax.plot(TH, 0 * TH, 'k-', lw=0.6); ax.plot(TH, d, 'C3-' if j == 0 else ('C2-' if j == 1 else 'C7-'), lw=2)
            ax.set_xticks(np.radians([0, 90, 180, 270])); ax.set_xticklabels(['nasal', 'inferior', 'temporal', 'superior'], fontsize=8); ax.set_yticks(np.round([-lim / 1.15, 0, lim / 1.15], 2)); ax.set_rlabel_position(135)
            M_ = 100 * 2 * np.sqrt(np.mean(np.abs(A @ HK[msk].T) ** 2)) if j == 2 else Mv
            ax.set_title("%s: %s\nM %.3f %% (null median %.3f)%s; radius %.0f px; axis %.2f..%.2f px" % (nm, lab, M_, Mn, (", p %.4f" % p) if p is not None else "", r_, -lim, lim), fontsize=9)
        ax = fig.add_axes([0.79, 0.55 - i * 0.48, 0.19, 0.35]); ss = list(S) if nm == 'POOLED' else ['ML_070222']
        if nm == 'POOLED':
            for k_, s_ in enumerate(S):
                o_ = S[s_]; ax.plot([k_ - .15], [o_['pupil']['M'] / o_['pupil']['M_null_med']], 'C3o');
                if 'limbus' in o_: ax.plot([k_ + .15], [o_['limbus']['M'] / o_['limbus']['M_null_med']], 'C2s')
            ax.set_xticks(range(len(S))); ax.set_xticklabels([s_[:6] for s_ in S], rotation=60, fontsize=8); ax.axhline(1, c='k', lw=0.6)
            ax.set_ylabel('M / its shuffled-null median'); rr_ = [S[s_]['limbus']['M_null_med'] * S[s_]['limbR_px'] / (S[s_]['pupil']['M_null_med'] * S[s_]['r_px']) for s_ in S if 'limbus' in S[s_]]
            ax.set_title('per session: pupil (red) vs limbus (green)\nlimbus null in px = %.1f-%.1fx the pupil null' % (min(rr_), max(rr_)), fontsize=9)
        else:
            ax.set_axis_off(); ax.text(0, 1, "ML limbus: M %.3f %% vs null %.3f, p %.3f\n= %.1f px vs %.1f px at r %.0f px\n\npupil: M %.3f %% vs %.3f, p %.4f\n= %.2f px vs %.2f px\n\nThe limbus test cannot exclude a limbus\nmorph of the pupil's size in px: its null\nis %.1fx the pupil's in px." % (
                L_['M'], L_['M_null_med'], L_['p'], L_['M'] * rl / 100, L_['M_null_med'] * rl / 100, rl, P_['M'], P_['M_null_med'], P_['p'], P_['M'] * rp / 100, P_['M_null_med'] * rp / 100,
                (L_['M_null_med'] * rl) / (P_['M_null_med'] * rp)), va='top', fontsize=10, family='monospace')
    fig.suptitle("Controls: end-inspiration minus end-expiration (px, + = outward) for the pupil, the limbus (lateral arcs |theta| <= 60 deg from horizontal: the only measured arcs) "
                 "and the pupil with shuffled phase (one U(0,2pi) offset per trial); grey = 95 % of 2000 shuffles.", fontsize=11)
    fig.savefig(O + "fig_controls.png", dpi=80); plt.close(fig)
# ---------------------------------------------------------------- videos and contact sheets
def video(name, mode, nf=48, cycles=2, fps=12):
    t = target(name); o, ol, cyc = t['P'], t['L'], t['cyc']; F = 1 if mode == 'true' else t['F']
    W_, H_ = 1600, 900; fig = plt.figure(figsize=(W_ / 100, H_ / 100), dpi=100); fig.patch.set_facecolor('w')
    pan = [('pupil', o['A'], RPX, C, RB, np.ones(360, bool), 'r')] if mode != 'controls' else \
          [('pupil', o['A'], RPX, C, RB, np.ones(360, bool), 'r'), ('limbus (lateral arcs)', ol['A'], LPX, LCEN, LB, LAT, 'lime'), ('pupil, SHUFFLED phase', o['A_null_rep'], RPX, C, RB, np.ones(360, bool), 'orange')]
    wimg = (0.52 if mode == 'exag' else 0.40) if mode != 'controls' else 0.215; arts = []
    for j, (lab, A, rpx, cen, rb, msk, col) in enumerate(pan):
        h = 1.3 * rpx if lab.startswith('limbus') else 1.25 * rpx; x0, x1, y0, y1 = int(cen[0] - h), int(cen[0] + h), int(max(cen[1] - h, 0)), int(min(cen[1] + h, G.shape[0]))
        ax = fig.add_axes([0.005 + j * (wimg + 0.005), 0.05, wimg, 0.8]); ax.imshow(G[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=255, extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5), interpolation='nearest')
        ax.set_xlim(cen[0] - h, cen[0] + h); ax.set_ylim(cen[1] + h, cen[1] - h); ax.set_axis_off()
        bx, by = xy(cen, rb); ax.plot(np.where(msk, bx, np.nan), np.where(msk, by, np.nan), '--', c='c', lw=0.8)
        if not msk.all(): ax.plot(np.where(~msk, bx, np.nan), np.where(~msk, by, np.nan), ':', c='0.6', lw=0.8)
        ln, = ax.plot([], [], '-', c=col, lw=1.6 if mode != 'true' else 1.0)
        for s_, l_ in SECT: ax.text(cen[0] + 1.13 * rpx * np.cos(np.radians(s_)), cen[1] + 1.13 * rpx * np.sin(np.radians(s_)), l_, color='y', fontsize=13, ha='center', va='center', weight='bold')
        if mode == 'controls':
            src = o if lab == 'pupil' else (ol if lab.startswith('limbus') else None)
            sub_ = ("M %.3f%% (null %.3f), p %.4f" % (src['M'], src['M_null_med'], src['p'])) if src is not None else ("one shuffle: M %.3f%% = the null median" % (100 * 2 * np.sqrt(np.mean(np.abs(A @ HK.T) ** 2))))
            sub_ += "\nnot significant: wobble = noise" if (src is not None and src['p'] >= 0.05) or src is None else ""
            ax.set_title(lab + "\n" + sub_, fontsize=10, color='k' if (src is not None and src['p'] < 0.05) else '0.3')
        else: ax.set_title(lab, fontsize=12)
        arts.append((ln, A, rpx, cen, rb, msk))
    zoom = None
    if mode == 'true':      # pixel-level zoom at the most-moving angle
        ang = int(np.argmax(np.abs(2 * (o['A'] @ HK.T)))); px, py = C[0] + RB[ang] * np.cos(TH[ang]), C[1] + RB[ang] * np.sin(TH[ang])
        az = fig.add_axes([0.415, 0.36, 0.115, 0.2]); az.imshow(G, cmap='gray', vmin=0, vmax=255, interpolation='nearest'); az.set_xlim(px - 5, px + 5); az.set_ylim(py + 5, py - 5)
        az.set_xticks(np.arange(int(px - 5), int(px + 6))); az.set_yticks(np.arange(int(py - 5), int(py + 6))); az.set_xticklabels([]); az.set_yticklabels([]); az.grid(c='0.5', lw=0.3)
        bx, by = xy(C, RB); sl = slice(max(ang - 10, 0), min(ang + 11, 360)); az.plot(bx[sl], by[sl], '--', c='c', lw=1); zl, = az.plot([], [], 'r-', lw=2)
        az.set_title("zoom 10x10 px at %d deg (%s)\ngrid = 1 pixel" % (DEG[ang], anat(DEG[ang])), fontsize=8, color='k'); zoom = (zl, sl)
    xr = 0.005 + len(pan) * (wimg + 0.005) + 0.01 if mode != 'true' else 0.545
    if mode == 'true': banner, bcol = "TRUE SCALE (deformation not magnified)   true amplitude +-%.2f px" % amp_px(o['A'], RPX), 'k'
    else: banner, bcol = "EXAGGERATED x%d   true amplitude +-%.2f px" % (F, amp_px(o['A'], RPX)), 'C3'
    fig.text(0.005, 0.955, banner, fontsize=26, weight='bold', color=bcol, va='center')
    fig.text(0.005, 0.905, "%s - LEFT eye - k>=2 shape (size-normalised, k=0,1 removed, gaze-corrected) - cyan dashed = mean outline%s" % (t['label'], "" if mode == 'true' else " - every panel x%d" % F), fontsize=11, va='center')
    # dial
    ad = fig.add_axes([xr, 0.56, 0.2, 0.29]); ad.set_aspect('equal'); ad.set_xlim(-1.5, 1.5); ad.set_ylim(-1.45, 1.45); ad.set_axis_off()
    ad.add_patch(Wedge((0, 0), 1, 90, 270, fc='#cfe3f5', ec='none')); ad.add_patch(Wedge((0, 0), 1, -90, 90, fc='#f8dccb', ec='none'))
    ad.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.5)); ad.text(0, 1.18, "0: end-inspiration", ha='center', fontsize=9); ad.text(0, -1.3, "180: end-expiration", ha='center', fontsize=9)
    ad.text(-1.08, 0, "inspi-\nration", ha='right', va='center', fontsize=9, color='#2060a0'); ad.text(1.08, 0, "expi-\nration", ha='left', va='center', fontsize=9, color='#a05020')
    needle, = ad.plot([0, 0], [0, 0.95], 'k-', lw=3); ptxt = ad.text(0, -0.25, "", ha='center', fontsize=12, weight='bold')
    ad.set_title("breathing phase", fontsize=11)
    # numbers
    sec, mx, mn = describe(4 * np.real(o['A'] @ HK.T) * RPX)
    info = ["%s" % t['n'], "pupil morph M %.3f%% (null %.3f) p %.4f" % (o['M'], o['M_null_med'], o['p']), "limbus M %.3f%% (null %.3f) p %.3f" % (ol['M'], ol['M_null_med'], ol['p']),
            "end-insp - end-exp: N %+.2f S %+.2f T %+.2f I %+.2f px" % (sec['nasal'], sec['superior'], sec['temporal'], sec['inferior']),
            "polarity of insp/exp uncertain (PHYSIO B0)"]
    if mode == 'controls': fig.text(0.01, 0.17, "\n".join(info), fontsize=11, va='top', family='monospace')
    else: fig.text(xr + 0.205, 0.84, "\n".join(info), fontsize=9.5, va='top', family='monospace')
    # delta r curve (true px)
    ac = fig.add_axes([xr + 0.035, 0.33, 1 - xr - 0.05, 0.19]); curves = []
    ymax = 0
    for (ln, A, rpx, cen, rb, msk), col in zip(arts, ['C3', 'C2', 'C1']):
        cl, = ac.plot([], [], '-', c=col, lw=2); dots, = ac.plot([], [], 'o', c=col, ms=3); curves.append((cl, dots, A, rpx, msk))
        ymax = max(ymax, np.nanmax(np.abs(2 * (A @ HK[msk].T))) * rpx)
    nb = null_band(o['An'], RPX); ac.fill_between(DEG, -nb, nb, color='0.88', zorder=0)
    ac.set_xlim(0, 360); ac.set_ylim(-1.35 * max(ymax, nb.max()), 1.35 * max(ymax, nb.max())); ac.axhline(0, c='k', lw=0.6)
    ac.set_xticks([0, 45, 90, 135, 180, 225, 270, 315, 360]); ac.set_xticklabels(['N', '', 'I', '', 'T', '', 'S', '', 'N'])
    ac.set_ylabel("radial change, TRUE px", fontsize=9); ac.set_title("deformation now, true px (line: fit; dots: phase-bin mean); grey: pupil null 95 %", fontsize=9)
    # HR / MAP cycle
    ah = fig.add_axes([xr + 0.035, 0.06, 1 - xr - 0.09, 0.19]); am = ah.twinx(); order = np.argsort([phase_deg(b) for b in range(12)]); ph = np.array([phase_deg(b) for b in range(12)])[order]
    hr, mp = cyc['bins'][order, 0], cyc['bins'][order, 1]; sh, sm = cyc['sem'][order, 0], cyc['sem'][order, 1]
    ah.errorbar(ph, hr, sh, fmt='-o', c='C0', ms=3, label='HR'); am.errorbar(ph, mp, sm, fmt='-s', c='C1', ms=3, label='MAP')
    ah.set_ylabel('HR, bpm (demeaned)', color='C0', fontsize=9); am.set_ylabel('MAP, mmHg (demeaned)', color='C1', fontsize=9); ah.set_xlim(-180, 180); ah.set_xticks([-180, -90, 0, 90, 180])
    ah.set_xticklabels(['-180 end-exp', '-90 insp', '0 end-insp', '90 exp', '180 end-exp'], fontsize=8)
    cur = ah.axvline(0, c='k', lw=2); ah.set_title("HR (R-R) and MAP (per-beat Finometer foot-to-foot mean)\nover the breathing cycle, same frames", fontsize=9)
    def draw(phi):
        b = int(np.argmin(np.abs(np.angle(np.exp(1j * (phi - BC))))))
        for ln, A, rpx, cen, rb, msk in arts:
            r = rb + F * fit(A, phi) * rpx; x_, y_ = xy(cen, r); ln.set_data(np.where(msk, x_, np.nan), np.where(msk, y_, np.nan))
        if zoom: zl, sl = zoom; x_, y_ = xy(C, RB + fit(o['A'], phi) * RPX); zl.set_data(x_[sl], y_[sl])
        for (cl, dots, A, rpx, msk), src in zip(curves, [o, ol, None]):
            cl.set_data(DEG, np.where(msk, fit(A, phi) * rpx, np.nan))
            if src is not None: dots.set_data(DEG[::15], np.where(msk, binv(src['bins'], b) * rpx, np.nan)[::15])
            else: dots.set_data(DEG[::15], (binv(o['bins_null'], b) * rpx)[::15])
        needle.set_data([0, 0.95 * np.sin(phi)], [0, 0.95 * np.cos(phi)]); pd_ = ((np.degrees(phi) + 180) % 360) - 180; ptxt.set_text("%+.0f deg" % pd_); cur.set_xdata([pd_, pd_])
    # contact sheet: 12 phase bins, image panels with the BIN MEAN outline (solid) and the fit (thin dashed)
    out = O + "video_%s_%s" % (name, mode); fig.canvas.draw()
    pr = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "%dx%d" % (W_, H_), "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out + ".mp4"], stdin=subprocess.PIPE)
    check = {}
    for i in range(nf * cycles):
        phi = 2 * np.pi * i / nf; draw(phi); fig.canvas.draw(); buf = np.asarray(fig.canvas.buffer_rgba()); pr.stdin.write(buf.tobytes())
        if i in (0, nf // 4, nf // 2, 3 * nf // 4): check[i] = buf.copy()
    pr.stdin.close(); pr.wait(); plt.close(fig)
    cs = np.concatenate([np.concatenate([check[0], check[nf // 4]], 1), np.concatenate([check[nf // 2], check[3 * nf // 4]], 1)], 0)
    plt.imsave(out + "_frames.png", cs[::2, ::2])
    contact(name, mode, t, F, pan, out + "_contact.png")
def contact(name, mode, t, F, pan, fn):
    nrow = len(pan); one = nrow == 1
    fig, axs = plt.subplots(2, 6, figsize=(24, 9.2), squeeze=False) if one else plt.subplots(nrow, 12, figsize=(30, 2.9 * nrow + 0.9), squeeze=False)
    for r_, (lab, A, rpx, cen, rb, msk, col) in enumerate(pan):
        src = t['P'] if lab == 'pupil' else (t['L'] if lab.startswith('limbus') else None); h = 1.3 * rpx if lab.startswith('limbus') else 1.2 * rpx
        for c_, b in enumerate(np.argsort([phase_deg(b) for b in range(12)])):
            ax = axs[c_ // 6, c_ % 6] if one else axs[r_, c_]; x0, x1, y0, y1 = int(cen[0] - h), int(cen[0] + h), int(max(cen[1] - h, 0)), int(min(cen[1] + h, G.shape[0]))
            ax.imshow(G[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=255, extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5)); ax.set_xlim(cen[0] - h, cen[0] + h); ax.set_ylim(cen[1] + h, cen[1] - h); ax.set_axis_off()
            dv = binv(src['bins'], b) if src is not None else binv(t['P']['bins_null'], b)
            bx, by = xy(cen, rb); ax.plot(np.where(msk, bx, np.nan), np.where(msk, by, np.nan), '--', c='c', lw=0.6)
            x_, y_ = xy(cen, rb + F * dv * rpx); ax.plot(np.where(msk, x_, np.nan), np.where(msk, y_, np.nan), '-', c=col, lw=1.2)
            x_, y_ = xy(cen, rb + F * fit(A, BC[b]) * rpx); ax.plot(np.where(msk, x_, np.nan), np.where(msk, y_, np.nan), ':', c='w', lw=0.7)
            ax.set_title("%s\nphase %+d%s" % (lab if (c_ == 0 and not one) else "", phase_deg(b), {0: " end-insp", 180: " end-exp", -180: " end-exp"}.get(int(phase_deg(b)), "")), fontsize=9)
    fig.suptitle(("TRUE SCALE" if F == 1 else "EXAGGERATED x%d" % F) + "  -  %s - 12 breathing-phase bins (solid = bin mean, white dotted = first-harmonic fit, cyan dashed = mean outline); true amplitude +-%.2f px" % (t['label'], amp_px(t['P']['A'], RPX)), fontsize=13, color='k' if F == 1 else 'C3')
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(fn, dpi=70 if one else 60); plt.close(fig)
if __name__ == "__main__":
    what = sys.argv[1:] or ['figs', 'videos']
    if 'figs' in what: fig_sessions(); fig_static('ML'); fig_static('POOLED'); fig_controls(); print("figs ok", flush=True)
    if 'videos' in what:
        for nm in ('ML', 'POOLED'):
            for md in ('true', 'exag', 'controls'): video(nm, md); print("video", nm, md, flush=True)
