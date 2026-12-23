"""p08: breathing (PRESPEC_BREATHING.md B0, B-a, B-b) per session.
B0  respiration estimators (EDR, RSA, SBP, pulse amplitude, video: pupil-centre y/x, ECC eye shift dy, lid brightness),
    60-s window rates, agreement with EDR (RSA for KC/ML), respiratory-band coherence with the reference.
B-a respiratory-phase-locked pupil SIZE in normal breathing; HR / SBP as positive controls; circular-shift nulls.
B-b Deep Breath event-locked pupil (calibration pass); slow breathing 0.1-Hz pupil power / coherence / lag.
Saves the 10-Hz phase series per record for p09 (shape).
usage: python -I p08_breathing.py <subject> [...]  -> PHYSIO/breathing/<sub>.json, <sub>.npz, qc/breath_<sub>.png"""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.signal as ss
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import OUT, manifest, trial_windows, baseline_blocks
from p03_trials import load, gap_interp
from p05_coherence import part_maps, CACHE, san, binned, fill_short

FS = 10.0; NSH = 500
REF_OVERRIDE = os.environ.get("REF")          # sensitivity: REF=HR uses the RSA (band-passed HR) as the phase reference
BO = os.path.join(OUT, "breathing" if not REF_OVERRIDE else "breathing_ref" + REF_OVERRIDE); os.makedirs(BO, exist_ok=True)
POINT = ('End Task', 'Start Stimulus', 'Stop Stimulus', 'Start Baseline', 'Stimulus Start', 'Stimulus End')


def excluded(sub, rec):
    """[(a, b)] LabChart intervals that are NOT normal breathing: every labelled block except Start Baseline
    (label-5 .. End Task+30 s); stimulus blocks label-5 .. off+30 (s90 off rule)."""
    M = manifest(sub); out = []
    for r in M['labchart']['records']:
        if r['record'] != rec: continue
        cms = r['comments']
        for i, (t, x) in enumerate(cms):
            if x in POINT or x.upper().startswith('BP CAL'): continue
            end = next((t2 for t2, x2 in cms[i + 1:i + 12] if 'End Task' in x2), t + 60)
            out.append((t - 5, end + 30))
    for t in trial_windows(sub).values():
        if t['record'] == rec: out.append((t['label'] - 5, t['off'] + 30))
    return out


def video_series(sub):
    """{record: dict(t, size, cx, cy, edy, edx, bright)} LEFT-eye calibration pass on LabChart time."""
    M = manifest(sub); res = {}
    for R in M['recordings']:
        if R['eye'] != 'LEFT': continue
        fps = R['fps']
        for v, rec, c, b in part_maps(R):
            fl = glob.glob(os.path.join(CACHE, "calib_" + san(v['file']) + "_*.npz"))
            if not fl: continue
            z = np.load(fl[0]); p = z['pupil']; n = len(p); tl = (np.arange(n) / fps - c) / b
            good = np.isfinite(p[:, 2]) & (p[:, 3] >= 0.6) & (z['blink'][:n] == 0)
            d = dict(t=tl, size=np.where(good, p[:, 2], np.nan), cx=np.where(good, p[:, 0], np.nan), cy=np.where(good, p[:, 1], np.nan),
                     edx=z['eye_dx'][:n].astype(float), edy=z['eye_dy'][:n].astype(float),
                     bright=np.where(z['blink'][:n] == 0, z['bright'][:n], np.nan).astype(float))
            med = ss.medfilt(np.nan_to_num(d['size'], nan=np.nanmedian(d['size'])), int(fps) | 1)
            d['size'][np.abs(d['size'] - med) > 0.1 * med] = np.nan
            keep = tl >= 0
            if rec in res:
                for k in d: res[rec][k] = np.r_[res[rec][k], d[k][keep]]
            else: res[rec] = {k: d[k][keep] for k in d}
    return res


def runs_filter(x, lo, hi, minlen=30.0):
    """band-pass every finite run >= minlen s; NaN elsewhere."""
    y = np.full(len(x), np.nan); m = np.isfinite(x)
    if not m.any(): return y
    b, a = ss.butter(2, [lo / (FS / 2), hi / (FS / 2)], 'band')
    d = np.diff(np.r_[0, m.astype(int), 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
    for s, e in zip(st, en):
        if (e - s) >= minlen * FS: y[s:e] = ss.filtfilt(b, a, x[s:e] - np.mean(x[s:e]))
    return y


def runs_hilbert(x, minlen=30.0):
    ph = np.full(len(x), np.nan); env = np.full(len(x), np.nan); m = np.isfinite(x)
    d = np.diff(np.r_[0, m.astype(int), 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
    for s, e in zip(st, en):
        if (e - s) >= minlen * FS:
            h = ss.hilbert(x[s:e]); ph[s:e] = np.angle(h); env[s:e] = np.abs(h)
    return ph, env


WIN = 30.0     # deviation from PRESPEC (60 s): inter-trial normal-breathing stretches are mostly < 60 s long


def win_rate(x):
    f, p = ss.periodogram(ss.detrend(x), FS, window='hann', nfft=4096)
    m = (f >= 0.10) & (f <= 0.60); mb = (f >= 0.05) & (f <= 1.0)
    i = np.argmax(p[m]); pr = p[m][i] / np.median(p[mb])
    if f[m][i] < 0.105: pr = 0.0          # maximum at the lower band edge = drift, not a respiratory peak (not 'clear')
    return f[m][i], pr


def dev(x, sec=30.0, pct=False):
    s = pd.Series(x); med = s.rolling(int(sec * FS), center=True, min_periods=int(sec * FS / 3)).median().values
    return 100 * (x / med - 1) if pct else x - med


def lockstats(x, phi, recid, rng, nsh=NSH):
    """first-harmonic A = mean(x e^{i phi}); Insp-Exp; 12-bin histogram; circular-shift null within records."""
    def stats(ph):
        m = np.isfinite(x) & np.isfinite(ph)
        if m.sum() < 200: return None
        A = np.mean(x[m] * np.exp(1j * ph[m])); ins = ph[m] < 0
        ie = np.mean(x[m][ins]) - np.mean(x[m][~ins])
        h = np.array([np.mean(x[m][(ph[m] >= -np.pi + k * np.pi / 6) & (ph[m] < -np.pi + (k + 1) * np.pi / 6)]) for k in range(12)])
        return A, ie, h, int(m.sum())
    o = stats(phi)
    if o is None: return None
    nullA, nullIE, nullH = [], [], []
    for _ in range(nsh):
        ph2 = phi.copy()
        for r in np.unique(recid):
            idx = np.where(recid == r)[0]; L = len(idx)
            if L < int(70 * FS): continue
            k = rng.integers(int(30 * FS), L - int(30 * FS)); ph2[idx] = np.roll(phi[idx], k)
        s = stats(ph2)
        if s: nullA.append(abs(s[0])); nullIE.append(s[1]); nullH.append(s[2])
    nullA = np.array(nullA); nullIE = np.array(nullIE); nullH = np.array(nullH)
    return dict(amp=float(2 * abs(o[0])), phase=float(np.angle(o[0])), ie=float(o[1]), n=o[3], hist=o[2].tolist(),
                p_amp=float((1 + (nullA >= abs(o[0])).sum()) / (len(nullA) + 1)),
                p_ie=float((1 + (np.abs(nullIE) >= abs(o[1])).sum()) / (len(nullIE) + 1)),
                null_amp95=float(2 * np.percentile(nullA, 95)), null_hist_lo=np.percentile(nullH, 2.5, 0).tolist(),
                null_hist_hi=np.percentile(nullH, 97.5, 0).tolist())


def run(sub):
    V = video_series(sub); rng = np.random.default_rng(7)
    T = trial_windows(sub); BB = baseline_blocks(sub)
    recs = sorted(set(V) & set(int(os.path.basename(f).split('_rec')[1].split('.')[0]) for f in glob.glob(os.path.join(OUT, "beats", sub + "_rec*.npz"))))
    S = {}; out = dict(subject=sub, records=recs)
    for rec in recs:
        D = load(sub, rec); v = V[rec]; dur = max(D['rr_t'].max(), D['bp_t'].max()) + 1; grid = np.arange(0, dur, 1 / FS)
        # EDR only at beats whose adjacent RR interval is valid (clipped / noisy ECG stretches excluded)
        fr = np.isfinite(D['rr']); bv = np.r_[fr, False] | np.r_[False, fr]
        edr = np.where(bv, D['edr'], np.nan)
        sig = dict(EDR=gap_interp(D['edr_t'], edr, grid) if D['src'] == 'ECG' else np.full(len(grid), np.nan),
                   RSA=gap_interp(D['rr_t'], D['rr'] * 1000, grid), HR=gap_interp(D['rr_t'], D['hr'], grid),
                   SBP=gap_interp(D['bp_t'], D['sbp'], grid, maxgap=5.0), PP=gap_interp(D['bp_t'], D['sbp'] - D['dbp'], grid, maxgap=5.0))
        for k, kk in (('vid_cy', 'cy'), ('vid_cx', 'cx'), ('vid_eyedy', 'edy'), ('vid_lid', 'bright'), ('pupil', 'size')):
            sig[k] = fill_short(binned(v['t'], v[kk], grid), 1.0)
        normal = np.ones(len(grid), bool)
        for a, b in excluded(sub, rec): normal[(grid >= a) & (grid <= b)] = False
        S[rec] = dict(grid=grid, sig=sig, normal=normal)
    ref_name = REF_OVERRIDE or ('EDR' if load(sub, recs[0])['src'] == 'ECG' else 'PP')
    out['ref'] = ref_name; cmp_name = 'EDR' if ref_name == 'EDR' else 'RSA'
    # ---- B0: windowed rates
    EST = ['EDR', 'RSA', 'SBP', 'PP', 'vid_cy', 'vid_cx', 'vid_eyedy', 'vid_lid']
    rows = []
    for rec, d in S.items():
        bp = {k: runs_filter(np.where(d['normal'], d['sig'][k], np.nan), 0.08, 0.7) for k in EST}
        d['bp'] = bp; L = int(WIN * FS)
        for a in range(0, len(d['grid']) - L, int(WIN / 2 * FS)):
            r = dict(record=rec, t=d['grid'][a])
            for k in EST:
                x = bp[k][a:a + L]
                if np.isfinite(x).mean() >= 0.9:
                    f, pr = win_rate(np.nan_to_num(x, nan=0.0)); r[k] = f; r[k + '_prom'] = pr
            rows.append(r)
    W = pd.DataFrame(rows)
    agree = {}
    for k in EST:
        if k not in W or cmp_name not in W or k == cmp_name: continue
        m = W[k].notna() & W[cmp_name].notna()
        if m.sum() < 3: continue
        dfr = (W.loc[m, k] - W.loc[m, cmp_name]).abs()
        clear = m & (W[k + '_prom'] >= 3) & (W[cmp_name + '_prom'] >= 3)
        agree[k] = dict(n_win=int(m.sum()), within_003=float((dfr <= 0.03).mean()), med_absdiff=float(dfr.median()),
                        n_clear=int(clear.sum()), within_003_clear=float(((W.loc[clear, k] - W.loc[clear, cmp_name]).abs() <= 0.03).mean()) if clear.sum() else np.nan)
    cons = []
    for _, r in W.iterrows():
        fs_ = [r[k] for k in EST if k in r and np.isfinite(r.get(k, np.nan)) and r.get(k + '_prom', 0) >= 3]
        if fs_: cons.append(np.median(fs_))
    out['rate_hz'] = float(np.median(cons)) if cons else np.nan; out['rate_bpm'] = out['rate_hz'] * 60
    out['rate_iqr_hz'] = [float(np.percentile(cons, 25)), float(np.percentile(cons, 75))] if cons else None
    out['n_windows'] = len(W); out['agreement_vs'] = cmp_name; out['agreement'] = agree
    out['est_rate_median'] = {k: float(W[k].median()) for k in EST if k in W and W[k].notna().any()}
    # ---- B0 coherence of each estimator with the comparator (EDR / RSA), 30-s Hann segments, respiratory band
    f0 = out['rate_hz'] if np.isfinite(out['rate_hz']) else 0.25; blo, bhi = max(0.10, f0 - 0.05), f0 + 0.05
    cohs = {}
    for k in EST:
        if k == cmp_name: continue
        Sxy = Sxx = Syy = 0; nseg = 0; L = int(WIN * FS); w = np.hanning(L)
        for rec, d in S.items():
            u_, v_ = d['bp'][k], d['bp'][cmp_name]
            for a0 in range(0, len(u_) - L, L // 2):
                u = u_[a0:a0 + L]; v = v_[a0:a0 + L]
                if np.isfinite(u).mean() < 0.95 or np.isfinite(v).mean() < 0.95: continue
                U = np.fft.rfft(np.nan_to_num(u) * w); Vv = np.fft.rfft(np.nan_to_num(v) * w)
                Sxy = Sxy + U * np.conj(Vv); Sxx = Sxx + np.abs(U) ** 2; Syy = Syy + np.abs(Vv) ** 2; nseg += 1
        if nseg >= 4:
            fq = np.fft.rfftfreq(L, 1 / FS); m = (fq >= blo) & (fq <= bhi); C = np.abs(Sxy) ** 2 / (Sxx * Syy)
            cohs[k] = dict(coh=float(C[m].mean()), n_seg=nseg, bias_1_over_n=1.0 / nseg)
    out['coherence_vs_' + cmp_name] = cohs
    # ---- reference phase
    f0 = out['rate_hz'] if np.isfinite(out['rate_hz']) else 0.25; lo, hi = max(0.08, f0 - 0.07), f0 + 0.07
    out['band'] = [lo, hi]
    allref, allhr = [], []
    for rec, d in S.items():
        d['ref'] = runs_filter(np.where(d['normal'], d['sig'][ref_name], np.nan), lo, hi)
        d['hrb'] = runs_filter(np.where(d['normal'], d['sig']['HR'], np.nan), lo, hi)
        allref.append(d['ref']); allhr.append(d['hrb'])
    R_ = np.concatenate(allref); H_ = np.concatenate(allhr); best = (0, 0)
    for lag in range(0, int(1.5 * FS) + 1):
        a = R_[:len(R_) - lag]; b = H_[lag:]; m = np.isfinite(a) & np.isfinite(b)
        if m.sum() > 500:
            c = np.corrcoef(a[m], b[m])[0, 1]
            if abs(c) > abs(best[1]): best = (lag / FS, c)
    sgn = 1.0 if best[1] >= 0 else -1.0; out['polarity'] = dict(lag_s=best[0], corr_ref_hr=best[1], flipped=sgn < 0)
    # independent polarity check: Deep Breath onset (deep inspiration) on the oriented, broadly filtered reference
    db = T.get('Deep Breath')
    if db and db['record'] in S:
        d = S[db['record']]; x = sgn * runs_filter(d['sig'][ref_name], 0.03, 0.7, minlen=20)
        g = d['grid']; pre = np.nanmean(x[(g >= db['on'] - 4) & (g < db['on'])]); post = np.nanmean(x[(g >= db['on'] + 1) & (g < db['on'] + 4)])
        sd = np.nanstd(x[(g >= db['on'] - 30) & (g < db['on'] - 4)])
        out['deepbreath_polarity'] = dict(delta_sd=float((post - pre) / sd) if sd > 0 else np.nan)
    phis, xs, hrs, sbps, recid = [], [], [], [], []
    for rec, d in S.items():
        ph, env = runs_hilbert(sgn * d['ref']); ph[env < 0.3 * np.nanmedian(env)] = np.nan; d['phi'] = ph
        # same reference, same orientation, over the WHOLE record (for p09: the pre-stimulus rest windows lie inside
        # the excluded stimulus blocks); slow breathing / meditation blocks are still blanked
        whole = d['sig'][ref_name].copy()
        for b_ in baseline_blocks(sub):
            if b_['record'] == rec and b_['name'] == 'Slow Breathing': whole[(d['grid'] >= b_['start']) & (d['grid'] <= b_['end'])] = np.nan
        pa, ea = runs_hilbert(sgn * runs_filter(whole, lo, hi)); pa[ea < 0.3 * np.nanmedian(ea)] = np.nan; d['phi_all'] = pa
        phis.append(ph); xs.append(np.where(d['normal'], dev(d['sig']['pupil'], pct=True), np.nan))
        hrs.append(np.where(d['normal'], dev(d['sig']['HR']), np.nan)); sbps.append(np.where(d['normal'], dev(d['sig']['SBP']), np.nan))
        recid.append(np.full(len(ph), rec))
    phi = np.concatenate(phis); recid = np.concatenate(recid)
    out['lock'] = {}
    for name, x in (('pupil', np.concatenate(xs)), ('HR', np.concatenate(hrs)), ('SBP', np.concatenate(sbps))):
        out['lock'][name] = lockstats(x, phi, recid, rng)
    out['normal_min'] = float(sum(d['normal'].sum() for d in S.values()) / FS / 60)
    out['phase_valid_min'] = float(np.isfinite(phi).sum() / FS / 60)
    # ---- B-b deep breath event-locked pupil (calib size)
    ev = {}
    gl = np.arange(-20, 45.01, 0.5)
    if db and db['record'] in S:
        d = S[db['record']]; g = d['grid']; p = d['sig']['pupil']
        base = np.nanmean(p[(g >= db['on'] - 15) & (g < db['on'] - 1)])
        ps = pd.Series(p).rolling(int(FS), center=True, min_periods=3).median().values      # 1-s median: 1/4-scale detector noise
        base = np.nanmean(ps[(g >= db['on'] - 15) & (g < db['on'] - 1)])
        ev['pupil'] = (100 * (np.interp(db['on'] + gl, g, ps, left=np.nan, right=np.nan) / base - 1)).tolist()
        for k in ('HR', 'SBP'):
            y = d['sig'][k]; b0 = np.nanmean(y[(g >= db['on'] - 15) & (g < db['on'] - 1)])
            ev[k] = (np.interp(db['on'] + gl, g, y, left=np.nan, right=np.nan) - b0).tolist()
        ev['off'] = db['off'] - db['on']
    out['deepbreath_ev'] = ev
    # ---- B-b slow breathing vs baseline (pupil 0.07-0.13 Hz)
    sb = [b for b in BB if b['name'] == 'Slow Breathing']; bl = [b for b in BB if b['name'] == 'Start Baseline']
    SBR = {}
    def blockseries(b, key):
        if b['record'] not in S: return None
        d = S[b['record']]; g = d['grid']; m = (g >= b['start'] + 20) & (g <= min(b['end'], b['start'] + 300))
        x = d['sig'][key][m]
        return x if np.isfinite(x).mean() >= 0.5 else None
    def band_pow(x):
        x = pd.Series(x).interpolate(limit_direction='both').values; f, p = ss.welch(ss.detrend(x), FS, nperseg=int(60 * FS))
        m = (f >= 0.07) & (f <= 0.13); return np.trapezoid(p[m], f[m])
    if sb:
        xs_ = blockseries(sb[-1], 'pupil'); xb = blockseries(max(bl, key=lambda b: b['end'] - b['start']), 'pupil') if bl else None
        if xs_ is not None:
            ms = np.nanmean(xs_)
            if xb is not None: SBR['ln_pow_ratio'] = float(np.log(band_pow(100 * xs_ / ms) / band_pow(100 * xb / np.nanmean(xb))))
            for k in ('SBP', 'RSA'):
                y = blockseries(sb[-1], k)
                if y is None: continue
                a = pd.Series(xs_).interpolate(limit_direction='both').values; c_ = pd.Series(y).interpolate(limit_direction='both').values
                f, Cxy = ss.coherence(ss.detrend(a), ss.detrend(c_), FS, nperseg=int(60 * FS))
                f, Pxy = ss.csd(ss.detrend(a), ss.detrend(c_), FS, nperseg=int(60 * FS))
                m = (f >= 0.07) & (f <= 0.13); i = np.argmax(Cxy[m])
                SBR['coh_' + k] = float(Cxy[m][i]); SBR['f_' + k] = float(f[m][i])
                # phase of pupil relative to k (positive = pupil lags)
                SBR['lag_deg_' + k] = float(-np.degrees(np.angle(Pxy[m][i])))
                SBR['lag_s_' + k] = SBR['lag_deg_' + k] / 360 / f[m][i]
            SBR['pupil_sb_ts'] = (100 * xs_ / ms - 100).tolist()[:3000]
    out['slowbreathing'] = SBR
    json.dump(out, open(os.path.join(BO, sub + ".json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(BO, sub + "_phase.npz"), **{"grid_%d" % r: S[r]['grid'] for r in S}, **{"phi_%d" % r: S[r]['phi'] for r in S}, **{"phiall_%d" % r: S[r]['phi_all'] for r in S})
    W.to_csv(os.path.join(BO, sub + "_windows.csv"), index=False)
    qc(sub, S, out, W, EST, ref_name, sgn)
    print(sub, "ref", ref_name, "rate %.3f Hz" % out['rate_hz'], "polarity", out['polarity'], out.get('deepbreath_polarity'),
          {k: (round(v['amp'], 3), round(v['p_amp'], 3), round(v['ie'], 3), round(v['p_ie'], 3)) for k, v in out['lock'].items() if v}, flush=True)


def qc(sub, S, out, W, EST, ref_name, sgn):
    fig = plt.figure(figsize=(20, 13)); gs = fig.add_gridspec(3, 4)
    # 60-s excerpt of normal breathing with the most estimators
    best = None
    for rec, d in S.items():
        L = int(60 * FS)
        for a in range(0, len(d['grid']) - L, int(15 * FS)):
            if not d['normal'][a:a + L].all(): continue
            sc = sum(np.isfinite(d['bp'][k][a:a + L]).mean() > 0.95 for k in EST) + np.isfinite(d['phi'][a:a + L]).mean()
            if best is None or sc > best[0]: best = (sc, rec, a)
    ax = fig.add_subplot(gs[0:2, 0:3])
    if best:
        _, rec, a = best; d = S[rec]; sl = slice(a, a + int(60 * FS)); t = d['grid'][sl]
        for i, k in enumerate(EST + ['pupil']):
            x = d['bp'][k][sl] if k != 'pupil' else runs_filter(np.where(d['normal'], d['sig']['pupil'], np.nan), 0.08, 0.7)[sl]
            if k == ref_name: x = sgn * x
            if not np.isfinite(x).any(): continue
            z = (x - np.nanmean(x)) / np.nanstd(x)
            ax.plot(t, z - 3 * i, lw=1.2 if k in (ref_name, 'pupil') else 0.8, color='C3' if k == ref_name else ('k' if k == 'pupil' else 'C%d' % (i % 10)))
            ax.text(t[0] - 1, -3 * i, k + (" (ref, oriented)" if k == ref_name else ""), ha='right', va='center', fontsize=8)
        ph = d['phi'][sl]
        for j in np.where(np.diff(np.sign(np.nan_to_num(ph))) > 0)[0]: ax.axvline(t[j], color='g', lw=0.6, alpha=0.6)
        ax.set_title("%s rec%d, normal breathing excerpt; band-passed 0.08-0.7 Hz, z-scored; green = phase 0 (end-inspiration)" % (sub, rec), fontsize=9)
        ax.set_yticks([]); ax.set_xlabel("LabChart s")
    ax = fig.add_subplot(gs[0:2, 3]); cmp = out['agreement_vs']
    for i, k in enumerate(EST):
        if k in W and cmp in W and k != cmp: ax.plot(W[cmp], W[k], 'o', ms=3, label=k, color='C%d' % (i % 10), alpha=0.7)
    ax.plot([0.1, 0.6], [0.1, 0.6], 'k-', lw=0.5); ax.set_xlabel("%s rate (Hz)" % cmp); ax.set_ylabel("estimator rate (Hz)"); ax.legend(fontsize=7)
    ax.set_title("30-s window rates vs %s; consensus %.3f Hz (%.1f /min)" % (cmp, out['rate_hz'], out['rate_bpm']), fontsize=9)
    cen = -np.pi + np.pi / 12 + np.arange(12) * np.pi / 6
    for j, k in enumerate(('pupil', 'HR', 'SBP')):
        L_ = out['lock'].get(k); ax = fig.add_subplot(gs[2, j])
        if not L_: continue
        ax.fill_between(cen, L_['null_hist_lo'], L_['null_hist_hi'], color='0.85', label='95 % null (circular shifts)')
        ax.plot(cen, L_['hist'], 'o-', color='k'); ax.axvline(0, color='g', lw=0.8); ax.axhline(0, color='k', lw=0.5)
        ax.set_title("%s vs resp. phase: amp %.3f (p %.3f), Insp-Exp %+.3f (p %.3f)" % (k, L_['amp'], L_['p_amp'], L_['ie'], L_['p_ie']), fontsize=8)
        ax.set_xlabel("phase (rad); <0 inspiration, >0 expiration"); ax.set_ylabel({'pupil': '% size', 'HR': 'bpm', 'SBP': 'mmHg'}[k])
        if j == 0: ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[2, 3]); ev = out['deepbreath_ev']
    if ev:
        gl = np.arange(-20, 45.01, 0.5); ax.plot(gl, ev['pupil'], 'k', label='pupil %'); ax.plot(gl, ev['SBP'], 'C0', label='SBP mmHg'); ax.plot(gl, ev['HR'], 'C3', label='HR bpm')
        ax.axvline(0, color='k', lw=0.6); ax.axvline(ev['off'], color='k', ls='--', lw=0.6); ax.legend(fontsize=7); ax.set_title("Deep Breath (calib pupil size)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "qc", "breath_%s%s.png" % (sub, "_ref" + REF_OVERRIDE if REF_OVERRIDE else "")), dpi=75); plt.close(fig)


if __name__ == "__main__":
    for s in sys.argv[1:]: run(s)
