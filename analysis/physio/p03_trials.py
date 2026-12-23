"""p03: per-trial and per-baseline-block physiological measures from the p02 beat files.

PRE-SPECIFIED windows (written before any trial value was looked at; same windows as the pupil analysis of record):
  rest = on-15 .. on-1 s (s57), stim = on .. off (LabChart Start..Stop Stimulus; s90 rule for missing marks).
  Primary per trial: mean HR (bpm), SBP, MAP (mmHg) in stim minus rest.
  Secondary: DBP; peak 5-s HR / MAP change (max and min of a 5-s running mean inside stim, minus rest mean);
  RMSSD (ms; rest vs stim; ultra-short, >= 8 successive differences required);
  Deep Breath: HR range (max-min of beat-to-beat HR) in on..on+14 vs on-15..on-1 (equal 14-s lengths);
  40-s spectral windows pre = on-40..on, post = on..on+40: ln HF RR power (0.15-0.40 Hz), RR and SBP power in the
  0.07-0.14 Hz 'Mayer' band (NOT the 5-min LF band: 40 s holds only 3-5 cycles of 0.1 Hz), EDR respiratory rate;
  BRS (sequence method) in the same 40-s windows when >= 1 sequence exists.
  Baseline blocks (Start Baseline, up to 300 s, and Slow Breathing at 0.1 Hz, up to 300 s): mean HR / SBP, RMSSD,
  ln LF (0.04-0.15) and ln HF (0.15-0.40) RR power (Welch, 120-s Hann segments, 50 % overlap), SBP LF power,
  EDR peak frequency, BRS. Slow breathing is the positive control for the spectral chain (expected: LF RR and SBP
  power up, EDR peak at ~0.1 Hz).
Event-locked time courses: HR, SBP, MAP on -20..+45 s (0.5 s grid), minus the rest-window mean.
usage: python -I p03_trials.py      (all subjects with beat files) -> PHYSIO/trials.csv, baseline_blocks.csv, evlocked.npz"""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.signal as ss
from common import OUT, SUBJECTS, LABELS, trial_windows, baseline_blocks

BEATS = os.path.join(OUT, "beats"); FS4 = 4.0
GRID = np.arange(-20, 45.01, 0.5)


def gap_interp(tb, v, t, maxgap=3.0):
    """Linear interpolation of beat values onto t; NaN where the nearest valid beats are > maxgap s apart."""
    m = np.isfinite(v); tb = tb[m]; v = v[m]
    out = np.full(len(t), np.nan)
    if len(tb) < 2: return out
    out[:] = np.interp(t, tb, v, left=np.nan, right=np.nan)
    j = np.searchsorted(tb, t); j0 = np.clip(j - 1, 0, len(tb) - 1); j1 = np.clip(j, 0, len(tb) - 1)
    out[(tb[j1] - tb[j0]) > maxgap] = np.nan
    return out


def load(sub, rec):
    fp = os.path.join(BEATS, "%s_rec%d.npz" % (sub, rec))
    if not os.path.exists(fp): return None
    z = dict(np.load(fp, allow_pickle=False)); fs = float(z['fs'])
    r = z['r'] / fs; rr = z['rr'].astype(float); ok = z['rr_ok'].astype(bool)
    D = dict(fs=fs, src=str(z['hr_source']))
    D['rr_t'] = r[1:]; D['rr'] = np.where(ok, rr, np.nan)                      # RR ending at beat i+1
    D['hr'] = 60.0 / D['rr']
    D['edr_t'] = r; D['edr'] = z['r_amp'].astype(float)
    bok = z['bp_ok'].astype(bool); tb = z['bp_tsys'] / fs
    D['bp_t'] = tb; D['sbp'] = np.where(bok, z['bp_sbp'], np.nan); D['dbp'] = np.where(bok, z['bp_dbp'], np.nan)
    D['map'] = np.where(bok, z['bp_map'], np.nan)
    # BP-derived pulse interval (for the ECG-vs-BP cross check)
    up = z['bp_up'] / fs; pi = np.diff(up); pok = bok[1:] & bok[:-1] & (pi > 0.3) & (pi < 2.0)
    D['pi_t'] = up[1:]; D['pi_hr'] = np.where(pok, 60 / pi, np.nan)
    return D


def wmean(D, key, tkey, a, b, need=0.6):
    t = np.arange(a, b, 1 / FS4); x = gap_interp(D[tkey], D[key], t)
    return np.nanmean(x) if np.isfinite(x).mean() >= need else np.nan


def run_peak(D, key, tkey, a, b, base):
    t = np.arange(a, b, 1 / FS4); x = gap_interp(D[tkey], D[key], t)
    if np.isfinite(x).mean() < 0.6 or not np.isfinite(base): return np.nan, np.nan
    k = int(5 * FS4); y = pd.Series(x).rolling(k, min_periods=int(0.8 * k), center=True).mean().values
    if not np.isfinite(y).any(): return np.nan, np.nan
    return np.nanmax(y) - base, np.nanmin(y) - base


def rmssd(D, a, b, nmin=8):
    m = (D['rr_t'] >= a) & (D['rr_t'] <= b); rr = D['rr'][m] * 1000
    d = np.diff(rr); d = d[np.isfinite(d)]
    return np.sqrt(np.mean(d ** 2)) if len(d) >= nmin else np.nan


def hr_range(D, a, b):
    m = (D['rr_t'] >= a) & (D['rr_t'] <= b); h = D['hr'][m]; h = h[np.isfinite(h)]
    return h.max() - h.min() if len(h) >= 8 else np.nan


def band_power(x, fs, bands, welch_seg=None):
    """Periodogram (Hann, linear detrend) or Welch; returns {band: power (unit^2)} and peak freq in 0.05-0.6 Hz."""
    x = x - np.nanmean(x)
    if welch_seg:
        f, p = ss.welch(x, fs, window='hann', nperseg=int(welch_seg * fs), noverlap=int(welch_seg * fs / 2), detrend='linear', nfft=4096)
    else:
        f, p = ss.periodogram(ss.detrend(x), fs, window='hann', nfft=4096)
    out = {}
    for k, (lo, hi) in bands.items():
        m = (f >= lo) & (f < hi); out[k] = np.trapezoid(p[m], f[m])
    m = (f >= 0.05) & (f <= 0.6); out['peak_f'] = f[m][np.argmax(p[m])]
    return out


def series(D, key, tkey, a, b, need=0.9, maxgap=3.0):
    t = np.arange(a, b, 1 / FS4); x = gap_interp(D[tkey], D[key], t, maxgap)
    if np.isfinite(x).mean() < need: return None
    s = pd.Series(x).interpolate(limit_direction='both').values
    return s


def edr_series(D, a, b):
    x = series(D, 'edr', 'edr_t', a, b, need=0.85)
    if x is None: return None
    bb, aa = ss.butter(2, [0.05 / (FS4 / 2), 0.7 / (FS4 / 2)], 'band'); return ss.filtfilt(bb, aa, x)


def brs_sequence(D, a, b, lag=0):
    """Sequence method (Bertinieri 1988; Parati): >= 3 consecutive beats with SBP and RR (RR lagged `lag` beats)
    moving the same way (|dSBP| >= 1 mmHg, |dRR| >= 5 ms), r >= 0.85; returns (mean slope ms/mmHg, n sequences)."""
    # pair each SBP beat with the RR interval that follows its R wave (lag 0) or the next one (lag 1)
    m = (D['bp_t'] >= a) & (D['bp_t'] <= b); tb = D['bp_t'][m]; sbp = D['sbp'][m]
    if len(tb) < 5: return np.nan, 0
    # RR interval starting after systole: rr_t marks the END beat; interval starts at rr_t - rr
    st = D['rr_t'] - D['rr']
    rr = []
    for t in tb:
        j = np.searchsorted(st, t - 0.4)       # first RR starting after this beat's R wave (systole ~0.2-0.4 s after R)
        j += lag
        rr.append(D['rr'][j] * 1000 if j < len(D['rr']) else np.nan)
    rr = np.array(rr); slopes = []
    i = 0; n = len(sbp)
    while i < n - 2:
        for sign in (1, -1):
            j = i
            while j + 1 < n and np.isfinite(sbp[j + 1]) and np.isfinite(rr[j + 1]) and np.isfinite(sbp[j]) and np.isfinite(rr[j]) \
                    and sign * (sbp[j + 1] - sbp[j]) >= 1 and sign * (rr[j + 1] - rr[j]) >= 5:
                j += 1
            if j - i >= 2:
                x, y = sbp[i:j + 1], rr[i:j + 1]
                if np.corrcoef(x, y)[0, 1] >= 0.85: slopes.append(np.polyfit(x, y, 1)[0])
                i = j; break
        else:
            i += 1; continue
    return (float(np.mean(slopes)) if slopes else np.nan), len(slopes)


def trial_rows(sub):
    T = trial_windows(sub); rows = []; ev = {}
    cache = {}
    for cond, w in T.items():
        rec = w['record']
        if rec not in cache: cache[rec] = load(sub, rec)
        D = cache[rec]
        if D is None: continue
        on, off = w['on'], w['off']; ra, rb = on - 15, on - 1
        r = dict(subject=sub, cond=cond, record=rec, on=on, off=off, stim_len=off - on, on_imputed=w['on_imputed'],
                 off_imputed=w['off_imputed'], hr_source=D['src'])
        for k, tk in (('hr', 'rr_t'), ('sbp', 'bp_t'), ('dbp', 'bp_t'), ('map', 'bp_t'), ('pi_hr', 'pi_t')):
            r[k + '_rest'] = wmean(D, k, tk, ra, rb); r[k + '_stim'] = wmean(D, k, tk, on, off)
            r['d_' + k] = r[k + '_stim'] - r[k + '_rest']
        for k, tk in (('hr', 'rr_t'), ('map', 'bp_t'), ('sbp', 'bp_t')):
            r['peakup_' + k], r['peakdown_' + k] = run_peak(D, k, tk, on, off, r[k + '_rest'])
        r['rmssd_rest'] = rmssd(D, ra, rb); r['rmssd_stim'] = rmssd(D, on, off); r['d_rmssd'] = r['rmssd_stim'] - r['rmssd_rest']
        r['hrrange_rest'] = hr_range(D, ra, rb); r['hrrange_stim'] = hr_range(D, on, on + 14); r['d_hrrange'] = r['hrrange_stim'] - r['hrrange_rest']
        bands = dict(hf=(0.15, 0.40), mayer=(0.07, 0.14))
        for lab, (a, b) in (('pre', (on - 40, on)), ('post', (on, on + 40))):
            x = series(D, 'rr', 'rr_t', a, b)
            if x is not None:
                P = band_power(x * 1000, FS4, bands); r['lnhf_' + lab] = np.log(P['hf']); r['lnmayer_rr_' + lab] = np.log(P['mayer'])
            else: r['lnhf_' + lab] = r['lnmayer_rr_' + lab] = np.nan
            x = series(D, 'sbp', 'bp_t', a, b)
            if x is not None:
                P = band_power(x, FS4, bands); r['lnmayer_sbp_' + lab] = np.log(P['mayer'])
            else: r['lnmayer_sbp_' + lab] = np.nan
            e = edr_series(D, a, b)
            r['resp_hz_' + lab] = band_power(e, FS4, dict(x=(0.05, 0.6)))['peak_f'] if e is not None else np.nan
            r['brs_' + lab], r['brs_n_' + lab] = brs_sequence(D, a, b)
        for k in ('lnhf', 'lnmayer_rr', 'lnmayer_sbp', 'resp_hz', 'brs'):
            r['d_' + k] = r[k + '_post'] - r[k + '_pre']
        # EDR amplitude (respiratory excursion) rest vs first 14 s of the stimulus (deep breath check)
        for lab, (a, b) in (('rest', (ra, rb)), ('stim', (on, on + 14))):
            e = edr_series(D, a - 10, b + 10)
            r['edr_sd_' + lab] = np.nanstd(e[int(10 * FS4):int((10 + b - a) * FS4)]) if e is not None else np.nan
        r['edr_sd_ratio'] = r['edr_sd_stim'] / r['edr_sd_rest']
        rows.append(r)
        tt = on + GRID
        ev[cond] = {k: gap_interp(D[tk], D[k], tt) - r[k + '_rest'] for k, tk in (('hr', 'rr_t'), ('sbp', 'bp_t'), ('map', 'bp_t'))}
        ev[cond]['off'] = off - on
    return rows, ev


def block_rows(sub):
    rows = []; B = baseline_blocks(sub)
    sb = [b for b in B if b['name'] == 'Slow Breathing']
    bl = [b for b in B if b['name'] == 'Start Baseline']
    pick = []
    if bl:
        for b in bl:   # a baseline ends where slow breathing starts (protocol V3 'redundant baselines')
            nxt = [s['start'] for s in sb if s['record'] == b['record'] and s['start'] > b['start']]
            b['end'] = min([b['end']] + nxt)
        b = max(bl, key=lambda b: b['end'] - b['start']); pick.append(dict(b, end=min(b['end'], b['start'] + 300)))
    if sb:
        b = sb[-1]; pick.append(dict(b, end=min(b['end'], b['start'] + 300)))
    for b in pick:
        D = load(sub, b['record'])
        if D is None: continue
        a, e = b['start'], b['end']
        r = dict(subject=sub, block=b['name'], record=b['record'], start=a, dur=e - a, hr_source=D['src'])
        r['hr'] = wmean(D, 'hr', 'rr_t', a, e); r['sbp'] = wmean(D, 'sbp', 'bp_t', a, e); r['map'] = wmean(D, 'map', 'bp_t', a, e)
        r['rmssd'] = rmssd(D, a, e)
        bands = dict(lf=(0.04, 0.15), hf=(0.15, 0.40))
        x = series(D, 'rr', 'rr_t', a, e, need=0.8)
        if x is not None:
            P = band_power(x * 1000, FS4, bands, welch_seg=120); r['lnlf_rr'] = np.log(P['lf']); r['lnhf_rr'] = np.log(P['hf']); r['rr_peak_f'] = P['peak_f']
        x = series(D, 'sbp', 'bp_t', a, e, need=0.8, maxgap=5)
        if x is not None:
            P = band_power(x, FS4, bands, welch_seg=120); r['lnlf_sbp'] = np.log(P['lf']); r['lnhf_sbp'] = np.log(P['hf'])
        x = series(D, 'edr', 'edr_t', a, e, need=0.8)
        if x is not None:
            bb, aa = ss.butter(2, [0.05 / 2, 0.7 / 2], 'band'); P = band_power(ss.filtfilt(bb, aa, x), FS4, dict(z=(0.05, 0.6)), welch_seg=60)
            r['edr_peak_f'] = P['peak_f']
        r['brs'], r['brs_n'] = brs_sequence(D, a, e)
        rows.append(r)
    return rows


if __name__ == "__main__":
    TR, BL, EV = [], [], {}
    for sub in SUBJECTS:
        if not glob.glob(os.path.join(BEATS, sub + "_rec*.npz")): continue
        r, ev = trial_rows(sub); TR += r; EV[sub] = ev; BL += block_rows(sub)
        print(sub, len(r), "trials", flush=True)
    pd.DataFrame(TR).to_csv(os.path.join(OUT, "trials.csv"), index=False)
    pd.DataFrame(BL).to_csv(os.path.join(OUT, "baseline_blocks.csv"), index=False)
    np.save(os.path.join(OUT, "evlocked.npy"), dict(grid=GRID, ev=EV), allow_pickle=True)
