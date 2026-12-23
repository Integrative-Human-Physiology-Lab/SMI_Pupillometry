"""p02: beat detection per subject and LabChart record.
ECG -> R peaks (NeuroKit2 'neurokit' detector on nk.ecg_clean), artefact correction with the Kubios / Lipponen-Tarvainen
(2019) algorithm (nk.signal_fixpeaks, iterative); the share of corrected beats is reported.
Finometer finger BP (continuous, mmHg, 1 kHz) -> beat-to-beat SBP / DBP / MAP: upstroke = max dP/dt, foot (DBP) =
minimum in the 300 ms before it, SBP = maximum up to the next foot, MAP = waveform mean foot-to-foot.
Physiocal (Finometer self-calibration: flat / step), saturation (>= 199.5 mmHg) and off-finger (< 20 mmHg) samples
are masked; beats touching the mask or outside physiological limits / > 25 mmHg from an 11-beat running median are
invalid. Subjects without a working ECG (KC, ML: "plugged into wrong input") get pulse intervals from the BP upstrokes,
corrected with the same Kubios algorithm.
EDR: R-peak amplitude (or, without ECG, pulse pressure) series = derived respiration.
usage: python -I p02_beats.py <subject> [<subject> ...]       writes PHYSIO/beats/<subject>_rec<k>.npz + QC figures"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, scipy.signal as ss
import neurokit2 as nk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import OUT, open_adi, get, trial_windows, baseline_blocks, manifest

BEATS = os.path.join(OUT, "beats"); QC = os.path.join(OUT, "qc"); os.makedirs(BEATS, exist_ok=True); os.makedirs(QC, exist_ok=True)


def ecg_usable(x):
    """A connected ECG channel has a ~1.65 V offset and >= 0.3 V p1-p99 range; a disconnected one sits at 0 V."""
    if x is None: return False
    p1, p99 = np.percentile(x, [1, 99])
    return (p99 - p1) > 0.2 and np.median(x) > 0.5


def pick_ecg(f, rec):
    best = None
    for c in f.channels:
        if c.name.strip().upper() != 'ECG' or c.n_samples[rec] == 0: continue
        x = np.asarray(c.get_data(rec + 1), float)
        if ecg_usable(x):
            r = np.subtract(*np.percentile(x, [99, 1]))
            if best is None or r > best[1]: best = (x, r, c.id)
    return (best[0], best[2]) if best else (None, None)


def ecg_mask(ecg, fs):
    """Clipped ECG (amplifier rails ~0 V / ~3.27 V) or a lead-off stretch: masked, dilated by 1 s. RR intervals that
    touch the mask are invalid (not interpolated)."""
    import scipy.ndimage as nd
    rail = ((ecg < 0.05) | (ecg > 3.25)).astype(float)
    bad = nd.uniform_filter1d(rail, int(0.03 * fs)) > 0.99          # >= 30 ms on a rail (an R peak only touches it)
    w = int(1.0 * fs)
    return nd.maximum_filter1d(bad.astype(np.uint8), 2 * w + 1) > 0


def r_peaks(ecg, fs):
    clean = nk.ecg_clean(ecg, sampling_rate=fs, method="neurokit")
    # polarity decided on a 300-s stretch (nk.ecg_invert's rolling window needs O(n*fs) memory on hour-long records)
    seg = clean[len(clean) // 3:len(clean) // 3 + int(300 * fs)]
    _, was_inv = nk.ecg_invert(seg, sampling_rate=fs, show=False)
    inv = -clean if was_inv else clean
    _, info = nk.ecg_peaks(inv, sampling_rate=fs, method="neurokit", correct_artifacts=False)
    pk = np.asarray(info["ECG_R_Peaks"], int)
    # refine to the local maximum of the cleaned (polarity-corrected) signal, +-25 ms
    w = int(0.025 * fs)
    pk = np.array([max(0, p - w) + int(np.argmax(inv[max(0, p - w):p + w + 1])) for p in pk])
    return inv, pk, bool(was_inv)


def fix_peaks(pk, fs, valid=None):
    """Kubios artefact correction. Returns corrected peaks and counts of each artefact type."""
    if len(pk) < 10: return pk, dict(ectopic=0, missed=0, extra=0, longshort=0, n=len(pk))
    art, clean = nk.signal_fixpeaks(pk, sampling_rate=fs, iterative=True, method="Kubios", show=False)
    cnt = {k: int(len(art.get(k, []))) for k in ("ectopic", "missed", "extra", "longshort")}
    cnt['n'] = len(pk)
    return np.asarray(clean, int), cnt


def bp_mask(bp, fs):
    bad = (bp < 20) | (bp >= 199.5)
    # flat runs (Physiocal holds the cuff pressure; the pulse disappears): pulse range over 1.5 s < 4 mmHg
    import scipy.ndimage as nd
    w = int(1.5 * fs)
    bad |= (nd.maximum_filter1d(bp, w) - nd.minimum_filter1d(bp, w)) < 4.0
    w2 = int(0.4 * fs)                       # Physiocal plateaus: ~0.5-1 s steps with ~1.5 mmHg ripple (KC 318-320 s)
    bad |= (nd.maximum_filter1d(bp, w2) - nd.minimum_filter1d(bp, w2)) < 2.5
    # dilate by 1 s
    k = int(1.0 * fs)
    bad = nd.maximum_filter1d(bad.astype(np.uint8), 2 * k + 1) > 0
    return bad


def bp_beats(bp, fs, mask):
    b, a = ss.butter(3, 15 / (fs / 2)); y = ss.filtfilt(b, a, bp)
    dy = np.gradient(y) * fs
    # adaptive height: 30 % of the running 90th percentile of dP/dt over 10 s
    step = int(fs); idx = np.arange(0, len(dy), step)
    ref = np.array([np.percentile(dy[max(0, i - 5 * step):i + 5 * step], 90) for i in idx])
    ref = np.interp(np.arange(len(dy)), idx, ref)
    up, _ = ss.find_peaks(dy, distance=int(0.33 * fs), height=np.maximum(0.3 * ref, 50.0))
    n = len(up); foot = np.zeros(n, int); sbp = np.full(n, np.nan); dbp = np.full(n, np.nan); mp = np.full(n, np.nan)
    tsys = np.zeros(n, int)
    for i, u in enumerate(up):
        a0 = max(0, u - int(0.3 * fs)); foot[i] = a0 + int(np.argmin(y[a0:u + 1]))
    for i, u in enumerate(up):
        e = up[i + 1] if i + 1 < n else min(len(y) - 1, u + int(0.6 * fs))
        e2 = min(e, u + int(0.45 * fs))
        tsys[i] = u + int(np.argmax(y[u:e2 + 1])); sbp[i] = y[tsys[i]]; dbp[i] = y[foot[i]]
        nf = foot[i + 1] if i + 1 < n else None
        if nf is not None and nf > foot[i]: mp[i] = y[foot[i]:nf].mean()
    ok = np.ones(n, bool)
    for i in range(n):
        nf = foot[i + 1] if i + 1 < n else min(len(y) - 1, up[i] + int(0.6 * fs))
        if mask[foot[i]:nf + 1].any(): ok[i] = False
    pp = sbp - dbp
    ok &= (sbp > 50) & (sbp < 250) & (dbp > 20) & (dbp < 150) & (pp > 10) & np.isfinite(mp)
    if n > 11:
        med = ss.medfilt(sbp, 11)
        ok &= np.abs(sbp - med) < 25
        medd = ss.medfilt(dbp, 11); ok &= np.abs(dbp - medd) < 20
    ibi = np.diff(up) / fs
    ok[1:] &= (ibi > 0.3) & (ibi < 2.0)
    return dict(up=up, foot=foot, tsys=tsys, sbp=sbp, dbp=dbp, map=mp, ok=ok)


def interesting_records(sub):
    T = trial_windows(sub); B = baseline_blocks(sub)
    return sorted(set([t['record'] for t in T.values()] + [b['record'] for b in B]))


def process(sub):
    f = open_adi(sub); T = trial_windows(sub); summary = []
    for rec in interesting_records(sub):
        bp, fs = get(f, 'BP', rec)
        ecg, ecg_id = pick_ecg(f, rec)
        out = dict(subject=sub, record=rec, fs=fs, n=len(bp), ecg_channel=ecg_id if ecg_id else -1)
        mask = bp_mask(bp, fs); B = bp_beats(bp, fs, mask)
        out.update({"bp_" + k: v for k, v in B.items()}); out['bp_mask_frac'] = float(mask.mean())
        if ecg is not None:
            cl, pk, inv = r_peaks(ecg, fs)
            pkc, cnt = fix_peaks(pk, fs)
            emask = ecg_mask(ecg, fs); out['ecg_mask_frac'] = float(emask.mean())
            out.update(r_raw=pk, r=pkc, ecg_inverted=inv, r_amp=cl[np.clip(pkc, 0, len(cl) - 1)], hr_source="ECG")
            src_pk = pkc
        else:
            # pulse intervals from BP upstrokes; beats inside a masked stretch are dropped and the gaps left as gaps
            up = B['up']                      # every upstroke; intervals touching the BP mask are invalidated below
            pkc, cnt = fix_peaks(up, fs)
            out.update(r_raw=up, r=pkc, ecg_inverted=False, r_amp=np.interp(pkc, B['up'], B['sbp'] - B['dbp']), hr_source="BP")
            src_pk = pkc
        out.update({"fix_" + k: v for k, v in cnt.items()})
        # valid RR: both beats outside BP-mask only matters for BP-derived intervals
        rr = np.diff(src_pk) / fs
        rr_ok = (rr > 0.3) & (rr < 2.0)
        n_xfail = 0; n_xchk = 0
        if ecg is not None:
            for i in range(len(rr)):
                if emask[src_pk[i]:src_pk[i + 1] + 1].any(): rr_ok[i] = False
            # independent cross-check against the finger-BP pulse: each R wave must be followed by a BP upstroke
            # 0.10-0.55 s later, and RR must match the pulse interval within 0.12 s (only where BP is unmasked)
            # The R-to-upstroke delay is not a fixed PTT here: it spreads over ~0.3 s within a record and the BP-derived
            # intervals have ~2x the RMSSD of the ECG intervals in most sessions, so the Finometer output timing jitters
            # beat to beat. The check therefore only catches GROSS errors (missed / extra R peaks, >= 0.25 s).
            ups = B['up']
            k0 = np.searchsorted(ups, src_pk); ok0 = k0 < len(ups)
            dly = (ups[np.clip(k0, 0, len(ups) - 1)] - src_pk) / fs
            lag = float(np.median(dly[ok0 & (dly < np.median(np.diff(src_pk)) / fs)]))
            out['r_to_bp_lag_s'] = lag; out['r_to_bp_lag_iqr'] = float(np.subtract(*np.percentile(dly[ok0 & (dly < 1.2)], [75, 25])))
            j = np.searchsorted(ups, src_pk + int((lag - 0.3) * fs))
            jj = np.clip(j, 0, len(ups) - 1)
            has = (j < len(ups)) & (ups[jj] <= src_pk + int((lag + 0.3) * fs))
            for i in range(len(rr)):
                a, b2 = src_pk[i], src_pk[i + 1]
                if mask[max(0, a + int((lag - 0.2) * fs)):max(0, b2 + int((lag + 0.2) * fs))].any() or not rr_ok[i]: continue
                n_xchk += 1
                bad = (not has[i]) or (not has[i + 1]) or abs((ups[jj[i + 1]] - ups[jj[i]]) / fs - rr[i]) > 0.25
                if bad: rr_ok[i] = False; n_xfail += 1
        out['xcheck_n'] = n_xchk; out['xcheck_fail'] = n_xfail
        if ecg is None:
            # an interval that spans a masked (no-pulse) stretch is not an RR interval
            for i in range(len(rr)):
                if mask[src_pk[i]:src_pk[i + 1]].any(): rr_ok[i] = False
        out.update(rr=rr, rr_ok=rr_ok)
        np.savez_compressed(os.path.join(BEATS, "%s_rec%d.npz" % (sub, rec)), **out)
        ncor = cnt['ectopic'] + cnt['missed'] + cnt['extra'] + cnt['longshort']
        s = dict(subject=sub, record=rec, dur_min=len(bp) / fs / 60, hr_source=out['hr_source'], ecg_channel=int(out['ecg_channel']),
                 ecg_inverted=bool(out['ecg_inverted']), n_beats=int(cnt['n']), n_corrected=int(ncor),
                 pct_corrected=100.0 * ncor / max(cnt['n'], 1), **{"n_" + k: cnt[k] for k in ("ectopic", "missed", "extra", "longshort")},
                 rr_valid_pct=100 * float(rr_ok.mean()) if len(rr) else np.nan, xcheck_fail_pct=100 * n_xfail / max(n_xchk, 1), r_to_bp_lag_s=out.get('r_to_bp_lag_s', np.nan), lag_iqr=out.get('r_to_bp_lag_iqr', np.nan),
                 bp_beats=int(len(B['up'])), bp_valid_pct=100 * float(B['ok'].mean()) if len(B['ok']) else np.nan,
                 bp_masked_pct=100 * out['bp_mask_frac'], ecg_masked_pct=100 * out.get('ecg_mask_frac', np.nan), mean_hr=60 / np.median(rr[rr_ok]) if rr_ok.any() else np.nan,
                 med_sbp=float(np.median(B['sbp'][B['ok']])) if B['ok'].any() else np.nan,
                 med_dbp=float(np.median(B['dbp'][B['ok']])) if B['ok'].any() else np.nan)
        summary.append(s); print(json.dumps(s), flush=True)
        qc_fig(sub, rec, fs, ecg, out, bp, B, mask, T)
    json.dump(summary, open(os.path.join(BEATS, sub + "_summary.json"), "w"), indent=1)


def qc_fig(sub, rec, fs, ecg, out, bp, B, mask, T):
    """Raw ECG (or BP when no ECG) with the detected beats, 3 excerpts: start of a trial's rest window, a stimulus,
    and the worst-corrected stretch; plus the BP waveform with SBP / DBP marks. Raw pixel = raw sample, no smoothing."""
    tr = [t for t in T.values() if t['record'] == rec]
    centres = []
    if tr:
        centres += [tr[0]['on'] - 8, tr[len(tr) // 2]['on'] + 5]
    else:
        centres += [len(bp) / fs * 0.3, len(bp) / fs * 0.6]
    raw = out['r_raw']; cor = out['r']
    # worst stretch: where raw and corrected peaks disagree most
    if len(raw) > 2:
        diff_t = np.setxor1d(raw, cor)
        if len(diff_t): centres.append(diff_t[len(diff_t) // 2] / fs)
        else: centres.append(len(bp) / fs * 0.8)
    fig, ax = plt.subplots(len(centres), 2, figsize=(18, 3.0 * len(centres)), squeeze=False)
    t = np.arange(len(bp)) / fs
    for i, c in enumerate(centres):
        a0, a1 = max(0, c - 6), min(len(bp) / fs, c + 6); sl = slice(int(a0 * fs), int(a1 * fs))
        A = ax[i, 0]
        if ecg is not None:
            A.plot(t[sl], ecg[sl], 'k', lw=0.6); em = ecg_mask(ecg, fs)
            A.fill_between(t[sl], ecg[sl].min(), ecg[sl].max(), where=em[sl], color='orange', alpha=0.25, label='ECG masked')
            m = (raw / fs >= a0) & (raw / fs < a1); A.plot(raw[m] / fs, ecg[raw[m]], 'o', mfc='none', mec='c', ms=9, label='detected')
            m = (cor / fs >= a0) & (cor / fs < a1); A.plot(cor[m] / fs, ecg[cor[m]], 'rx', ms=7, label='after correction')
            for q in np.where(~out['rr_ok'])[0]:
                if cor[q] / fs < a1 and cor[q + 1] / fs > a0: A.axvspan(cor[q] / fs, cor[q + 1] / fs, color='r', alpha=0.12, lw=0)
            A.set_ylabel("raw ECG (V); red span = RR rejected")
        else:
            A.plot(t[sl], bp[sl], 'k', lw=0.6)
            m = (raw / fs >= a0) & (raw / fs < a1); A.plot(raw[m] / fs, bp[raw[m]], 'o', mfc='none', mec='c', ms=9, label='upstroke')
            m = (cor / fs >= a0) & (cor / fs < a1); A.plot(cor[m] / fs, bp[cor[m]], 'rx', ms=7, label='after correction')
            A.set_ylabel("BP (mmHg) - no ECG")
        A.legend(loc='upper right', fontsize=7); A.set_title("%s rec%d  %.0f-%.0f s" % (sub, rec, a0, a1), fontsize=9)
        A = ax[i, 1]; A.plot(t[sl], bp[sl], 'k', lw=0.6)
        A.fill_between(t[sl], 0, 200, where=mask[sl], color='orange', alpha=0.25, label='masked')
        m = (B['tsys'] / fs >= a0) & (B['tsys'] / fs < a1)
        A.plot(B['tsys'][m & B['ok']] / fs, B['sbp'][m & B['ok']], 'rv', ms=5, label='SBP')
        A.plot(B['foot'][m & B['ok']] / fs, B['dbp'][m & B['ok']], 'b^', ms=5, label='DBP')
        A.plot(B['tsys'][m & ~B['ok']] / fs, B['sbp'][m & ~B['ok']], 'x', color='grey', ms=6, label='invalid beat')
        lo, hi = np.percentile(bp[sl], [0.5, 99.5]); A.set_ylim(lo - 10, hi + 10); A.set_ylabel("finger BP (mmHg)")
        A.legend(loc='upper right', fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(QC, "beats_%s_rec%d.png" % (sub, rec)), dpi=80); plt.close(fig)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        process(s)
