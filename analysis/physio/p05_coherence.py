"""p05 (EXPLORATORY): whole-recording coupling of pupil SIZE with RR, SBP and the BP waveform.

Pupil: the whole-recording calibration pass of every LEFT-eye video part (analysis/_cache/calib_<file>_<n>.npz,
Detector2D on every frame, 1/4 scale; size = sum of the ellipse axes; blink labels from the same pass). Frames with
blink >= 1, confidence < 0.6 or a size > 10 % from the 1-s running median are dropped. Video frames are put on
LabChart record time with the manifest's per-part sync fit (time-in-part = c + slope * t_labchart), the same mapping
the analysis of record used to cut its windows.
Series at 10 Hz: pupil size (bin means), RR (beat-to-beat, linear between beats), SBP, BP waveform (4 Hz low-pass).
Gaps <= 1 s (pupil) / 3 s (beats) are interpolated; longer gaps stay missing.
Coherence: Welch-type magnitude-squared coherence over 60-s Hann segments (50 % overlap) in which both series are
>= 95 % observed; >= 8 segments required. Bands (pre-specified): Mayer 0.07-0.13 Hz; respiratory = the subject's
EDR spectral peak +-0.04 Hz (within 0.12-0.45 Hz); cardiac = the subject's median HR frequency +-0.08 Hz
(pupil vs BP waveform only: RR and SBP are beat-sampled and carry no cardiac-frequency content).
Null: 200 phase-randomised surrogates of the pupil series (amplitude spectrum kept, same missing-data mask),
p = (1 + #null >= observed) / 201 per subject x pair x band; group: Stouffer z over subjects; BH over all
pair x band group tests.
usage: python -I p05_coherence.py <subject> [...]   -> PHYSIO/coherence/<subject>.json (+ series npz)"""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, scipy.signal as ss
from common import OUT, manifest, open_adi, get
from p03_trials import load, gap_interp

CACHE = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache"
FS = 10.0; SEG = 60.0; NSUR = 200
REST_ONLY = "--rest-only" in sys.argv          # sensitivity: blank slow breathing blocks and every stimulus block
CO = os.path.join(OUT, "coherence_restonly" if REST_ONLY else "coherence"); os.makedirs(CO, exist_ok=True)
san = lambda s: "".join(c if c.isalnum() else "_" for c in s)


def part_maps(R):
    """[(part dict, record, c, slope)] for every part x synced record, following to_frame()'s chaining rule."""
    fit = R.get('timing'); out = []
    if not fit: return out
    b = fit['slope']; ics = {(d['record'], d['part']): d['c'] for d in fit['intercepts']}
    recs = sorted(set(d['record'] for d in fit['intercepts']))
    fps = R['fps']
    for rec in recs:
        for pi, v in enumerate(R['parts']):
            c = ics.get((rec, pi))
            if c is None:
                ref = [(q, cc) for (r, q), cc in ics.items() if r == rec]
                q, cc = ref[0]
                c = cc - sum(R['parts'][k]['frames'] for k in range(q, pi)) / fps if pi > q else cc + sum(R['parts'][k]['frames'] for k in range(pi, q)) / fps
            out.append((v, rec, c, b))
    return out


def pupil_series(sub):
    """{record: (t_labchart, size)} from the LEFT-eye calibration passes."""
    M = manifest(sub); res = {}
    for R in M['recordings']:
        if R['eye'] != 'LEFT': continue
        fps = R['fps']
        for v, rec, c, b in part_maps(R):
            fl = glob.glob(os.path.join(CACHE, "calib_" + san(v['file']) + "_*.npz"))
            if not fl: continue
            z = np.load(fl[0]); p = z['pupil']; bl = z['blink']
            n = len(p); tp = np.arange(n) / fps; tl = (tp - c) / b
            size = p[:, 2].astype(float); conf = p[:, 3]
            good = np.isfinite(size) & (conf >= 0.6) & (bl[:n] == 0)
            size[~good] = np.nan
            med = ss.medfilt(np.nan_to_num(size, nan=np.nanmedian(size)), int(fps) | 1)
            size[np.abs(size - med) > 0.1 * med] = np.nan
            keep = (tl >= 0)
            T, S = res.get(rec, (np.zeros(0), np.zeros(0)))
            res[rec] = (np.r_[T, tl[keep]], np.r_[S, size[keep]])
    return res


def binned(t, x, grid):
    idx = np.floor((t - grid[0]) * FS).astype(int); ok = (idx >= 0) & (idx < len(grid)) & np.isfinite(x)
    s = np.bincount(idx[ok], x[ok], len(grid)); n = np.bincount(idx[ok], None, len(grid))
    y = np.where(n >= 1, s / np.maximum(n, 1), np.nan)
    return y


def fill_short(y, maxgap):
    m = np.isfinite(y); out = y.copy()
    if m.sum() < 2: return out
    i = np.arange(len(y)); out = np.interp(i, i[m], y[m])
    # re-blank long gaps
    run = 0; start = 0
    for k in range(len(y) + 1):
        if k < len(y) and not m[k]:
            if run == 0: start = k
            run += 1
        else:
            if run > maxgap * FS: out[start:start + run] = np.nan
            run = 0
    out[:np.argmax(m)] = np.nan; out[len(y) - np.argmax(m[::-1]):] = np.nan
    return out


def segments(*xs):
    L = int(SEG * FS); st = int(L / 2); segs = []
    n = min(len(x) for x in xs)
    for a in range(0, n - L + 1, st):
        if all(np.isfinite(x[a:a + L]).mean() >= 0.95 for x in xs): segs.append(a)
    return segs


def coh(parts):
    """parts: [(x, y, segs)] pooled over records -> (f, |Sxy|^2 / (Sxx Syy))."""
    L = int(SEG * FS); w = np.hanning(L); Sxy = 0; Sxx = 0; Syy = 0
    for x, y, segs in parts:
        for a in segs:
            u = x[a:a + L]; v = y[a:a + L]
            u = ss.detrend(np.nan_to_num(u, nan=np.nanmean(u))) * w; v = ss.detrend(np.nan_to_num(v, nan=np.nanmean(v))) * w
            U = np.fft.rfft(u); V = np.fft.rfft(v); Sxy = Sxy + U * np.conj(V); Sxx = Sxx + np.abs(U) ** 2; Syy = Syy + np.abs(V) ** 2
    f = np.fft.rfftfreq(L, 1 / FS)
    return f, np.abs(Sxy) ** 2 / (Sxx * Syy)


def phase_surrogate(x, rng):
    m = np.isfinite(x); xf = np.where(m, x, np.nanmean(x)); X = np.fft.rfft(xf - xf.mean())
    ph = rng.uniform(0, 2 * np.pi, len(X)); ph[0] = 0
    if len(xf) % 2 == 0: ph[-1] = 0
    y = np.fft.irfft(np.abs(X) * np.exp(1j * ph), len(xf)) + xf.mean()
    y[~m] = np.nan; return y


def run(sub):
    from p02_beats import bp_mask
    P = pupil_series(sub); f = open_adi(sub); out = dict(subject=sub, records={}); rng = np.random.default_rng(12345)
    store = {"pupil-RR": [], "pupil-SBP": [], "pupil-BPwave": []}; hrs = []; resps = []
    for rec, (tp, sz) in P.items():
        D = load(sub, rec)
        if D is None: continue
        bp, fsb = get(f, 'BP', rec)
        dur = len(bp) / fsb; grid = np.arange(0, dur, 1 / FS)
        pup = fill_short(binned(tp, sz, grid), 1.0)
        if REST_ONLY:
            from common import baseline_blocks, trial_windows
            for b_ in baseline_blocks(sub):
                if b_['record'] == rec and b_['name'] == 'Slow Breathing': pup[(grid >= b_['start']) & (grid <= b_['end'])] = np.nan
            for t_ in trial_windows(sub).values():
                if t_['record'] == rec: pup[(grid >= t_['label'] - 5) & (grid <= t_['off'] + 30)] = np.nan
        if np.isfinite(pup).mean() < 0.05: continue
        rr = gap_interp(D['rr_t'], D['rr'] * 1000, grid); sbp = gap_interp(D['bp_t'], D['sbp'], grid, maxgap=5.0)   # bridges a Physiocal (~2-4 s incl. 1-s guard)
        bb, aa = ss.butter(3, 4 / (fsb / 2)); bpl = ss.filtfilt(bb, aa, bp); msk = bp_mask(bp, fsb)
        ix = np.minimum((grid * fsb).astype(int), len(bp) - 1); bpw = bpl[ix]; bpw[msk[ix]] = np.nan
        edr = fill_short(gap_interp(D['edr_t'], D['edr'], grid), 3.0)
        hrs.append(np.nanmedian(D['hr']) / 60)
        em = np.isfinite(edr)
        if em.mean() > 0.5:
            ef = np.where(em, edr, np.nanmean(edr)); fq, pw = ss.welch(ss.detrend(ef), FS, nperseg=int(60 * FS))
            m = (fq >= 0.12) & (fq <= 0.45); resps.append((fq[m][np.argmax(pw[m])], em.sum()))
        R = dict(dur_min=dur / 60, pupil_cov=float(np.isfinite(pup).mean()))
        for name, y in (("pupil-RR", rr), ("pupil-SBP", sbp), ("pupil-BPwave", bpw)):
            segs = segments(pup, y); R['nseg_' + name] = len(segs)
            if segs: store[name].append((pup, y, segs))
        out['records'][str(rec)] = R
    hr_hz = float(np.median(hrs)) if hrs else np.nan
    resp = float(sorted(resps, key=lambda r: -r[1])[0][0]) if resps else np.nan
    bands = dict(mayer=(0.07, 0.13), resp=(resp - 0.04, resp + 0.04) if np.isfinite(resp) else None,
                 cardiac=(hr_hz - 0.08, hr_hz + 0.08))
    out.update(hr_hz=hr_hz, resp_hz=resp, pairs={}); spectra = {}
    for name, bnames in (("pupil-RR", ("mayer", "resp")), ("pupil-SBP", ("mayer", "resp")), ("pupil-BPwave", ("mayer", "resp", "cardiac"))):
        parts = store[name]; nseg = sum(len(p[2]) for p in parts)
        if nseg < 8: out['pairs'][name] = dict(n_seg=nseg); continue
        fq, C = coh(parts); null = []
        for _ in range(NSUR):
            null.append(coh([(phase_surrogate(x, rng), y, sg) for x, y, sg in parts])[1])
        null = np.array(null); res = dict(n_seg=nseg)
        for bn in bnames:
            if bands[bn] is None: continue
            lo, hi = bands[bn]; m = (fq >= lo) & (fq <= hi)
            o = float(C[m].mean()); nb = null[:, m].mean(1)
            res[bn] = dict(coh=o, null_mean=float(nb.mean()), null_95=float(np.percentile(nb, 95)),
                           p=float((1 + (nb >= o).sum()) / (NSUR + 1)), z=float((o - nb.mean()) / nb.std()))
        out['pairs'][name] = res; spectra[name] = dict(f=fq, C=C, null_mean=null.mean(0), null_95=np.percentile(null, 95, 0), n_seg=nseg)
        print(sub, name, nseg, {b: (round(res[b]['coh'], 3), round(res[b]['p'], 3)) for b in res if b != 'n_seg'}, flush=True)
    json.dump(out, open(os.path.join(CO, sub + ".json"), "w"), indent=1)
    np.save(os.path.join(CO, sub + "_spectra.npy"), spectra, allow_pickle=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if not s.startswith("--"): run(s)
