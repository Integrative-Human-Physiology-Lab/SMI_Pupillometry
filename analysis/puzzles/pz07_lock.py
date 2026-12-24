"""Puzzle 7: respiratory phase-locking of every channel, with p09's statistic (PHYSIO/PRESPEC_BREATHING.md B-c), on the SAME
frames (FINALFIX rest windows on-16..on-1) and the SAME phase (PHYSIO/breathing*/<sub>_phase.npz, phiall).

Shape channels (k = 2, 3 of the size-normalised profile, common angle mask >= 80 % per trial, per-session regression on the
detector pupil centre removed, exactly p09):
  pupil      FINALFIX profile (gradient or intensity), >= 180 angles (p09)
  pupilLAT   the pupil profile on the lateral arcs only (|theta| <= 60 deg from horizontal: never touched by the lids), >= 60 angles
  pupil@L    the same pupil profile restricted to the angles where the limbus is valid in that trial (like-for-like coverage)
  limbus     template-registered limbus outline (pz07_limbreg: 72 sectors of 5 deg), LATERAL arcs only (|theta| <= 60 deg from
             horizontal: the lids hide the limbus top and bottom), >= 60 angles; pupil@L uses the same lateral, limbus-valid angles
Scalar channels (per trial demeaned, no gaze regression; px unless noted): pupil size (%), pupil centre x/y, limbus R (%), limbus
centre x/y, glint T x/y, N x/y, glint separation (%), glint midpoint - limbus centre x/y, upper-lid height, sensor-defect centroid x/y
(mean of 6 image-fixed blobs), HR (bpm) and MAP (mmHg; per beat, the mean of the Finometer waveform from the beat's foot to the next beat's foot, PHYSIO p02_beats.bp_beats) interpolated to the frame times.
Per session: A = mean(c e^{i phi}); amplitude a = 2|A| (the sinusoid's amplitude; peak-to-peak = 2a); M = 2 x 100 x RMS_theta|sum A_c
basis_c| (% radius, = p09). Null: NS surrogates, an independent U(0, 2pi) phase offset per trial; p one-sided; group Stouffer z.
Also returned: the preferred phase of each channel (angle of A; for shape the dominant coefficient), for the phase comparisons.
usage: python pz07_lock.py <LEFT|RIGHT> <gradient|intensity> [PHASEDIR] [SHIFT_s]  -> PUZZLES/p7/lock_<eye>_<method>[...].csv"""
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/physio")
from p03_trials import load, gap_interp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pz07_limbreg import register
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; PH = "D:/Komisaruk_Lab/Iris Study/PHYSIO/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
TH = np.radians(np.arange(360) + 0.5)
H = np.column_stack([np.ones(360)] + [f(k * TH) for k in (1, 2, 3) for f in (np.cos, np.sin)]); K2 = slice(3, 7)
NS = int(os.environ.get("NS", 1000)); COEF = ['k2c', 'k2s', 'k3c', 'k3s']
DEG = (np.arange(360) + 0.5) % 360; LAT = (np.minimum(DEG, 360 - DEG) <= 60) | (np.abs(DEG - 180) <= 60)   # lateral arcs: limbus not under the lids
GAZE = os.environ.get("GAZE", "p09")   # shape covariate model: p09 (pupil centre) | none | p09g (p09 on frames with glints) |
                                       # pccr (pupil - glint midpoint = gaze, + glint midpoint = translation) | pccr_gaze (gaze only)
def onset(b): return b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
def shape_coefs(R, good, mask, minang):
    C = np.full((len(R), 4), np.nan)
    for i in np.where(good)[0]:
        r = R[i]; v = np.isfinite(r); m = v & mask
        if m.sum() < minang: continue
        rho = r / np.nanmean(r[v]); co, *_ = np.linalg.lstsq(H[m], rho[m], rcond=None); C[i] = co[K2]
    return C
def trial_shape(R, w, minang, extra_mask=None):
    good = w & (np.isfinite(R).sum(1) >= minang)
    if good.sum() < 20: return None
    mask = np.isfinite(R[good]).mean(0) >= 0.8
    if extra_mask is not None: mask &= extra_mask
    if mask.sum() < minang: return None
    return shape_coefs(R, good, mask, minang)
def lock(trials, kind, rng):
    """trials: list of dict(v=(n,) or (n,4), phi=(n,)); kind 'shape' or 'scalar'. Each trial's complex sum s_t = sum(v e^{i phi})
    is computed once; a surrogate rotates every s_t by its own U(0, 2pi) offset (identical to p09's per-trial phase offset)."""
    V = [t['v'] - np.nanmean(t['v'], 0) for t in trials]; n = sum(len(v) for v in V)
    St = np.array([(v * np.exp(1j * t['phi'])[(slice(None),) + (None,) * (v.ndim - 1)]).sum(0) for v, t in zip(V, trials)])   # (T,) or (T, 4)
    def stat(A):
        if kind == 'shape': return 2 * 100 * np.sqrt(np.mean(np.abs(A @ H[:, K2].T) ** 2, -1))
        return 2 * np.abs(A)
    A0 = St.sum(0) / n; s0 = float(stat(A0[None])[0])
    E = np.exp(1j * rng.uniform(0, 2 * np.pi, (NS, len(trials)))); An = (E @ St.reshape(len(trials), -1)).reshape((NS,) + St.shape[1:]) / n; null = stat(An)
    p = (1 + (null >= s0).sum()) / (NS + 1)
    ph = np.angle(A0[np.argmax(np.abs(A0))]) if kind == 'shape' else np.angle(A0)
    return dict(stat=s0, p=float(p), null_med=float(np.median(null)), null_95=float(np.percentile(null, 95)), phase_deg=float(np.degrees(ph)),
                coef=np.abs(A0).tolist() if kind == 'shape' else None, n=int(n),
                re=np.real(A0).ravel().tolist(), im=np.imag(A0).ravel().tolist())
def session(sub, eye, method, phd, shift, rng):
    fw = os.path.join(FF, "FINALFIX_" + eye, method + "_gated", sub + "_windows.npy"); fc = OUT + "chan_%s_%s.npy" % (sub, eye); pz = os.path.join(PH, phd, sub + "_phase.npz")
    if not (os.path.exists(fw) and os.path.exists(fc) and os.path.exists(pz)): return None
    W = np.load(fw, allow_pickle=True).item(); CH = np.load(fc, allow_pickle=True).item(); Z = np.load(pz); beats = {}
    chans = {k: [] for k in ['pupil_shape', 'pupilLAT_shape', 'pupilL_shape', 'limbus_shape', 'pupil_size', 'pupil_cx', 'pupil_cy', 'limbus_R', 'limbus_cx', 'limbus_cy', 'gT_x', 'gT_y', 'gN_x', 'gN_y',
                             'glint_sep', 'glint_angle', 'gmid_limb_x', 'gmid_limb_y', 'lid', 'defect_x', 'defect_y', 'HR', 'MAP']}
    cen = {k: [] for k in ('pupil_shape', 'pupilL_shape', 'limbus_shape')}
    for cond, v in W.items():
        if cond not in LABELS or cond not in CH: continue
        b = v['block']; on = onset(b); rec = b['record']; ch = CH[cond]
        if "phiall_%d" % rec not in Z.files: continue
        n = min(len(v['x']), len(ch['x'])); x = v['x'][:n]; R = v['R'][:n]; Cc = v['C'][:n]; w = (x >= on - 16) & (x < on - 1)
        g = Z["grid_%d" % rec]; ph = Z["phiall_%d" % rec]; zz = np.exp(1j * np.nan_to_num(ph)); zz[~np.isfinite(ph)] = np.nan
        j = np.clip(np.round((x + shift) * 10).astype(int), 0, len(g) - 1); phf = np.angle(zz[j]); phf[~np.isfinite(zz[j])] = np.nan
        L = register(ch['sect'][:n], ch['R0'])[0]       # template-registered limbus outline (pz07_limbreg, vectorised)
        lc = ch['limb_cal'][:n].copy()
        for i_ in range(n):                              # limbus centre / R from the registered outline's k = 0, 1 terms
            m_ = np.isfinite(L[i_])
            if m_.sum() >= 90: c_, *_ = np.linalg.lstsq(H[m_], L[i_][m_], rcond=None); lc[i_] = [lc[i_, 0] + c_[1], lc[i_, 1] + c_[2], c_[0]]
            else: lc[i_] = np.nan
        Lmask = np.isfinite(L[w]).mean(0) >= 0.8 if w.any() else None
        shp = dict(pupil_shape=trial_shape(R, w, 180), pupilLAT_shape=trial_shape(R, w, 60, LAT), limbus_shape=trial_shape(L, w, 60, LAT), pupilL_shape=trial_shape(R, w, 60, Lmask & LAT) if Lmask is not None else None)
        gm = np.c_[(ch['glint'][:n, 0] + ch['glint'][:n, 2]) / 2, (ch['glint'][:n, 1] + ch['glint'][:n, 3]) / 2]
        for k, C in shp.items():
            if C is None: continue
            ok = np.isfinite(C[:, 0]) & np.isfinite(phf) & np.isfinite(Cc[:, 0])
            if GAZE != "p09" and GAZE != "none": ok &= np.isfinite(gm[:, 0])
            if ok.sum() >= 15: chans[k].append(dict(v=C[ok], phi=phf[ok], cen=Cc[ok, :2], gm=gm[ok], rest_mean=np.nanmean(C[ok], 0)))
        size = np.nanmean(np.where(np.isfinite(R).sum(1, keepdims=True) >= 180, R, np.nan), 1)
        gl = ch['glint']; df = ch['defect']
        if rec not in beats: beats[rec] = load(sub, rec)
        D = beats[rec]
        hr = gap_interp(D['rr_t'], D['hr'], x) if D is not None else np.full(n, np.nan); mapv = gap_interp(D['bp_t'], D['map'], x, maxgap=5.0) if D is not None else np.full(n, np.nan)
        sc = dict(pupil_size=100 * (size / np.nanmean(size[w]) - 1), pupil_cx=Cc[:, 0], pupil_cy=Cc[:, 1], limbus_R=100 * (lc[:n, 2] / np.nanmean(lc[:n, 2][w]) - 1),
                  limbus_cx=lc[:n, 0], limbus_cy=lc[:n, 1], gT_x=gl[:n, 0], gT_y=gl[:n, 1], gN_x=gl[:n, 2], gN_y=gl[:n, 3],
                  glint_sep=100 * (np.hypot(gl[:n, 2] - gl[:n, 0], gl[:n, 3] - gl[:n, 1]) / np.nanmean(np.hypot(gl[:n, 2] - gl[:n, 0], gl[:n, 3] - gl[:n, 1])[w]) - 1),
                  gmid_limb_x=(gl[:n, 0] + gl[:n, 2]) / 2 - lc[:n, 0], gmid_limb_y=(gl[:n, 1] + gl[:n, 3]) / 2 - lc[:n, 1], lid=ch['lid'][:n],
                  glint_angle=np.degrees(np.arctan2(gl[:n, 3] - gl[:n, 1], gl[:n, 2] - gl[:n, 0])),
                  defect_x=np.nanmean(df[:n, 0::3], 1), defect_y=np.nanmean(df[:n, 1::3], 1), HR=hr, MAP=mapv)
        for k, s in sc.items():
            ok = w & np.isfinite(s) & np.isfinite(phf)
            if k.startswith('glint') or k.startswith('g'):   # glint outliers (wrong component): > 5 MAD from the trial median
                if ok.sum() > 10: md = np.median(s[ok]); mad = np.median(np.abs(s[ok] - md)) + 1e-9; ok &= np.abs(s - md) < 5 * 1.4826 * mad
            if ok.sum() >= 15: chans[k].append(dict(v=s[ok], phi=phf[ok]))
    out = {}
    for k, trials in chans.items():
        if len(trials) < 3: continue
        if k.endswith('_shape') and GAZE != "none":     # covariate model, pooled over the session's trials (p09: pupil centre)
            cov = lambda t: t['cen'] if GAZE in ("p09", "p09g") else (np.c_[t['cen'] - t['gm'], t['gm']] if GAZE == "pccr" else t['cen'] - t['gm'])
            X = np.vstack([cov(t) for t in trials]); Y = np.vstack([t['v'] for t in trials]); A_ = np.c_[np.ones(len(X)), X]; beta, *_ = np.linalg.lstsq(A_, Y, rcond=None)
            for t in trials: t['v'] = t['v'] - (np.c_[np.ones(len(t['v'])), cov(t)] @ beta - beta[0])
        out[k] = lock(trials, 'shape' if k.endswith('_shape') else 'scalar', rng); out[k]['n_trials'] = len(trials)
        if k.endswith('_shape'): out[k]['rest_k2'] = np.nanmean([t['rest_mean'] for t in trials], 0)[:2].tolist()
    return out
def main(eye, method, phd="breathing", shift=0.0):
    rng = np.random.default_rng(7); rows = []
    for fc in sorted(glob.glob(OUT + "chan_*_%s.npy" % eye)):
        sub = os.path.basename(fc)[5:-len("_%s.npy" % eye)]; o = session(sub, eye, method, phd, shift, rng)
        if not o: continue
        for k, d in o.items(): rows.append(dict(subject=sub, eye=eye, method=method, channel=k, **{kk: vv for kk, vv in d.items() if kk not in ('coef', 're', 'im', 'rest_k2')}, **({'rest_k2c': d['rest_k2'][0], 'rest_k2s': d['rest_k2'][1]} if 'rest_k2' in d else {}),
                                               **{'re_%d' % i: v for i, v in enumerate(d['re'])}, **{'im_%d' % i: v for i, v in enumerate(d['im'])},
                                               **({c: d['coef'][i] for i, c in enumerate(COEF)} if d['coef'] else {})))
        print(sub, eye, {k: "%.3g p%.3f" % (d['stat'], d['p']) for k, d in o.items()}, flush=True)
    df = pd.DataFrame(rows); tag = ("" if (phd, shift) == ("breathing", 0.0) else "_%s%s" % (phd, "_shift%g" % shift if shift else "")) + ("" if GAZE == "p09" else "_gaze-" + GAZE)
    df.to_csv(OUT + "lock_%s_%s%s.csv" % (eye, method, tag), index=False)
    g = df.groupby('channel').apply(lambda d: pd.Series(dict(n=len(d), n_p05=int((d.p < .05).sum()), stouffer_z=norm.isf(d.p.clip(1e-12, 1 - 1e-6)).sum() / np.sqrt(len(d)),
                                                              mean_stat=d.stat.mean(), mean_null_med=d.null_med.mean())), include_groups=False)
    g['p_group'] = norm.sf(g.stouffer_z); g.to_csv(OUT + "group_%s_%s%s.csv" % (eye, method, tag)); print(g.round(4).to_string(), flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]; main(a[0], a[1], a[2] if len(a) > 2 else "breathing", float(a[3]) if len(a) > 3 else 0.0)
