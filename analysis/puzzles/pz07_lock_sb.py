"""Puzzle 7(d): phase-locking in Start Baseline (normal breathing) and Slow Breathing (paced 0.1 Hz) blocks, same channels and
statistic as pz07_lock (p09's), with the blocks cut into CHUNK-s pseudo-trials (each demeaned, each given its own random phase
offset in the null; a single long block would make p09's per-trial offset null degenerate). Phase: pz07_sbphase (EDR/PP, p08's
polarity; Slow Breathing band 0.05-0.16 Hz) or the RSA phase (PHASE=HR). Windows: Start Baseline label+10..end, Slow Breathing
label+20..end (paced rhythm established). Pupil: pz07_sbwin (s90 verbatim on these blocks, 2.5 Hz).
usage: python pz07_lock_sb.py <LEFT|RIGHT> <gradient|intensity> -> PUZZLES/p7/lockSB_<eye>_<method>[_HR].csv, groupSB_...csv"""
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pz07_lock as P
from pz07_limbreg import register
from p03_trials import load, gap_interp
OUT = P.OUT; HZ = 2.5; CHUNK = float(os.environ.get("CHUNK", 20)); PHK = "phiHR_" if os.environ.get("PHASE") == "HR" else "phi_"
def session(sub, eye, method, rng):
    fw = OUT + "SB_%s/%s/%s_windows.npy" % (eye, method, sub); fc = OUT + "chanSB_%s_%s.npy" % (sub, eye); fp = OUT + "sbphase_%s.npz" % sub
    if not (os.path.exists(fw) and os.path.exists(fc) and os.path.exists(fp)): return None
    W = np.load(fw, allow_pickle=True).item(); CH = np.load(fc, allow_pickle=True).item(); Z = np.load(fp); res = {}
    for name in ('Start Baseline', 'Slow Breathing'):
        if name not in W or name not in CH: continue
        v = W[name]; ch = CH[name]; b = v['block']; rec = b['record']
        key = [k[4:] for k in Z.files if k.startswith('blk_' + name.replace(' ', '')) and int(Z[k][0]) == rec and abs(Z[k][1] - b['label_s']) < 2]
        if not key: continue
        g = Z['grid_' + key[0]]; ph = Z[PHK + key[0]]
        n = min(len(v['x']), len(ch['x'])); x = v['x'][:n]; R = v['R'][:n]; Cc = v['C'][:n]
        j = np.round((x - g[0]) * 10).astype(int); inb = (j >= 0) & (j < len(g)); phf = np.full(n, np.nan); phf[inb] = ph[j[inb]]
        a0 = b['label_s'] + (20 if name == 'Slow Breathing' else 10); a1 = b['end_s'] if b['end_s'] else b['label_s'] + 300
        L = register(ch['sect'][:n], ch['R0'])[0]; lc = np.full((n, 3), np.nan)
        for i_ in range(n):
            m_ = np.isfinite(L[i_])
            if m_.sum() >= 90 and np.isfinite(ch['limb_cal'][i_, 0]): c_, *_ = np.linalg.lstsq(P.H[m_], L[i_][m_], rcond=None); lc[i_] = [ch['limb_cal'][i_, 0] + c_[1], ch['limb_cal'][i_, 1] + c_[2], c_[0]]
        D = load(sub, rec); gl = ch['glint'][:n]; df = ch['defect'][:n]
        size = np.nanmean(np.where(np.isfinite(R).sum(1, keepdims=True) >= 180, R, np.nan), 1)
        sep = np.hypot(gl[:, 2] - gl[:, 0], gl[:, 3] - gl[:, 1])
        scal = dict(pupil_size=100 * (size / np.nanmean(size) - 1), pupil_cx=Cc[:, 0], pupil_cy=Cc[:, 1], limbus_R=100 * (lc[:, 2] / np.nanmean(lc[:, 2]) - 1), limbus_cx=lc[:, 0], limbus_cy=lc[:, 1],
                    gT_x=gl[:, 0], gT_y=gl[:, 1], gN_x=gl[:, 2], gN_y=gl[:, 3], glint_sep=100 * (sep / np.nanmean(sep) - 1), gmid_limb_x=(gl[:, 0] + gl[:, 2]) / 2 - lc[:, 0],
                    gmid_limb_y=(gl[:, 1] + gl[:, 3]) / 2 - lc[:, 1], lid=ch['lid'][:n], defect_x=np.nanmean(df[:, 0::3], 1), defect_y=np.nanmean(df[:, 1::3], 1),
                    HR=gap_interp(D['rr_t'], D['hr'], x) if D else np.full(n, np.nan), SBP=gap_interp(D['bp_t'], D['sbp'], x, maxgap=5.0) if D else np.full(n, np.nan))
        chans = {k: [] for k in ['pupil_shape', 'pupilLAT_shape', 'pupilL_shape', 'limbus_shape'] + list(scal)}
        for c0 in np.arange(a0, a1 - CHUNK + 1e-9, CHUNK):
            w = (x >= c0) & (x < c0 + CHUNK)
            if w.sum() < 0.6 * CHUNK * HZ: continue
            Lmask = np.isfinite(L[w]).mean(0) >= 0.8
            shp = dict(pupil_shape=P.trial_shape(R, w, 180), pupilLAT_shape=P.trial_shape(R, w, 60, P.LAT), limbus_shape=P.trial_shape(L, w, 60, P.LAT), pupilL_shape=P.trial_shape(R, w, 60, Lmask & P.LAT))
            for k, C in shp.items():
                if C is None: continue
                gm = np.c_[(gl[:, 0] + gl[:, 2]) / 2, (gl[:, 1] + gl[:, 3]) / 2]
                ok = w & np.isfinite(C[:, 0]) & np.isfinite(phf) & np.isfinite(Cc[:, 0])
                if P.GAZE not in ("p09", "none"): ok &= np.isfinite(gm[:, 0])
                if ok.sum() >= 0.5 * CHUNK * HZ: chans[k].append(dict(v=C[ok], phi=phf[ok], cen=Cc[ok, :2], gm=gm[ok]))
            for k, s in scal.items():
                ok = w & np.isfinite(s) & np.isfinite(phf)
                if k.startswith('g') and ok.sum() > 10: md = np.median(s[ok]); mad = np.median(np.abs(s[ok] - md)) + 1e-9; ok &= np.abs(s - md) < 5 * 1.4826 * mad
                if ok.sum() >= 0.5 * CHUNK * HZ: chans[k].append(dict(v=s[ok], phi=phf[ok]))
        for k, trials in chans.items():
            if len(trials) < 3: continue
            if k.endswith('_shape') and P.GAZE != "none":
                cov = lambda t: t['cen'] if P.GAZE in ("p09", "p09g") else (np.c_[t['cen'] - t['gm'], t['gm']] if P.GAZE == "pccr" else t['cen'] - t['gm'])
                X = np.vstack([cov(t) for t in trials]); Y = np.vstack([t['v'] for t in trials]); A_ = np.c_[np.ones(len(X)), X]; beta, *_ = np.linalg.lstsq(A_, Y, rcond=None)
                for t in trials: t['v'] = t['v'] - (np.c_[np.ones(len(t['v'])), cov(t)] @ beta - beta[0])
            o = P.lock(trials, 'shape' if k.endswith('_shape') else 'scalar', rng); o['n_trials'] = len(trials); res[(name, k)] = o
    return res
def main(eye, method):
    rng = np.random.default_rng(17); rows = []
    for fc in sorted(glob.glob(OUT + "chanSB_*_%s.npy" % eye)):
        sub = os.path.basename(fc)[7:-len("_%s.npy" % eye)]; o = session(sub, eye, method, rng)
        if not o: continue
        for (blk, k), d in o.items(): rows.append(dict(subject=sub, eye=eye, method=method, block=blk, channel=k, **{kk: vv for kk, vv in d.items() if kk != 'coef'},
                                                      **({c: d['coef'][i] for i, c in enumerate(P.COEF)} if d['coef'] else {})))
        print(sub, {"%s|%s" % (b_[:5], k): "%.3g p%.3f" % (d['stat'], d['p']) for (b_, k), d in o.items() if k in ('pupil_shape', 'limbus_shape', 'glint_sep', 'pupil_size', 'HR')}, flush=True)
    df = pd.DataFrame(rows); tag = ("_HR" if PHK == "phiHR_" else "") + ("" if P.GAZE == "p09" else "_gaze-" + P.GAZE)
    df.to_csv(OUT + "lockSB_%s_%s%s.csv" % (eye, method, tag), index=False)
    g = df.groupby(['block', 'channel']).apply(lambda d: pd.Series(dict(n=len(d), n_p05=int((d.p < .05).sum()), stouffer_z=norm.isf(d.p.clip(1e-12, 1)).sum() / np.sqrt(len(d)),
                                                                         mean_stat=d.stat.mean(), mean_null_med=d.null_med.mean())), include_groups=False)
    g['p_group'] = norm.sf(g.stouffer_z); g.to_csv(OUT + "groupSB_%s_%s%s.csv" % (eye, method, tag)); print(g.round(4).to_string(), flush=True)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
