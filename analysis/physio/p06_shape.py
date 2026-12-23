"""p06 (EXPLORATORY): k >= 2 pupil-shape change per trial with the audit's fixes (PRESPEC.md, family D).
Input: FINALFIX_LEFT/<method>_gated/<sub>_windows.npy (analysis of record; read only).
  1 size-normalised rho = r / frame mean (frames with >= 180 valid angles)
  2 common angle mask: angles valid in >= 80 % of frames in each of the three 7-s windows (>= 180 needed)
  3 per-frame LSQ harmonics k = 0..3 on the common angles; keep k = 2, 3 (k = 1 excluded: not eye-referenced)
  4 gaze covariate: per session, rest-window frames of all trials pooled; each k>=2 coefficient regressed on (cx, cy);
    prediction subtracted from every frame
  5 S(a->b) = RMS_theta of the difference of window-mean k>=2 profiles (% of radius);
    null N = S(on-14..on-8 -> on-7..on-1), stim S = S(on-7..on-1 -> on..on+7), excess = S - N
  6 flag trials whose stim-rest centre shift is outside the session's pooled rest 5-95 % range (gaze extrapolation)
usage: python -I p06_shape.py <method: gradient|intensity> -> PHYSIO/shape_<method>.csv"""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import OUT, FINALFIX, LABELS

TH = np.radians(np.arange(360) + 0.5)
H = np.column_stack([np.ones(360)] + [f(k * TH) for k in (1, 2, 3) for f in (np.cos, np.sin)])   # cols: 0 | k1 c,s | k2 c,s | k3 c,s
K2 = slice(3, 7)


def onset(b):
    return b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3


def frame_coefs(R, mask):
    C = np.full((len(R), H.shape[1]), np.nan)
    for i, r in enumerate(R):
        v = np.isfinite(r)
        if v.sum() < 180: continue
        rho = r / np.nanmean(r[v])
        m = v & mask
        if m.sum() < 180: continue
        C[i], *_ = np.linalg.lstsq(H[m], rho[m], rcond=None)
    return C


def prof(c):          # k>=2 profile (fraction of radius) from 4 coefs
    return H[:, K2] @ c


def S(c0, c1):
    return 100 * np.sqrt(np.mean((prof(c1) - prof(c0)) ** 2))


def run(method):
    rows = []
    for fp in sorted(glob.glob(os.path.join(FINALFIX, "FINALFIX_LEFT", method + "_gated", "*_windows.npy"))):
        sub = os.path.basename(fp).replace("_windows.npy", "")
        W = np.load(fp, allow_pickle=True).item()
        per = {}
        for cond, v in W.items():
            if cond not in LABELS: continue
            x, R, Cc = v['x'], v['R'], v['C']; on = onset(v['block'])
            win = {'a': (x >= on - 14) & (x < on - 8), 'r': (x >= on - 7) & (x < on - 1), 's': (x >= on) & (x < on + 7)}
            good = np.isfinite(R).sum(1) >= 180
            mask = np.ones(360, bool)
            for k, w in win.items():
                ww = w & good
                if ww.sum() < 10: mask[:] = False; break
                mask &= np.isfinite(R[ww]).mean(0) >= 0.8
            if mask.sum() < 180: continue
            C = frame_coefs(R, mask)
            per[cond] = dict(x=x, C=C, cen=Cc[:, :2], win=win, on=on, nmask=int(mask.sum()))
        # gaze model per session: pooled rest frames (on-15..on-1)
        X, Y = [], []
        for cond, d in per.items():
            rest = (d['x'] >= d['on'] - 15) & (d['x'] < d['on'] - 1) & np.isfinite(d['C'][:, 3]) & np.isfinite(d['cen'][:, 0])
            X.append(d['cen'][rest]); Y.append(d['C'][rest][:, K2])
        if not X: continue
        X = np.vstack(X); Y = np.vstack(Y); A = np.c_[np.ones(len(X)), X]
        beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
        ss_res = ((Y - A @ beta) ** 2).sum(0); ss_tot = ((Y - Y.mean(0)) ** 2).sum(0); r2 = 1 - ss_res / ss_tot
        lo, hi = np.percentile(X, 5, 0), np.percentile(X, 95, 0); rngc = hi - lo
        for cond, d in per.items():
            C = d['C'].copy(); okc = np.isfinite(d['cen'][:, 0])
            Cg = C.copy(); Cg[:, K2] = C[:, K2] - (np.c_[np.ones(len(C)), d['cen']] @ beta - beta[0])
            Cg[~okc, :] = np.nan
            out = dict(subject=sub, cond=cond, method=method, n_common_angles=d['nmask'], gaze_r2_k2c=r2[0], gaze_r2_k2s=r2[1])
            for lab, CC in (('raw', C), ('gaze', Cg)):
                m = {k: np.nanmean(CC[w][:, K2], 0) if np.isfinite(CC[w][:, 3]).sum() >= 10 else None for k, w in d['win'].items()}
                if any(v is None for v in m.values()): continue
                out['N_' + lab] = S(m['a'], m['r']); out['S_' + lab] = S(m['r'], m['s']); out['excess_' + lab] = out['S_' + lab] - out['N_' + lab]
            cr = np.nanmean(d['cen'][d['win']['r']], 0); cs = np.nanmean(d['cen'][d['win']['s']], 0); dc = cs - cr
            out['dcen_x'], out['dcen_y'] = dc; out['dcen_abs'] = float(np.hypot(*dc))
            out['gaze_extrap'] = bool(np.any(np.abs(dc) > rngc))
            rows.append(out)
        print(sub, len(per), "trials; gaze R2 k2 cos/sin %.2f/%.2f" % tuple(r2[:2]), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "shape_%s.csv" % method), index=False); return df


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "gradient")
