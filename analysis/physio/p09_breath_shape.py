"""p09 (EXPLORATORY, pre-declared B-c): respiratory-phase-locked pupil SHAPE in the pre-stimulus rest windows.
FINALFIX_LEFT/gradient_gated windows, frames on-16..on-1 (5 Hz). Per trial: size-normalised rho = r / frame mean,
common angle mask over the rest window (>= 80 % valid, >= 180 angles), LSQ harmonics k = 0..3, keep k = 2, 3; per
session the k>=2 coefficients are regressed on the pupil centre over all rest frames and the prediction removed.
Phase = the p08 reference phase (phi_all: same reference / orientation, whole record) at each frame time.
Per session: first-harmonic A_c = mean(c e^{i phi}) per coefficient (c demeaned per trial); M = 2 x 100 x RMS_theta |sum_c A_c basis_c|
(% of radius). Size reference: frame mean radius, % deviation from the trial mean (not in the family).
Null: 500 surrogates, each trial's phase shifted by an independent U(0, 2 pi).
usage: python -I p09_breath_shape.py -> PHYSIO/breathing/shape_lock.csv"""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import OUT, FINALFIX, LABELS
from p06_shape import H, K2, onset

METHOD = os.environ.get("METHOD", "gradient"); PHD = os.environ.get("PHASEDIR", "breathing")   # sensitivities
SHIFT = float(os.environ.get("PHASE_SHIFT", "0"))   # negative control: phase taken SHIFT s later (wrong breaths)
NS = 500; COEF = ['k2c', 'k2s', 'k3c', 'k3s']
rng = np.random.default_rng(11); rows = []
for fp in sorted(glob.glob(os.path.join(FINALFIX, "FINALFIX_LEFT", METHOD + "_gated", "*_windows.npy"))):
    sub = os.path.basename(fp).replace("_windows.npy", "")
    pz = os.path.join(OUT, PHD, sub + "_phase.npz")
    if not os.path.exists(pz): continue
    Z = np.load(pz); W = np.load(fp, allow_pickle=True).item()
    trials = []
    for cond, v in W.items():
        if cond not in LABELS: continue
        b = v['block']; on = onset(b); rec = b['record']
        if "phiall_%d" % rec not in Z.files: continue
        x, R, Cc = v['x'], v['R'], v['C']; w = (x >= on - 16) & (x < on - 1)
        good = w & (np.isfinite(R).sum(1) >= 180)
        if good.sum() < 20: continue
        mask = np.isfinite(R[good]).mean(0) >= 0.8
        if mask.sum() < 180: continue
        C = np.full((len(x), 4), np.nan); size = np.full(len(x), np.nan)
        for i in np.where(good)[0]:
            r = R[i]; m = np.isfinite(r) & mask
            if m.sum() < 180: continue
            rho = r / np.nanmean(r[np.isfinite(r)]); co, *_ = np.linalg.lstsq(H[m], rho[m], rcond=None); C[i] = co[K2]
            size[i] = np.nanmean(r[np.isfinite(r)])
        g = Z["grid_%d" % rec]; ph = Z["phiall_%d" % rec]
        z = np.exp(1j * np.nan_to_num(ph)); z[~np.isfinite(ph)] = np.nan
        j = np.clip(np.round((x + SHIFT) * 10).astype(int), 0, len(g) - 1); phf = np.angle(z[j]); phf[~np.isfinite(z[j])] = np.nan
        ok = np.isfinite(C[:, 0]) & np.isfinite(phf) & np.isfinite(Cc[:, 0])
        if ok.sum() < 15: continue
        trials.append(dict(cond=cond, C=C[ok], cen=Cc[ok, :2], phi=phf[ok], size=100 * (size[ok] / np.mean(size[ok]) - 1)))
    if len(trials) < 3: continue
    X = np.vstack([t['cen'] for t in trials]); Y = np.vstack([t['C'] for t in trials]); A_ = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(A_, Y, rcond=None)
    for t in trials:
        t['C'] = t['C'] - (np.c_[np.ones(len(t['cen'])), t['cen']] @ beta - beta[0]); t['C'] = t['C'] - t['C'].mean(0)
    def stat(offsets):
        Cs = np.vstack([t['C'] for t in trials]); ph = np.concatenate([t['phi'] + o for t, o in zip(trials, offsets)])
        sz = np.concatenate([t['size'] for t in trials]); e = np.exp(1j * ph)
        A = (Cs * e[:, None]).mean(0); prof = H[:, K2] @ A
        return A, 2 * 100 * np.sqrt(np.mean(np.abs(prof) ** 2)), np.mean(sz * e)
    A0, M0, S0 = stat(np.zeros(len(trials)))
    nA, nM, nS = [], [], []
    for _ in range(NS):
        a, m, s_ = stat(rng.uniform(0, 2 * np.pi, len(trials))); nA.append(np.abs(a)); nM.append(m); nS.append(abs(s_))
    nA = np.array(nA); nM = np.array(nM); nS = np.array(nS)
    r = dict(subject=sub, n_trials=len(trials), n_frames=int(sum(len(t['phi']) for t in trials)), M_pct=M0,
             p_M=(1 + (nM >= M0).sum()) / (NS + 1), size_amp_pct=2 * abs(S0), p_size=(1 + (nS >= abs(S0)).sum()) / (NS + 1))
    for k, c in enumerate(COEF):
        r[c + '_amp_pct'] = 2 * 100 * abs(A0[k]); r['p_' + c] = (1 + (nA[:, k] >= abs(A0[k])).sum()) / (NS + 1)
    rows.append(r); print(sub, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
tag = "" if (METHOD, PHD, SHIFT) == ("gradient", "breathing", 0) else "_%s_%s%s" % (METHOD, PHD, "_shift%g" % SHIFT if SHIFT else "")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "breathing", "shape_lock%s.csv" % tag), index=False)
