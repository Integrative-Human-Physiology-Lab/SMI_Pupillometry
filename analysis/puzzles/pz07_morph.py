"""Puzzle 7 follow-up: WHAT SHAPE does the breathing-locked pupil wobble morph in and out of? (Valentin 2026-12-24)

Same frames, phase, measure and gaze correction as pz07_lock (p09's statistic, PHYSIO/PRESPEC_BREATHING.md B-c):
  LEFT eye, FINALFIX_LEFT gradient profiles, rest windows on-16..on-1 s (5 Hz), PHYSIO breathing phase (phiall; 0 = reference peak ~
  end-inspiration, +-pi = end-expiration, inspiration = (-pi, 0); the absolute polarity is uncertain in 5/9 sessions, PHYSIO B0).
  Per frame: size-normalised profile rho = r / mean r, least-squares harmonic fit on the trial's common angles (>= 80 % of the trial's
  frames, >= 180 angles); k = 0 (size) and k = 1 (centre offset) are fitted and DROPPED; k = 2, 3 kept (the audit measure, K3 fit)
  and, separately, k = 2..6 from a K6 fit (harmonic table only). Gaze correction p09: the k>=2 coefficients regressed on the detector
  pupil centre, pooled over the session's trials, slope removed. Per-trial demeaning.
Outputs per session and pooled (equal-weight mean of the 9 sessions' size-normalised patterns, common image angles: all left eyes):
  bins    12 breathing-phase bins (centres 0, 30, ..., 330 deg) - mean k>=2 deviation coefficients -> delta rho(theta) per bin
  A       first respiratory harmonic A_c = mean(c e^{i phi}) (= pz07_lock's A); morph delta rho(theta, phi) = 2 Re(A(theta) e^{-i phi})
  diff    end-inspiration minus end-expiration: fit 4 Re A(theta); bins: bin(0) - bin(180)
  null    NS shuffles, independent U(0, 2 pi) phase offset per trial (pz07_lock's null); per-theta 95 % band of |diff|; the shuffle
          with the median amplitude kept as the representative 'shuffled-phase' pattern
  limbus  template-registered limbus outline (pz07_limbreg), LATERAL arcs only (|theta| <= 60 deg from horizontal), K3 fit, >= 60
          angles, same gaze correction and statistic (pz07_lock's limbus_shape)
  cycle   HR, MAP (per-beat Finometer foot-to-foot mean, PHYSIO p02_beats) and pupil size, per-trial demeaned, in the same 12 bins
Angles: image coordinates, x = cx + r cos theta, y = cy + r sin theta (y down): theta 0 = image-right = NASAL for the left eye,
90 = image-down = INFERIOR, 180 = image-left = TEMPORAL, 270 = image-up = SUPERIOR.
usage: python -I pz07_morph.py -> PUZZLES/P7_MORPH/morph.npy, morph_tables.md"""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/physio")
from p03_trials import load, gap_interp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pz07_limbreg import register
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; PH = "D:/Komisaruk_Lab/Iris Study/PHYSIO/"; P7 = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/"
OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/P7_MORPH/"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
TH = np.radians(np.arange(360) + 0.5); DEG = (np.arange(360) + 0.5) % 360
LAT = (np.minimum(DEG, 360 - DEG) <= 60) | (np.abs(DEG - 180) <= 60)
def basis(K): return np.column_stack([np.ones(360)] + [f(k * TH) for k in range(1, K + 1) for f in (np.cos, np.sin)])
H3, H6 = basis(3), basis(6)                     # columns: 1, c1, s1, c2, s2, ...; k >= 2 starts at column 3
NB = 12; BC = np.radians(np.arange(NB) * 30.0); NS = int(os.environ.get("NS", 1000))
def onset(b): return b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
def coefs(R, w, minang, Hm, extra=None):
    """pz07_lock.trial_shape generalised to any basis; returns (n, ncoef_k>=2) or None"""
    good = w & (np.isfinite(R).sum(1) >= minang)
    if good.sum() < 20: return None
    mask = np.isfinite(R[good]).mean(0) >= 0.8
    if extra is not None: mask &= extra
    if mask.sum() < minang: return None
    C = np.full((len(R), Hm.shape[1] - 3), np.nan)
    for i in np.where(good)[0]:
        r = R[i]; v = np.isfinite(r); m = v & mask
        if m.sum() < minang: continue
        co, *_ = np.linalg.lstsq(Hm[m], r[m] / np.nanmean(r[v]), rcond=None); C[i] = co[3:]
    return C
def gaze_correct(trials):
    X = np.vstack([t['cen'] for t in trials]); Y = np.vstack([t['v'] for t in trials]); beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(X)), X], Y, rcond=None)
    for t in trials: t['v'] = t['v'] - (np.c_[np.ones(len(t['v'])), t['cen']] @ beta - beta[0])
def first_harm(trials):
    n = sum(len(t['v']) for t in trials)
    St = np.array([((t['v'] - t['v'].mean(0)) * np.exp(1j * t['phi'])[:, None]).sum(0) for t in trials]); return St, St.sum(0) / n
def binned(trials, key='v'):
    V = np.vstack([t[key] - np.nanmean(t[key], 0) for t in trials]); ph = np.concatenate([t['phi'] for t in trials])
    d = np.angle(np.exp(1j * (ph[:, None] - BC[None, :]))); b = np.argmin(np.abs(d), 1)
    M = np.array([np.nanmean(V[b == k], 0) if (b == k).sum() else np.full(V.shape[1], np.nan) for k in range(NB)])
    S = np.array([np.nanstd(V[b == k], 0) / np.sqrt(max((b == k).sum(), 1)) for k in range(NB)]); N = np.bincount(b, minlength=NB)
    return M, S, N
def session(sub, rng):
    fw = os.path.join(FF, "FINALFIX_LEFT", "gradient_gated", sub + "_windows.npy"); fc = P7 + "chan_%s_LEFT.npy" % sub; pz = os.path.join(PH, "breathing", sub + "_phase.npz")
    if not (os.path.exists(fw) and os.path.exists(fc) and os.path.exists(pz)): return None
    W = np.load(fw, allow_pickle=True).item(); CH = np.load(fc, allow_pickle=True).item(); Z = np.load(pz); beats = {}
    T3, T6, TL, TS = [], [], [], []; rads, limR, frames = [], [], []
    for cond, v in W.items():
        if cond not in LABELS or cond not in CH: continue
        b = v['block']; on = onset(b); rec = b['record']; ch = CH[cond]
        if "phiall_%d" % rec not in Z.files: continue
        n = min(len(v['x']), len(ch['x'])); x = v['x'][:n]; R = v['R'][:n]; Cc = v['C'][:n]; w = (x >= on - 16) & (x < on - 1)
        g = Z["grid_%d" % rec]; ph = Z["phiall_%d" % rec]; zz = np.exp(1j * np.nan_to_num(ph)); zz[~np.isfinite(ph)] = np.nan
        j = np.clip(np.round(x * 10).astype(int), 0, len(g) - 1); phf = np.angle(zz[j]); phf[~np.isfinite(zz[j])] = np.nan
        L = register(ch['sect'][:n], ch['R0'])[0]
        if rec not in beats: beats[rec] = load(sub, rec)
        D = beats[rec]
        hr = gap_interp(D['rr_t'], D['hr'], x) if D is not None else np.full(n, np.nan)
        mp = gap_interp(D['bp_t'], D['map'], x, maxgap=5.0) if D is not None else np.full(n, np.nan)
        size = np.nanmean(np.where(np.isfinite(R).sum(1, keepdims=True) >= 180, R, np.nan), 1)
        for C, lst, key in ((coefs(R, w, 180, H3), T3, 'p3'), (coefs(R, w, 300, H6), T6, 'p6'), (coefs(L, w, 60, H3, LAT), TL, 'L')):
            if C is None: continue
            ok = np.isfinite(C[:, 0]) & np.isfinite(phf) & np.isfinite(Cc[:, 0])
            if ok.sum() >= 15: lst.append(dict(v=C[ok], phi=phf[ok], cen=Cc[ok, :2], cond=cond, idx=np.where(ok)[0]))
        ok = w & np.isfinite(phf)
        if ok.sum() >= 15:
            sc = np.c_[hr, mp, 100 * (size / np.nanmean(size[w]) - 1)][ok]; TS.append(dict(v=sc, phi=phf[ok]))
        rads.append(size[w]); limR.append(ch['limb_cal'][:n][w, 2])
    if len(T3) < 3: return None
    for T in (T3, T6, TL):
        if len(T) >= 3: gaze_correct(T)
    out = dict(sub=sub, r_px=float(np.nanmedian(np.concatenate(rads))), limbR_px=float(np.nanmedian(np.concatenate(limR))))
    for key, T, Hm in (('pupil', T3, H3), ('pupil6', T6, H6), ('limbus', TL, H3)):
        if len(T) < 3: continue
        St, A = first_harm(T); n = sum(len(t['v']) for t in T)
        E = np.exp(1j * rng.uniform(0, 2 * np.pi, (NS, len(T)))); An = (E @ St) / n          # (NS, ncoef) shuffled-phase first harmonics
        Bm, Bs, Bn = binned(T)
        # shuffled-phase BINS for the representative null: re-bin with one shuffle's offsets (the median-amplitude shuffle)
        amp = lambda a: 2 * 100 * np.sqrt(np.mean(np.abs(a @ Hm[:, 3:].T) ** 2, -1))
        a0 = float(amp(A[None])[0]); an = amp(An); i_med = int(np.argsort(an)[len(an) // 2]); p = (1 + (an >= a0).sum()) / (NS + 1)
        Tsh = [dict(v=t['v'], phi=np.angle(np.exp(1j * (t['phi'] + np.angle(E[i_med, k]))))) for k, t in enumerate(T)]
        Bm_sh, _, _ = binned(Tsh)
        out[key] = dict(A=A, An=An, A_null_rep=An[i_med], M=a0, M_null_med=float(np.median(an)), p=float(p), bins=Bm, bins_sem=Bs, bins_n=Bn, bins_null=Bm_sh,
                        n_frames=int(n), n_trials=len(T))
        if key in ('pupil', 'pupil6'):     # per-harmonic amplitude (sinusoid amplitude of the k-th harmonic's radial wobble, % of radius) and p
            out[key]['k_amp'] = {k: float(200 * np.sqrt(np.mean(np.abs(A[2 * (k - 2):2 * (k - 2) + 2] @ Hm[:, 3 + 2 * (k - 2):5 + 2 * (k - 2)].T) ** 2)))
                                 for k in range(2, (Hm.shape[1] - 1) // 2 + 1)}
            out[key]['k_p'] = {k: float((1 + (200 * np.sqrt(np.mean(np.abs(An[:, 2 * (k - 2):2 * (k - 2) + 2] @ Hm[:, 3 + 2 * (k - 2):5 + 2 * (k - 2)].T) ** 2, -1))
                                              >= out[key]['k_amp'][k]).sum()) / (NS + 1)) for k in range(2, (Hm.shape[1] - 1) // 2 + 1)}
    if TS:
        Sm, Ss, Sn = binned(TS); out['cycle'] = dict(bins=Sm, sem=Ss, n=Sn, names=['HR (bpm)', 'MAP (mmHg)', 'pupil size (%)'])
    return out
def anat(deg):
    d = deg % 360
    return 'nasal' if (d < 45 or d >= 315) else ('inferior' if d < 135 else ('temporal' if d < 225 else 'superior'))
def describe(dr):
    """dr: (360,) radial change in px (end-insp minus end-exp). Sector means, the two largest outward and inward lobes."""
    sec = {s: float(np.mean(dr[[anat(t) == s for t in DEG]])) for s in ('nasal', 'superior', 'temporal', 'inferior')}
    imax, imin = int(np.argmax(dr)), int(np.argmin(dr))
    return sec, (float(DEG[imax]), float(dr[imax])), (float(DEG[imin]), float(dr[imin]))
def main():
    os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(24); S = {}
    for fc in sorted(glob.glob(P7 + "chan_*_LEFT.npy")):
        sub = os.path.basename(fc)[5:-len("_LEFT.npy")]; o = session(sub, rng)
        if o: S[sub] = o; print(sub, "pupil M %.3f (null %.3f) p %.4f; limbus M %.3f (null %.3f) p %.3f; r %.0f px" % (o['pupil']['M'], o['pupil']['M_null_med'], o['pupil']['p'],
                                  o['limbus']['M'] if 'limbus' in o else np.nan, o['limbus']['M_null_med'] if 'limbus' in o else np.nan, o['limbus']['p'] if 'limbus' in o else np.nan, o['r_px']), flush=True)
    # check: K3 pupil A reproduces pz07_lock (LEFT gradient, p09)
    Lk = pd.read_csv(P7 + "lock_LEFT_gradient.csv"); Lk = Lk[Lk.channel == 'pupil_shape'].set_index('subject')
    for sub, o in S.items():
        a = np.array([Lk.loc[sub, 're_%d' % i] + 1j * Lk.loc[sub, 'im_%d' % i] for i in range(4)]); print(sub, "A matches pz07_lock:", np.allclose(a, o['pupil']['A'], atol=1e-9), "M %.4f vs %.4f" % (o['pupil']['M'], Lk.loc[sub, 'stat']))
    # pooled: equal-weight mean of the sessions' size-normalised patterns (pupil over all, limbus over sessions that have it)
    pool = {}
    for key in ('pupil', 'pupil6', 'limbus'):
        ss = [o[key] for o in S.values() if key in o]; Hm = H6 if key == 'pupil6' else H3
        A = np.mean([s['A'] for s in ss], 0); An = np.mean([s['An'] for s in ss], 0); amp = lambda a: 2 * 100 * np.sqrt(np.mean(np.abs(a @ Hm[:, 3:].T) ** 2, -1))
        a0 = float(amp(A[None])[0]); an = amp(An); i_med = int(np.argsort(an)[len(an) // 2])
        pool[key] = dict(A=A, An=An, A_null_rep=An[i_med], M=a0, M_null_med=float(np.median(an)), p=float((1 + (an >= a0).sum()) / (len(an) + 1)),
                         bins=np.mean([s['bins'] for s in ss], 0), bins_sem=np.sqrt(np.sum([s['bins_sem'] ** 2 for s in ss], 0)) / len(ss),
                         bins_null=np.mean([s['bins_null'] for s in ss], 0), n_sessions=len(ss), r_px=float(np.mean([o['r_px'] for o in S.values() if key in o])))
    pool['cycle'] = dict(bins=np.mean([o['cycle']['bins'] for o in S.values()], 0), sem=np.sqrt(np.sum([o['cycle']['sem'] ** 2 for o in S.values()], 0)) / len(S), names=S[next(iter(S))]['cycle']['names'])
    np.save(OUT + "morph.npy", dict(S=S, pool=pool), allow_pickle=True)
    # tables
    md = ["# P7_MORPH tables (generated by pz07_morph.py)", "", "Angles: image coords; LEFT eye: 0 deg = image-right = nasal, 90 = inferior, 180 = temporal, 270 = superior.",
          "M = 2 x 100 x RMS_theta |A(theta)| (% radius; pz07_lock's statistic). diff = end-insp - end-exp radial change = 4 Re A(theta) x r (px).", "",
          "| session | r px | pupil M % (null) p | limbus M % (null) p | diff RMS px | diff max out (deg, anat, px) | diff max in (deg, anat, px) | nasal / sup / temp / inf mean diff px | insp-exp share of full morph |", "|---|---|---|---|---|---|---|---|---|"]
    def row(name, o, rpx, lim):
        A = o['A']; dr = 4 * np.real(A @ H3[:, 3:].T) * rpx; sec, mx, mn = describe(dr)
        full = 2 * np.max([np.sqrt(np.mean((2 * np.real(A @ H3[:, 3:].T * np.exp(-1j * f))) ** 2)) for f in np.linspace(0, np.pi, 181)])   # peak-to-peak RMS over the cycle
        share = np.sqrt(np.mean((4 * np.real(A @ H3[:, 3:].T)) ** 2)) / full if full > 0 else np.nan
        ls = "%.3f (%.3f) %.3f" % (lim['M'], lim['M_null_med'], lim['p']) if lim else "-"
        md.append("| %s | %.0f | %.3f (%.3f) %.4f | %s | %.3f | %.0f %s %+.3f | %.0f %s %+.3f | %+.3f / %+.3f / %+.3f / %+.3f | %.2f |" % (name, rpx, o['M'], o['M_null_med'], o['p'], ls, np.sqrt(np.mean(dr ** 2)),
                  mx[0], anat(mx[0]), mx[1], mn[0], anat(mn[0]), mn[1], sec['nasal'], sec['superior'], sec['temporal'], sec['inferior'], share))
    for sub, o in S.items(): row(sub, o['pupil'], o['r_px'], o.get('limbus'))
    row("POOLED (%d)" % len(S), pool['pupil'], pool['pupil']['r_px'], pool['limbus'])
    md += ["", "## Which harmonics carry it (sinusoid amplitude of each harmonic's radial wobble, % of radius; p vs shuffled phase)",
           "k = 2, 3: the audit's K3 fit (all trials). k = 4..6: a K6 fit on trials whose common angle mask has >= 300 of 360 angles (with lid gaps",
           "the high harmonics are unconstrained; n trials given).", "",
           "| session | k=2 | k=3 | K6 n trials | k=2 (K6) | k=4 | k=5 | k=6 |", "|---|---|---|---|---|---|---|---|"]
    zz = {}
    for sub, o in S.items():
        a = o['pupil']; b = o.get('pupil6'); cells = ["%.3f (p %.3f)" % (a['k_amp'][k], a['k_p'][k]) for k in (2, 3)]
        cells += [str(b['n_trials']) if b else "0"] + (["%.3f (p %.3f)" % (b['k_amp'][k], b['k_p'][k]) for k in (2, 4, 5, 6)] if b else ["-"] * 4)
        md.append("| %s | " % sub + " | ".join(cells) + " |")
        for k in (2, 3): zz.setdefault('K3_%d' % k, []).append(a['k_p'][k])
        if b:
            for k in (4, 5, 6): zz.setdefault('K6_%d' % k, []).append(b['k_p'][k])
    z = {k: norm.isf(np.clip(v, 1e-12, 1 - 1e-6)).sum() / np.sqrt(len(v)) for k, v in zz.items()}
    md.append("| Stouffer z | %.2f | %.2f | | | %.2f (n %d) | %.2f | %.2f |" % (z['K3_2'], z['K3_3'], z.get('K6_4', np.nan), len(zz.get('K6_4', [])), z.get('K6_5', np.nan), z.get('K6_6', np.nan)))
    # k=2 orientation of the morph at end-inspiration (pupil elongated along this image axis) and of the rest ellipse is not stored here
    md += ["", "## k = 2 axis: at end-inspiration (phase 0) the pupil is LONGER along (deg, image coords; 0 = nasal-temporal horizontal, 90 = vertical)", ""]
    for sub, o in [(s_, o_["pupil"]) for s_, o_ in S.items()] + [("POOLED", pool["pupil"])]:
        A = o['A']; c2 = 2 * np.real(A[:2]); ax = 0.5 * np.degrees(np.arctan2(c2[1], c2[0])) % 180
        md.append("- %s: k2 amplitude at end-insp %.3f %% radius, long axis %.0f deg; preferred phase of the k>=2 morph %.0f deg" % (
            sub, 100 * np.hypot(*c2), ax, np.degrees(np.angle(A[np.argmax(np.abs(A))]))))
    open(OUT + "morph_tables.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
if __name__ == "__main__":
    main()
