"""P7_PHASE: check the inspiration / expiration labels of puzzle 7 against an external standard (Schaefer et al. 2025, J Physiol
603:1607-1625, doi 10.1113/JP287205: pupil SIZE smallest around inhalation onset, largest during exhalation), and test whether the
breathing-locked pupil SHAPE survives the size-, gaze- and other explained components (literature controls, reports/Pupil shape and
autonomic rhythms.md).

Frames, phase, measure and null are exactly puzzle 7's (pz07_lock / pz07_morph):
  LEFT eye, FINALFIX_LEFT gradient profiles, rest windows on-16..on-1 s (5 Hz), PHYSIO breathing phase phiall (0 = reference peak =
  'end-inspiration', +-180 = 'inspiration onset'; inspiration = (-180, 0)). Statistic: per-trial demeaned first harmonic
  A = mean(x e^{i phi}); null: NS shuffles, an independent U(0, 2 pi) phase offset per trial.
Schaefer phase: phi_S = phi + 180 deg (0 = inhalation onset, 90 = peak inhalation flow, 180 = exhalation onset, 270 = peak exhalation).
Our Hilbert phase spends equal time in the two halves; Schaefer's is piecewise linear between BreathMetrics events (inhalation is
usually shorter than exhalation), so timings agree only to ~+-30 deg.

Per session:
  size        pupil size, % of the trial's rest mean, from the k = 0 term of a K3 fit on the trial's common angles (lid-robust);
              P7's mean-of-valid-radii measure kept as a check (size_p7)
  polarity    projection of the size first harmonic on Schaefer's digitised Fig. 1B first harmonic (pz07_schaefer_digitise.py);
              log likelihood ratio (labels right vs flipped) with Schaefer's population amplitude converted to % of this pupil
              (0.55 mm per z, Exp. 4 normal breathing; diameter in mm from the limbus radius, HVID 11.7 mm); also for PHYSIO's
              whole-recording calibration-pass size lock (p08 B-a, independent frames) and combined
  shape       k >= 2 (k2 + k3) M, and the k2 'ellipticity' e = projection of k2 on the session's resting k2 direction; covariate
              sets (pooled per-session regression, P7 style): none, p09 (pupil centre), limbus centre, gaze + image position (pupil
              centre, limbus centre, glint midpoint), size, lid + covered-edge fraction, all
  size->shape slope from the STIMULUS frames (on..off of the same trials, independent of the rest frames; within-trial demeaned,
              jointly with pupil centre), predicted breathing-locked k2 = slope x size first harmonic, vs observed
  gaze->shape slope (k2 on limbus centre, pooled rest frames) x limbus-centre first harmonic, vs observed; axis comparison
  cardiac     k >= 2 shape and size locked to the cardiac phase (R-R or pulse interval, linear), same statistic and null
  depth       per-trial respiratory pulse-pressure amplitude (SBP - DBP, Finometer) as breathing depth; RSA = HR first harmonic
usage: python -I pz07_phase.py -> PUZZLES/P7_PHASE/phase.npy, phase_tables.md"""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import norm, spearmanr, rankdata
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/physio")
from p03_trials import load, gap_interp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pz07_limbreg import register
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; PH = "D:/Komisaruk_Lab/Iris Study/PHYSIO/"; P7 = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/"
OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/P7_PHASE/"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
TH = np.radians(np.arange(360) + 0.5)
H3 = np.column_stack([np.ones(360)] + [f(k * TH) for k in (1, 2, 3) for f in (np.cos, np.sin)])
NS = int(os.environ.get("NS", 2000)); NB = 18; BCS = np.radians(np.arange(NB) * 20 + 10)        # Schaefer bins 10..350
SCH = json.load(open(OUT + "schaefer_fig1B.json")); PHI_T_S = np.radians(SCH['first_harmonic']['phase_of_max_deg'])
PHI_T = PHI_T_S - np.pi                                          # template max in OUR phase convention
MU_MM = SCH['first_harmonic']['amp_z'] * SCH['mm_per_z_exp4']['normal']   # Schaefer first-harmonic amplitude, mm of diameter
HVID = 11.7; PXMM_DEFAULT = 66.0                              # px/mm where the limbus is not measured (P7 physics: ~66 px/mm)
PX_PER_DEG = 10.8                                             # pupil-centre px per degree of eye rotation (P7 physics)
def marg_llr(z, e):
    """log LR labels-right vs flipped for a projection z (in null SD units) when the true amplitude b ~ HalfNormal(e) (e = expected z of a
    Schaefer-average effect): allows for a weaker or absent individual effect"""
    b = np.linspace(0, 6 * e, 2001); w = np.exp(-b ** 2 / (2 * e ** 2)); Lp = np.sum(w * np.exp(-(z - b) ** 2 / 2)); Lm = np.sum(w * np.exp(-(z + b) ** 2 / 2))
    return float(np.log(Lp / Lm))
def onset(b): return b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
def fit_frames(R, idx, mask, minang):
    """per frame in idx: normalised k2,k3 (P7 measure) and k0 in px on the common mask; NaN if < minang angles"""
    C = np.full((len(R), 4), np.nan); k0 = np.full(len(R), np.nan)
    for i in idx:
        r = R[i]; v = np.isfinite(r); m = v & mask
        if m.sum() < minang: continue
        co, *_ = np.linalg.lstsq(H3[m], r[m] / np.nanmean(r[v]), rcond=None); C[i] = co[3:7]
        c0, *_ = np.linalg.lstsq(H3[m], r[m], rcond=None); k0[i] = c0[0]
    return C, k0
def cardiac_phase(D, x):
    if D is None: return np.full(len(x), np.nan)
    r = D['edr_t']; ok = np.r_[np.isfinite(D['rr']), False]          # beat i valid if the interval to beat i+1 is valid
    j = np.searchsorted(r, x) - 1; out = np.full(len(x), np.nan)
    g = (j >= 0) & (j < len(r) - 1)
    jj = j[g]; dt = r[jj + 1] - r[jj]; good = ok[jj] & (dt > 0.4) & (dt < 1.6)
    ph = 2 * np.pi * (x[g] - r[jj]) / dt; ph[~good] = np.nan; out[g] = ph
    return np.angle(np.exp(1j * out))
def lockA(T, key, rng, E=None):
    """T: trials with t[key] (n,) or (n,p) and t['phi']; returns A (first harmonic, per-trial demeaned) and shuffled An (NS, ...)"""
    V = [t[key] - np.nanmean(t[key], 0) for t in T]; n = sum(len(v) for v in V)
    St = np.array([(np.nan_to_num(v) * np.exp(1j * t['phi'])[(slice(None),) + (None,) * (v.ndim - 1)]).sum(0) for v, t in zip(V, T)])
    if E is None: E = np.exp(1j * rng.uniform(0, 2 * np.pi, (NS, len(T))))
    An = (E @ St.reshape(len(T), -1)).reshape((NS,) + St.shape[1:]) / n
    return St.sum(0) / n, An, E
def Mstat(A, cols=slice(0, 4)):
    """P7's M (% radius): 2 x 100 x RMS_theta |sum_c A_c basis_c|, on the chosen k>=2 coefficient columns"""
    B = H3[:, 3:7][:, cols]; return 2 * 100 * np.sqrt(np.mean(np.abs(np.atleast_2d(A)[..., cols] @ B.T) ** 2, -1))
def pval(s0, null): return float((1 + (null >= s0).sum()) / (len(null) + 1))
def regress_out(T, key, covs, newkey, nb=False):
    """pooled per-session OLS of t[key] on the covariates (intercept), slope part removed; frames with any NaN covariate dropped.
    nb=True: the slope is estimated from NON-breathing variation only (per trial, X and Y are first residualised on [1, cos phi, sin phi]),
    so a covariate that merely oscillates with breathing cannot absorb the shape's breathing lock by collinearity; the slope is then
    applied to the full covariates (causal-slope estimate, out-of-band)"""
    keep = [np.all(np.isfinite(np.column_stack([t[c] for c in covs])), 1) & np.all(np.isfinite(np.atleast_2d(t[key].T).T), 1) for t in T]
    Xl = [np.column_stack([t[c] for c in covs])[k] for t, k in zip(T, keep)]; Yl = [np.atleast_2d(t[key].T).T[k] for t, k in zip(T, keep)]
    if nb:
        def res(M_, ph):
            Dm = np.c_[np.ones(len(ph)), np.cos(ph), np.sin(ph)]; c_, *_ = np.linalg.lstsq(Dm, M_, rcond=None); return M_ - Dm @ c_
        ok_ = [len(x) >= 15 for x in Xl]
        if sum(ok_) < 3: return [], None
        X = np.vstack([res(x, t['phi'][k]) for x, t, k, o_ in zip(Xl, T, keep, ok_) if o_]); Y = np.vstack([res(y, t['phi'][k]) for y, t, k, o_ in zip(Yl, T, keep, ok_) if o_])
        b_, *_ = np.linalg.lstsq(X, Y, rcond=None); beta = np.vstack([np.zeros((1, Y.shape[1])), b_])
    else:
        X = np.vstack(Xl); Y = np.vstack(Yl); beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(X)), X], Y, rcond=None)
    out = []
    for t, k in zip(T, keep):
        if k.sum() < 15: continue
        u = dict(phi=t['phi'][k], cphi=t['cphi'][k]); Xi = np.column_stack([t[c] for c in covs])[k]
        u[newkey] = np.atleast_2d(t[key].T).T[k] - Xi @ beta[1:]; out.append(u)
    return out, beta[1:]
def session(sub, rng):
    fw = os.path.join(FF, "FINALFIX_LEFT", "gradient_gated", sub + "_windows.npy"); fc = P7 + "chan_%s_LEFT.npy" % sub; pz = os.path.join(PH, "breathing", sub + "_phase.npz")
    if not (os.path.exists(fw) and os.path.exists(fc) and os.path.exists(pz)): return None
    W = np.load(fw, allow_pickle=True).item(); CH = np.load(fc, allow_pickle=True).item(); Z = np.load(pz); beats = {}
    T, STIM = [], []; limR = []
    for cond, v in W.items():
        if cond not in LABELS or cond not in CH: continue
        b = v['block']; on = onset(b); off = b['stim_off_s'] if b['stim_off_s'] is not None else on + 20; rec = b['record']; ch = CH[cond]
        if "phiall_%d" % rec not in Z.files: continue
        xa = v['x']; Ra = v['R']; Ca = v['C']; n = min(len(xa), len(ch['x'])); x = xa[:n]; R = Ra[:n]; w = (x >= on - 16) & (x < on - 1)
        good = w & (np.isfinite(R).sum(1) >= 180)
        if good.sum() < 20: continue
        mask = np.isfinite(R[good]).mean(0) >= 0.8
        if mask.sum() < 180: continue
        g = Z["grid_%d" % rec]; ph = Z["phiall_%d" % rec]; zz = np.exp(1j * np.nan_to_num(ph)); zz[~np.isfinite(ph)] = np.nan
        j = np.clip(np.round(x * 10).astype(int), 0, len(g) - 1); phf = np.angle(zz[j]); phf[~np.isfinite(zz[j])] = np.nan
        C, k0 = fit_frames(R, np.where(good)[0], mask, 180)
        if rec not in beats: beats[rec] = load(sub, rec)
        D = beats[rec]
        L = register(ch['sect'][:n], ch['R0'])[0]; lc = np.full((n, 3), np.nan)
        for i_ in range(n):
            m_ = np.isfinite(L[i_])
            if m_.sum() >= 90: c_, *_ = np.linalg.lstsq(H3[m_], L[i_][m_], rcond=None); lc[i_] = [ch['limb_cal'][i_, 0] + c_[1], ch['limb_cal'][i_, 1] + c_[2], c_[0]]
        gl = ch['glint'][:n]; gm = np.c_[(gl[:, 0] + gl[:, 2]) / 2, (gl[:, 1] + gl[:, 3]) / 2]
        hr = gap_interp(D['rr_t'], D['hr'], x) if D is not None else np.full(n, np.nan)
        mp = gap_interp(D['bp_t'], D['map'], x, maxgap=5.0) if D is not None else np.full(n, np.nan)
        pp = gap_interp(D['bp_t'], D['sbp'] - D['dbp'], x, maxgap=5.0) if D is not None else np.full(n, np.nan)
        cph = cardiac_phase(D, x)
        size_p7 = np.nanmean(np.where(np.isfinite(R).sum(1, keepdims=True) >= 180, R, np.nan), 1)
        ok = np.isfinite(C[:, 0]) & np.isfinite(phf) & np.isfinite(Ca[:n, 0]) & w
        if ok.sum() < 15: continue
        m0 = np.nanmean(k0[ok]); m7 = np.nanmean(size_p7[w])
        T.append(dict(cond=cond, v=C[ok], phi=phf[ok], cphi=cph[ok], cx=Ca[:n, 0][ok], cy=Ca[:n, 1][ok], lx=lc[ok, 0], ly=lc[ok, 1],
                      gx=gm[ok, 0], gy=gm[ok, 1], size=100 * (k0[ok] / m0 - 1), size_p7=100 * (size_p7[ok] / m7 - 1), r_px=m0,
                      lid=ch['lid'][:n][ok].astype(float), cover=1 - np.isfinite(R[ok]).mean(1), cover_mask=1 - (np.isfinite(R[ok]) & mask).sum(1) / mask.sum(),
                      HR=hr[ok], MAP=mp[ok], PP=pp[ok]))
        limR.append(lc[w, 2])
        # stimulus frames (on..off) of the same trial, same common mask: size -> shape slope (independent of the rest frames)
        ws = (xa >= on) & (xa <= off) & (np.isfinite(Ra).sum(1) >= 180)
        if ws.sum() >= 20:
            Cs, k0s = fit_frames(Ra, np.where(ws)[0], mask, 180); oks = ws & np.isfinite(Cs[:, 0])
            if oks.sum() >= 20: STIM.append(dict(v=Cs[oks], size=100 * (k0s[oks] / m0 - 1), cx=Ca[oks, 0], cy=Ca[oks, 1]))
    if len(T) < 3: return None
    out = dict(sub=sub, n_trials=len(T), n_frames=int(sum(len(t['phi']) for t in T)), r_px=float(np.median([t['r_px'] for t in T])),
               limbR_px=float(np.nanmedian(np.concatenate(limR))))
    out['px_per_mm'] = 2 * out['limbR_px'] / HVID if np.isfinite(out['limbR_px']) else PXMM_DEFAULT; out['diam_mm'] = 2 * out['r_px'] / out['px_per_mm']
    # ---- P7 gaze correction (p09: pupil centre) -> 'v' ; resting k2 direction
    for t in T: t['cen'] = np.c_[t['cx'], t['cy']]
    rest = np.nanmean(np.vstack([t['v'] for t in T]), 0)[:2]; out['rest_k2'] = rest.tolist(); u = rest / np.hypot(*rest)
    Tp, beta_c = regress_out(T, 'v', ['cx', 'cy'], 'v')
    for t in Tp: t['e'] = t['v'][:, :2] @ u
    # ---- scalar channels (same E for every channel within a session: identical shuffles)
    E = np.exp(1j * rng.uniform(0, 2 * np.pi, (NS, len(T)))); res = {}
    for key in ('size', 'size_p7', 'HR', 'MAP', 'PP', 'cx', 'cy', 'lx', 'ly', 'gx', 'gy', 'lid', 'cover'):
        Tk = [dict(x=t[key][np.isfinite(t[key])], phi=t['phi'][np.isfinite(t[key])]) for t in T]; idx = [k for k, t in enumerate(Tk) if len(t['x']) >= 15]
        if len(idx) < 3: continue
        A, An, _ = lockA([Tk[k] for k in idx], 'x', rng, E[:, idx]); a0 = 2 * abs(A); an = 2 * np.abs(An)
        res[key] = dict(A=A, An=An, amp=float(a0), null_med=float(np.median(an)), p=pval(a0, an), phase=float(np.angle(A)))
    out['scalar'] = res
    # Schaefer-format bins (18 x 20 deg, phi_S = phi + 180) of size, and of the shuffled null (200 shuffles) for a 95 % band
    S_ = np.concatenate([t['size'] - np.mean(t['size']) for t in T]); P_ = np.concatenate([t['phi'] for t in T]) + np.pi
    def bins18(s, p):
        b = np.floor((p % (2 * np.pi)) / np.radians(20)).astype(int) % NB
        return np.array([np.mean(s[b == k]) if (b == k).any() else np.nan for k in range(NB)]), np.array([np.std(s[b == k]) / np.sqrt(max((b == k).sum(), 1)) for k in range(NB)])
    m_, se_ = bins18(S_, P_); NBN = []
    for i in range(200):
        Ps = np.concatenate([t['phi'] + np.angle(E[i, k]) for k, t in enumerate(T)]) + np.pi; NBN.append(bins18(S_, Ps)[0])
    out['size_bins'] = dict(mean=m_, sem=se_, null_lo=np.nanpercentile(NBN, 2.5, 0), null_hi=np.nanpercentile(NBN, 97.5, 0), sd_frames=float(np.std(S_)))
    # ---- polarity from size: projection on Schaefer's first harmonic
    s = res['size']; mu = 100 * MU_MM / out['diam_mm']                         # Schaefer amplitude, % of this pupil's diameter
    proj = float(np.real(2 * s['A'] * np.exp(-1j * PHI_T))); sp = float(np.std(np.real(2 * s['An'] * np.exp(-1j * PHI_T))))
    out['pol'] = dict(proj=proj, sd=sp, z=proj / sp, mu=mu, llr=2 * mu * proj / sp ** 2, mllr=marg_llr(proj / sp, mu / sp), dphase_deg=float(np.degrees(np.angle(np.exp(1j * (s['phase'] - PHI_T))))),
                      expected_z=mu / sp)
    # ---- shape: covariate sets
    lid_ok = np.mean(np.concatenate([np.isfinite(t['lid']) for t in T])) >= 0.5
    SETS = dict(none=[], p09=['cx', 'cy'], limbus=['lx', 'ly'], gaze_image=['cx', 'cy', 'lx', 'ly', 'gx', 'gy'], size=['size'], size_p09=['size', 'cx', 'cy'],
                lid=(['lid', 'cover_mask'] if lid_ok else ['cover_mask']), gaze_size=['cx', 'cy', 'lx', 'ly', 'gx', 'gy', 'size'],
                all_nolimbus=['cx', 'cy', 'gx', 'gy', 'size'] + (['lid', 'cover_mask'] if lid_ok else ['cover_mask']),
                all=['cx', 'cy', 'lx', 'ly', 'gx', 'gy', 'size'] + (['lid', 'cover_mask'] if lid_ok else ['cover_mask']))
    # eye pose WITHOUT the pupil centre: limbus centre = gaze (muscle-independent), glint midpoint = translation / image position. With the
    # limbus centre in the model, a pupil-centre term measures the pupil's decentration inside the limbus, an iris variable (overcontrol)
    SETS['eye'] = ['lx', 'ly', 'gx', 'gy']; SETS['eye_size'] = ['lx', 'ly', 'gx', 'gy', 'size']; SETS['eye_size_lid'] = ['lx', 'ly', 'gx', 'gy', 'size'] + (['lid', 'cover_mask'] if lid_ok else ['cover_mask'])
    for k_ in ('p09', 'size', 'size_p09', 'gaze_size', 'all_nolimbus', 'all', 'eye', 'eye_size', 'eye_size_lid'): SETS[k_ + '_nb'] = SETS[k_]
    shp = {}
    for name, covs in SETS.items():
        if covs:
            Tc, beta = regress_out(T, 'v', covs, 'w', nb=name.endswith('_nb'))
            # baseline on the SAME frames: P7's p09 correction only (frames where all of this set's covariates exist)
            Tq = [dict(t, v=np.where(np.all(np.isfinite(np.column_stack([t[c] for c in covs])), 1)[:, None], t['v'], np.nan)) for t in T]
            Tq = [dict({k: (vv[np.isfinite(t['v'][:, 0])] if (hasattr(vv, 'shape') and len(np.shape(vv)) and len(vv) == len(t['v'])) else vv) for k, vv in t.items()}) for t in Tq]
            Tq = [t for t in Tq if len(t['v']) >= 15]
            Tb, _ = regress_out(Tq, 'v', ['cx', 'cy'], 'w') if len(Tq) >= 3 else ([], None)
        else: Tc = [dict(w=t['v'].copy(), phi=t['phi'], cphi=t['cphi']) for t in T]; beta = None
        if len(Tc) < 3: continue
        Ek = np.exp(1j * rng.uniform(0, 2 * np.pi, (NS, len(Tc))))
        A, An, _ = lockA(Tc, 'w', rng, Ek)
        d = dict(A=A, n_frames=int(sum(len(t['phi']) for t in Tc)), covs=covs)
        if covs and len(Tb) >= 3:
            Ab, Abn, _ = lockA(Tb, 'w', rng); d['same_frames_p09'] = dict(M=float(Mstat(Ab)[0]), null_med=float(np.median(Mstat(Abn))), p=pval(float(Mstat(Ab)[0]), Mstat(Abn)))
        for lab, cols in (('k23', slice(0, 4)), ('k2', slice(0, 2)), ('k3', slice(2, 4))):
            m0_ = float(Mstat(A, cols)[0]); mn = Mstat(An, cols); d[lab] = dict(M=m0_, null_med=float(np.median(mn)), p=pval(m0_, mn))
        ee = [dict(e=t['w'][:, :2] @ u, phi=t['phi']) for t in Tc]; Ae, Aen, _ = lockA(ee, 'e', rng, Ek)
        d['e'] = dict(A=Ae, amp=float(200 * abs(Ae)), null_med=float(np.median(200 * np.abs(Aen))), p=pval(200 * abs(Ae), 200 * np.abs(Aen)), phase=float(np.angle(Ae)),
                      sd=float(np.std(np.real(200 * Aen))))
        if beta is not None:
            d['beta'] = beta; Aref = shp['none']['A'] if 'none' in shp else None; d['contrib'] = {}
            for ci, c in enumerate(covs):          # breathing-locked k2 explained by this covariate: slope x the covariate's first harmonic
                if c in res:
                    Ac = beta[ci] * res[c]['A']; d['contrib'][c] = dict(M_k2=float(Mstat(Ac, slice(0, 2))[0]),
                        cos=float(np.real(np.vdot(Ac[:2], Aref[:2])) / (np.linalg.norm(Ac[:2]) * np.linalg.norm(Aref[:2]) + 1e-30)) if Aref is not None else np.nan)
        shp[name] = d
    out['shape'] = shp
    # ---- size -> shape slope from the stimulus frames (within-trial demeaned; jointly with pupil centre)
    if len(STIM) >= 3:
        def slope(lim):
            X, Y = [], []
            for t in STIM:
                k = np.abs(t['size']) <= lim if lim else np.ones(len(t['size']), bool)
                if k.sum() < 10: continue
                X.append(np.c_[t['size'][k] - t['size'][k].mean(), t['cx'][k] - t['cx'][k].mean(), t['cy'][k] - t['cy'][k].mean()]); Y.append(t['v'][k] - t['v'][k].mean(0))
            X = np.vstack(X); Y = np.vstack(Y); b, *_ = np.linalg.lstsq(X, Y, rcond=None)
            # bootstrap over trials for the slope SE
            return b[0], X[:, 0].std(), len(X)
        b_all, sdx, nx = slope(None); b_loc, sdl, nl = slope(8.0)
        # rest frames' own slope (in-sample, mostly non-respiratory hippus)
        b_rest = shp['size_p09']['beta'][0]
        Aobs = shp['p09']['A']; Asz = res['size']['A']
        pr = {}
        for lab, b in (('stim_all', b_all), ('stim_local8', b_loc), ('rest', b_rest)):
            Ap = b * Asz                                                     # predicted k2,k3 first harmonic (complex, per coefficient)
            num = np.vdot(Ap[:2], Aobs[:2]); cos = float(np.real(num) / (np.linalg.norm(Ap[:2]) * np.linalg.norm(Aobs[:2]) + 1e-30))
            pr[lab] = dict(slope_k2=b[:2].tolist(), slope_k2_pct_per_pct=float(100 * np.hypot(*b[:2])), M_pred=float(Mstat(Ap, slice(0, 2))[0]), M_obs=float(Mstat(Aobs, slice(0, 2))[0]),
                           ratio=float(Mstat(Ap, slice(0, 2))[0] / Mstat(Aobs, slice(0, 2))[0]), cos=cos,
                           e_pred=float(200 * np.real(np.dot(b[:2], u) * Asz * np.exp(-1j * shp['p09']['e']['phase']))), e_obs=shp['p09']['e']['amp'],
                           slope_e_pct_per_pct=float(100 * np.dot(b[:2], u)))
        pr['stim_n'] = nx; pr['stim_size_sd'] = float(sdx); out['size_pred'] = pr
        # residual after the stimulus-slope prediction: v - b_all x size (per frame), then the P7 lock
        for t in Tp: pass
        out['size_resid'] = {}
        for lab_b, bb in (('all', b_all), ('local8', b_loc)):
            Tr = [dict(w=t['v'] - np.outer(t['size'], bb), phi=t['phi'], cx=t['cx'], cy=t['cy'], cphi=t['cphi']) for t in T]
            Tr2, _ = regress_out(Tr, 'w', ['cx', 'cy'], 'w'); Ek = np.exp(1j * rng.uniform(0, 2 * np.pi, (NS, len(Tr2)))); A, An, _ = lockA(Tr2, 'w', rng, Ek)
            ee = [dict(e=t['w'][:, :2] @ u, phi=t['phi']) for t in Tr2]; Ae, Aen, _ = lockA(ee, 'e', rng, Ek)
            out['size_resid'][lab_b] = {lab: dict(M=float(Mstat(A, c)[0]), null_med=float(np.median(Mstat(An, c))), p=pval(float(Mstat(A, c)[0]), Mstat(An, c))) for lab, c in (('k23', slice(0, 4)), ('k2', slice(0, 2)))}
            out['size_resid'][lab_b]['e'] = dict(amp=float(200 * abs(Ae)), phase=float(np.angle(Ae)), p=pval(200 * abs(Ae), 200 * np.abs(Aen)), sd=float(np.std(np.real(200 * Aen))))
    # ---- gaze -> shape: slope of k2 on limbus centre (pooled rest frames, P7 regression) x limbus-centre first harmonic
    if 'lx' in res and 'ly' in res and 'limbus' in shp:
        bL = shp['limbus']['beta']                                            # (2 covariates, 4 coefs)
        AL = np.array([res['lx']['A'], res['ly']['A']]); Ap = AL @ bL; Aobs = shp['none']['A']
        cos = float(np.real(np.vdot(Ap[:2], Aobs[:2])) / (np.linalg.norm(Ap[:2]) * np.linalg.norm(Aobs[:2]) + 1e-30))
        bP = shp['p09']['beta'] if 'beta' in shp['p09'] else None; AP = np.array([res['cx']['A'], res['cy']['A']]); App = AP @ bP
        # direction of the breathing-locked limbus-centre motion (principal axis of the 2-D ellipse traced by Re(A e^{-i f}))
        def motion_axis(Ax, Ay):
            f = np.linspace(0, np.pi, 181); X = np.real(Ax * np.exp(-1j * f)); Y = np.real(Ay * np.exp(-1j * f)); k = np.argmax(X ** 2 + Y ** 2)
            return float(np.degrees(np.arctan2(Y[k], X[k])) % 180), float(2 * np.hypot(X[k], Y[k]))
        axL, ampL = motion_axis(res['lx']['A'], res['ly']['A']); axP, ampP = motion_axis(res['cx']['A'], res['cy']['A'])
        c2 = np.real(Aobs[:2] * np.exp(-1j * np.angle(Aobs[np.argmax(np.abs(Aobs[:2]))])))   # k2 pattern at its own peak phase
        ax_m = float(0.5 * np.degrees(np.arctan2(c2[1], c2[0])) % 180)
        # physics: all pupil-centre motion taken as eye rotation (PX_PER_DEG); resting obliquity alpha0 from the resting k2 (k2 = alpha^2 / 4)
        a0 = 2 * np.sqrt(np.hypot(*rest)); rot = ampP / PX_PER_DEG; dk2 = a0 / 2 * np.radians(rot)
        out['gaze_phys'] = dict(alpha0_deg=float(np.degrees(a0)), rot_deg=float(rot), dk2_pct=float(100 * dk2), e_obs_pct=float(shp['p09']['e']['amp']),
                                rot_needed_deg=float(shp['p09']['e']['amp'] / 100 / (a0 / 2) * 180 / np.pi))
        out['gaze_pred'] = dict(M_pred_limbus=float(Mstat(Ap, slice(0, 2))[0]), M_obs=float(Mstat(Aobs, slice(0, 2))[0]), cos_limbus=cos,
                                M_pred_pupilcentre=float(Mstat(App, slice(0, 2))[0]),
                                limbus_motion_axis_deg=axL, limbus_motion_amp_px=ampL, pupil_motion_axis_deg=axP, pupil_motion_amp_px=ampP,
                                morph_k2_long_axis_deg=ax_m, d_axis_mod90=float(((ax_m - axL + 45) % 90) - 45),
                                rest_long_axis_deg=float(0.5 * np.degrees(np.arctan2(rest[1], rest[0])) % 180))
    # ---- cardiac-band lock (shape after p09, and size)
    Tc = [dict(w=t['v'][np.isfinite(t['cphi'])], phi=t['cphi'][np.isfinite(t['cphi'])]) for t in Tp]; Tc = [t for t in Tc if len(t['phi']) >= 15]
    Ts = [dict(x=t['size'][np.isfinite(t['cphi'])], phi=t['cphi'][np.isfinite(t['cphi'])]) for t in T]; Ts = [t for t in Ts if len(t['phi']) >= 15]
    if len(Tc) >= 3:
        pos = {}
        for key in ('cy', 'gy', 'ly', 'HR'):
            Tk = [dict(x=t[key][np.isfinite(t['cphi']) & np.isfinite(t[key])], phi=t['cphi'][np.isfinite(t['cphi']) & np.isfinite(t[key])]) for t in T]; Tk = [t for t in Tk if len(t['phi']) >= 15]
            if len(Tk) >= 3: Ak, Akn, _ = lockA(Tk, 'x', rng); pos[key] = dict(amp=float(2 * abs(Ak)), null_med=float(np.median(2 * np.abs(Akn))), p=pval(2 * abs(Ak), 2 * np.abs(Akn)))
        A, An, Ek = lockA(Tc, 'w', rng); As, Asn, _ = lockA(Ts, 'x', rng) if len(Ts) == len(Tc) else lockA(Ts, 'x', rng)
        out['cardiac'] = dict(k23=dict(M=float(Mstat(A)[0]), null_med=float(np.median(Mstat(An))), p=pval(float(Mstat(A)[0]), Mstat(An))),
                              size=dict(amp=float(2 * abs(As)), null_med=float(np.median(2 * np.abs(Asn))), p=pval(2 * abs(As), 2 * np.abs(Asn))),
                              n_frames=int(sum(len(t['phi']) for t in Tc)), pos=pos)
    # ---- per-trial depth (PP respiratory amplitude), RSA (HR) and ellipticity amplitudes
    rows = []
    for t, tp in zip(T, Tp if len(Tp) == len(T) else [None] * len(T)):
        r = dict(cond=t['cond'])
        for key in ('PP', 'HR', 'size'):
            m = np.isfinite(t[key])
            r[key] = float(2 * abs(np.mean((t[key][m] - t[key][m].mean()) * np.exp(1j * t['phi'][m])))) if m.sum() >= 15 else np.nan
        if tp is not None: r['e'] = float(200 * abs(np.mean((tp['e'] - tp['e'].mean()) * np.exp(1j * tp['phi']))))
        rows.append(r)
    out['trials'] = rows
    return out
def stouffer(ps): ps = np.clip(np.array(ps, float), 1e-12, 1 - 1e-6); return float(norm.isf(ps).sum() / np.sqrt(len(ps)))
def rayleigh(angles, w=None):
    a = np.asarray(angles); w = np.ones(len(a)) if w is None else np.asarray(w, float); R = np.abs(np.sum(w * np.exp(1j * a))) / np.sum(w); n = len(a)
    Z = n * R ** 2; p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n)); return float(R), float(min(max(p, 0), 1)), float(np.angle(np.sum(w * np.exp(1j * a))))
def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz); r = np.corrcoef(ex, ey)[0, 1]
    n = len(x); t = r * np.sqrt((n - 3) / max(1 - r ** 2, 1e-12)); from scipy.stats import t as tdist
    return float(r), float(2 * tdist.sf(abs(t), n - 3))
def sig(x): return float(1 / (1 + np.exp(-x)))
def main():
    rng = np.random.default_rng(2412); S = {}
    for fc in sorted(glob.glob(P7 + "chan_*_LEFT.npy")):
        sub = os.path.basename(fc)[5:-len("_LEFT.npy")]; o = session(sub, rng)
        if o:
            S[sub] = o; s = o['scalar']['size']; po = o['pol']
            print(sub, "size %.2f%% (null %.2f) p %.3f phase %.0f deg; proj z %+.2f (expected %.2f) llr %+.2f mllr %+.2f; shape p09 M %.3f p %.4f" % (
                s['amp'], s['null_med'], s['p'], np.degrees(s['phase']), po['z'], po['expected_z'], po['llr'], po['mllr'], o['shape']['p09']['k23']['M'], o['shape']['p09']['k23']['p']), flush=True)
    Lk = pd.read_csv(P7 + "lock_LEFT_gradient.csv"); LkS = Lk[Lk.channel == 'pupil_shape'].set_index('subject')
    for sub, o in S.items(): print("check", sub, "M %.4f vs pz07_lock %.4f" % (o['shape']['p09']['k23']['M'], LkS.loc[sub, 'stat']))
    # PHYSIO whole-recording size lock (calibration pass, normal breathing outside the stimulus blocks; frames independent of the rest windows)
    for sub, o in S.items():
        d = json.load(open(PH + "breathing/%s.json" % sub)); L = d['lock']['pupil']; sa = L['null_amp95'] / 2.448
        A2 = L['amp'] * np.exp(1j * L['phase']); proj = float(np.real(A2 * np.exp(-1j * PHI_T))); mu = 100 * MU_MM / o['diam_mm']
        o['whole'] = dict(amp=L['amp'], p=L['p_amp'], phase=L['phase'], sd=sa, null95=L['null_amp95'], z=proj / sa, llr=2 * mu * proj / sa ** 2, mllr=marg_llr(proj / sa, mu / sa),
                          expected_z=mu / sa, hist=L['hist'], lo=L['null_hist_lo'], hi=L['null_hist_hi'], minutes=d['phase_valid_min'], ref=d['ref'],
                          corr_ref_hr=d['polarity']['corr_ref_hr'], deep=d.get('deepbreath_polarity', {}).get('delta_sd', np.nan), HR=d['lock']['HR'])
        from scipy.stats import rice
        o['whole']['P_amp_le_if_schaefer'] = float(rice(b=mu / sa, scale=sa).cdf(L['amp'])); o['pol']['P_amp_le_if_schaefer'] = float(rice(b=o['pol']['mu'] / o['pol']['sd'], scale=o['pol']['sd']).cdf(o['scalar']['size']['amp']))
        o['P_rest'] = sig(o['pol']['mllr']); o['P_whole'] = sig(o['whole']['mllr']); o['P_comb'] = sig(o['pol']['mllr'] + o['whole']['mllr'])
        o['P_comb_fixedamp'] = sig(o['pol']['llr'] + o['whole']['llr'])
        o['verdict_size'] = 'keep' if o['P_comb'] >= 0.9 else ('flip' if o['P_comb'] <= 0.1 else ('lean keep' if o['P_comb'] >= 0.67 else ('lean flip' if o['P_comb'] <= 0.33 else 'undetermined')))
    # ---- task 3: phase of 'most elliptical' (max of e) in Schaefer convention under the labels: old, size-decided (P_comb < .5 flipped),
    #      strong-only (P_comb <= .1 flipped); for the P7 measure (p09) and the size-explained residual (stimulus slope, then p09)
    ph3 = {}
    for lab, getA in (('p09', lambda o: o['shape']['p09']['e']), ('size_resid', lambda o: o['size_resid']['all']['e']), ('all_nolimbus', lambda o: o['shape']['all_nolimbus']['e'])):
        rows = []
        for sub, o in S.items():
            e = getA(o); a = e['phase'] + np.pi                                       # Schaefer phase of max ellipticity
            rows.append(dict(sub=sub, phS_old=a, phS_size=a + (np.pi if o['P_comb'] < 0.5 else 0), phS_strong=a + (np.pi if o['P_comb'] <= 0.1 else 0),
                             w=e['amp'] / e['sd'], p=e['p']))
        df = pd.DataFrame(rows); r = {}
        for col in ('phS_old', 'phS_size', 'phS_strong'):
            R, p, m = rayleigh(df[col].values); Rw, pw, mw = rayleigh(df[col].values, df['w'].values)
            R5, p5, m5 = rayleigh(df[col].values[df.p < .05]) if (df.p < .05).sum() >= 2 else (np.nan, np.nan, np.nan)
            r[col] = dict(R=R, p=p, mean_deg=float(np.degrees(m) % 360), Rw=Rw, mean_w_deg=float(np.degrees(mw) % 360), R_locked=R5, p_locked=p5, mean_locked_deg=float(np.degrees(m5) % 360) if np.isfinite(m5) else np.nan)
        ph3[lab] = dict(rows=df, ray=r)
    np.save(OUT + "phase.npy", dict(S=S, ph3={k: dict(rows=v['rows'].to_dict('list'), ray=v['ray']) for k, v in ph3.items()}), allow_pickle=True)
    # ================= tables
    md = ["# P7_PHASE tables (generated by pz07_phase.py)", "",
          "Phase: ours phi (0 = 'end-inspiration' = reference peak, +-180 = 'inspiration onset'); Schaefer phi_S = phi + 180 (0 = inhalation onset). All phases below are phi_S.",
          "Schaefer template (Fig. 1B, n-weighted mean of the 5 experiments, digitised): first harmonic max at %.0f deg, min at %.0f deg; amplitude %.3f z = %.3f mm of diameter (0.55 mm/z, Exp. 4 normal breathing)." % (
              np.degrees(PHI_T_S), (np.degrees(PHI_T_S) + 180) % 360, SCH['first_harmonic']['amp_z'], MU_MM), "",
          "## 1. Size lock and polarity", "",
          "rest = puzzle-7 frames (rest windows on-16..on-1 s, FINALFIX, 5 Hz); whole = PHYSIO p08 calibration-pass size in all normal breathing outside the stimulus blocks (independent frames).",
          "z = projection of the size first harmonic on Schaefer's (positive = labels agree), in null-SD units; 'exp.' = the z a Schaefer-average effect would give in this pupil.",
          "P = P(labels right) from the marginal likelihood ratio (individual amplitude ~ half-normal with Schaefer's average as scale); fixed-amplitude version in brackets.", "",
          "| session | ref | diam mm | rest: amp % (null) p | rest: max at | rest z (exp.) | whole: amp % (null95) p, min | whole: max at | whole z (exp.) | P rest / whole / **combined** [fixed amp] | verdict (size) | RSA corr(ref,HR) | deep-breath dSD |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sub, o in S.items():
        s = o['scalar']['size']; p = o['pol']; w = o['whole']
        md.append("| %s | %s | %.1f%s | %.2f (%.2f) %.3f | %.0f | %+.2f (%.1f) | %.2f (%.2f) %.3f, %.0f | %.0f | %+.2f (%.1f) | %.2f / %.2f / **%.2f** [%.2f] | %s | %+.2f | %+.2f |" % (
            sub, w['ref'], o['diam_mm'], "" if np.isfinite(o['limbR_px']) else "*", s['amp'], s['null_med'], s['p'], np.degrees(s['phase'] + np.pi) % 360, p['z'], p['expected_z'], w['amp'], w['null95'], w['p'], w['minutes'],
            np.degrees(w['phase'] + np.pi) % 360, w['z'], w['expected_z'], o['P_rest'], o['P_whole'], o['P_comb'], o['P_comb_fixedamp'], o['verdict_size'], w['corr_ref_hr'], w['deep']))
    zr = [o['pol']['z'] for o in S.values()]; zw = [o['whole']['z'] for o in S.values()]
    md += ["", "(* no limbus: %.0f px/mm assumed.)" % PXMM_DEFAULT, "",
           "- Signed projection, Stouffer over sessions (labels as they are): rest %+.2f, whole %+.2f; positive in rest %d/9, whole %d/9." % (np.sum(zr) / 3, np.sum(zw) / 3, sum(z > 0 for z in zr), sum(z > 0 for z in zw)),
           "- If every session had Schaefer's average effect, the expected Stouffer would be rest %+.1f, whole %+.1f." % (np.sum([o['pol']['expected_z'] for o in S.values()]) / 3, np.sum([o['whole']['expected_z'] for o in S.values()]) / 3),
           "- Size lock, direction-free (Stouffer of p): rest %.2f (%d/9 p < .05; P7 mean-radius size %.2f); whole %.2f (%d/9)." % (
               stouffer([o['scalar']['size']['p'] for o in S.values()]), sum(o['scalar']['size']['p'] < .05 for o in S.values()), stouffer([o['scalar']['size_p7']['p'] for o in S.values()]),
               stouffer([o['whole']['p'] for o in S.values()]), sum(o['whole']['p'] < .05 for o in S.values())),
           "- P(amplitude this small | a Schaefer-average effect at any phase), Rice: " + ", ".join("%s rest %.2f / whole %.3f" % (k, o['pol']['P_amp_le_if_schaefer'], o['whole']['P_amp_le_if_schaefer']) for k, o in S.items()),
           "- HR phase (max) at phi_S, rest frames: " + ", ".join("%s %.0f (p %.3f)" % (k[:2] + k[3:5] if k.startswith('BN') else k[:2], np.degrees(o['scalar']['HR']['phase'] + np.pi) % 360, o['scalar']['HR']['p']) for k, o in S.items())]
    # ---- shape covariates
    md += ["", "## 2. Shape lock after each covariate set (pooled per-session regression on the rest frames; Stouffer z over the sessions that have the covariates)", "",
           "| set | covariates | n sess | k>=2 z (n p<.05) | same frames, p09 only | k2 z | k3 z | ellipticity e z | mean M / null |", "|---|---|---|---|---|---|---|---|---|"]
    names = list(S[next(iter(S))]['shape'])
    for name in names:
        ss = [o['shape'][name] for o in S.values() if name in o['shape']]; sb = [s['same_frames_p09']['p'] for s in ss if 'same_frames_p09' in s]
        md.append("| %s | %s | %d | %.2f (%d) | %s | %.2f | %.2f | %.2f | %.3f / %.3f |" % (name, "+".join(ss[0]['covs']) or "-", len(ss), stouffer([s['k23']['p'] for s in ss]), sum(s['k23']['p'] < .05 for s in ss),
                  "%.2f" % stouffer(sb) if sb else "-", stouffer([s['k2']['p'] for s in ss]), stouffer([s['k3']['p'] for s in ss]), stouffer([s['e']['p'] for s in ss]),
                  np.mean([s['k23']['M'] for s in ss]), np.mean([s['k23']['null_med'] for s in ss])))
    md += ["", "Per session k>=2 M (p): " + " / ".join(names), ""]
    for sub, o in S.items():
        md.append("- %s: " % sub + " / ".join("%.3f (%.3f)" % (o['shape'][k]['k23']['M'], o['shape'][k]['k23']['p']) if k in o['shape'] else "-" for k in names)
                  + "; lid %s" % ("used" if 'lid' in o['shape']['lid']['covs'] else "not measured (covered fraction only)"))
    md += ['', 'Breathing-locked k2 attributed to each covariate (slope x covariate first harmonic; M_k2 %% radius, cos with the uncorrected k2 lock):', '']
    for sub, o in S.items():
        for nm in ('gaze_size_nb', 'eye_size_nb', 'all_nolimbus_nb', 'eye_size_lid_nb'):
            if nm in o['shape'] and 'contrib' in o['shape'][nm]:
                md.append('- %s %s (uncorrected k2 M %.3f): ' % (sub, nm, o['shape']['none']['k2']['M']) + ', '.join('%s %.3f (%+.2f)' % (c, v['M_k2'], v['cos']) for c, v in o['shape'][nm]['contrib'].items()))
    # ---- size -> shape
    md += ["", "## 3. Size -> shape (Wyatt / Aguirre): slope from the stimulus frames x breathing-locked size, vs observed k2 (p09)", "",
           "| session | stim frames (size SD %) | |dk2|/dsize, % radius per % size: all / |size|<=8 % / rest frames | along resting ellipse (all; - = more elliptical when smaller) | M_k2 pred (all / local) / obs | cos(pred, obs) | residual k>=2 M (null) p: all slope / local slope |",
           "|---|---|---|---|---|---|---|"]
    for sub, o in S.items():
        if 'size_pred' not in o: continue
        q = o['size_pred']; r = o['size_resid']
        md.append("| %s | %d (%.1f) | %.4f / %.4f / %.4f | %+.4f | %.3f / %.3f / %.3f | %+.2f | %.3f (%.3f) %.4f / %.3f (%.3f) %.4f |" % (sub, q['stim_n'], q['stim_size_sd'], q['stim_all']['slope_k2_pct_per_pct'], q['stim_local8']['slope_k2_pct_per_pct'],
                  q['rest']['slope_k2_pct_per_pct'], q['stim_all']['slope_e_pct_per_pct'], q['stim_all']['M_pred'], q['stim_local8']['M_pred'], q['stim_all']['M_obs'], q['stim_all']['cos'],
                  r['all']['k23']['M'], r['all']['k23']['null_med'], r['all']['k23']['p'], r['local8']['k23']['M'], r['local8']['k23']['null_med'], r['local8']['k23']['p']))
    md.append("\nResidual Stouffer (k>=2): all-slope %.2f, local-slope %.2f; P7 p09 on the same frames %.2f." % (stouffer([o['size_resid']['all']['k23']['p'] for o in S.values()]),
              stouffer([o['size_resid']['local8']['k23']['p'] for o in S.values()]), stouffer([o['shape']['p09']['k23']['p'] for o in S.values()])))
    # ---- gaze
    md += ["", "## 4. Gaze / foreshortening", "",
           "Empirical: k2-on-limbus-centre slope (pooled rest frames) x breathing-locked limbus-centre motion. Physics: all breathing-locked pupil-centre motion taken as rotation (%.1f px/deg), dk2 = alpha0/2 x d alpha with alpha0 from the resting k2 (k2 = alpha^2/4)." % PX_PER_DEG, "",
           "| session | limbus motion amp px (axis) | pupil-centre motion amp px (axis) | M_k2 pred limbus / pupil centre / obs | cos(pred, obs) | morph k2 axis | axis diff mod 90 | physics: alpha0, rotation, dk2 pred vs e obs (%), rotation needed |",
           "|---|---|---|---|---|---|---|---|"]
    for sub, o in S.items():
        if 'gaze_pred' not in o: md.append("| %s | no limbus | | | | | | |" % sub); continue
        g = o['gaze_pred']; f = o['gaze_phys']
        md.append("| %s | %.2f (%.0f) | %.2f (%.0f) | %.3f / %.3f / %.3f | %+.2f | %.0f | %+.0f | %.1f deg, %.2f deg, %.3f vs %.3f, %.2f deg |" % (sub, g['limbus_motion_amp_px'], g['limbus_motion_axis_deg'], g['pupil_motion_amp_px'], g['pupil_motion_axis_deg'],
                  g['M_pred_limbus'], g['M_pred_pupilcentre'], g['M_obs'], g['cos_limbus'], g['morph_k2_long_axis_deg'], g['d_axis_mod90'], f['alpha0_deg'], f['rot_deg'], f['dk2_pct'], f['e_obs_pct'], f['rot_needed_deg']))
    # ---- cardiac
    md += ["", "## 5. Cardiac-phase lock (same frames, same null; positive-control candidates: pupil-centre y, glint y, limbus y, HR)", "",
           "| session | shape k>=2 M (null) p | size % (null) p | pupil cy px p | glint y px p | limbus y px p |", "|---|---|---|---|---|---|"]
    for sub, o in S.items():
        if 'cardiac' not in o: continue
        c = o['cardiac']; ps = c['pos']; f = lambda k: "%.2f (%.2f) %.3f" % (ps[k]['amp'], ps[k]['null_med'], ps[k]['p']) if k in ps else "-"
        md.append("| %s | %.3f (%.3f) %.3f | %.2f (%.2f) %.3f | %s | %s | %s |" % (sub, c['k23']['M'], c['k23']['null_med'], c['k23']['p'], c['size']['amp'], c['size']['null_med'], c['size']['p'], f('cy'), f('gy'), f('ly')))
    st = lambda k: stouffer([o['cardiac']['pos'][k]['p'] for o in S.values() if 'cardiac' in o and k in o['cardiac']['pos']])
    md.append("\nStouffer: shape %.2f, size %.2f, pupil cy %.2f, glint y %.2f, limbus y %.2f." % (stouffer([o['cardiac']['k23']['p'] for o in S.values()]), stouffer([o['cardiac']['size']['p'] for o in S.values()]), st('cy'), st('gy'), st('ly')))
    # ---- depth / RSA
    subs = list(S)
    shp_ratio = np.array([S[s]['shape']['p09']['k23']['M'] / S[s]['shape']['p09']['k23']['null_med'] for s in subs]); shp_net = np.array([S[s]['shape']['p09']['k23']['M'] - S[s]['shape']['p09']['k23']['null_med'] for s in subs])
    hr_ratio = np.array([S[s]['scalar']['HR']['amp'] / S[s]['scalar']['HR']['null_med'] for s in subs]); hr_amp = np.array([S[s]['scalar']['HR']['amp'] for s in subs])
    pp_ratio = np.array([S[s]['scalar']['PP']['amp'] / S[s]['scalar']['PP']['null_med'] for s in subs]); pp_amp = np.array([S[s]['scalar']['PP']['amp'] for s in subs])
    sz_ratio = np.array([S[s]['scalar']['size']['amp'] / S[s]['scalar']['size']['null_med'] for s in subs])
    R = lambda a, b: "%+.2f (p %.3f)" % tuple(spearmanr(a, b))
    md += ["", "## 6. Breathing depth (respiratory pulse-pressure, SBP - DBP, amplitude) vs RSA", "",
           "Across sessions (Spearman, n = 9). 'ratio' = lock amplitude / its null median (P7's lock strength); 'amp' = amplitude.", "",
           "| | vs RSA (HR ratio) | vs RSA (HR amp, bpm) | vs depth (PP ratio) | vs depth (PP amp) | vs RSA, partial on depth (ratio / amp) |", "|---|---|---|---|---|---|",
           "| shape lock (ratio) | %s | %s | %s | %s | %+.2f (p %.3f) / %+.2f (p %.3f) |" % (R(shp_ratio, hr_ratio), R(shp_ratio, hr_amp), R(shp_ratio, pp_ratio), R(shp_ratio, pp_amp), *partial_spearman(shp_ratio, hr_ratio, pp_ratio), *partial_spearman(shp_ratio, hr_amp, pp_amp)),
           "| shape lock (net M) | %s | %s | %s | %s | %+.2f (p %.3f) / %+.2f (p %.3f) |" % (R(shp_net, hr_ratio), R(shp_net, hr_amp), R(shp_net, pp_ratio), R(shp_net, pp_amp), *partial_spearman(shp_net, hr_ratio, pp_ratio), *partial_spearman(shp_net, hr_amp, pp_amp)),
           "| size lock (ratio) | %s | %s | %s | %s | %+.2f (p %.3f) / %+.2f (p %.3f) |" % (R(sz_ratio, hr_ratio), R(sz_ratio, hr_amp), R(sz_ratio, pp_ratio), R(sz_ratio, pp_amp), *partial_spearman(sz_ratio, hr_ratio, pp_ratio), *partial_spearman(sz_ratio, hr_amp, pp_amp)),
           "| RSA (HR ratio) | | | %s | %s | |" % (R(hr_ratio, pp_ratio), R(hr_ratio, pp_amp)), "",
           "| session | RSA bpm (ratio) | depth PP mmHg (null) p | shape M / null |", "|---|---|---|---|"]
    for i, s in enumerate(subs):
        q = S[s]['scalar']; md.append("| %s | %.2f (%.1f) | %.2f (%.2f) %.3f | %.2f |" % (s, q['HR']['amp'], hr_ratio[i], q['PP']['amp'], q['PP']['null_med'], q['PP']['p'], shp_ratio[i]))
    X = []
    for s in subs:
        df = pd.DataFrame(S[s]['trials']).dropna()
        if len(df) >= 4: X.append((df[['PP', 'HR', 'e', 'size']] - df[['PP', 'HR', 'e', 'size']].mean()) / df[['PP', 'HR', 'e', 'size']].std())
    X = pd.concat(X); pw = partial_spearman(X['e'].values, X['HR'].values, X['PP'].values)
    md.append("\nWithin sessions (per trial, z-scored per session, %d trials): ellipticity amp vs RSA %s; vs depth %s; vs RSA | depth %+.2f (p %.3f); size amp vs depth %s." % (
        len(X), R(X['e'], X['HR']), R(X['e'], X['PP']), pw[0], pw[1], R(X['size'], X['PP'])))
    # ---- task 3
    md += ["", "## 7. When is each pupil most elliptical (max of e, along its own resting ellipse), phi_S, under each labelling", "",
           "| session | e amp % (p) p09 | max at: old labels | size-decided (P<.5 flipped) | strong only (P<=.1 flipped) | size-residual e amp (p), max at (old) |", "|---|---|---|---|---|---|"]
    a = ph3['p09']['rows']; b = ph3['size_resid']['rows']
    for i, sub in enumerate(a['sub']):
        e = S[sub]['shape']['p09']['e']; er = S[sub]['size_resid']['all']['e']
        md.append("| %s | %.3f (%.3f) | %.0f | %.0f | %.0f | %.3f (%.3f), %.0f |" % (sub, e['amp'], e['p'], np.degrees(a['phS_old'][i]) % 360, np.degrees(a['phS_size'][i]) % 360, np.degrees(a['phS_strong'][i]) % 360,
                  er['amp'], er['p'], np.degrees(b['phS_old'][i]) % 360))
    md += ["", "Rayleigh across sessions (R, p, mean phi_S; weighted by e amplitude / null SD; locked sessions only):", ""]
    for lab, v in ph3.items():
        for col, rr in v['ray'].items():
            md.append("- %s, %s: R %.2f p %.3f mean %.0f; weighted R %.2f mean %.0f; locked (p<.05) R %s p %s mean %s" % (lab, col, rr['R'], rr['p'], rr['mean_deg'], rr['Rw'], rr['mean_w_deg'],
                      "%.2f" % rr['R_locked'] if np.isfinite(rr['R_locked']) else "-", "%.3f" % rr['p_locked'] if np.isfinite(rr['p_locked']) else "-", "%.0f" % rr['mean_locked_deg'] if np.isfinite(rr['mean_locked_deg']) else "-"))
    open(OUT + "phase_tables.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
if __name__ == "__main__":
    main()
