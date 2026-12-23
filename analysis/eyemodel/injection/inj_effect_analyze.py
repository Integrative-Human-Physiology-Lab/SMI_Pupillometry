"""INJECTION step 3: effect-level recovery, power and false-positive rate.
Models: the no-lid onset model (s82: response-aligned excess unevenness 0..2 s, speed + centre-speed regressors) and the
rest control (s64: STIM - NULL localRMS and LRasym), computed with the AUDIT's verbatim re-implementation
(AUDIT/code/a3_measure_sensitivity.py, checked here to reproduce FINALFIX: L Pupil onset L -0.17 n8, R +0.00 n6),
on the injected runs' gated windows (20 % gate as s81). Measure variants: orig (record) | scale | nok1 (AUDIT a3) |
common (AUDIT a6 common-angle mask; rest only) | proposed = scale + nok1 (+ common for rest) | gaze / proposed+gaze (rest:
pupil-centre position covariate, within-window pooled per-angle slope, as the lid covariate of lidcov_models).
Per config and subject: value e_i; increment D_i = e_i(config) - e_i(E_zero) (same re-encode, same frames).
Detection: one-sample t-test of e_i at the actual n; POWER = fraction of 4000 subject resamples (with replacement, size n)
with p < .05 and the injected sign; FPR (null configs: E_zero, Sh_ shuffled-time pull, negative controls) = fraction of
resamples with p < .05 (either sign). Resampling with replacement inflates both a little; the E_zero row is the
reference for that inflation.
usage: python inj_effect_analyze.py"""
import os, glob, csv, json, numpy as np, warnings, importlib.util
from scipy import stats as st
warnings.filterwarnings("ignore")
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"; COND = "L Pupil"
spec = importlib.util.spec_from_file_location("a3", "D:/Komisaruk_Lab/Iris Study/AUDIT/code/a3_measure_sensitivity.py")
a3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(a3)
METHODS = [("gradient", "s90", "gradient"), ("intensity", "s90", "intensity"), ("loggrad", "s91", "loggrad")]
rng = np.random.default_rng(20261223); NB = 4000

def gate(R):
    R = R.copy(); med = np.nanmedian(R, 1, keepdims=True); R[np.abs(R - med) > 0.2 * med] = np.nan; return R
def transform(R, mode):
    if mode == "proposed": return a3.transform(a3.transform(R, "scale"), "nok1")
    return a3.transform(R, mode)
def fillc(a):
    a = np.asarray(a, float).copy()
    if np.isfinite(a).mean() <= 0.5: return None
    a[~np.isfinite(a)] = np.nanmedian(a); return a
def gaze_adjust(v, R, wins):
    """pupil-centre covariate (proposed gaze proxy), as the lid covariate in lidcov_models: per angle, radius regressed on
    (cx, cy) with WITHIN-window variation only (each window demeaned, pooled slope), profiles adjusted to the reference
    window's mean centre: R - (Z - Zref) beta"""
    x = v['x']; Z = [fillc(v['C'][:, 0]), fillc(v['C'][:, 1])]
    if any(z is None for z in Z): return R
    Z = np.column_stack(Z); good = np.isfinite(R).sum(1) > 90
    Wm = [(x >= a) & (x < e) & good for a, e in wins]
    Zc = np.full_like(Z, np.nan); Rc = np.full_like(R, np.nan)
    for w in Wm:
        if w.sum() < 5: continue
        Zc[w] = Z[w] - Z[w].mean(0); Rc[w] = R[w] - np.nanmean(R[w], 0)
    use = np.isfinite(Zc).all(1); Zref = Z[Wm[1]].mean(0) if Wm[1].sum() else Z[use].mean(0)
    beta = np.zeros((2, 360))
    for k in range(360):
        m = use & np.isfinite(Rc[:, k])
        if m.sum() >= 10: beta[:, k] = np.linalg.lstsq(Zc[m], Rc[m, k], rcond=None)[0]
    return R - (Z - Zref) @ beta
def s64_cell(v, mode, common_mask, gaze=False):
    x = v['x']; b = v['block']; on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
    R = transform(v['R'], "orig" if mode == "common" else mode.replace("+common", ""))
    if gaze: R = gaze_adjust(v, R, [(on - 14, on - 8), (on - 7, on - 1), (on, on + 7)])
    def wmX(a, e):
        s = (x >= a) & (x < e); X = R[s]; X = X[np.isfinite(X).sum(1) > 90]; return X if len(X) >= 10 else None
    Z = [wmX(on - 14, on - 8), wmX(on - 7, on - 1), wmX(on, on + 7)]
    if any(z is None for z in Z): return np.nan, np.nan
    if common_mask:
        f = [np.isfinite(z).mean(0) for z in Z]; com = (f[0] >= .8) & (f[1] >= .8) & (f[2] >= .8)
        if com[135:226].sum() < 30 or np.r_[com[315:], com[:46]].sum() < 30: return np.nan, np.nan
        Z = [np.where(com, z, np.nan) for z in Z]
    a, r, s = [np.nanmean(z, 0) for z in Z]
    return tuple(np.array(a3.meas(r, s)) - np.array(a3.meas(a, r)))
def onset_cell(v, mode):
    e = a3.trial(v, transform(v['R'], mode)); return np.nan if e is None else e
RMODES = {"orig": ("orig", False, False), "scale": ("scale", False, False), "nok1": ("nok1", False, False), "common": ("common", True, False),
          "proposed": ("proposed", True, False), "gaze": ("orig", False, True), "proposed+gaze": ("proposed", True, True)}
OMODES = ["orig", "scale", "nok1", "proposed"]

rows = []; vals = {}
for sd in sorted(glob.glob(I + "/effect/*_*")):
    sub, eye = os.path.basename(sd).rsplit("_", 1)
    for cfgd in sorted(glob.glob(sd + "/*")):
        cfg = os.path.basename(cfgd)
        for meth, scr, fm in METHODS:
            f = "%s/%s/%s/%s_windows.npy" % (cfgd, scr, fm, sub)
            if not os.path.exists(f): continue
            v = np.load(f, allow_pickle=True).item().get(COND)
            if v is None: continue
            v = dict(v); v['R'] = gate(v['R'])
            for om in OMODES: vals[(eye, meth, cfg, "onset", om, sub)] = onset_cell(v, om)
            for rm, (tm, cm, gz) in RMODES.items():
                rv, lv = s64_cell(v, tm if rm != "common" else "common", cm, gz)
                vals[(eye, meth, cfg, "localRMS", rm, sub)] = rv; vals[(eye, meth, cfg, "LRasym", rm, sub)] = lv
np.save(I + "/effect_values.npy", vals, allow_pickle=True)

def ttest(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3 or v.std(ddof=1) == 0: return len(v), np.nan, np.nan, np.nan
    return len(v), v.mean(), v.std(ddof=1), st.ttest_1samp(v, 0).pvalue
def boot(v, sign):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
    if n < 3: return np.nan
    S = v[rng.integers(0, n, (NB, n))]; m = S.mean(1); s = S.std(1, ddof=1); t = np.where(s > 0, m / (s / np.sqrt(n)), 0)
    p = 2 * st.t.sf(np.abs(t), n - 1)
    return float(np.mean((p < .05) & ((np.sign(m) == sign) if sign else True)))
keys = sorted(set(k[:5] for k in vals))
for eye, meth, cfg, meas, mode in keys:
    subs = sorted(s for (e, m, c, me, mo, s) in vals if (e, m, c, me, mo) == (eye, meth, cfg, meas, mode))
    e = np.array([vals[(eye, meth, cfg, meas, mode, s)] for s in subs])
    z = np.array([vals.get((eye, meth, "E_zero", meas, mode, s), np.nan) for s in subs]); D = e - z
    ok = np.isfinite(e)
    n, m, sd, p = ttest(e); nD, mD, sdD, pD = ttest(D)
    sign = 1 if mD > 0 else -1 if np.isfinite(mD) else 0
    null = cfg in ("E_zero",) or cfg.startswith("Sh_") or "scale" in cfg or "trans" in cfg
    rows.append(dict(eye=eye, method=meth, config=cfg, measure=meas, variant=mode, n=n, mean=m, sd=sd, p=p, inc_n=nD, inc_mean=mD, inc_sd=sdD, inc_p=pD,
                     power=boot(e, 0 if null else sign), power_inc=boot(D, 0 if null else sign), null=null,
                     per_subject=" ".join("%s:%+.2f" % (s[:2], x) for s, x in zip(subs, D) if np.isfinite(x))))
with open(I + "/effect_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
print("rows", len(rows))
