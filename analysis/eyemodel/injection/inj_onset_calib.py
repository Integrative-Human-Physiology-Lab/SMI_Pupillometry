"""INJECTION: why the onset measure barely sees a small pull, and what the reported onset excesses correspond to.
The onset unevenness U (s82/s66) is an RMS over angles of the frame's deviation from the rest-mean profile, so an added
deformation d(theta) (uncorrelated with the frame's own deviation e) adds in QUADRATURE: U' ~ sqrt(U^2 + m^2),
m = RMS over angles of d after removing its mean and k = 1 part (the per-frame demeaning and the detector centre).
1. Check on the injection: per subject, predicted increment mean_window[sqrt(U^2 + m^2) - U] (U = the E_zero run's own
   frames in the 0..2 s window) vs the measured increment of the On_sec90_A runs.
2. Invert for the reported cells (FINALFIX gradient/intensity/loggrad gated, no-lid model): the m (and the 45-deg
   sector-pull amplitude A, m = c45 * A) whose quadrature increment equals the reported mean excess, using that
   condition's own window U.
usage: python inj_onset_calib.py -> onset_calib.md"""
import os, glob, numpy as np, importlib.util, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import inj_warp
spec = importlib.util.spec_from_file_location("a3", "D:/Komisaruk_Lab/Iris Study/AUDIT/code/a3_measure_sensitivity.py")
a3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(a3)
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"; FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"
TH = np.radians(np.arange(360.0)); B = np.column_stack([np.ones(360), np.cos(TH), np.sin(TH)])
b45 = inj_warp.delta_profile("sec90", 1.0); r = b45 - B @ np.linalg.lstsq(B, b45, rcond=None)[0]; C45 = float(np.sqrt(np.mean(r ** 2)))
def gate(R):
    R = R.copy(); med = np.nanmedian(R, 1, keepdims=True); R[np.abs(R - med) > 0.2 * med] = np.nan; return R
def window_U(v):
    """the s82 trial's U on the 0..2 s frames (alignment, reference and U exactly as a3.trial), or None"""
    x, R, Cc = v['x'], v['R'], v['C']; b = v['block']; on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
    ok = (np.isfinite(R).sum(1) > 90) & np.isfinite(Cc[:, 0]); x = x[ok]; R = R[ok]
    if len(x) < 40: return None
    rr = np.nanmean(R, 1); rest = (x >= on - 15) & (x < on - 4)
    if rest.sum() < 20: return None
    mu, sd = rr[rest].mean(), rr[rest].std(); band = max(3 * sd, 0.01 * mu); late = (x >= on + 2) & (x < on + 12)
    sgn = np.sign(np.nanmean(rr[late]) - mu) if late.any() else 0
    if sgn == 0: return None
    out = (sgn * (rr - mu) > band); t0 = None
    for i in np.where((x >= on - 3) & (x < on + 8))[0]:
        if i + 2 < len(x) and out[i] and out[i + 1] and out[i + 2]: t0 = x[i]; break
    if t0 is None: return None
    refm = (x >= on - 15) & (x < t0 - 4)
    if refm.sum() < 15: return None
    d = R - np.nanmean(R[refm], 0); d = d - np.nanmean(d, 1, keepdims=True); U = np.sqrt(np.nanmean(d ** 2, 1))
    t = x - t0; return U[(t >= 0) & (t < 2)]
def pred(Uw, m): return float(np.mean(np.sqrt(Uw ** 2 + m ** 2) - Uw))
OUT = ["c45 (RMS of a 1-px 45-deg sector pull after removing its mean and k = 1 part) = %.3f px\n" % C45]
OUT.append("### 1. Quadrature check on the injected onset pulls (L Pupil, gradient), increment of the onset excess, px\n")
OUT.append("| eye | A px | subjects | measured mean increment | quadrature prediction (k=1 removed) | prediction if the detector centre removed only 75 % of k=1 |"); OUT.append("|---|---|---|---|---|---|")
for eye in ("LEFT", "RIGHT"):
    subs = sorted(os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(I + "/effect/*_" + eye))
    for A in (0.5, 1, 2, 4, 8):
        meas_, pr_, pr2 = [], [], []
        n = ("%g" % A).replace(".", "p")
        for s in subs:
            def ld(cfg):
                f = "%s/effect/%s_%s/%s/s90/gradient/%s_windows.npy" % (I, s, eye, cfg, s)
                if not os.path.exists(f): return None
                v = dict(np.load(f, allow_pickle=True).item()["L Pupil"]); v['R'] = gate(v['R']); return v
            z, w = ld("E_zero"), ld("On_sec90_" + n)
            if z is None or w is None: continue
            e0 = a3.trial(z, z['R']); e1 = a3.trial(w, w['R']); Uw = window_U(z)
            if e0 is None or e1 is None or Uw is None or not np.isfinite(e0) or not np.isfinite(e1): continue
            meas_.append(e1 - e0); pr_.append(pred(Uw, C45 * A))
            r2 = b45 - 0.75 * (B[:, 1:] @ np.linalg.lstsq(B[:, 1:], b45, rcond=None)[0]); r2 = r2 - r2.mean(); pr2.append(pred(Uw, A * float(np.sqrt(np.mean(r2 ** 2)))))
        if meas_: OUT.append("| %s | %g | %d | %+.3f | %+.3f | %+.3f |" % (eye, A, len(meas_), np.mean(meas_), np.mean(pr_), np.mean(pr2)))
OUT.append("\n### 2. Reported onset cells (no-lid model, p < .10): the added RMS deformation m, and the 45-deg sector pull, whose quadrature increment equals the reported excess\n")
OUT.append("| eye | condition | method | n | reported excess px | median window U px | m px | 45-deg pull A = m / c45, px | pull A as % of pupil radius | or a cos 2theta of amplitude m / 0.707, px |"); OUT.append("|---|---|---|---|---|---|---|---|---|---|")
import csv
class _R(dict):
    __getattr__ = dict.get
E = [_R(r) for r in csv.DictReader(open(FF + "/models/lidcov_effects.csv"))]
for r in E:
    for k in ("n", "mean", "p"): r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
E = sorted([r for r in E if r["analysis"] == "onset" and r["model"] == "s82" and r["p"] < .10], key=lambda r: (r["eye"], r["cond"], r["method"]))
SETS = {"gradient": "FINALFIX_%s/gradient_gated", "intensity": "FINALFIX_%s/intensity_gated", "loggrad": "LOGGRADFIX_%s/loggrad_gated"}
for rw in E:
    Us, Rr = [], []
    for f in glob.glob(FF + "/" + (SETS[rw.method] % rw.eye) + "/*.npy"):
        W = np.load(f, allow_pickle=True).item()
        if rw.cond not in W: continue
        Uw = window_U(W[rw.cond])
        if Uw is not None and len(Uw): Us.append(Uw); Rr.append(np.nanmean(W[rw.cond]['R']))
    if not Us: continue
    lo, hi = 0.0, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2; val = np.mean([pred(u, mid) for u in Us]); lo, hi = (mid, hi) if val < rw["mean"] else (lo, mid)
    m = (lo + hi) / 2
    OUT.append("| %s | %s | %s | %d | %+.2f (p=%.3f) | %.2f | %.1f | %.0f | %.0f %% | %.1f |" % (rw.eye[0], rw.cond, rw.method, int(rw.n), rw["mean"], rw.p, np.median(np.concatenate(Us)), m, m / C45, 100 * m / C45 / np.mean(Rr), m / 0.7071))
open(I + "/onset_calib.md", "w").write("\n".join(OUT) + "\n"); print("\n".join(OUT))
