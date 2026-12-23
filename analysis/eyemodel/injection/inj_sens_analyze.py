"""INJECTION step 2: frame-level sensitivity. Recovered vs injected, per subject-eye, method, mode, amplitude, path
(re = warped + re-encoded with x264 at the source's GOP/profile/QP; raw = warped, no re-encode).
Every run's windows are gated exactly as s81 (|r - frame median| > 20 % -> NaN), as the models use them.
Pairing: each injected run is compared with the zero run of the SAME path (re_zero / raw_zero), frame by frame, on
frames valid (> 90 angles, centre known) in both.

Quantities (truth = the same quantity computed on the injected displacement delta(theta) itself):
 per angle    d(theta) = r_inj - r_0 in the pipeline's own centre (as recorded), and 'fixed-centre' d + dc.(cos, sin)
              (dc = the detector-centre shift) = the boundary movement about a fixed point.
 sector gain  mean d over the bump core (|theta - centre| <= 10 deg) / mean delta there.
 measures on window means (the 12-s window, frames valid in both runs) of the change profile, as the models compute them:
   LRasym     mean d over 135..225 deg minus mean over 315..45 deg          (s64)
   localRMS   RMS of (d - mean d) over valid angles                          (s64)
   dU         onset unevenness: mean over frames of U_inj - U_0, U = RMS_theta of the frame's demeaned deviation from
              the zero run's mean profile (s82 / s66 'U')
   k0, k1 (= |(a1, b1)|), k2 (= |(a2, b2)|): harmonic fit k <= 2 of the window-mean change profile
 measure variants (AUDIT proposals): orig | scale (r / rbar_frame * median rbar) | nok1 (per-frame k=1 removed, >= 180
 valid angles) | common (angles valid in >= 80 % of frames of BOTH runs) | scale+nok1+common ('proposed').
Outputs: sens_frames.csv (one row per subject-eye x method x config x variant x measure), sens_summary.md, figures.
usage: python inj_sens_analyze.py"""
import os, glob, re, csv, json, numpy as np, warnings
warnings.filterwarnings("ignore")
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inj_warp, inj_run
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"; SENS = I + "/sens"
TH = np.radians(np.arange(360.0)); THh = np.radians(np.arange(360) + 0.5)
HB2 = np.column_stack([np.ones(360)] + [f(k * THh) for k in range(1, 3) for f in (np.cos, np.sin)])
METHODS = [("gradient", "s90", "gradient"), ("intensity", "s90", "intensity"), ("loggrad", "s91", "loggrad")]

def gate(R):
    R = R.copy(); med = np.nanmedian(R, 1, keepdims=True); R[np.abs(R - med) > 0.2 * med] = np.nan; return R
def load(d, sub, folder, meth):
    f = "%s/%s/%s/%s_windows.npy" % (d, folder, meth, sub)
    if not os.path.exists(f): return None
    v = list(np.load(f, allow_pickle=True).item().values())[0]; return dict(x=v['x'], R=gate(v['R']), C=v['C'])
def harm2(R):
    C = np.full((len(R), 5), np.nan)
    for i, r in enumerate(R):
        m = np.isfinite(r)
        if m.sum() >= 180: C[i], *_ = np.linalg.lstsq(HB2[m], r[m], rcond=None)
    return C
def variant(R, which, common=None):
    R = R.copy()
    if "scale" in which:
        mr = np.nanmean(R, 1, keepdims=True); R = R / mr * np.nanmedian(mr)
    if "nok1" in which:
        C = harm2(R); R = R - (C[:, 1:2] * np.cos(THh)[None] + C[:, 2:3] * np.sin(THh)[None])
    if "common" in which and common is not None: R[:, ~common] = np.nan
    return R
VARIANTS = {"orig": "", "scale": "scale", "nok1": "nok1", "common": "common", "proposed": "scale+nok1+common"}
def lr(d): return np.nanmean(d[135:226]) - np.nanmean(np.r_[d[315:], d[:46]])
def rms(d): d = d - np.nanmean(d); return np.sqrt(np.nanmean(d ** 2))
def hk(d):
    m = np.isfinite(d)
    if m.sum() < 90: return np.nan, np.nan, np.nan
    c, *_ = np.linalg.lstsq(HB2[m], d[m], rcond=None); return c[0], np.hypot(c[1], c[2]), np.hypot(c[3], c[4])
def U(R, ref):
    d = R - ref[None]; d = d - np.nanmean(d, 1, keepdims=True); return np.sqrt(np.nanmean(d ** 2, 1))

def true_delta(mode, A, Rh):
    if mode.startswith("trans"):
        phi = np.radians(float(mode[5:])); return A * np.cos(TH - phi)
    return inj_warp.delta_profile(mode, A, Rh)

rows = []; percfg = {}
for sd in sorted(glob.glob(SENS + "/*_*")):
    se = os.path.basename(sd); sub, eye = se.rsplit("_", 1)
    G = inj_run.load_geometry(sub, eye)["L Pupil"]
    for meth, scr, folder_m in METHODS:
        base = {p: load("%s/%s_zero" % (sd, p), sub, scr, folder_m) for p in ("re", "raw")}
        if base["re"] is None: continue
        # compression floor: re_zero vs raw_zero
        for cfgd in sorted(glob.glob(sd + "/*")):
            cfg = os.path.basename(cfgd); m_ = re.match(r"(re|raw)_(\w+?)_(\d+p?\d*)$", cfg)
            if not m_: continue
            path, mode, A = m_.group(1), m_.group(2), float(m_.group(3).replace("p", "."))
            Z = base[path]; V = load(cfgd, sub, scr, folder_m)
            if V is None or Z is None: continue
            n = min(len(Z['x']), len(V['x']))
            ok = (np.isfinite(Z['R'][:n]).sum(1) > 90) & (np.isfinite(V['R'][:n]).sum(1) > 90) & np.isfinite(Z['C'][:n, 0]) & np.isfinite(V['C'][:n, 0])
            if ok.sum() < 10: continue
            idx = np.where(ok)[0]
            # truth per frame (record geometry at that frame)
            D = np.array([true_delta(mode, A, inj_run.geom_at(G, Z['x'][i])[2]) if inj_run.geom_at(G, Z['x'][i]) is not None else np.full(360, np.nan) for i in idx])
            R0 = Z['R'][idx]; R1 = V['R'][idx]; dc = V['C'][idx, :2] - Z['C'][idx, :2]
            d = R1 - R0; dfix = d + dc[:, :1] * np.cos(TH)[None] + dc[:, 1:2] * np.sin(TH)[None]
            # angle validity in both
            common = (np.isfinite(R0).mean(0) >= .8) & (np.isfinite(R1).mean(0) >= .8)
            rec = dict(sub=sub, eye=eye, method=meth, path=path, mode=mode, A=A, nframes=len(idx), dcx=float(np.median(dc[:, 0])), dcy=float(np.median(dc[:, 1])))
            # sector gain (own centre and fixed centre)
            if mode.startswith("sec"):
                c0 = float(mode[3:].split("w")[0]); core = np.abs((np.arange(360) - c0 + 180) % 360 - 180) <= 10
                dm = np.nanmean(d[:, core], 1); dfm = np.nanmean(dfix[:, core], 1); tm = np.nanmean(D[:, core], 1)
                rec.update(core_valid=float(np.isfinite(d[:, core]).mean()), sec_rec=float(np.nanmean(dm)), sec_rec_med=float(np.nanmedian(dm)), sec_fix_med=float(np.nanmedian(dfm)), sec_rec_sd=float(np.nanstd(dm)),
                           sec_fix=float(np.nanmean(dfm)), sec_fix_sd=float(np.nanstd(dfm)), sec_true=float(np.nanmean(tm)))
            # truths: D about the fixed warp centre, and Dk = D with its full-circle k=1 part removed (what any centre fitted
            # to the same pupil absorbs: a pure translation has Dk = 0; this is the ideal centre-referenced shape change)
            K1 = np.column_stack([np.cos(TH), np.sin(TH)])
            Dk = D - (D @ K1 / 180.0) @ K1.T
            rec.update(dc_k1_x=float(np.nanmedian(D @ K1[:, 0] / 180.0)), dc_k1_y=float(np.nanmedian(D @ K1[:, 1] / 180.0)))
            for vn, vw in VARIANTS.items():
                A0 = variant(R0, vw, common); A1 = variant(R1, vw, common); r0v = np.nanmean(A0, 0)
                dw = np.nanmean(A1, 0) - np.nanmean(A0, 0)
                dU = np.nanmean(U(A1, r0v) - U(A0, r0v))
                k0, k1, k2 = hk(dw)
                fr = np.array([(lr(A1[i] - A0[i]), rms(A1[i] - A0[i])) for i in range(len(A0))]); fU = U(A1, r0v) - U(A0, r0v)
                tr = {}
                for tn, DD in (("fixed", D), ("k1free", Dk)):
                    J = np.isfinite(A0) & np.isfinite(A1); T1v = np.where(J, variant(R0 + DD, vw, common), np.nan); T0v = np.where(J, A0, np.nan)
                    tw = np.nanmean(T1v, 0) - np.nanmean(T0v, 0)
                    tU = np.nanmean(U(T1v, r0v) - U(T0v, r0v)); h = hk(tw)
                    tr[tn] = dict(LRasym=lr(tw), localRMS=rms(tw), dU=tU, k0=h[0], k1=h[1], k2=h[2])
                for meas, rv, fsd in (("LRasym", lr(dw), np.nanstd(fr[:, 0])), ("localRMS", rms(dw), np.nanstd(fr[:, 1])), ("dU", dU, np.nanstd(fU)),
                                      ("k0", k0, np.nan), ("k1", k1, np.nan), ("k2", k2, np.nan)):
                    r2 = dict(rec); r2.update(variant=vn, measure=meas, recovered=float(rv), truth=float(tr["fixed"][meas]), truth_k1free=float(tr["k1free"][meas]),
                                              frame_sd=float(fsd)); rows.append(r2)
            percfg[(sub, eye, meth, path, mode, A)] = (np.nanmean(d, 0), np.nanmean(dfix, 0), np.nanmean(D, 0), np.isfinite(d).mean(0))
        print(sub, eye, meth, "done", flush=True)

keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(I + "/sens_frames.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys, restval=""); w.writeheader(); [w.writerow(r) for r in rows]
np.save(I + "/sens_profiles.npy", percfg, allow_pickle=True)
print("rows", len(rows))
