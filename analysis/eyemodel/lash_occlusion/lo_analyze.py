"""LASH_OCCLUSION steps 2b-4 (after lo_extract.py for all subject-eyes and lo_model_bn.py for BN).
 2b. Crossings per frame and angle (angle must have a record edge, gradient or intensity, and lie outside the lid region
     = border + BAND px; BAND 6 = the band the lid-occlusion analysis already masks):
       DARK   = thin dark band on the IRIS side: vout >= T (relative darkening vs both flanks, d +3..+15 px)
       BRIGHT = thin bright line on the PUPIL side: rin >= TB grey levels (d -15..-3 px; an illuminated lash over the pupil),
                no glint on the annulus at that angle
       ANY    = DARK | BRIGHT
       PUPIL-FIXED = the angle (+-2 deg) carries crossings (> 5 % of frames) in >= 3 OTHER blocks of the same eye: these sit at
                a fixed place on the pupil/iris (crypts, furrows, notches) although the lid moves by up to ~200 px between
                blocks; a lash hangs from the lid.
       LASH   = ANY & not PUPIL-FIXED  (the lash candidates)
     BN: compared with the model projection of the detector strands (step 1).
 3.  Bias: record boundary at a crossed angle minus the same angle in neighbouring frames (+-1..5 samples, +-1 s) without a
     crossing there, after removing the frame-to-frame change of the non-crossed valid angles within +-5..30 deg.
     Control = same statistic at non-crossed angles >= 20 deg from any crossing. Gradient, intensity, log-gradient.
     CI: bootstrap over subjects. Also the rate at which the crossed angle is MISSING in the record.
 4.  Masked copies of the record windows (crossed angles +-1 deg -> NaN), variants ANY and LASH ->
     LASH_OCCLUSION/masked_<VAR>_<TAG>/{FINALFIX,LOGGRADFIX}_<eye>/<m>_gated/<sub>_windows.npy (for lidcov_models_fix.py).
usage: python lo_analyze.py [T=0.12] [TB=10] [BAND=6]"""
import sys, os, glob, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lo_common as L
T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.12; TB = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
BAND = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0; TAG = "T%.2f_B%.0f_lid%.0f" % (T, TB, BAND)
OUTL = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUTL.append(s)
def dil(M, w):
    out = M.copy()
    for s in range(1, w + 1): out |= np.roll(M, s, 1) | np.roll(M, -s, 1)
    return out
LG = lambda eye, sub: np.load("%s/LOGGRADFIX_%s/loggrad_gated/%s_windows.npy" % (L.FFX, eye, sub), allow_pickle=True).item()
rng = np.random.default_rng(0); X = {}; REC = {}
# ---------- pass 1: crossings ----------
for f in sorted(glob.glob(L.OUT + "/bands/*.npy")):
    sub, eye = os.path.basename(f)[:-4].rsplit("_", 1); B = np.load(f, allow_pickle=True).item(); D = L.load_record(sub, eye); LGd = LG(eye, sub)
    for c, b in B.items():
        d = D[c]; vout = b['vout'].astype(float); rin = b['rin'].astype(float)
        valid = np.isfinite(d['RG']) | np.isfinite(d['RI']); meas = np.isfinite(vout[:, 0])
        lid = np.zeros(vout.shape, bool); near = np.zeros(vout.shape, bool)
        for i in np.where(meas)[0]:
            bd = d['border'][i] if d['border'] is not None else None; rf = b['rfit'][i].astype(float)
            lid[i] = L.lid_region(d['C'][i, 0], d['C'][i, 1], rf, bd, band=BAND)
            near[i] = L.lid_region(d['C'][i, 0], d['C'][i, 1], rf, bd, band=BAND + 60) & ~lid[i]
        ok = valid & ~lid & meas[:, None]
        dark = ok & (np.nan_to_num(vout, nan=-1) >= T); bright = ok & (np.nan_to_num(rin, nan=-99) >= TB) & ~b['glint']
        X[(sub, eye, c)] = dict(dark=dark, bright=bright, any=dark | bright, meas=meas, valid=valid, lid=lid, near=near)
        REC[(sub, eye, c)] = dict(gradient=d['RG'], intensity=d['RI'], loggrad=LGd[c]['R'])
for (sub, eye) in sorted({k[:2] for k in X}):
    ks = [k for k in X if k[:2] == (sub, eye)]
    use = {k: dil(X[k]['any'], 2)[X[k]['meas']].mean(0) > 0.05 for k in ks}
    for k in ks:
        others = np.sum([use[q] for q in ks if q != k], 0) if len(ks) > 1 else np.zeros(360)
        fx = np.broadcast_to(others >= 3, X[k]['any'].shape); X[k]['fixed'] = X[k]['any'] & fx; X[k]['lash'] = X[k]['any'] & ~fx
CATS = ("dark", "bright", "any", "lash")
P("=== 2b. Crossings of the pupil-edge annulus. DARK band on the iris side (vout >= %.2f) | BRIGHT line on the pupil side (rin >= %.0f grey) | lid region (border + %.0f px) excluded" % (T, TB, BAND))
P("    cells: % of frames with >= 1 crossed angle / % of valid edge angles crossed.  LASH = ANY minus pupil-fixed crossings")
P("%-12s %-5s | %6s | %s" % ("subject", "eye", "frames", " | ".join("%-27s" % c.upper() for c in CATS)) + " | ANY in near-lid zone (%) | ANY upper half (%)")
SUMR = {}
for sub in L.SUBS:
    for eye in ("LEFT", "RIGHT"):
        ks = [k for k in X if k[:2] == (sub, eye)]
        if not ks: continue
        nfr = sum(X[k]['meas'].sum() for k in ks); nva = sum(X[k]['valid'][X[k]['meas']].sum() for k in ks); cells = []
        for cat in CATS:
            fr = sum(X[k][cat][X[k]['meas']].any(1).sum() for k in ks) / nfr; an = sum(X[k][cat].sum() for k in ks) / nva
            SUMR[(sub, eye, cat)] = (fr, an); cells.append("%5.1f %% / %5.2f %%" % (100 * fr, 100 * an))
        na = sum(X[k]['any'].sum() for k in ks); nn = sum((X[k]['any'] & X[k]['near']).sum() for k in ks); nu = sum(X[k]['any'][:, 180:].sum() for k in ks)
        P("%-12s %-5s | %6d | %s | %5.1f | %5.1f" % (sub, eye, nfr, " | ".join("%-27s" % c for c in cells), 100 * nn / max(na, 1), 100 * nu / max(na, 1)))
for eye in ("LEFT", "RIGHT"):
    for cat in CATS:
        v = np.array([SUMR[k] for k in SUMR if k[1] == eye and k[2] == cat])
        P("  %-5s %-6s median over subjects %5.1f %% frames, %.2f %% of valid angles | max %5.1f %% / %.2f %%" % (eye, cat, 100 * np.median(v[:, 0]), 100 * np.median(v[:, 1]), 100 * v[:, 0].max(), 100 * v[:, 1].max()))
# ---------- BN vs model ----------
P("\n=== BN_070622 LEFT: data-driven crossings vs the model projection of the detector strands (step 1); angle-frames outside the lid region with a record edge")
Mo = np.load(L.OUT + "/model/BN_070622_LEFT.npy", allow_pickle=True).item()
for cls in ("lashes", "lashes_defocused", "lash_shadows", "lash_unrooted", "rejected_mask", "rejected_any"):
    nm = tp = 0; nd = {q: 0 for q in ("any", "lash")}
    for c, r in Mo.items():
        Xc = X[("BN_070622", "LEFT", c)]; v = r['valid'] & Xc['meas']
        mc = r['cross'][cls][v] & ~Xc['lid'][v] & Xc['valid'][v]; nm += mc.sum(); tp += (mc & dil(Xc['any'], 3)[v]).sum()
        for q in nd: nd[q] += (Xc[q][v] & ~dil(mc, 3)).sum()
    P("  %-17s model-crossed %5d | of these data-detected (ANY, +-3 deg) %5d | data-only ANY %5d, LASH %5d" % (cls, nm, tp, nd['any'], nd['lash']))
# ---------- 3 bias ----------
def disp(R, i, k, cd, meas):
    dl = []
    for j in list(range(i - 5, i)) + list(range(i + 1, i + 6)):
        if j < 0 or j >= len(R) or cd[j, k] or not meas[j] or not np.isfinite(R[j, k]): continue
        nb = (np.arange(k - 30, k + 31) % 360); nb = nb[np.abs(((nb - k + 180) % 360) - 180) >= 5]
        ok = np.isfinite(R[i, nb]) & np.isfinite(R[j, nb]) & ~cd[i, nb] & ~cd[j, nb]
        if ok.sum() < 8: continue
        dl.append((R[i, k] - R[j, k] - np.median(R[i, nb[ok]] - R[j, nb[ok]])) if np.isfinite(R[i, k]) else np.nan)
    if not dl: return None
    return (np.nanmedian(dl) if np.isfinite(dl).any() else np.nan, float(not np.isfinite(R[i, k])))
BIAS = {}
for key, Xc in X.items():
    sub, eye, c = key; cd = dil(Xc['any'], 2); far = ~dil(Xc['any'], 20)
    for m, R in REC[key].items():
        for cat in ("dark", "bright", "lash"):
            for i, k in zip(*np.where(Xc[cat])):
                r = disp(R, i, k, cd, Xc['meas'])
                if r: BIAS.setdefault((eye, m, cat), []).append((sub,) + r)
        for i in np.where(Xc['meas'] & Xc['any'].any(1))[0]:
            ks = np.where(far[i] & Xc['valid'][i])[0]
            for k in (rng.choice(ks, min(5, len(ks)), replace=False) if len(ks) else []):
                r = disp(R, i, k, cd, Xc['meas'])
                if r: BIAS.setdefault((eye, m, "control"), []).append((sub,) + r)
P("\n=== 3. BIAS at crossed angles: record boundary minus the same angle in +-1 s neighbours without a crossing (local change removed), px, + = outward; 95% CI = bootstrap over subjects")
P("%-5s %-9s %-8s | %6s | %3s | %-32s | %6s | %s" % ("eye", "method", "set", "n", "sub", "mean [95% CI] (median)", "|d|p90", "missing rate (control)"))
BOUT = []
for eye in ("LEFT", "RIGHT"):
    for m in ("gradient", "intensity", "loggrad"):
        ctl = BIAS.get((eye, m, "control"), []); mctl = np.mean([r[2] for r in ctl]) if ctl else np.nan
        for cat in ("control", "dark", "bright", "lash"):
            rows = BIAS.get((eye, m, cat), [])
            if len(rows) < 5: P("%-5s %-9s %-8s | %6d | too few" % (eye, m, cat, len(rows))); continue
            subs = np.array([r[0] for r in rows]); dl = np.array([r[1] for r in rows], float); mis = np.array([r[2] for r in rows]); us = np.unique(subs); bs = []
            for _ in range(1000):
                vv = np.concatenate([dl[subs == s] for s in rng.choice(us, len(us))]); vv = vv[np.isfinite(vv)]
                if len(vv): bs.append(vv.mean())
            lo, hi = np.percentile(bs, [2.5, 97.5]); fv = dl[np.isfinite(dl)]
            P("%-5s %-9s %-8s | %6d | %3d | %+.2f [%+.2f, %+.2f] (%+.2f)    | %6.2f | %.3f (%.3f)" % (eye, m, cat, len(fv), len(us), fv.mean(), lo, hi, np.median(fv), np.percentile(np.abs(fv), 90), mis.mean(), mctl))
            BOUT.append(dict(eye=eye, method=m, set=cat, n=len(fv), n_sub=len(us), mean=fv.mean(), lo=lo, hi=hi, median=np.median(fv), p90abs=np.percentile(np.abs(fv), 90), missing=mis.mean(), missing_control=mctl))
P("\n  per subject, mean px (n): gradient / intensity, for DARK | BRIGHT")
for eye in ("LEFT", "RIGHT"):
    for sub in L.SUBS:
        cells = []
        for cat in ("dark", "bright"):
            s = []
            for m in ("gradient", "intensity"):
                v = np.array([r[1] for r in BIAS.get((eye, m, cat), []) if r[0] == sub], float); v = v[np.isfinite(v)]
                s.append("%+.2f (%d)" % (v.mean(), len(v)) if len(v) else "-")
            cells.append(" / ".join(s))
        if any(cc != "- / -" for cc in cells): P("   %-5s %-12s %-28s | %s" % (eye, sub, cells[0], cells[1]))
# ---------- 4 masked copies ----------
for var in ("ANY", "LASH"):
    base = "%s/masked_%s_%s" % (L.OUT, var, TAG); nm = []
    for eye in ("LEFT", "RIGHT"):
        for pre, meth in (("FINALFIX", "gradient"), ("FINALFIX", "intensity"), ("LOGGRADFIX", "loggrad")):
            for wf in glob.glob("%s/%s_%s/%s_gated/*_windows.npy" % (L.FFX, pre, eye, meth)):
                sub = os.path.basename(wf).split("_windows")[0]; W = np.load(wf, allow_pickle=True).item()
                for c, v in W.items():
                    Xc = X.get((sub, eye, c))
                    if Xc is None: continue
                    Mk = dil(Xc[var.lower()], 1); before = np.isfinite(v['R']).sum(); v['R'] = np.where(Mk, np.nan, v['R'])
                    nm.append((before - np.isfinite(v['R']).sum()) / max(before, 1))
                od = "%s/%s_%s/%s_gated" % (base, pre, eye, meth); os.makedirs(od, exist_ok=True); np.save("%s/%s_windows.npy" % (od, sub), W, allow_pickle=True)
    P("\n=== 4. masked copies %s: %.3f %% of valid record points masked (mean over blocks; max %.2f %%) -> %s" % (var, 100 * np.mean(nm), 100 * np.max(nm), base))
open("%s/analysis_%s.txt" % (L.OUT, TAG), "w").write("\n".join(OUTL) + "\n")
with open("%s/bias_%s.csv" % (L.OUT, TAG), "w", newline="") as fh:
    w = csv.DictWriter(fh, list(BOUT[0].keys())); w.writeheader(); [w.writerow(r) for r in BOUT]
np.save("%s/crossings_%s.npy" % (L.OUT, TAG), {"%s|%s|%s" % k: v for k, v in X.items()}, allow_pickle=True)
