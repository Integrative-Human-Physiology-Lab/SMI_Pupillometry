"""INJECTION step 2 report: tables (markdown) and figures from sens_frames.csv (+ the compression floor computed from the
zero runs directly). usage: python inj_sens_report.py  -> sens_report.md, fig_sens_*.png"""
import os, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
I = "D:/Komisaruk_Lab/Iris Study/INJECTION"; d = pd.read_csv(I + "/sens_frames.csv")
SE = [("BN_070622", "LEFT", "good"), ("KC_070222", "RIGHT", "average"), ("LU_070622", "RIGHT", "poor")]
METH = ["gradient", "intensity", "loggrad"]; OUT = []
def P(s=""): OUT.append(s)
def lab(s, e): return "%s %s" % (s[:2], e[0])
P("## Compression floor: re-encoded vs not, nothing injected (re_zero vs raw_zero)\n")
P("| subject-eye | quality | method | frames valid raw / re / both | median abs per-angle change px | window LRasym change | window localRMS change | dU |")
P("|---|---|---|---|---|---|---|---|")
def gate(R):
    R = R.copy(); med = np.nanmedian(R, 1, keepdims=True); R[np.abs(R - med) > 0.2 * med] = np.nan; return R
for s, e, q in SE:
    for m, scr in (("gradient", "s90"), ("intensity", "s90"), ("loggrad", "s91")):
        f = lambda p: "%s/sens/%s_%s/%s_zero/%s/%s/%s_windows.npy" % (I, s, e, p, scr, m, s)
        if not (os.path.exists(f("raw")) and os.path.exists(f("re"))): continue
        a = list(np.load(f("raw"), allow_pickle=True).item().values())[0]; b = list(np.load(f("re"), allow_pickle=True).item().values())[0]
        Ra, Rb = gate(a['R']), gate(b['R']); va = np.isfinite(Ra).sum(1) > 90; vb = np.isfinite(Rb).sum(1) > 90; j = va & vb
        dd = Rb[j] - Ra[j]; w = np.nanmean(Rb[j], 0) - np.nanmean(Ra[j], 0)
        lr = np.nanmean(w[135:226]) - np.nanmean(np.r_[w[315:], w[:46]]); w0 = w - np.nanmean(w)
        ref = np.nanmean(Ra[j], 0)
        def U(R): x = R - ref; x = x - np.nanmean(x, 1, keepdims=True); return np.sqrt(np.nanmean(x ** 2, 1))
        P("| %s | %s | %s | %d / %d / %d | %.2f | %+.2f | %.2f | %+.2f |" % (lab(s, e), q, m, va.sum(), vb.sum(), j.sum(), np.nanmedian(np.abs(dd)), lr, np.sqrt(np.nanmean(w0 ** 2)), np.nanmean(U(Rb[j]) - U(Ra[j]))))

# ---- sector recovery per angle
P("\n## Sector pulls: recovered / injected at the bump core (|theta - centre| <= 10 deg), re-encoded, slope over A = 0.25-2 px\n")
P("own = in the pipeline's own (detector) centre, as the record measures it; fixed = about a fixed point (own + the detector-centre shift projected on the ray); valid = share of core angles measured. Median over frames per run, then least-squares slope through 0 over amplitudes.\n")
sec = d[(d.measure == "LRasym") & (d.variant == "orig") & d['mode'].str.startswith("sec") & (d.path == "re") & (d.A >= 0.25)]
angs = sorted(sec['mode'].unique(), key=lambda m: float(m[3:]))
hdr = "| angle |" + "|".join(" %s %s " % (lab(s, e), m[:4]) for s, e, q in SE for m in METH) + "|"
P(hdr); P("|---|" + "---|" * (len(SE) * len(METH)))
G = {}
for a_ in angs:
    cells = []
    for s, e, q in SE:
        for m in METH:
            x = sec[(sec['sub'] == s) & (sec.eye == e) & (sec.method == m) & (sec['mode'] == a_)]
            if len(x) == 0 or x.core_valid.mean() < 0.1: cells.append(" - "); continue
            t = x.sec_true.values; go = np.sum(t * x.sec_rec_med.values) / np.sum(t * t); gf = np.sum(t * x.sec_fix_med.values) / np.sum(t * t)
            G[(s, e, m, a_)] = (go, gf, x.core_valid.mean()); cells.append(" %.2f / %.2f (%d%%) " % (go, gf, 100 * x.core_valid.mean()))
    P("| %s deg |" % a_[3:] + "|".join(cells) + "|")
P("\nCells: own / fixed gain (valid %). 0 deg sits on the left-eye glint, 180 deg on the right-eye glint, 270 deg under the upper lid, 295 deg = the WT-left lash angle.")

# ---- per-frame noise of the sector recovery: single-frame and 12-s-window detection limits
P("\n## Noise of the local recovery (re-encoded): per-frame SD of the core recovered pull, px; window of N frames: SD / sqrt(N)\n")
P("| subject-eye | method | per-frame SD own (median over sector runs) | frames per window | 2-SD limit, single frame | 2-SD limit, 12-s window |"); P("|---|---|---|---|---|---|")
for s, e, q in SE:
    for m in METH:
        x = sec[(sec['sub'] == s) & (sec.eye == e) & (sec.method == m) & (sec.core_valid > .5)]
        if len(x) == 0: continue
        sd = np.nanmedian(x.sec_rec_sd); n = np.nanmedian(x.nframes)
        P("| %s (%s) | %s | %.2f | %d | %.2f | %.2f |" % (lab(s, e), q, m, sd, n, 2 * sd, 2 * sd / np.sqrt(n)))

# ---- measures: response per px, orig vs proposed, for every mode
P("\n## Measure response to each injected mode (re-encoded, A = 2 px; window means of the 12-s window), px\n")
P("rec = recovered by the pipeline; ideal = the same measure on the exact injected displacement with its k = 1 (translation) part removed, on the same angles. For scale / trans / cos1 the ideal shape response is 0 (negative controls); for orig localRMS the measured value at 0 injection (noise floor) is in the first table's localRMS column.\n")
MEAS = ["LRasym", "localRMS", "dU", "k2"]; VAR = ["orig", "scale", "nok1", "common", "proposed"]
modes = ["scale", "trans0", "trans90", "cos1", "cos2"] + angs
for s, e, q in SE:
    for m in ["gradient"] if s != "BN_070622" else METH:
        x = d[(d['sub'] == s) & (d.eye == e) & (d.method == m) & (d.path == "re") & (d.A == 2)]
        if len(x) == 0: continue
        P("\n**%s %s (%s), %s**\n" % (s, e, q, m))
        P("| mode |" + "|".join(" %s %s " % (me, v) for me in MEAS for v in ("orig", "proposed")) + "|")
        P("|---|" + "---|" * (2 * len(MEAS)))
        for mo in modes:
            y = x[x['mode'] == mo]
            if len(y) == 0: continue
            cells = []
            for me in MEAS:
                for v in ("orig", "proposed"):
                    z = y[(y.measure == me) & (y.variant == v)]
                    cells.append(" %+.2f (%+.2f) " % (z.recovered.iloc[0], z.truth_k1free.iloc[0]) if len(z) else " - ")
            P("| %s |" % mo + "|".join(cells) + "|")
P("\nCells: recovered (ideal).")

# ---- negative controls pooled
P("\n## Negative controls pooled (re-encoded, A = 1 and 2 px): |recovered| per px injected, mean over subject-eyes and methods\n")
P("| control | variant |" + "|".join(" %s " % me for me in MEAS) + "|"); P("|---|---|" + "---|" * len(MEAS))
for mo in ("scale", "trans0", "trans90", "cos1"):
    for v in VAR:
        cells = []
        for me in MEAS:
            z = d[(d['mode'] == mo) & (d.variant == v) & (d.measure == me) & (d.path == "re") & (d.A >= 1)]
            cells.append(" %.3f " % np.nanmean(np.abs(z.recovered) / z.A) if len(z) else " - ")
        P("| %s | %s |" % (mo, v) + "|".join(cells) + "|")
P("\nFor comparison, the response per px to a true k = 2 shape change (cos 2theta) and to sector pulls:\n")
P("| mode | variant |" + "|".join(" %s " % me for me in MEAS) + "|"); P("|---|---|" + "---|" * len(MEAS))
for mo in ["cos2"] + angs:
    for v in ("orig", "proposed"):
        cells = []
        for me in MEAS:
            z = d[(d['mode'] == mo) & (d.variant == v) & (d.measure == me) & (d.path == "re") & (d.A >= 1)]
            cells.append(" %.3f " % np.nanmean(np.abs(z.recovered) / z.A) if len(z) else " - ")
        P("| %s | %s |" % (mo, v) + "|".join(cells) + "|")

# ---- recovery curves (gain, bias, SD) per measure: regression of recovered on ideal across amplitudes and shape modes
P("\n## Recovery curves: recovered = gain x ideal + bias (shape modes cos2 + all sectors, A = 0.1-2 px, re-encoded), per subject-eye and method\n")
P("| subject-eye | method | measure | variant | gain | bias px | residual SD px | n runs |"); P("|---|---|---|---|---|---|---|---|")
CUR = {}
for s, e, q in SE:
    for m in METH:
        for me in ("k2", "localRMS", "dU", "LRasym"):
            for v in ("orig", "proposed"):
                z = d[(d['sub'] == s) & (d.eye == e) & (d.method == m) & (d.measure == me) & (d.variant == v) & (d.path == "re") & (d['mode'].isin(["cos2"] + angs))]
                z = z[np.isfinite(z.recovered) & np.isfinite(z.truth_k1free)]
                if len(z) < 5: continue
                X = np.c_[z.truth_k1free, np.ones(len(z))]; co, *_ = np.linalg.lstsq(X, z.recovered, rcond=None); r = z.recovered - X @ co
                CUR[(s, e, m, me, v)] = co; P("| %s | %s | %s | %s | %.2f | %+.2f | %.2f | %d |" % (lab(s, e), m, me, v, co[0], co[1], np.std(r), len(z)))

# ---- compression share
P("\n## Share of the compression (sector pulls and cos 2theta at 0.5 and 2 px): re-encoded vs warp-only (raw)\n")
P("| subject-eye | method | A | local gain own raw / re | per-frame SD raw / re | k2 (cos2) raw / re |"); P("|---|---|---|---|---|---|")
for s, e, q in SE:
    for m in METH:
        for A in (0.5, 2):
            z = d[(d['sub'] == s) & (d.eye == e) & (d.method == m) & (d.A == A) & (d.measure == "LRasym") & (d.variant == "orig") & d['mode'].str.startswith("sec") & (d.core_valid > .5)]
            k = d[(d['sub'] == s) & (d.eye == e) & (d.method == m) & (d.A == A) & (d.measure == "k2") & (d.variant == "orig") & (d['mode'] == "cos2")]
            if len(z) == 0: continue
            g = {p: np.nanmedian(z[z.path == p].sec_rec_med / z[z.path == p].sec_true) for p in ("raw", "re")}
            sdv = {p: np.nanmedian(z[z.path == p].sec_rec_sd) for p in ("raw", "re")}
            kk = {p: (k[k.path == p].recovered.iloc[0] if (k.path == p).any() else np.nan) for p in ("raw", "re")}
            P("| %s | %s | %.1f | %.2f / %.2f | %.2f / %.2f | %.2f / %.2f |" % (lab(s, e), m, A, g["raw"], g["re"], sdv["raw"], sdv["re"], kk["raw"], kk["re"]))
open(I + "/sens_report.md", "w").write("\n".join(OUT) + "\n"); print("\n".join(OUT)[:3000])

# ---- figures
fig, axs = plt.subplots(len(SE), 3, figsize=(14, 4 * len(SE)), squeeze=False)
for i, (s, e, q) in enumerate(SE):
    for j, m in enumerate(METH):
        a = axs[i, j]
        for mo, col in zip(angs, plt.cm.tab10(np.arange(len(angs)))):
            z = sec[(sec['sub'] == s) & (sec.eye == e) & (sec.method == m) & (sec['mode'] == mo) & (sec.core_valid > .3)].sort_values("A")
            if len(z) == 0: continue
            a.plot(z.sec_true, z.sec_rec_med, "o-", color=col, ms=3, label=mo[3:] + " own")
            a.plot(z.sec_true, z.sec_fix_med, "x--", color=col, ms=4, lw=.8)
        a.plot([0, 2], [0, 2], "k:", lw=1); a.set_xlim(0, 2.1); a.set_ylim(-0.5, 3)
        a.set_title("%s %s (%s) %s" % (s, e, q, m), fontsize=9); a.set_xlabel("injected pull at core, px"); a.set_ylabel("recovered, px")
        if i == 0 and j == 0: a.legend(fontsize=6, ncol=2, title="angle: o own centre, x fixed", title_fontsize=6)
plt.tight_layout(); plt.savefig(I + "/fig_sens_recovery_curves.png", dpi=80); plt.close()
fig, axs = plt.subplots(1, len(MEAS), figsize=(16, 4.5))
for k_, me in enumerate(MEAS):
    a = axs[k_]; mm = ["scale", "trans0", "trans90", "cos1", "cos2", "sec90", "sec135", "sec270"]
    for v, off, col in (("orig", -0.2, "0.5"), ("proposed", 0.2, "C3")):
        vals = [np.nanmean(np.abs(d[(d['mode'] == mo) & (d.variant == v) & (d.measure == me) & (d.path == "re") & (d.A >= 1)].eval("recovered / A"))) for mo in mm]
        a.bar(np.arange(len(mm)) + off, vals, 0.4, color=col, label=v)
    a.set_xticks(range(len(mm))); a.set_xticklabels(mm, rotation=45, fontsize=8); a.set_title(me + ": |response| per px injected", fontsize=9)
    if k_ == 0: a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(I + "/fig_sens_measure_response.png", dpi=80); plt.close()
