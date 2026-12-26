"""counts of low lids in the windows of the existing analysis (rules: PREREG_ride_pipeline_and_replication.md, part B). Reads s90border lid files, manifests and limbus radii only."""
import json, glob, os, warnings, numpy as np; warnings.filterwarnings("ignore", category=RuntimeWarning)
B = "D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/s90border/"; MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests/"; C = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/"; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/"
def limbus(M, eye):
    v = []
    for r in M["recordings"]:
        if r["eye"] != eye or not r["blocks"]: continue
        for p in r["parts"]:
            f = glob.glob(C + "calib_" + "".join(c if c.isalnum() else "_" for c in p["file"]) + "_*.npz")
            if f: v.append(np.load(f[0])["limbus_R"])
    v = np.concatenate(v) if v else np.array([np.nan]); v = v[np.isfinite(v) & (v > 300) & (v < 480)]; return (float(np.median(v)), False) if len(v) > 300 else (390., True)
R0 = limbus(json.load(open(MAN + "BN_070622.json")), "LEFT")[0]; MM80 = 80 / R0 * 5.85; rows = []; meta = {}
for f in sorted(glob.glob(B + "*.npy")):
    n = os.path.basename(f)[:-4]; sub, eye = n.rsplit("_", 1); M = json.load(open(MAN + sub + ".json")); LR, fb = limbus(M, eye); pm = LR / 5.85; D = np.load(f, allow_pickle=True).item(); meta[n] = dict(px_per_mm=round(pm, 1), fallback=fb, low_px=round(MM80 * pm, 1)); bl = {}
    for r in M["recordings"]:
        if r["eye"] == eye and r["blocks"]:
            for b in r["blocks"]:
                if b["name"] in D and b["on_video"]: bl[b["name"]] = b                     # the last one wins, as in the batch
    for nm, d in D.items():
        b = bl[nm]; on = b["stim_on_s"] if b["stim_on_s"] is not None else b["label_s"] + 3; off = b["stim_off_s"] if b["stim_off_s"] is not None else (b["end_s"] if b["end_s"] else on + 20); c = {k: i for i, k in enumerate(d["cols"])}; m, x = d["M"], d["x"]; ok = np.isfinite(m[:, c["open_px"]]) & (np.nan_to_num(m[:, c["blink"]]) < 1) & (m[:, c["closed"]] == 0); gap = (m[:, c["open_px"]] - m[:, c["Rr"]]) / pm; r = dict(sub=sub, eye=eye, cond=nm)
        for w, k in dict(base=(x >= on - 15) & (x <= on - 1), task=(x >= on) & (x <= off), on2=(x >= on) & (x <= on + 2)).items():
            q = gap[ok & k]; r.update({w + "_n": len(q), w + "_low": float((q < MM80).mean()) if len(q) else np.nan, w + "_vlow": float((q < MM80 * .75).mean()) if len(q) else np.nan, w + "_gap": float(np.median(q)) if len(q) else np.nan})
        rows.append(r)
def ci(v):
    from scipy.stats import t
    v = np.array(v); v = v[np.isfinite(v)]; h = t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 2 else np.nan; return dict(mean=round(float(v.mean()), 3), lo=round(float(v.mean() - h), 3), hi=round(float(v.mean() + h), 3), n=len(v), neg=int((v < 0).sum()))
out = dict(low_mm=round(MM80, 2), very_low_mm=round(MM80 * .75, 2), meta=meta, rows=rows, by_subject={}, by_condition={}); print("80 px = %.2f mm, 60 px = %.2f mm (BN limbus radius %.0f px)" % (MM80, .75 * MM80, R0)); print(json.dumps(meta))
for n in meta:
    q = [r for r in rows if f"{r['sub']}_{r['eye']}" == n]; t = {w: (sum(r[w + "_n"] for r in q), sum(r[w + "_n"] * r[w + "_low"] for r in q if r[w + "_n"]), sum(r[w + "_n"] * r[w + "_vlow"] for r in q if r[w + "_n"])) for w in ("base", "task")}; out["by_subject"][n] = {w: dict(frames=t[w][0], low=int(round(t[w][1])), low_share=round(t[w][1] / t[w][0], 3), below_60px_share=round(t[w][2] / t[w][0], 3)) for w in t}; print(n, json.dumps(out["by_subject"][n]))
for eye in ("LEFT", "RIGHT"):
    print("==", eye, "task minus baseline (gap mm; share low); on2 = first 2 s")
    for c in ('R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn', 'ALL'):
        q = [r for r in rows if r["eye"] == eye and (r["cond"] == c or c == "ALL")]
        if c == "ALL": s = sorted(set(r["sub"] for r in q)); g = lambda a: [np.nanmean([r[a[0]] - r[a[1]] for r in q if r["sub"] == u]) for u in s]
        else: g = lambda a: [r[a[0]] - r[a[1]] for r in q]
        o = dict(base_low=round(float(np.nanmean([r["base_low"] for r in q])), 2), task_low=round(float(np.nanmean([r["task_low"] for r in q])), 2), d_low=ci(g(("task_low", "base_low"))), d_gap=ci(g(("task_gap", "base_gap"))), d_low_on2=ci(g(("on2_low", "base_low"))), d_gap_on2=ci(g(("on2_gap", "base_gap")))); out["by_condition"][f"{eye} {c}"] = o; print("%-11s" % c, "low %.2f -> %.2f" % (o["base_low"], o["task_low"]), *["| %s %+.2f [%+.2f,%+.2f] %d/%d neg" % (k, v["mean"], v["lo"], v["hi"], v["neg"], v["n"]) for k, v in o.items() if isinstance(v, dict)])
json.dump(out, open(OUT + "ride_low_lid_counts.json", "w"), indent=1)
