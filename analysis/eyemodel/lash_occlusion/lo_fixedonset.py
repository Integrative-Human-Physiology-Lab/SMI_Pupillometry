"""step 4b: onset model with the response ALIGNMENT held at the record's. The models script's trial() takes the response
onset t0 and the edge-speed regressor from the mean radius r = nanmean(R); masking a few angles changes r a little and can
move t0 by a sample or more (threshold crossing), which changes the trial's excess for reasons unrelated to the lashes.
Here r comes from the RECORD profile, the unevenness U from the MASKED profile (the models script's own trial(), exec'd;
one replacement, asserted). usage: python lo_fixedonset.py <masked dir> <out csv>"""
import os, sys, csv, numpy as np
src = open("D:/Komisaruk_Lab/Iris Study/FINALFIX/code/lidcov_models_fix.py").read()
head = src.split("# ---------- (C) frame-level")[0]
tri = "def trial(v):" + src.split("def trial(v):")[1].split("EFF = []")[0]
old = "r = np.nanmean(R, 1); rest"; assert tri.count(old) == 1
tri = tri.replace(old, "r = (np.nanmean(R, 1) if 'r_rec' not in v else v['r_rec'][ok]); rest")
masked, outp = sys.argv[1], sys.argv[2]; NS = {}
for tag, res in (("record", "D:/Komisaruk_Lab/Iris Study/FINALFIX"), ("masked", masked)):
    os.environ.update(OUTDIR=os.environ.get("TEMP", ".") + "/lo_fixedonset", RESDIR=res, PREFIX_G="FINALFIX", PREFIX_L="LOGGRADFIX")
    ns = {}; exec(compile(head + "\nMODES = ['s82', '+lid', '+lid+blink', 'placebo']\n" + tri, "models", "exec"), ns); NS[tag] = ns
for key, D in NS['masked']['DATA'].items():
    for c, v in D.items(): v['r_rec'] = np.nanmean(NS['record']['DATA'][key][c]['R'], 1)
ci, CONDS = NS['record']['ci'], NS['record']['CONDS']; rows = []
for eye in ("LEFT", "RIGHT"):
    for meth in ("gradient", "intensity", "loggrad"):
        for c in CONDS:
            for tag in ("record", "masked"):
                T = [tr for (e, m, s), D in NS[tag]['DATA'].items() if e == eye and m == meth and c in D for tr in [NS['record']['trial'](D[c]) if tag == "record" else NS['masked']['trial'](D[c])] if tr is not None]
                if len(T) < 4: continue
                for mode in ("s82", "+lid+blink"):
                    n, mm, lo, hi, p, _ = ci([tr[0][mode][2] for tr in T if tr[0][mode] is not None])
                    rows.append(dict(eye=eye, method=meth, cond=c, model=mode, version=tag, n=n, mean=mm, lo=lo, hi=hi, p=p))
with open(outp, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
idx = {(r['eye'], r['method'], r['cond'], r['model'], r['version']): r for r in rows}
print("onset excess 0-2 s, response alignment fixed to the record: record | masked (mean [CI] p n)")
for k in sorted({k[:4] for k in idx}):
    a, b = idx.get(k + ("record",)), idx.get(k + ("masked",))
    f = lambda r: "%+.2f [%+.2f,%+.2f] p=%.3f%s n%d" % (r['mean'], r['lo'], r['hi'], r['p'], "*" if r['p'] < .05 else " ", r['n']) if r and np.isfinite(r['mean']) else "-"
    flag = " <-- p crosses .05" if a and b and ((a['p'] < .05) != (b['p'] < .05)) else ""
    print("%-5s %-9s %-11s %-10s | %s | %s%s" % (*k, f(a), f(b), flag))
