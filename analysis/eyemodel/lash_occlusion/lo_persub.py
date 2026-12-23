"""per-subject onset excess (models script's own trial(), exec'd from FINALFIX/code/lidcov_models_fix.py up to section A)
for record vs masked. usage: python lo_persub.py <masked dir> <eye> <cond> [model]"""
import os, sys, numpy as np
src = open("D:/Komisaruk_Lab/Iris Study/FINALFIX/code/lidcov_models_fix.py").read()
head = src.split("EFF = []")[0].replace('P("\\n=== C. FRAME LEVEL', 'if False: P("').split("# ---------- (C) frame-level")[0]
tri = "def trial(v):" + src.split("def trial(v):")[1].split("EFF = []")[0]
masked, eye, cond = sys.argv[1], sys.argv[2], sys.argv[3]; model = sys.argv[4] if len(sys.argv) > 4 else "+lid+blink"
out = {}
for tag, res in (("record", "D:/Komisaruk_Lab/Iris Study/FINALFIX"), ("masked", masked)):
    os.environ.update(OUTDIR=os.environ.get("TEMP", ".") + "/lo_persub", RESDIR=res, PREFIX_G="FINALFIX", PREFIX_L="LOGGRADFIX")
    ns = {}; exec(compile(head + "\nMODES = ['s82', '+lid', '+lid+blink', 'placebo']\n" + tri, "models", "exec"), ns)
    for (e, m, sub), D in ns['DATA'].items():
        if e != eye or cond not in D or m not in ("gradient", "intensity"): continue
        tr = ns['trial'](D[cond]); out.setdefault((m, sub), {})[tag] = (tr[0][model][2] if tr and tr[0][model] is not None else None, tr[1] if tr else None)
for (m, sub), d in sorted(out.items()):
    r, k = d.get("record", (None, None)), d.get("masked", (None, None))
    f = lambda x: "%+.2f" % x if x is not None and np.isfinite(x) else "  -  "
    print("%-9s %-12s record %s (t0 %s) | masked %s (t0 %s)" % (m, sub, f(r[0]), f(r[1]), f(k[0]), f(k[1])))
