"""step 4 table: every effect of the FINALFIX models, record vs lash-masked (variants ANY and LASH).
usage: python lo_compare.py <TAG>  -> LASH_OCCLUSION/effects_old_vs_masked_<TAG>.csv, compare_<TAG>.md"""
import sys, csv, numpy as np
TAG = sys.argv[1]; O = "D:/Komisaruk_Lab/Iris Study/LASH_OCCLUSION"; F = "D:/Komisaruk_Lab/Iris Study/FINALFIX"
def rd(p):
    out = {}
    for r in csv.DictReader(open(p)):
        k = (r['analysis'], r['eye'], r['method'], r['cond'], r['measure'], r['model'])
        out[k] = dict(n=int(float(r['n'])), mean=float(r['mean']) if r['mean'] not in ('', 'nan') else np.nan, lo=float(r['lo']) if r['lo'] not in ('', 'nan') else np.nan,
                      hi=float(r['hi']) if r['hi'] not in ('', 'nan') else np.nan, p=float(r['p']) if r['p'] not in ('', 'nan') else np.nan)
    return out
old = rd(F + "/models/lidcov_effects.csv"); rec = rd(O + "/models_record/lidcov_effects.csv")
dmax = max(abs(old[k]['mean'] - rec[k]['mean']) for k in old if k in rec and np.isfinite(old[k]['mean']))
import os
V = {v: rd("%s/models_%s_%s/lidcov_effects.csv" % (O, v, TAG)) for v in ("ANY", "ANY5", "LASH", "NOWTL") if os.path.exists("%s/models_%s_%s/lidcov_effects.csv" % (O, v, TAG))}
L = ["# Old (FINALFIX record) vs lash-masked, every effect (%s)" % TAG, "",
     "Reproduction check: the models script on the unmasked record vs FINALFIX/models/lidcov_effects.csv: max |d mean| = %.2g px over %d cells." % (dmax, len(old)), ""]
rows = []; fmt = lambda c: ("%+.2f [%+.2f, %+.2f] p=%.3f%s n%d" % (c['mean'], c['lo'], c['hi'], c['p'], "*" if c['p'] < .05 else "", c['n'])) if c and np.isfinite(c['mean']) else "-"
for k in sorted(old):
    r = dict(zip(("analysis", "eye", "method", "cond", "measure", "model"), k)); o = old[k]
    r.update(old_n=o['n'], old_mean=o['mean'], old_lo=o['lo'], old_hi=o['hi'], old_p=o['p'])
    for v in V:
        m = V[v].get(k)
        r.update({"%s_n" % v: m['n'] if m else np.nan, "%s_mean" % v: m['mean'] if m else np.nan, "%s_lo" % v: m['lo'] if m else np.nan, "%s_hi" % v: m['hi'] if m else np.nan, "%s_p" % v: m['p'] if m else np.nan})
    rows.append(r)
with open("%s/effects_old_vs_masked_%s.csv" % (O, TAG), "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
L.append("## Summary per variant (models 'no lid' = s82/before and '+ lid + blink'; placebo and '+lid' only in the CSV)"); L.append("")
L.append("| variant | cells | median abs d mean px | max abs d mean px | sign flips (both |mean| > 0.1) | lose p<.05 | gain p<.05 |"); L.append("|---|---|---|---|---|---|---|")
for v in V:
    d = []; flips = lose = gain = 0; nc = 0; ch = []
    for r in rows:
        if r['model'] not in ("s82", "before", "+lid+blink") or not np.isfinite(r['old_mean']) or not np.isfinite(r["%s_mean" % v]): continue
        nc += 1; d.append(abs(r["%s_mean" % v] - r['old_mean']))
        if abs(r['old_mean']) > .1 and abs(r["%s_mean" % v]) > .1 and np.sign(r['old_mean']) != np.sign(r["%s_mean" % v]): flips += 1
        if r['old_p'] < .05 and not r["%s_p" % v] < .05: lose += 1; ch.append(("lose", r))
        if not r['old_p'] < .05 and r["%s_p" % v] < .05: gain += 1; ch.append(("gain", r))
    L.append("| %s | %d | %.3f | %.3f | %d | %d | %d |" % (v, nc, np.median(d), np.max(d), flips, lose, gain))
    for t, r in ch:
        L.append("  - %s %s: %s %s %s %s %s %s: old %s -> %s" % (v, t, r['analysis'], r['eye'], r['method'], r['cond'], r['measure'].split("_")[0], r['model'],
                 fmt(dict(n=r['old_n'], mean=r['old_mean'], lo=r['old_lo'], hi=r['old_hi'], p=r['old_p'])), fmt(dict(n=r['%s_n' % v], mean=r['%s_mean' % v], lo=r['%s_lo' % v], hi=r['%s_hi' % v], p=r['%s_p' % v]))))
L.append(""); L.append("## Every effect (no lid / + lid + blink)"); L.append("")
L.append("| effect | eye | condition | method | model | old (record) | " + " | ".join({"ANY": "masked ANY (+-1 deg)", "ANY5": "masked ANY (+-5 deg)", "LASH": "masked LASH", "NOWTL": "without WT left eye"}[v] for v in V) + " |"); L.append("|---" * (6 + len(V)) + "|")
lab = {"excess_0_2s_px": "Onset pull", "LRasym_stim_minus_null_px": "Rest LRasym", "localRMS_stim_minus_null_px": "Rest localRMS"}
for r in sorted(rows, key=lambda r: (r['measure'], r['eye'], r['cond'], r['method'], r['model'])):
    if r['model'] not in ("s82", "before", "+lid+blink"): continue
    g = lambda v: dict(n=r['%s_n' % v], mean=r['%s_mean' % v], lo=r['%s_lo' % v], hi=r['%s_hi' % v], p=r['%s_p' % v]) if np.isfinite(r['%s_mean' % v]) else None
    L.append("| %s | %s | %s | %s | %s | %s | " % (lab.get(r['measure'], r['measure']), r['eye'], r['cond'], r['method'], "no lid" if r['model'] in ("s82", "before") else "+ lid + blink",
             fmt(dict(n=r['old_n'], mean=r['old_mean'], lo=r['old_lo'], hi=r['old_hi'], p=r['old_p']))) + " | ".join(fmt(g(v)) for v in V) + " |")
open("%s/compare_%s.md" % (O, TAG), "w").write("\n".join(L) + "\n"); print("\n".join(L[:30]))
