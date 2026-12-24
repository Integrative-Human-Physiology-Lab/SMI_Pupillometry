"""lash_synth/ls_compare.py -- phase 2 vs v3 vs v3da: synthetic validation, local real-frame checks, sanity held-out, PopEYE.
Writes LASH_SYNTH/validation/COMPARE_v3.md (tables, copied into RESULTS.md by hand)."""
import json, os, numpy as np
L = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/"
def J(p):
    try: return json.load(open(L + p))
    except Exception: return None
tags = [("phase2", "validation/validation_phase2.json", "real/real_summary_phase2.json", "real/popeye/popeye_check_phase2.json"),
        ("v3", "validation/validation_v3.json", "real/real_summary_v3.json", "real/popeye/popeye_check_v3.json"),
        ("v3da", "validation/validation_v3da.json", "real/real_summary.json", "real/popeye/popeye_check_v3da.json")]
out = ["# phase 2 vs v3 (synthetic only) vs v3da (+ real-NIR adaptation): comparison\n"]
# ---- synthetic edge table
out.append("## Synthetic held-out pupil edge: median |error| px / p90 / > 3 px (plain on raw | on LashFree)\n")
out.append("| true alpha | " + " | ".join(t for t, *_ in tags) + " |"); out.append("|---|" + "---|" * len(tags))
V = {t: J(v) for t, v, *_ in tags}
bins = list((V["phase2"] or V["v3"] or {}).get("edge_by_alpha", {}).keys())
for b in bins:
    row = [b]
    for t, *_ in tags:
        d = (V[t] or {}).get("edge_by_alpha", {}).get(b)
        row.append("—" if not d else "%.2f/%.1f/%d%% \\| %.2f/%.1f/%d%%" % (d["plain"]["mae"], d["plain"]["p90"], 100 * d["plain"]["out3"], d["lashfree_net"]["mae"], d["lashfree_net"]["p90"], 100 * d["lashfree_net"]["out3"]))
    out.append("| " + " | ".join(row) + " |")
out.append("\n## Layers (synthetic)\n"); out.append("| metric | " + " | ".join(t for t, *_ in tags) + " |"); out.append("|---|" + "---|" * len(tags))
for k in ("alpha_mae", "iou", "orient_deg", "sh_mae", "lf_mae_under", "in_mae_under"):
    out.append(f"| {k} | " + " | ".join("—" if not V[t] else "%.3f" % V[t]["layers"].get(k, float("nan")) for t, *_ in tags) + " |")
out.append("\n## Injection under lashes (gain median [95 % CI], bias px median)\n"); out.append("| test | " + " | ".join(t for t, *_ in tags) + " |"); out.append("|---|" + "---|" * len(tags))
keys = sorted({k for t, *_ in tags for k in ((V[t] or {}).get("injection") or {}) if "under" in k})
for k in keys:
    row = [k]
    for t, *_ in tags:
        d = ((V[t] or {}).get("injection") or {}).get(k)
        ci = (d or {}).get("gain_ci95") or (d or {}).get("gain_iqr")
        row.append("—" if not d else "%.2f [%s] n=%d, bias %+.2f" % (d["gain_median"], ", ".join("%.2f" % x for x in ci) if ci else "", d["n_pairs"], d["bias_px_median"] or 0))
    out.append("| " + " | ".join(row) + " |")
# ---- real frames
out.append("\n## Real frames (local inference)\n"); out.append("| check | " + " | ".join(t for t, *_ in tags) + " |"); out.append("|---|" + "---|" * len(tags))
R = {t: J(r) for t, _, r, _ in tags}
def g(t, f):
    try: return f(R[t])
    except Exception: return "—"
rows = [("BN pupil-interior alpha (mean over 7 frames)", lambda r: "%.3f" % np.mean(list(r["BN"]["pupil_interior_alpha_mean"].values()))),
        ("BN temporal SD of edge under lashes: raw -> lash-removed (px)", lambda r: "%.2f -> %.2f" % (r["BN"]["temporal_sd_raw_under"], r["BN"]["temporal_sd_lf_under"])),
        ("WT 295 deg sector: alpha at the edge (median over lash frames)", lambda r: "%.3f" % np.median(r["WT"]["alpha_at_edge_in_sector"])),
        ("WT sector edge minus clear ref, raw (px, per frame)", lambda r: ", ".join("%+.1f" % x for x in r["WT"]["sector_277_301_raw_minus_ref_px"])),
        ("WT sector edge minus clear ref, lash-removed (px)", lambda r: ", ".join("%+.1f" % x for x in r["WT"]["sector_277_301_lashfree_minus_ref_px"])),
        ("WT pupil-interior alpha (mean)", lambda r: "%.3f" % np.mean(list(r["WT"]["pupil_interior_alpha_mean"].values()))),
        ("V01 sanity hair: median alpha / orient err", lambda r: "%.2f / %.1f deg" % (r["BN_sanity_heldout"][0]["alpha_median"], r["BN_sanity_heldout"][0]["orient_err_deg_median"]))]
for name, f in rows: out.append(f"| {name} | " + " | ".join(g(t, f) for t, *_ in tags) + " |")
Pz = {t: J(p) for t, _, _, p in tags}
for k in ("pupil_inner_alpha", "field_frac_alpha_gt_0p5"):
    out.append(f"| PopEYE {k} | " + " | ".join("—" if not Pz[t] else "%.3f" % Pz[t]["summary"][k] for t, *_ in tags) + " |")
open(L + "validation/COMPARE_v3.md", "w", encoding="utf-8").write("\n".join(out)); print("\n".join(out))
