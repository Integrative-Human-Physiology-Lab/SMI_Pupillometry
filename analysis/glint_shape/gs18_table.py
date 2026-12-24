"""GLINT_SHAPE: markdown tables from ALL_SUBJECTS.json (for RESULTS.md section 7)."""
import json, numpy as np
A = json.load(open("D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/ALL_SUBJECTS.json"))
f = lambda x, d=2: ("%%.%df" % d) % x if isinstance(x, (int, float)) and x is not None and np.isfinite(x) else "-"
print("| recording | frames (pair %) | T deconv. h x v px (ratio; round-source ratio) | N deconv. h x v px (ratio; round-source) | edge width T/N (magnification T/N) | T / N source semi-axes h x v mm | M core sigma h x v px | fast clean frames 3-10 / >=10 px/fr |")
print("|---|---|---|---|---|---|---|---|")
for r, v in A.items():
    T, N = v.get("T_fit", {}), v.get("N_fit", {}); w = v.get("wing_test", {}); Ts, Ns = v.get("T_source_mm_semi_hv", [np.nan] * 2), v.get("N_source_mm_semi_hv", [np.nan] * 2)
    Mc = v.get("M_core_sigma_hv") or [np.nan, np.nan]; fc = v.get("fast_clean_frames", {})
    print("| %s | %d (%.0f) | %s x %s (%s; %s) | %s x %s (%s; %s) | %s (%s) | %s x %s / %s x %s | %s x %s | %s / %s |" % (r, v["frames"], 100 * v["pair_frac"], f(T.get("h"), 1), f(T.get("v"), 1), f(T.get("ratio")), f(v.get("T_round_source_ratio")),
          f(N.get("h"), 1), f(N.get("v"), 1), f(N.get("ratio")), f(v.get("N_round_source_ratio")), f(w.get("edge_ratio_T_over_N")), f(w.get("magnification_ratio"), 1), f(Ts[0]), f(Ts[1]), f(Ns[0]), f(Ns[1]), f(Mc[0]), f(Mc[1]), fc.get("3-10", "-"), fc.get(">=10", "-")))
print()
print("| recording | keratometry frames / bins | Q (aspheric, +- se) | held-out ratio corr sphere T / N | aspheric T / N | held-out rms baseline / sphere / aspheric | tear: events, IBIs (median s) | T hf d(4-6 s) [CI], KM BUT | N hf d(4-6 s) | T rough d(4-6 s) | M peak/flux d(4-6 s) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r, v in A.items():
    k = v.get("cornea", {}); t = v.get("tear", {})
    if "error" in k: kk = "error | - | - | - | -"
    else:
        kk = "%d / %d | %s +- %s | %s / %s | %s / %s | %s / %s / %s" % (k["n_frames"], k["bins"], f(k["Q"]), f(k["Q_se"]), f(k["corr_sphere"]["T"]), f(k["corr_sphere"]["N"]), f(k["corr_aspheric"]["T"]), f(k["corr_aspheric"]["N"]),
                                                     f(k["held_rms"]["baseline"], 3), f(k["held_rms"]["sphere"], 3), f(k["held_rms"]["aspheric"], 3))
    if "error" in t or not t: tt = "error | - | - | - | -"
    else:
        g = lambda key, d=2: "%s [%s, %s]" % (f(t[key]["d6"], d), f(t[key]["d6_ci"][0], d), f(t[key]["d6_ci"][1], d)) if t.get(key) and t[key].get("d6") is not None else "-"
        tt = "%s, %d (%s) | %s, %s | %s | %s | %s" % (t["source"], t["n_ibi"], f(t["ibi_median_s"], 1), g("T_hf"), f(t["T_hf"]["km"], 1) if t.get("T_hf") else "-", g("N_hf"), g("T_rough", 3), g("M_strehl", 4))
    print("| %s | %s | %s |" % (r, kk, tt))
