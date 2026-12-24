"""BLINKS: markdown tables for RESULTS.md from BLINKS/validation/*.json (b4_collect.py, b6_downstream.py).
usage: python b7_tables.py  -> BLINKS/validation/tables.md"""
import json, numpy as np
V = "D:/Komisaruk_Lab/Iris Study/BLINKS/validation"
L = []
P = L.append
rt = json.load(open(V + "/rates.json"))
P("### Blink rates and durations per recording\n")
P("| subject | eye | recording | fps | valid min | full | partial | long | blinks/min | full/min | partial/min | partial share | duration ms, median [IQR] (full+partial) | long closed s | lid-with-gaze (not counted) | constriction episodes | no-image s | no-eye s | px/mm | open aperture mm |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rt:
    P("| %s | %s | %s | %d | %.1f | %d | %d | %d | %.1f | %.1f | %.1f | %.0f %% | %s [%s-%s] | %.1f | %d | %d | %.0f | %.0f | %.1f | %.1f |" % (
        r["subject"], r["eye"], r["rid"], r["fps"], r["valid_min"], r["full"], r["partial"], r["long"], r["rate_per_min"], r["rate_full_per_min"],
        r["rate_partial_per_min"], 100 * r["partial_frac"], int(r["dur_ms_median"]) if r["dur_ms_median"] else "-", *(int(x) for x in (r["dur_ms_iqr"] or [0, 0])),
        r["long_total_s"], r["lid_with_gaze"], r["n_constriction"], r["no_image_s"], r["no_eye_s"], r["px_per_mm"], r["open_aperture_mm"]))
# per subject-eye pooled over recordings
P("\n### Per subject and eye (recordings pooled)\n")
P("| subject | eye | valid min | blinks/min | full/min | partial/min | long (n, total s) | partial share |")
P("|---|---|---|---|---|---|---|---|")
by = {}
for r in rt: by.setdefault((r["subject"], r["eye"]), []).append(r)
for (s, e), rs in sorted(by.items()):
    vm = sum(r["valid_min"] for r in rs); n = sum(r["n_events"] for r in rs); f = sum(r["full"] for r in rs); p = sum(r["partial"] for r in rs)
    P("| %s | %s | %.1f | %.1f | %.1f | %.1f | %d, %.0f | %.0f %% |" % (s, e, vm, n / vm, f / vm, p / vm, sum(r["long"] for r in rs), sum(r["long_total_s"] for r in rs), 100 * p / max(1, f + p)))
k = json.load(open(V + "/kinematics.json"))
P("\n### Kinematics of full blinks (median [IQR])\n")
P("| fps | n | duration ms | closing ms | opening ms | peak closing mm/s | peak opening mm/s | closing amplitude mm | openness at onset mm | closing shorter than opening | closing faster than opening |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for fps, d in sorted(k.items()):
    q = lambda x: "%.0f [%.0f-%.0f]" % (x[1], x[0], x[2])
    P("| %s | %d | %s | %s | %s | %s | %s | %.1f [%.1f-%.1f] | %.1f | %.0f %% | %.0f %% |" % (fps, d["n"], q(d["dur_ms"]), q(d["closing_ms"]), q(d["opening_ms"]), q(d["peak_close_mm_s"]),
                                                                                q(d["peak_open_mm_s"]), d["close_amp_mm"][1], d["close_amp_mm"][0], d["close_amp_mm"][2], d["onset_openness_mm"][1],
                                                                                100 * d["frac_closing_shorter"], 100 * d["frac_close_faster"]))
a = json.load(open(V + "/s90_agreement.json"))
P("\n### (a) Agreement with the s90border lid border (task blocks, 5 Hz)\n")
P("| recording | samples | s90 blink-flagged | s90 lid lowered > 2 mm | ours lowered > 2 mm | a1: lid row abs diff median (mm), r [n] | P(ours lowered given s90 lowered), non-blink | P(s90 lowered given ours lowered), non-blink | same, s90 blink-flagged frames |")
P("|---|---|---|---|---|---|---|---|---|")
fr = lambda x: "%d/%d" % (x[0], x[1]) if x[1] else "-"
for key, d in sorted(a.items()):
    P("| %s | %d | %d | %d | %d | %s | %s | %s | %s |" % (key, d["n_samples"], d["n_blink_flagged"], d["s90_lowered"], d["ours_lowered"],
                                                     ("%.2f, %.2f [%d]" % (d["a1_absdiff_median_mm"], d["a1_r"] if d["a1_r"] is not None else np.nan, d["a1_n"])) if d["a1_n"] else "-",
                                                     fr(d["a2_P_ours_low_given_s90_low_nonblink"]), fr(d["a2_P_s90_low_given_ours_low_nonblink"]), fr(d["a2_P_s90_low_given_ours_low_blinkflag"])))
tot = lambda k_: [sum(d[k_][0] for d in a.values()), sum(d[k_][1] for d in a.values())]
P("| **all** | %d | %d | %d | %d | | %s | %s | %s |" % (sum(d["n_samples"] for d in a.values()), sum(d["n_blink_flagged"] for d in a.values()), sum(d["s90_lowered"] for d in a.values()),
                                                      sum(d["ours_lowered"] for d in a.values()), fr(tot("a2_P_ours_low_given_s90_low_nonblink")), fr(tot("a2_P_s90_low_given_ours_low_nonblink")),
                                                      fr(tot("a2_P_s90_low_given_ours_low_blinkflag"))))
try:
    d = json.load(open(V + "/downstream.json"))
    P("\n### Old blink sources vs the new events\n")
    P("ILLUM_BATCH clip flags (the '+ blink' recovery covariate):\n")
    P("| subject | eye | task | ILLUM blink frames | in a new event | in no-image / no-eye | in constriction | elsewhere (open eye) | new events | of which ILLUM-flagged | time-since-blink abs diff median s | recovery covariate r old vs new |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in d["illum_clips"]:
        P("| %s | %s | %s | %d | %d | %d | %d | %d | %d | %d | %s | %s |" % (r["subject"], r["eye"], r["task"], r["illum_blink_frames"], r["in_new_event"], r["no_image_or_no_eye"],
                                                                     r["constriction"], r["none"], r["new_events"], r["new_events_flagged_by_illum"], r["tsb_absdiff_median_s"], r["recovery_r"]))
    P("\ncalib_pass labels (frames excluded by the analysis of record s90_final.py and by PHYSIO):\n")
    P("| recording | calib-flagged frames | in a new event | in no-image / no-eye | in constriction | open eye | new-event frames | of which NOT calib-flagged |")
    P("|---|---|---|---|---|---|---|---|")
    for r in d["calib_pass"]:
        P("| %s | %d | %d | %d | %d | %d | %d | %d (%.0f %%) |" % (r["key"], r["calib_flagged"], r["calib_flagged_in_new_event"], r["calib_flagged_dark_or_noeye"], r["calib_flagged_constriction"],
                                                            r["calib_flagged_open"], r["new_event_frames"], r["new_event_frames_not_calib_flagged"], 100 * r["new_event_frames_not_calib_flagged"] / max(1, r["new_event_frames"])))
except FileNotFoundError:
    pass
open(V + "/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
