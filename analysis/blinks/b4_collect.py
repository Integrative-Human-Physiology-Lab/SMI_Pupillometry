"""BLINKS pass 4: per subject-eye output JSON + the validations for RESULTS.md.
  BLINKS/<subject>_<eye>_blinks.json : method, parameters, per recording: events, episodes (no_image, no_eye, constriction),
                                       per-frame openness (t s, openness mm, flags; flags 1 dark, 2 no_eye, 4 in event, 8 constriction)
  BLINKS/validation/*.json|csv       : (a) agreement with the s90border lid border, (b) kinematics, (c) known events,
                                       (d) the old fullrec/blinks.json, rates and durations per subject.
usage: python b4_collect.py"""
import os, sys, json, glob, numpy as np
B = "D:/Komisaruk_Lab/Iris Study/BLINKS"; OUT = B + "/out"; SIG = B + "/signals"; VAL = B + "/validation"
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; S90 = "D:/Komisaruk_Lab/Iris Study/LID_COVARIATE/s90border"
os.makedirs(VAL, exist_ok=True)
METHOD = dict(
    algorithm="Nystrom, Andersson, Niehorster, Hessels & Hooge (2024) Behav Res Methods 56:3280-3299, doi 10.3758/s13428-023-02333-9; "
              "authors' code github.com/marcus-nystrom/BlinkDetector (HEAD 27184ea, MIT), vendored in analysis/blinks/nystrom2024.py with marked changes C1-C5",
    openness_signal="b2_signals.py: upper-lid margin = first row (top-down) starting a 3-row run darker than the recording's closed-lid skin template "
                    "(5 strips at the fissure centre, 1/8-scale cache); clipped at the open-lid border of LID_COVARIATE/s90border; "
                    "openness = upper-lid travel left to the closed resting row (frame bottom where the closed lid fills the strip); median of strips; mm via the calibrated limbus radius / 5.855 mm",
    kinds=dict(full="pupil completely covered (no pupil core) with the lid >= half way down, at some frame of the event",
               partial="Nystrom event with part of the pupil visible throughout",
               long="pupil covered with the lid >= half way down for > 1 s: voluntary closure or eyes closed"),
    not_blinks=dict(no_image="camera dark (frame mean < 0.6 x or sd < 0.4 x the recording median)",
                    no_eye="no pupil and no closed-lid match (NCC < 0.7) for >= 0.5 s, plus < 2-s islands between such runs (goggle off / re-seat)",
                    constriction="pupil area < 0.8 and height, width < 0.92 x the previous 10 s with the lid clear of the pupil, >= 1 s (light reflex)",
                    lid_with_gaze="partial event with the pupil visible (>= 80 %) and the pupil top moving down >= 50 % of the lid descent"),
    settings=dict(gap_fill_ms=40, filter_samples=3, min_amplitude="15 % (C7; Table 2: 10 %) of the running 60-s median openness of open-ish samples", min_peak_velocity="2 x T_vel",
                  T_vel="max(3 MAD(v), 10 mm/s)", min_blink_ms=30, merge_ms=100))


def load_res():
    R = {}
    for f in sorted(glob.glob(OUT + "/*.json")):
        r = json.load(open(f)); R[r["key"]] = r
    return R


def write_subject_json(R):
    by = {}
    for k, r in R.items(): by.setdefault((r["subject"], r["eye"]), []).append(r)
    for (sub, eye), L in by.items():
        recs = []
        for r in sorted(L, key=lambda r: r["rid"]):
            z = np.load(OUT + "/" + r["key"] + ".npz")
            pf = dict(t_s=np.round(z["t"], 4).tolist(), openness_mm=[None if not np.isfinite(v) else round(float(v), 2) for v in z["openness_mm"]],
                      flags=z["flags"].astype(int).tolist())
            d = {k: v for k, v in r.items() if k not in ("key",)}; d["per_frame"] = pf; recs.append(d)
        json.dump(dict(subject=sub, eye=eye, method=METHOD, time="video time (s) from the recording start, parts concatenated; frame = global frame index",
                       recordings=recs), open("%s/%s_%s_blinks.json" % (B, sub, eye), "w"))


def blink_events(r):
    return [e for e in r["events"] if not e["lid_with_gaze"]]


def rates(R):
    rows = []
    for k, r in sorted(R.items()):
        E = blink_events(r); vs = r["valid_s"] / 60.0
        cnt = {kk: sum(e["kind"] == kk for e in E) for kk in ("full", "partial", "long")}
        spont = [e for e in E if e["kind"] != "long"]
        rows.append(dict(key=k, subject=r["subject"], eye=r["eye"], rid=r["rid"], fps=r["fps"], valid_min=round(vs, 1), n_events=len(E), **cnt,
                         lid_with_gaze=sum(e["lid_with_gaze"] for e in r["events"]),
                         rate_per_min=round(len(E) / vs, 2) if vs else None, rate_full_per_min=round(cnt["full"] / vs, 2) if vs else None,
                         rate_partial_per_min=round(cnt["partial"] / vs, 2) if vs else None,
                         partial_frac=round(cnt["partial"] / max(1, cnt["full"] + cnt["partial"]), 3),
                         dur_ms_median=round(1000 * np.median([e["dur_s"] for e in spont]), 0) if spont else None,
                         dur_ms_iqr=[round(1000 * np.percentile([e["dur_s"] for e in spont], q), 0) for q in (25, 75)] if spont else None,
                         long_total_s=round(sum(e["closed_s"] for e in E if e["kind"] == "long"), 1), n_constriction=len(r["constriction"]),
                         no_image_s=round(sum(e["end_s"] - e["start_s"] for e in r["no_image"]), 1), no_eye_s=round(sum(e["end_s"] - e["start_s"] for e in r["no_eye"]), 1),
                         px_per_mm=round(r["px_per_mm"], 1), open_aperture_mm=round(r["open_aperture_mm"], 1)))
    json.dump(rows, open(VAL + "/rates.json", "w"), indent=1); return rows


def kinematics(R):
    """(b) closing / opening durations and peak velocities of full blinks (not long, not lid_with_gaze), per frame rate"""
    out = {}
    for fps in (30.0, 60.0):
        E = [e for r in R.values() if r["fps"] == fps for e in blink_events(r) if e["kind"] == "full"]
        if not E: continue
        f = lambda k: np.array([e[k] for e in E], float)
        q = lambda x: [round(float(np.percentile(x, p)), 1) for p in (25, 50, 75)]
        out[str(int(fps))] = dict(n=len(E), dur_ms=q(1000 * f("dur_s")), closing_ms=q(1000 * f("closing_s")), opening_ms=q(1000 * f("opening_s")),
                                  peak_close_mm_s=q(f("peak_close_mm_s")), peak_open_mm_s=q(f("peak_open_mm_s")),
                                  close_amp_mm=q(f("close_amp_mm")), onset_openness_mm=q(f("onset_mm")),
                                  frac_closing_shorter=round(float(np.mean(f("closing_s") < f("opening_s"))), 3),
                                  frac_close_faster=round(float(np.mean(f("peak_close_mm_s") > f("peak_open_mm_s"))), 3))
    json.dump(out, open(VAL + "/kinematics.json", "w"), indent=1); return out


def s90_agreement(R):
    """(a) at every s90border sample (5 Hz in the task blocks; the validated two-line border, 13.8 px vs hand tracings) compare
       its lid border at the centre strip column with this signal's lid row (central strip, unclipped y_u). s90border's own
       'closed' flag only marks frames without a pupil detection and its border is HELD on blink-flagged frames (s90lid logic),
       so the comparison is stated per s90 blink flag:
         a1 lid row where s90's border is lowered > 2 mm below its open median (the lid is on the eye by the validated
            detector): median |ours - s90| px, r
         a2 lowered agreement: P(ours lowered > 2 mm | s90 lowered > 2 mm) and P(s90 lowered | ours lowered), non-blink frames"""
    res = {}
    for k, r in R.items():
        f = os.path.join(S90, "%s_%s.npy" % (r["subject"], r["eye"]))
        if not os.path.exists(f): continue
        M = json.load(open(os.path.join(MAN, r["subject"] + ".json"))); Rec = [x for x in M["recordings"] if x["id"] == r["rid"]][0]
        d = np.load(f, allow_pickle=True).item(); z = np.load(OUT + "/" + k + ".npz"); s = np.load(SIG + "/" + k + ".npz", allow_pickle=True)
        t = z["t"]; mm = z["openness_mm"]; yu = s["y_u"][:, 2] * 8.0 + 4.0; xc = s["xc"]; off2 = s["strip_offsets"][2]; ppm = r["px_per_mm"]
        fps = Rec["fps"]; rows = []
        for b in Rec["blocks"]:
            if b["name"] not in d: continue
            X = d[b["name"]]; ci = {c: i for i, c in enumerate(X["cols"])}; Mx = X["M"]
            tv = b["label_frame"] / fps + (X["x"] - b["label_s"])
            j = np.clip(np.searchsorted(t, tv - 0.5 / fps), 0, len(t) - 1); okt = np.abs(t[j] - tv) < 0.6 / fps
            for i in np.where(okt)[0]:
                q = Mx[i]; jj = j[i]
                if not np.isfinite(mm[jj]) or q[ci["closed"]] == 1 or q[ci["border_meas"]] != 1 or q[ci["relocated"]] == 1 or not np.isfinite(q[ci["ba"]]): continue
                by = float(np.polyval(q[[ci["ba"], ci["bb"], ci["bc"]]], 8.0 * (xc[jj] + off2) + 4.0))
                rows.append((by, yu[jj], float(np.nan_to_num(q[ci["blink"]])), mm[jj]))
        if len(rows) < 20: continue
        A = np.array(rows); nb = A[:, 2] < 1; open_s90 = np.median(A[nb, 0]); open_ours = np.median(A[nb, 1])
        s90_low = A[:, 0] > open_s90 + 2 * ppm; our_low = A[:, 1] > max(open_ours, s["y_open"][2] * 8 + 4) + 2 * ppm
        L = A[s90_low]
        def pr(m1, m2): return [int((m1 & m2).sum()), int(m2.sum())]          # [both, condition] -> P = both / condition
        res[k] = dict(n_samples=len(A), n_blink_flagged=int((~nb).sum()), s90_lowered=int(s90_low.sum()), ours_lowered=int(our_low.sum()),
                      a1_n=int(len(L)), a1_absdiff_median_px=round(float(np.median(np.abs(L[:, 1] - L[:, 0]))), 1) if len(L) else None,
                      a1_absdiff_median_mm=round(float(np.median(np.abs(L[:, 1] - L[:, 0])) / ppm), 2) if len(L) else None,
                      a1_r=round(float(np.corrcoef(L[:, 0], L[:, 1])[0, 1]), 3) if len(L) > 5 else None,
                      a2_P_ours_low_given_s90_low_nonblink=pr(our_low[nb], s90_low[nb]), a2_P_s90_low_given_ours_low_nonblink=pr(s90_low[nb], our_low[nb]),
                      a2_P_s90_low_given_ours_low_blinkflag=pr(s90_low[~nb], our_low[~nb]))
    json.dump(res, open(VAL + "/s90_agreement.json", "w"), indent=1); return res


def kappa(tp, fn, fp, tn):
    n = tp + fn + fp + tn; po = (tp + tn) / n; pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def known_events(R):
    """(c) the 6 known L Scratch blinks of BN_070622 LEFT (clip frames 85, 315, 784, 1086, 1243, 1551; raw g = 48155 + n;
       LASH_MATCH/cotracker) and the 28-s closure at 7:21-7:49 of the second (part-1) file (Valentin)."""
    k = [x for x in R if x.startswith("BN_070622_LEFT")]
    if not k: return {}
    r = R[k[0]]; E = r["events"]; mins = np.array([e["min_f"] for e in E]); out = dict(L_Scratch=[], closure=None)
    for n in (85, 315, 784, 1086, 1243, 1551):
        g = 48155 + n; j = int(np.argmin(np.abs(mins - g))); e = E[j]
        out["L_Scratch"].append(dict(clip_frame=n, raw_frame=g, found_min_frame=e["min_f"], offset_frames=int(e["min_f"] - g), kind=e["kind"],
                                     dur_ms=round(1000 * e["dur_s"]), min_mm=round(e["min_mm"], 2)))
    p1 = r["parts"][1]["first_frame"]; a, b = p1 + int((7 * 60 + 21) * 30), p1 + int((7 * 60 + 49) * 30)
    ov = [e for e in E if e["end_f"] >= a and e["start_f"] <= b]
    out["closure"] = dict(expected_part1_s=[441, 469], events=[dict(kind=e["kind"], start_part1_s=round((e["start_f"] - p1) / 30, 2),
                                                                     end_part1_s=round((e["end_f"] - p1) / 30, 2), closed_s=round(e["closed_s"], 1)) for e in ov])
    json.dump(out, open(VAL + "/known_events.json", "w"), indent=1); return out


def old_detector(R):
    """(d) old LASH_MATCH/fullrec/blinks.json (BN_070622 LEFT, same global frames): what each old event is now"""
    k = [x for x in R if x.startswith("BN_070622_LEFT")]
    if not k: return {}
    r = R[k[0]]; z = np.load(OUT + "/" + k[0] + ".npz"); fl = z["flags"]
    old = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/blinks.json"))["events"]
    E = r["events"]; cat = {}
    for o in old:
        s, e = o["start"], (o["steady"] or o["reopen_end"])
        hit = [x for x in E if x["end_f"] >= s - 2 and x["start_f"] <= e + 2]
        if hit: c = "matched:" + hit[0]["kind"] + (":gaze" if hit[0]["lid_with_gaze"] else "")
        elif (fl[s:e + 1] & 3).any(): c = "now no_image/no_eye"
        elif (fl[s:e + 1] & 8).any(): c = "now constriction"
        else: c = "not an event"
        cat.setdefault(o["kind"] + "->" + c, 0); cat[o["kind"] + "->" + c] += 1
    old_long = [o for o in old if (o["steady"] or o["reopen_end"]) - o["start"] > 30]
    new_not_old = sum(1 for x in E if not any(o["start"] - 2 <= x["min_f"] <= (o["steady"] or o["reopen_end"]) + 2 for o in old))
    out = dict(n_old=len(old), n_new=len(E), categories=cat, old_long_gt_1s=len(old_long), new_events_not_in_old=new_not_old,
               frames=dict((str(g), dict(flags=int(fl[g]), in_event=[x["kind"] for x in E if x["start_f"] <= g <= x["end_f"]])) for g in (41003, 13165)))
    json.dump(out, open(VAL + "/old_detector.json", "w"), indent=1); return out


if __name__ == "__main__":
    R = load_res()
    write_subject_json(R)
    for name, fn in (("rates", rates), ("kinematics", kinematics), ("s90", s90_agreement), ("known", known_events), ("old", old_detector)):
        print("==", name); print(json.dumps(fn(R), indent=0, default=float)[:3000])
