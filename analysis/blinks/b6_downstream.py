"""BLINKS pass 6: how far the OLD blink sources agree with the new events (to judge downstream impact; nothing is re-run).
  (1) ILLUM_BATCH clip flags (blink = no pupil or pupil area < 40 % of the 3-s running median; illum_core.blink_flags) = the
      'blink recovery' covariate of LID_COVARIATE/lidcov_models.py, newborder/, FINALFIX/lidcov_models_fix.py and INJECTION's
      '+ lid + blink' models. Per clip, on the clip's 30 Hz frames mapped to video time with the manifest block
      (video t = label_frame / fps + labchart_s - label_s):
        frac of ILLUM blink frames inside a new event (+-2 frames) / inside no_image|no_eye / inside constriction / none,
        frac of new events (min frame inside the clip) that ILLUM flags within +-2 frames,
        and the time-since-blink covariate's change: median |tsb_old - tsb_new| over the clip's frames.
  (2) LASH_MATCH/fullrec/reopenings.json (selected from the old blinks.json): is there a new event at each reopening?
  (3) calib_pass.py blink labels (analysis/_cache/calib_<part>.npz 'blink' >= 1) = the frames the analysis of record
      (s90_final.py -> FINAL / FINALFIX / LOGGRAD / INJECTION) excludes, and PHYSIO p05/p08 drop. Per recording, per frame:
      calib-flagged & in a new event (+-2 frames), calib-flagged elsewhere (by flag), new-event frames calib leaves in.
Writes BLINKS/validation/downstream.json.  usage: python b6_downstream.py"""
import os, json, glob, csv, numpy as np
B = "D:/Komisaruk_Lab/Iris Study/BLINKS"; OUT = B + "/out"; ILL = "D:/Komisaruk_Lab/Iris Study/ILLUM_BATCH/clips"
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"


def main():
    R = {}
    for f in glob.glob(OUT + "/*.json"):
        r = json.load(open(f)); R.setdefault((r["subject"], r["eye"]), []).append(r)
    rows = []
    for f in sorted(glob.glob(ILL + "/*_meta.json")):
        meta = json.load(open(f)); key = (meta["sub"], meta["eye"])
        if key not in R: continue
        M = json.load(open(os.path.join(MAN, meta["sub"] + ".json")))
        hit = None
        for Rec in M["recordings"]:
            if Rec["eye"] != meta["eye"] or Rec["id"] not in meta["name"]: continue   # the clip name carries the recording id
            for b in Rec["blocks"]:
                if b["name"] == meta["task"] and abs(b["label_s"] - meta["lc0"]) < 1.0 and Rec["id"] in [r["rid"] for r in R[key]]: hit = (Rec, b)
        if hit is None: continue
        Rec, b = hit; r = [x for x in R[key] if x["rid"] == Rec["id"]][0]; z = np.load(OUT + "/" + r["key"] + ".npz"); t = z["t"]; fl = z["flags"]
        with open(f[:-10] + ".csv") as fh:
            rd = csv.reader(fh); h = next(rd); rr = list(rd)
        lc = np.array([float(x[h.index("labchart_s")]) for x in rr]); bl = np.array([int(float(x[h.index("blink")])) for x in rr]) == 1
        tv = b["label_frame"] / Rec["fps"] + (lc - b["label_s"]); j = np.clip(np.searchsorted(t, tv), 0, len(t) - 1)
        inb = np.zeros(len(t), bool)
        E = [e for e in r["events"] if not e["lid_with_gaze"]]
        for e in E: inb[max(0, e["start_f"] - 2):e["end_f"] + 3] = True
        cat = dict(in_new_event=int((bl & inb[j]).sum()), no_image_or_no_eye=int((bl & ~inb[j] & ((fl[j] & 3) > 0)).sum()),
                   constriction=int((bl & ~inb[j] & ((fl[j] & 3) == 0) & ((fl[j] & 8) > 0)).sum()))
        cat["none"] = int(bl.sum()) - sum(cat.values())
        ev_in = [e for e in E if tv[0] <= e["min_s"] <= tv[-1]]
        cov = sum(1 for e in ev_in if bl[np.abs(tv - e["min_s"]) <= 2.5 / 30].any())
        # time-since-blink covariate, old vs new (s), on the clip frames
        def tsb(times):
            times = np.sort(np.asarray(times))
            if len(times) == 0: return np.full(len(tv), np.nan)
            k = np.searchsorted(times, tv, side="right") - 1
            return np.where(k >= 0, tv - times[np.maximum(k, 0)], np.nan)
        old_t = tv[bl]; new_t = np.concatenate([t[e["start_f"]:e["end_f"] + 1] for e in E]) if E else np.array([])
        d = np.abs(tsb(old_t) - tsb(new_t)); rec_old = np.exp(-tsb(old_t) / 1.5); rec_new = np.exp(-tsb(new_t) / 1.5)
        rows.append(dict(clip=os.path.basename(f)[:-10], subject=meta["sub"], eye=meta["eye"], task=meta["task"], n_frames=len(bl),
                         illum_blink_frames=int(bl.sum()), **cat, new_events=len(ev_in), new_events_flagged_by_illum=cov,
                         tsb_absdiff_median_s=round(float(np.nanmedian(d)), 2) if np.isfinite(d).any() else None,
                         recovery_r=round(float(np.corrcoef(np.nan_to_num(rec_old), np.nan_to_num(rec_new))[0, 1]), 3) if len(bl) > 10 and np.nanstd(np.nan_to_num(rec_old)) > 0 and np.nanstd(np.nan_to_num(rec_new)) > 0 else None))
    # (2) reopenings
    reo = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/reopenings.json"))["reopenings"]
    bn = [x for x in R.get(("BN_070622", "LEFT"), [])]
    rr2 = []
    if bn:
        E = bn[0]["events"]
        for o in reo:
            m = o["min"]; h = [e for e in E if e["start_f"] - 2 <= m <= e["end_f"] + 2]
            rr2.append(dict(id=o["id"], min=m, split=o.get("split"), old_depth=round(o["depth"], 3), new=h[0]["kind"] + (":gaze" if h[0]["lid_with_gaze"] else "") if h else None,
                            new_min_mm=round(h[0]["min_mm"], 2) if h else None))
    # (3) calib_pass labels
    CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache"; rr3 = []
    for key, L in R.items():
        for r in L:
            z = np.load(OUT + "/" + r["key"] + ".npz"); fl = z["flags"]; n = len(fl); cb = np.full(n, -1, np.int16)
            for p in r["parts"]:
                c = glob.glob(os.path.join(CAL, "calib_%s_*.npz" % p["file"].replace(" ", "_").replace(".", "_")))
                if not c: continue
                lab = np.load(c[0], allow_pickle=True)["blink"]; a = p["first_frame"]; m = min(len(lab), n - a); cb[a:a + m] = lab[:m]
            if (cb < 0).all(): continue
            inb = np.zeros(n, bool); core = np.zeros(n, bool)
            for e in r["events"]:
                if e["lid_with_gaze"]: continue
                inb[max(0, e["start_f"] - 2):e["end_f"] + 3] = True; core[e["start_f"]:e["end_f"] + 1] = True
            has = cb >= 0; cf = has & (cb >= 1)
            rr3.append(dict(key=r["key"], frames_with_calib=int(has.sum()), calib_flagged=int(cf.sum()), calib_flagged_in_new_event=int((cf & inb).sum()),
                            calib_flagged_dark_or_noeye=int((cf & ~inb & ((fl & 3) > 0)).sum()), calib_flagged_constriction=int((cf & ~inb & ((fl & 3) == 0) & ((fl & 8) > 0)).sum()),
                            calib_flagged_open=int((cf & ~inb & (fl == 0)).sum()), new_event_frames=int((core & has).sum()),
                            new_event_frames_not_calib_flagged=int((core & has & ~cf).sum())))
    json.dump(dict(illum_clips=rows, reopenings=rr2, calib_pass=rr3), open(B + "/validation/downstream.json", "w"), indent=1)
    # summary
    if rows:
        tot = {k: sum(r[k] for r in rows) for k in ("illum_blink_frames", "in_new_event", "no_image_or_no_eye", "constriction", "none", "new_events", "new_events_flagged_by_illum")}
        print("ILLUM clips", len(rows), tot)
        for cond in ("R Pupil", "L Pupil"):
            s = [r for r in rows if r["task"] == cond]
            if s: print(cond, {k: sum(r[k] for r in s) for k in ("illum_blink_frames", "in_new_event", "no_image_or_no_eye", "constriction", "none", "new_events", "new_events_flagged_by_illum")})
    if rr3:
        tot = {k: sum(r[k] for r in rr3) for k in rr3[0] if k != "key"}; print("calib_pass", tot)
    print("reopenings", len(rr2), {k: sum(1 for x in rr2 if (x["new"] or "none").split(":")[0] == k) for k in ("full", "partial", "long", "none")}, "gaze", sum(1 for x in rr2 if x["new"] and "gaze" in x["new"]))


if __name__ == "__main__":
    main()
