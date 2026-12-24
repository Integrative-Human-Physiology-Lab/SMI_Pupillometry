"""BLINKS pass 3: blinks from the eye-openness signal (b2_signals.py) with the Nystrom et al. (2024) algorithm (nystrom2024.py),
then classification and the separate flags.

Per recording (cache key):
  1. px/mm = calibrated limbus radius (analysis/_cache/calib_<part>.npz, median over the recording's parts) / 5.855 mm
     (HVID 11.71 mm, Rufer et al. 2005, EYE_ANATOMY_REFERENCE/SUMMARY.md). Fallback 391 px (the same goggles/camera).
  2. Nystrom detection on each valid segment (EO not NaN after the 40 ms gap fill), with ONE T_vel per recording.
  3. Per event, from the raw EO between onset and offset:
       min (time of minimum EO), depth = 1 - EO_min / EO_onset (fraction of the opening closed),
       closed_s = time with EO <= 2 mm (the authors' Settings.full_blink_max_opening = 2 mm, 'full vs partial'),
       closing_s = onset -> first minimum, opening_s = last minimum -> offset, peak closing / opening velocity (mm/s),
       pupil_vis = visible pupil area at the minimum / pupil area just before onset.
     kind = 'long'    closed_s > 1 s (voluntary closure or eyes closed; the task's definition)
            'full'    EO_min <= 2 mm (lids meet within 2 mm, Nystrom Settings)
            'partial' otherwise
     lid_with_gaze = partial event whose pupil stays visible (pupil_vis >= 0.8) while the pupil top moves down with the lid by
            >= 50 % of the lid descent: a lid movement that follows a downward eye movement (Nystrom 2024 Discussion: EO
            alone cannot separate a vertical saccade from a blink). Reported, not counted as a blink.
  4. Separate episodes (NOT blinks): no_image (camera dark), no_eye (eye not in view: goggle off / re-seat), constriction
     (pupil with the lid clear of it, EO >= 0.9 fully-open: 0.5-s median area < 0.8 x the median of the previous 10 s AND
     height and width each < 0.92 x theirs, for >= 1 s; the light reflex; one-axis shrink = gaze foreshortening, excluded),
     each with start / end / extreme.
Writes BLINKS/out/<key>.npz (per frame) and returns a dict for the per-subject JSON (b4_collect.py).
usage: python b3_detect.py <cache key>"""
import sys, os, json, glob, numpy as np
from scipy.ndimage import median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nystrom2024 as NY
SIG = "D:/Komisaruk_Lab/Iris Study/BLINKS/signals"; OUT = "D:/Komisaruk_Lab/Iris Study/BLINKS/out"
CACHE = "D:/Komisaruk_Lab/Iris Study/BLINKS/cache"; CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache"
HVID_R_MM = 11.71 / 2; FULL_MM = 2.0; LONG_S = 1.0


def san(f):
    return f.replace(" ", "_").replace(".", "_")


def px_per_mm(meta):
    R = []
    for p in meta["parts"]:
        for f in glob.glob(os.path.join(CAL, "calib_%s_*.npz" % san(p["file"]))):
            z = np.load(f, allow_pickle=True)
            if "limbus_R" in z.files:
                r = z["limbus_R"]; r = r[np.isfinite(r)]
                if len(r) > 100 and 300 < np.median(r) < 460: R.append(float(np.median(r)))
    r = float(np.median(R)) if R else 391.0
    return r / HVID_R_MM, r, ("calib limbus_R, %d parts" % len(R)) if R else "fallback 391 px"


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def detect(key):
    z = np.load(os.path.join(SIG, key + ".npz"), allow_pickle=True); meta = json.load(open(os.path.join(CACHE, key, "meta.json")))
    t = z["t"]; fps = float(z["fps"]); EO = z["EO"].astype(float); PU = z["pupil"]; n = len(t); tms = (t - t[0]) * 1000.0
    ppm, Rl, ppm_src = px_per_mm(meta)
    # valid segments after the 40 ms gap fill
    eo_f = NY.interpolate_nans(tms, EO, gap_dur=40); good = np.isfinite(eo_f)
    # one T_vel per recording (C3 floor inside)
    v_all = np.full(n, np.nan)
    for a, b in runs(good):
        if b - a >= 3:
            v_all[a:b] = np.gradient(eo_f[a:b]) * fps                      # = 3-point SG derivative (C1)
    from scipy import stats
    T_vel = max(3 * stats.median_abs_deviation(v_all, nan_policy="omit"), 8.0 * fps)
    fully = median_filter(np.nan_to_num(eo_f, nan=np.nanmedian(eo_f)), NY.nearest_odd_integer(60 * fps), mode="nearest")
    rows = []
    for a, b in runs(good):
        if b - a < fps: continue
        bp, _, _, _ = NY.blink_detector_eo(tms[a:b], eo_f[a:b], fps, ppm, T_vel=T_vel)
        rows += bp
    ev = []
    for r in rows:
        on = int(np.searchsorted(tms, r[0])); off = int(np.searchsorted(tms, r[1])); off = max(off, on + 1)
        seg = eo_f[on:off + 1]
        if not np.isfinite(seg).any(): continue
        mn_v = np.nanmin(seg); imn = on + int(np.nanargmin(seg)); ilast = on + len(seg) - 1 - int(np.nanargmin(seg[::-1]))
        eo_on = eo_f[on] if np.isfinite(eo_f[on]) else np.nanmax(seg)
        closed = seg <= FULL_MM * ppm; closed_s = float(closed.sum() / fps)
        pre = PU[max(0, on - int(0.3 * fps)):on, 0]; pre_a = float(np.median(pre)) if len(pre) else np.nan
        pv = float(PU[imn, 0] / pre_a) if pre_a and pre_a > 0 else np.nan
        # lid-with-gaze test: pupil top shift vs lid descent (both full px)
        lid_desc = eo_on - mn_v
        ptop0 = np.nanmedian(PU[max(0, on - int(0.3 * fps)):on, 3]) if on > 0 else np.nan
        ptop1 = PU[imn, 3]
        gaze = bool(np.isfinite(pv) and pv >= 0.8 and np.isfinite(ptop0) and np.isfinite(ptop1) and lid_desc > 0 and 8 * (ptop1 - ptop0) >= 0.5 * lid_desc)
        kind = "long" if closed_s > LONG_S else ("full" if mn_v <= FULL_MM * ppm else "partial")
        ev.append(dict(start_s=float(t[on]), end_s=float(t[off]), min_s=float(t[imn]), start_f=on, end_f=off, min_f=imn, kind=kind,
                       depth=float(np.clip(1 - mn_v / eo_on, 0, 1)) if eo_on > 0 else np.nan,
                       min_mm=float(mn_v / ppm), onset_mm=float(eo_on / ppm), fully_open_mm=float(fully[imn] / ppm),
                       dur_s=float(t[off] - t[on]), closed_s=closed_s, closing_s=float(t[imn] - t[on]), opening_s=float(t[off] - t[ilast]),
                       peak_close_mm_s=float(-r[10] / ppm), peak_open_mm_s=float(r[9] / ppm),
                       close_amp_mm=float(r[12] / ppm), open_amp_mm=float(r[11] / ppm), pupil_vis=pv, lid_with_gaze=gaze))
    # ---- separate episodes ----
    dark, noeye = z["dark"], z["noeye"]
    ep_dark = [dict(start_s=float(t[a]), end_s=float(t[b - 1]), start_f=int(a), end_f=int(b - 1)) for a, b in runs(dark)]
    ep_noeye = [dict(start_s=float(t[a]), end_s=float(t[b - 1]), start_f=int(a), end_f=int(b - 1)) for a, b in runs(noeye)]
    # constriction = the pupil shrinks in BOTH axes (height and width); a gaze turn foreshortens only one axis (BN f31198-31265,
    # eye turned far right: area -50 % with the height unchanged)
    okp = (eo_f >= 0.9 * fully) & (PU[:, 0] > 0)
    def rel(x):
        X = np.where(okp, x, np.nan); Xm = median_filter(np.nan_to_num(X, nan=0), int(0.5 * fps) | 1, mode="nearest"); Xm[~np.isfinite(X)] = np.nan
        w10 = int(10 * fps); step = max(1, int(0.25 * fps)); idx = np.arange(w10, n, step)
        rv = np.array([np.nanmedian(Xm[i - w10:i]) if np.isfinite(Xm[i - w10:i]).sum() > fps else np.nan for i in idx])
        ref = np.interp(np.arange(n), idx, rv, left=np.nan, right=np.nan) if len(idx) else np.full(n, np.nan)
        return Xm / ref
    ratio = rel(PU[:, 0]); rh = rel(PU[:, 4] - PU[:, 3]); rw = rel(PU[:, 6])
    con = (np.nan_to_num(ratio, nan=1) < 0.8) & (np.nan_to_num(rh, nan=1) < 0.92) & (np.nan_to_num(rw, nan=1) < 0.92)
    ep_con = []
    for a, b in runs(con):
        if (t[b - 1] - t[a]) >= 1.0:
            ep_con.append(dict(start_s=float(t[a]), end_s=float(t[b - 1]), start_f=int(a), end_f=int(b - 1), min_ratio=float(np.nanmin(ratio[a:b]))))
    # ---- per-frame flags: 1 dark, 2 no_eye, 4 in blink event, 8 constriction ----
    flags = np.zeros(n, np.uint8); flags[dark] |= 1; flags[noeye] |= 2
    for e in ev: flags[e["start_f"]:e["end_f"] + 1] |= 4
    for e in ep_con: flags[e["start_f"]:e["end_f"] + 1] |= 8
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, key + ".npz"), t=t, openness_px=EO.astype(np.float32), openness_mm=(EO / ppm).astype(np.float32),
                        openness_rel=(EO / fully).astype(np.float32), flags=flags, velocity_px_s=v_all.astype(np.float32))
    res = dict(key=key, rid=meta["rid"], subject=meta["subject"], eye=meta["eye"], fps=fps, n_frames=n, duration_s=float(t[-1] - t[0]),
               parts=meta["parts"], px_per_mm=ppm, limbus_R_px=Rl, px_per_mm_source=ppm_src, open_aperture_mm=float(z["A_open_px"] / ppm),
               y_open_source=str(z["y_open_src"]), T_vel_mm_s=float(T_vel / ppm), valid_s=float(np.isfinite(eo_f).sum() / fps),
               events=ev, no_image=ep_dark, no_eye=ep_noeye, constriction=ep_con)
    print(key, "events", len(ev), {k: sum(e["kind"] == k for e in ev) for k in ("full", "partial", "long")}, "lid_with_gaze", sum(e["lid_with_gaze"] for e in ev),
          "| constriction", len(ep_con), "no_image", len(ep_dark), "no_eye", len(ep_noeye), "| px/mm %.1f (%s), T_vel %.1f mm/s" % (ppm, ppm_src, T_vel / ppm), flush=True)
    json.dump(res, open(os.path.join(OUT, key + ".json"), "w"), indent=0, default=float)
    return res


if __name__ == "__main__":
    detect(sys.argv[1])
