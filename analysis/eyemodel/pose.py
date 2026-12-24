"""Per-frame eye pose for movement tracking (Plan 2, Task 6 brought forward; Valentin 2026-12-20).

For a subject's task block (L Scratch, R Nipple; LEFT eye) over the onset window stim_on-15 s .. stim_on+10 s, every
video frame of the source Cloner part (read sequentially with ffmpeg, like the final batch s90):
  1. analyze() with the final-batch settings (margin lid, glare ray rule, stuck pixels; lower lid off) -> pupil outline;
  2. the calibrated limbus centre (calib v6: pooled fit + eye shift) or, where there is none, the pupil centre
     (src_pupil = 1, flagged), and the main corneal glints (inside the limbus);
  3. a PER-SUBJECT rig fit (the goggle-fixed LED directions; camera distance at the thin-lens 78 mm, scale from the
     subject's limbus) on that subject's own frames, then the per-frame pose -> gaze (eye ROTATION, deg) and the eye
     centre's frame pixel (goggle/head SLIP relative to the camera), by pccr.py (the numpy mirror of the C# RigFit /
     frame_states, so thousands of frames need not queue on the shared render server). Gaze never comes from the
     pupil shape.
  4. the pose-corrected outline: every valid edge point back-projected (camera ray) onto the apparent pupil plane
     (through the pupil centre at depth IrisZ along the gaze, normal = gaze) and expressed in the eye's own axes
     (e1 ~ image right, e2 ~ image down at gaze 0) -> 360-angle radius profile, in px-equivalent at gaze 0
     (x px_per_mm of the pupil plane) and in mm. The predicted outline of a circular pupil at that pose is the
     foreshortened ellipse stored per frame.
Writes PLAN2/pose/<subject>_<cond>.npz: x (LabChart time), R (pose-corrected profiles, px-equivalent), R_mm, R_meas
(the measured profiles, as the batch), gaze_h, gaze_v, slip_x, slip_y (px, relative to the median over the rest
window), eye_u, eye_v, n_glints, src_pupil, rms_px, ell (cx, cy, a, b, angle of the predicted circle), meta (json).

Measurements are cached per block in PLAN2/pose/meas/ (the slow part: analyze() on every frame), so the pose solve can
be redone. Approximations (flagged in meta): camera distance = the thin-lens 78 mm for every subject (glints do not
identify it), the camera scale from the subject's own limbus radius; the back-projection ignores corneal refraction
(apparent pupil plane); CL and frames without a calibrated limbus use the pupil centre.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import glints as G
from . import pccr as PC
from . import sessions as S

MAN = Path("C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests")
RAW = Path("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW")
OUT = S.PLAN2 / "pose"
SUBJECTS = ["BN_070622", "BN_071622", "CL_06012022", "DB_070922", "KC_070222", "LU_070622", "ML_070222", "NS_071322", "WT_05182022"]
CONDS = {"L Scratch": "L_Scratch", "R Nipple": "R_Nipple"}
P = dict(dark_off=25, glint_th=200, glare_pad=28, lid_mode="margin", flatten=False, boundary="gradient", spike_px=6.0,
         lid_band=6.0, min_conf=0.55, center="detector", limbus=False)
MISS = -1e9
LIMBUS_Z, IRIS_Z, LIMBUS_R = 10.4526, 9.75, 5.9          # EyeOptics.LeGrand (C#): LimbusZ, IrisZ (apex 13.15 - 3.4)


def _san(s):
    return "".join(c if c.isalnum() else "_" for c in s)


def calib_for(fname):
    c = glob.glob(str(S.CACHE / ("calib_" + _san(fname) + "_*.npz")))
    if not c:
        return None
    z = np.load(c[0])
    out = dict(blink=z["blink"] if "blink" in z.files else None)
    D = np.vstack([np.asarray(z[k]).reshape(-1, 2) for k in ("hot", "dead") if k in z.files]).astype(int) if any(
        k in z.files for k in ("hot", "dead")) else np.zeros((0, 2), int)
    out["defects"] = D if len(D) else None
    if "limbus_x" in z.files:
        import calib_pass as cp
        X, Y, RR = z["limbus_x"].copy(), z["limbus_y"].copy(), z["limbus_R"].copy()
        T = z["limbus_segments"]
        good, Rrec = cp.limbus_good_segments(T)
        for row, gd in zip(T, good):
            if not gd:
                a_, b_ = int(row[1]), int(row[2]) + 1
                X[a_:b_] = np.nan; Y[a_:b_] = np.nan; RR[a_:b_] = np.nan
        out.update(lx=X, ly=Y, lR=RR, Rrec=Rrec)
    return out


def load_rig(session="BN_070622_LEFT"):
    return json.loads((S.PLAN2 / session / "rig_fit.json").read_text())


def frames_for_block(sub, block_name, pre=15.0, post=10.0):
    """yield (labchart_t, part_frame, part_file, gray) for every video frame of the window."""
    M = json.load(open(MAN / (sub + ".json")))
    for R in M["recordings"]:
        if R["eye"] != "LEFT" or not R["blocks"]:
            continue
        fps = R["fps"]
        for b in R["blocks"]:
            if b["name"] != block_name or not b["on_video"]:
                continue
            on = b["stim_on_s"] if b["stim_on_s"] is not None else b["label_s"] + 3
            x0, x1 = on - pre, on + post
            v0, v1 = b["label_frame"] / fps + (x0 - b["label_s"]), b["label_frame"] / fps + (x1 - b["label_s"])
            for p in R["parts"]:
                a, e = max(v0, p["first_frame"] / fps), min(v1, (p["first_frame"] + p["frames"]) / fps)
                if e <= a:
                    continue
                f = RAW / sub / p["file"]
                W = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width",
                                        "-of", "csv=p=0", str(f)], capture_output=True, text=True).stdout.split()[0])
                pr = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", "%.6f" % (a - p["first_frame"] / fps), "-t", "%.6f" % (e - a),
                                       "-i", str(f), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
                k = 0
                # 2026-12-23 (FINALFIX/RIGHT_EYE_FIX.md): cache index = decoded index (first frame with PTS >= ss) + k;
                # round(t*fps) was 4-16 frames late on the RIGHT REC files (PTS skips), 1 early on half-frame LEFT seeks.
                sys.path.insert(0, str(S.HERE)) if str(S.HERE) not in sys.path else None
                import frametime as _ft
                i0 = _ft.first_index_at(_ft.pts_list(str(f), p["frames"]), float("%.6f" % (a - p["first_frame"] / fps)))
                while True:
                    buf = pr.stdout.read(W * 1080)
                    if len(buf) < W * 1080:
                        break
                    g = np.frombuffer(buf, np.uint8).reshape(1080, W).copy()
                    t = a + k / fps; fr = i0 + k; k += 1
                    yield b["label_s"] + (t - b["label_frame"] / fps), fr, p["file"], g, on
                pr.wait()
            return


def eye_axes(gx, gy):
    a, b = np.radians(gx), np.radians(gy)
    e3 = np.array([np.cos(b) * np.sin(a), np.sin(b), -np.cos(b) * np.cos(a)])         # gaze (toward the camera)
    def proj(v):
        v = v - (v @ e3) * e3
        return v / np.linalg.norm(v)
    e1 = proj(np.array([-1.0, 0, 0]))                                                   # image right at gaze 0 (mirror)
    e2 = np.cross(e3, e1); e2 = e2 if e2 @ np.array([0, -1.0, 0]) > 0 else -e2       # image down at gaze 0
    return e1, e2, e3


def backproject(pts, gx, gy, eu, ev, fpx, D):
    """frame points -> (n, 2) mm coordinates in the apparent pupil plane, eye axes."""
    e1, e2, e3 = eye_axes(gx, gy)
    C = e3 * IRIS_Z
    o = np.array([0.0, 0.0, -D])
    d = np.c_[-(pts[:, 0] - eu) / fpx, -(pts[:, 1] - ev) / fpx, np.ones(len(pts))]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = ((C - o) @ e3) / (d @ e3)
    Pp = o + t[:, None] * d - C
    return np.c_[Pp @ e1, Pp @ e2]


def predicted_ellipse(gx, gy, eu, ev, fpx, D, r_mm):
    """the image ellipse of a circle of radius r_mm in the pupil plane at this pose: (cx, cy, a, b, angle deg)."""
    import cv2
    e1, e2, e3 = eye_axes(gx, gy)
    C = e3 * IRIS_Z
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    P3 = C + r_mm * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    z = P3[:, 2] + D
    uv = np.c_[eu - fpx * P3[:, 0] / z, ev - fpx * P3[:, 1] / z].astype(np.float32)
    (cx, cy), (A, B), ang = cv2.fitEllipse(uv)
    return cx, cy, A / 2, B / 2, ang



MEAS = OUT / "meas"


def measure_block(sub, block_name, out_dir=MEAS):
    """the slow part: analyze() + limbus + glints on every frame of the window -> meas npz (or None)."""
    sys.path.insert(0, str(S.HERE))
    import iris_inspect_qt as IQ
    from pupil_detectors import Detector2D
    det = Detector2D(properties={"pupil_size_min": 20, "pupil_size_max": 250}); prev = None
    cal_cache = {}
    X, ON, OK, BL, CX, CY, RR, PTS, MISS, PROF, LIM, GN, GT, RREC = ([] for _ in range(14))
    for x, fr, fname, g, on in frames_for_block(sub, block_name):
        if fname not in cal_cache:
            cal_cache[fname] = calib_for(fname) or {}
        cal = cal_cache[fname]
        bl = cal.get("blink")
        isb = bool(bl is not None and 0 <= fr < len(bl) and bl[fr] >= 1)
        o = IQ.analyze(g, det, **P, prev_el=prev, defects=cal.get("defects"), defect_pad=6, lower="off")
        if o.get("ok") and o.get("ellipse") is not None:
            prev = o["ellipse"]
        ok = bool(o.get("ok")) and not isb
        X.append(x); ON.append(on); OK.append(ok); BL.append(isb)
        lim = (np.nan, np.nan, np.nan); gn = gt = (np.nan, np.nan)
        pts = np.full((360, 2), np.nan); miss = np.ones(360, bool); prof = np.full(360, np.nan)
        if ok:
            if "lx" in cal and 0 <= fr < len(cal["lx"]) and np.isfinite(cal["lx"][fr]):
                lim = (float(cal["lx"][fr]), float(cal["ly"][fr]), float(cal["lR"][fr]))
            G_ = G.detect_glints(g, o["cx"], o["cy"], o["Rr"], glint_th=200, eye="LEFT",
                                 limbus=lim if np.isfinite(lim[0]) else None)
            gn = (G_["nasal"]["u"], G_["nasal"]["v"]) if G_["nasal"] else gn
            gt = (G_["temporal"]["u"], G_["temporal"]["v"]) if G_["temporal"] else gt
            m = min(360, len(o["pts"])); pts[:m] = o["pts"][:m]; miss[:m] = o["miss"][:m]; prof = o["prof"]
        CX.append(o.get("cx", np.nan) if ok else np.nan); CY.append(o.get("cy", np.nan) if ok else np.nan)
        RR.append(o.get("Rr", np.nan) if ok else np.nan); PTS.append(pts); MISS.append(miss); PROF.append(prof)
        LIM.append(lim); GN.append(gn); GT.append(gt); RREC.append(cal.get("Rrec", np.nan) or np.nan)
    if not X:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{sub}_{CONDS[block_name]}.npz"
    np.savez_compressed(p, x=np.array(X), stim_on=ON[0], ok=np.array(OK), blink=np.array(BL), cx=np.array(CX), cy=np.array(CY),
                        Rr=np.array(RR), pts=np.array(PTS, np.float32), miss=np.array(MISS), prof=np.array(PROF, np.float32),
                        lim=np.array(LIM), gn=np.array(GN), gt=np.array(GT), Rrec=np.array(RREC, float))
    return p


def solve_subject(sub, meas_dir=MEAS, out_dir=OUT, D=86.0, n_fit=40, per_window=True):
    """rig fit (LED directions) on the subject's own frames, then the per-frame pose and the pose-corrected profiles.
    per_window: one rig per condition window (a fit over both windows of DB left a median glint error of 8.9 px vs
    1.8 px per window: the goggles sit differently between the blocks, e.g. a re-seat or a depth slip)."""
    if per_window:
        outs = []
        for c in CONDS.values():
            if (meas_dir / f"{sub}_{c}.npz").exists():
                outs += _solve(sub, {c: np.load(meas_dir / f"{sub}_{c}.npz")}, out_dir, D, n_fit)
        return outs
    Z = {c: np.load(meas_dir / f"{sub}_{c}.npz") for c in CONDS.values() if (meas_dir / f"{sub}_{c}.npz").exists()}
    return _solve(sub, Z, out_dir, D, n_fit) if Z else []


def _solve(sub, Z, out_dir, D, n_fit):
    sys.path.insert(0, str(S.HERE))
    import iris_inspect_qt as IQ
    def obs(z):
        ok = z["ok"]; lim = z["lim"]; has_l = np.isfinite(lim[:, 0])
        c = np.where(has_l[:, None], lim[:, :2], np.c_[z["cx"], z["cy"]])
        # the rim LEDs sit at eye level: a "main glint" far above/below the pupil centre is another reflection
        # (DB R Nipple: a blob up-left taken as the temporal glint)
        far = lambda g: np.abs(g[:, 1] - z["cy"]) > G.MAX_DV * z["Rr"]
        gn = np.where(far(z["gn"])[:, None], np.nan, z["gn"]); gt = np.where(far(z["gt"])[:, None], np.nan, z["gt"])
        return ok, c, gn, gt, (~has_l).astype(int)
    # R_limbus: the calibrated limbus radius (frames), else the recording's, else (CL) the override
    Rl = np.concatenate([z["lim"][z["ok"], 2] for z in Z.values()]); Rl = Rl[np.isfinite(Rl)]
    Rrec = np.concatenate([z["Rrec"] for z in Z.values()]); Rrec = Rrec[np.isfinite(Rrec)]
    if len(Rl):
        R_limbus, R_src = float(np.median(Rl)), "calibrated limbus (frames)"
    elif sub.startswith("CL_"):
        R_limbus, R_src = 415.0, "CL: calib QC-good segments of part _1 (approximate)"
    elif len(Rrec):
        R_limbus, R_src = float(np.median(Rrec)), "calibration record radius (no QC-good frames; approximate)"
    else:
        R_limbus, R_src = 392.0, "BN value (no limbus for this subject; approximate)"
    # rig fit sample: frames with both glints, spread over both conditions
    C, GN_, GT_, SP = [], [], [], []
    for z in Z.values():
        ok, c, gn, gt, sp = obs(z)
        sel = np.where(ok & np.isfinite(gn[:, 0]) & np.isfinite(gt[:, 0]) & np.isfinite(c[:, 0]))[0]
        sel = sel[np.linspace(0, len(sel) - 1, min(len(sel), n_fit // len(Z))).astype(int)] if len(sel) else sel
        C.append(c[sel]); GN_.append(gn[sel]); GT_.append(gt[sel]); SP.append(sp[sel])
    C, GN_, GT_, SP = (np.concatenate(a) for a in (C, GN_, GT_, SP))
    one_glint = False
    if len(C) < 10:
        # too few frames with both glints (CL: the temporal glint is mostly absent): fit on frames with the nasal
        # glint only; the temporal LED keeps its prior direction (flagged)
        C, GN_, GT_, SP = [], [], [], []
        for z in Z.values():
            ok, c, gn, gt, sp = obs(z)
            sel = np.where(ok & np.isfinite(gn[:, 0]) & np.isfinite(c[:, 0]))[0]
            sel = sel[np.linspace(0, len(sel) - 1, min(len(sel), n_fit // len(Z))).astype(int)] if len(sel) else sel
            C.append(c[sel]); GN_.append(gn[sel]); GT_.append(np.full((len(sel), 2), np.nan)); SP.append(sp[sel])
        C, GN_, GT_, SP = (np.concatenate(a) for a in (C, GN_, GT_, SP))
        one_glint = True
        if len(C) < 10:
            raise RuntimeError(f"{sub}: only {len(C)} frames with a glint for the rig fit")
    rig = PC.fit_rig(C, GN_, GT_, SP, R_limbus, D=D)
    outs = []
    for cond, z in Z.items():
        ok, c, gn, gt, sp = obs(z)
        n = len(ok); idx = np.where(ok & np.isfinite(c[:, 0]))[0]
        Pz, rms = PC.pose(c[idx], gn[idx], gt[idx], sp[idx], rig["LN"], rig["LT"], D, rig["fpx"])
        nan = lambda: np.full(n, np.nan)
        gh, gv, eu, ev, rr = nan(), nan(), nan(), nan(), nan()
        gh[idx], gv[idx], eu[idx], ev[idx] = Pz.T; rr[idx] = rms
        ng = (np.isfinite(gn[:, 0]).astype(int) + np.isfinite(gt[:, 0]).astype(int)); ng[~ok] = 0
        R = np.full((n, 360), np.nan); Rmm = R.copy(); ell = np.full((n, 5), np.nan)
        ppm = rig["fpx"] / (D - IRIS_Z)
        for i in idx:
            pts = z["pts"][i].astype(float); miss = z["miss"][i] | ~np.isfinite(pts[:, 0])
            if (~miss).sum() < 30:
                continue
            q = backproject(np.nan_to_num(pts), gh[i], gv[i], eu[i], ev[i], rig["fpx"], D)
            cc = np.median(q[~miss], axis=0); qq = q - cc
            prof = IQ.radius_profile(np.degrees(np.arctan2(qq[:, 1], qq[:, 0])) % 360, np.hypot(qq[:, 0], qq[:, 1]), miss)
            Rmm[i] = prof; R[i] = prof * ppm
            if np.isfinite(prof).any():
                ell[i] = predicted_ellipse(gh[i], gv[i], eu[i], ev[i], rig["fpx"], D, float(np.nanmean(prof)))
        x = z["x"]; on = float(z["stim_on"])
        rest = (x >= on - 15) & (x < on - 1) & np.isfinite(eu)
        slip_x = eu - (np.nanmedian(eu[rest]) if rest.any() else np.nanmedian(eu))
        slip_y = ev - (np.nanmedian(ev[rest]) if rest.any() else np.nanmedian(ev))
        meta = dict(subject=sub, condition=cond, stim_on=on, fPx=rig["fpx"], distMm=D, R_limbus_px=R_limbus, R_limbus_src=R_src,
                    px_per_mm_pupil_plane=ppm, led_az_el_deg=[float(v) for v in rig["led"]], rig_fit_frames=int(len(C)),
                    rig_fit_median_px=rig["median_px"], rig_fit_p90_px=rig["p90_px"], rig_fit_rejected=rig["rejected"],
                    pose_median_rms_px=float(np.nanmedian(rr)),
                    rig_scope="per condition window" if len(Z) == 1 else "per subject (both windows)",
                    approximations=["camera distance = 86 mm prior (goggle photos: lens ~48 mm lateral, plate 38 mm at 45 deg; not identifiable from glints); scale from the limbus radius (%s)" % R_src,
                                    "LED directions fitted per subject on its own frames; gauge: mean gaze over the fit frames = 0 (absolute gaze unknown)",
                                    "back-projection on the apparent pupil plane (no corneal refraction)",
                                    "frames without a calibrated limbus use the pupil centre (src_pupil = 1)"] +
                                   (["rig fitted on the NASAL glint only (too few frames with both glints): the temporal LED keeps its prior direction"] if one_glint else []),
                    frames=int(n), valid=int(len(idx)), analyze=P)
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{sub}_{cond}.npz"
        np.savez_compressed(p, x=x, R=R, R_mm=Rmm, R_meas=z["prof"], gaze_h=gh, gaze_v=gv, slip_x=slip_x, slip_y=slip_y,
                            eye_u=eu, eye_v=ev, n_glints=ng, src_pupil=sp, rms_px=rr, ell=ell, stim_on=on, meta=json.dumps(meta))
        outs.append(p)
    return outs


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "all"
    if args and args[0] in ("measure", "solve", "all"):
        mode, args = args[0], args[1:]
    for s in args or SUBJECTS:
        if mode in ("measure", "all"):
            for cond in CONDS:
                if (MEAS / f"{s}_{CONDS[cond]}.npz").exists():
                    print(s, cond, "measured already", flush=True); continue
                try:
                    print(s, cond, measure_block(s, cond), flush=True)
                except Exception as e:
                    import traceback; traceback.print_exc(); print(s, cond, "MEASURE FAILED", e, flush=True)
        if mode in ("solve", "all"):
            try:
                print(s, solve_subject(s), flush=True)
            except Exception as e:
                import traceback; traceback.print_exc(); print(s, "SOLVE FAILED", e, flush=True)
