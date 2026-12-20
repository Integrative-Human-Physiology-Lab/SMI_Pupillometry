"""Per-frame eye pose for movement tracking (Plan 2, Task 6 brought forward; Valentin 2026-12-20).

For a subject's task block (L Scratch, R Nipple; LEFT eye) over the onset window stim_on-15 s .. stim_on+10 s, every
video frame of the source Cloner part (read sequentially with ffmpeg, like the final batch s90):
  1. analyze() with the final-batch settings (margin lid, glare ray rule, stuck pixels; lower lid off) -> pupil outline;
  2. the calibrated limbus centre (calib v6: pooled fit + eye shift) or, where there is none, the pupil centre
     (src_pupil = 1, flagged), and the main corneal glints (inside the limbus);
  3. the Unity job frame_states with the session's fitted rig (camera + goggle-fixed LEDs) -> gaze (eye ROTATION, deg)
     and the eye centre's frame pixel (goggle/head SLIP relative to the camera). Gaze never comes from the pupil shape.
  4. the pose-corrected outline: every valid edge point back-projected (camera ray) onto the apparent pupil plane
     (through the pupil centre at depth IrisZ along the gaze, normal = gaze) and expressed in the eye's own axes
     (e1 ~ image right, e2 ~ image down at gaze 0) -> 360-angle radius profile, in px-equivalent at gaze 0
     (x px_per_mm of the pupil plane) and in mm. The predicted outline of a circular pupil at that pose is the
     foreshortened ellipse stored per frame.
Writes PLAN2/pose/<subject>_<cond>.npz: x (LabChart time), R (pose-corrected profiles, px-equivalent), R_mm, R_meas
(the measured profiles, as the batch), gaze_h, gaze_v, slip_x, slip_y (px, relative to the median over the rest
window), eye_u, eye_v, n_glints, src_pupil, rms_px, ell (cx, cy, a, b, angle of the predicted circle), meta (json).

Approximations (flagged in meta): the rig (LED directions, camera distance) is the BN_070622 pilot fit for every
subject, the camera scale per subject from its own limbus radius; the back-projection ignores corneal refraction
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
from . import server_client as SC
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
                while True:
                    buf = pr.stdout.read(W * 1080)
                    if len(buf) < W * 1080:
                        break
                    g = np.frombuffer(buf, np.uint8).reshape(1080, W).copy()
                    t = a + k / fps; k += 1
                    fr = int(round((t - p["first_frame"] / fps) * fps))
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


def run_block(sub, block_name, rig=None, out_dir=OUT):
    sys.path.insert(0, str(S.HERE))
    import iris_inspect_qt as IQ
    from pupil_detectors import Detector2D
    rig = rig or load_rig()
    det = Detector2D(properties={"pupil_size_min": 20, "pupil_size_max": 250}); prev = None
    rows = []; cal_cache = {}
    for x, fr, fname, g, on in frames_for_block(sub, block_name):
        if fname not in cal_cache:
            cal_cache[fname] = calib_for(fname) or {}
        cal = cal_cache[fname]
        bl = cal.get("blink")
        isb = bl is not None and 0 <= fr < len(bl) and bl[fr] >= 1
        o = IQ.analyze(g, det, **P, prev_el=prev, defects=cal.get("defects"), defect_pad=6, lower="off")
        if o.get("ok") and o.get("ellipse") is not None:
            prev = o["ellipse"]
        row = dict(x=x, on=on, blink=isb, ok=bool(o.get("ok")) and not isb)
        if row["ok"]:
            lim = None
            if "lx" in cal and 0 <= fr < len(cal["lx"]) and np.isfinite(cal["lx"][fr]):
                lim = (float(cal["lx"][fr]), float(cal["ly"][fr]), float(cal["lR"][fr]))
            gl = G.detect_glints(g, o["cx"], o["cy"], o["Rr"], glint_th=200, eye="LEFT", limbus=lim)
            row.update(cx=o["cx"], cy=o["cy"], Rr=o["Rr"], pts=o["pts"], miss=o["miss"], prof=o["prof"], lim=lim,
                       gn=gl["nasal"], gt=gl["temporal"], Rrec=cal.get("Rrec"))
        rows.append(row)
    if not rows:
        return None
    # the session camera for this subject: the pilot D, the subject's own limbus scale
    Rl = [r["lim"][2] for r in rows if r["ok"] and r["lim"] is not None]
    Rrec = next((r["Rrec"] for r in rows if r.get("Rrec")), None)
    R_limbus = float(np.median(Rl)) if Rl else (float(Rrec) if Rrec and np.isfinite(Rrec) else float(rig["R_limbus_px"]))
    D = float(rig["cam"]["distMm"]); fpx = R_limbus * (D - LIMBUS_Z) / LIMBUS_R
    led = {l["name"]: [l["x"], l["y"], l["z"]] for l in rig["leds"]}
    ok = [i for i, r in enumerate(rows) if r["ok"]]
    def col(f):
        return [f(rows[i]) for i in ok]
    pay = dict(cu=col(lambda r: r["lim"][0] if r["lim"] else r["cx"]), cv=col(lambda r: r["lim"][1] if r["lim"] else r["cy"]),
               src_pupil=col(lambda r: 0 if r["lim"] else 1),
               nu=col(lambda r: r["gn"]["u"] if r["gn"] else MISS), nv=col(lambda r: r["gn"]["v"] if r["gn"] else MISS),
               tu=col(lambda r: r["gt"]["u"] if r["gt"] else MISS), tv=col(lambda r: r["gt"]["v"] if r["gt"] else MISS),
               Rr=col(lambda r: r["Rr"]), fPx=fpx, distMm=D, R_limbus_px=R_limbus, ledN=led["LED_nasal"], ledT=led["LED_temporal"])
    st = SC.submit("frame_states", pay, timeout_s=1800) if ok else None
    n = len(rows); nan = lambda: np.full(n, np.nan)
    gaze_h, gaze_v, eu, ev, rms, ng, srcp = nan(), nan(), nan(), nan(), nan(), np.zeros(n, int), np.zeros(n, int)
    R = np.full((n, 360), np.nan); Rmm = R.copy(); Rmeas = R.copy(); ell = np.full((n, 5), np.nan)
    ppm = fpx / (D - IRIS_Z)
    for j, i in enumerate(ok):
        r = rows[i]
        gaze_h[i], gaze_v[i], eu[i], ev[i] = st["gazeX"][j], st["gazeY"][j], st["eye_u"][j], st["eye_v"][j]
        rms[i] = st["rms_px"][j]; ng[i] = st["n_glints"][j]; srcp[i] = pay["src_pupil"][j]
        Rmeas[i] = r["prof"]
        if not np.isfinite(gaze_h[i]):
            continue
        q = backproject(r["pts"], gaze_h[i], gaze_v[i], eu[i], ev[i], fpx, D)
        c = np.nanmedian(q[~r["miss"]], axis=0) if (~r["miss"]).sum() > 30 else np.zeros(2)
        qq = q - c                                       # about the outline's own centre (as the batch centres on the pupil)
        ap = np.degrees(np.arctan2(qq[:, 1], qq[:, 0])) % 360; rp = np.hypot(qq[:, 0], qq[:, 1])
        prof = IQ.radius_profile(ap, rp, r["miss"])
        Rmm[i] = prof; R[i] = prof * ppm
        if np.isfinite(prof).any():
            ell[i] = predicted_ellipse(gaze_h[i], gaze_v[i], eu[i], ev[i], fpx, D, float(np.nanmean(prof)))
    x = np.array([r["x"] for r in rows]); on = rows[0]["on"]
    rest = (x >= on - 15) & (x < on - 1) & np.isfinite(eu)
    slip_x = eu - (np.nanmedian(eu[rest]) if rest.any() else np.nanmedian(eu))
    slip_y = ev - (np.nanmedian(ev[rest]) if rest.any() else np.nanmedian(ev))
    meta = dict(subject=sub, condition=block_name, stim_on=on, fPx=fpx, distMm=D, R_limbus_px=R_limbus, px_per_mm_pupil_plane=ppm,
                rig_session=rig.get("session"), rig_fit_median_px=rig.get("median_px"), leds=led,
                approximations=["rig (LED directions, camera distance) = the BN_070622 LEFT pilot fit, reused for every subject; "
                                "camera scale from this subject's limbus radius",
                                "back-projection on the apparent pupil plane (no corneal refraction)",
                                "frames without a calibrated limbus use the pupil centre (src_pupil = 1)"] +
                               (["this subject has no calibrated limbus: gaze from pupil centre + glints"] if srcp[ok].all() else []),
                frames=n, valid=len(ok), blink=int(sum(r["blink"] for r in rows)), analyze=P)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{sub}_{CONDS[block_name]}.npz"
    np.savez_compressed(p, x=x, R=R, R_mm=Rmm, R_meas=Rmeas, gaze_h=gaze_h, gaze_v=gaze_v, slip_x=slip_x, slip_y=slip_y,
                        eye_u=eu, eye_v=ev, n_glints=ng, src_pupil=srcp, rms_px=rms, ell=ell, stim_on=on, meta=json.dumps(meta))
    return p


if __name__ == "__main__":
    subs = sys.argv[1:] or SUBJECTS
    rig = load_rig()
    for s in subs:
        for cond in CONDS:
            try:
                print(s, cond, run_block(s, cond, rig), flush=True)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(s, cond, "FAILED", e, flush=True)
