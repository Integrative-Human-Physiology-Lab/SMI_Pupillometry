"""Plan 2 pilot sessions and the per-frame calibration lookups for task clips (read-only).

SESSIONS names the pilot clips. limbus_cal_for / eye_shift_for mirror the GUI's Main._clipSource +
Main._loadCalibClip + Main._limbusCal mapping: a task clip's sidecar .json + the subject manifest give where each clip
frame sits in the source Cloner part(s); the calibration pass caches (analysis/_cache/calib_*.npz, calib v6) hold the
per-frame limbus (pooled segment fit + eye shift) and the eye shift. Nothing here writes anywhere.
"""
from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]                  # analysis/
CACHE = HERE / "_cache"
TASK_CLIPS = Path("D:/Komisaruk_Lab/Iris Study/TASK_CLIPS")
GUI_RECORDS = Path("D:/Komisaruk_Lab/Iris Study/GUI_RECORDS")      # READ ONLY (hand-drawn lids)
MAN_DIR = Path("C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests")
RAW_DIR = Path("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW")
RENDERS = Path("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS")
PLAN2 = RENDERS / "PLAN2"

SESSIONS: dict[str, dict] = {
    "CL_06012022_LEFT": dict(subject="CL_06012022", eye="LEFT", stem="CL_06012022_LEFT_V0215_20780203_171829",
                             clips=["03_L_Pupil", "08_L_Nipple"], forced=[]),
    "BN_070622_LEFT": dict(subject="BN_070622", eye="LEFT", stem="BN_070622_LEFT_V0215_20780207_165810",
                           clips=["01_Start_Baseline", "05_R_Scratch", "06_L_Scratch"],
                           forced=[("06_L_Scratch", 530)]),
}


def clip_path(subject: str, task: str) -> str:
    """the task clip <subject>_<EYE>_..._<task>.mp4 (first match)."""
    hits = sorted((TASK_CLIPS / subject).glob(f"{subject}_*_{task}.mp4"))
    if not hits:
        raise FileNotFoundError(f"no clip {subject} *_{task}.mp4 in {TASK_CLIPS / subject}")
    return str(hits[0]).replace("\\", "/")


def session_clips(session: str) -> list[str]:
    s = SESSIONS[session]
    return [clip_path(s["subject"], t) for t in s["clips"]]


def session_for_clip(path: str) -> str | None:
    """the pilot session a clip belongs to (subject + eye from the file name), or None."""
    b = os.path.basename(str(path))
    for name, s in SESSIONS.items():
        if b.startswith(s["subject"] + "_" + s["eye"] + "_"):
            return name
    return None


def clip_eye(path: str) -> str:
    m = re.search(r"_(LEFT|RIGHT)_", os.path.basename(str(path)))
    return m.group(1) if m else "LEFT"


def _calib_file(raw: Path, n: int) -> Path:
    key = "calib_" + "".join(c if c.isalnum() else "_" for c in (os.path.basename(str(raw)) + "_" + str(n))) + ".npz"
    return CACHE / key


@functools.lru_cache(maxsize=32)
def _clip_source(clip: str):
    """[(raw part, part frames, first raw frame, first clip frame, n frames)] like Main._clipSource, or None."""
    side = os.path.splitext(clip)[0] + ".json"
    if not os.path.exists(side):
        return None
    j = json.load(open(side))
    M = json.load(open(MAN_DIR / (j["subject"] + ".json")))
    R = [r for r in M["recordings"] if r["id"] == j["recording"] and r["eye"] == j["eye"]][0]
    import cv2
    cap = cv2.VideoCapture(clip)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(round((j["video_end_s"] - j["video_start_s"]) * R["fps"]))
    cap.release()
    f0 = int(round(j["video_start_s"] * R["fps"]))
    # 2026-12-23 (FINALFIX/RIGHT_EYE_FIX.md): RIGHT REC files skip PTS slots, so time*fps is not the decoded index
    # of the calibration cache (4-16 frames late); gap-free files (all LEFT) keep the old formula.
    import sys; sys.path.insert(0, str(HERE)) if str(HERE) not in sys.path else None
    import frametime as _ft
    for part in R["parts"]:
        p0 = part["first_frame"] / R["fps"]
        if p0 <= j["video_start_s"] < p0 + part["frames"] / R["fps"]:
            pts = _ft.pts_list(str(RAW_DIR / j["subject"] / part["file"]), int(part["frames"]))
            if _ft.has_gaps(pts, R["fps"]):
                f0 = part["first_frame"] + _ft.first_index_at(pts, float("%.6f" % (j["video_start_s"] - p0)))
            break
    out = []
    for part in R["parts"]:
        a = max(f0, part["first_frame"])
        e = min(f0 + n, part["first_frame"] + part["frames"])
        if e > a:
            out.append((RAW_DIR / j["subject"] / part["file"], int(part["frames"]), a - part["first_frame"], a - f0, e - a))
    return tuple(out) or None


@functools.lru_cache(maxsize=32)
def _clip_calib(clip: str):
    """per-clip-frame arrays (limbus x, y, R with bad segments NaN; eye dx, dy) sliced from the source caches."""
    src = _clip_source(clip)
    if src is None:
        return None
    import calib_pass as cp
    N = max(k + L for _, _, _, k, L in src)
    lx = np.full(N, np.nan); ly = lx.copy(); lR = lx.copy(); ex = lx.copy(); ey = lx.copy()
    rrec = None
    got = False
    for raw, nraw, a, k, L in src:
        cf = _calib_file(raw, nraw)
        if not cf.exists():
            continue
        z = np.load(cf)
        got = True
        if "limbus_x" in z:
            X, Y, RR = z["limbus_x"].copy(), z["limbus_y"].copy(), z["limbus_R"].copy()
            T = z["limbus_segments"]
            good, Rrec = cp.limbus_good_segments(T)
            for row, gd in zip(T, good):
                if not gd:
                    a_, b_ = int(row[1]), int(row[2]) + 1
                    X[a_:b_] = np.nan; Y[a_:b_] = np.nan; RR[a_:b_] = np.nan
            m = max(0, min(L, len(X) - a))          # some caches hold fewer limbus frames than the part
            lx[k:k + m] = X[a:a + m]; ly[k:k + m] = Y[a:a + m]; lR[k:k + m] = RR[a:a + m]
            rrec = Rrec if rrec is None else rrec
        if "eye_dx" in z:
            m = max(0, min(L, len(z["eye_dx"]) - a))
            ex[k:k + m] = z["eye_dx"][a:a + m]; ey[k:k + m] = z["eye_dy"][a:a + m]
    if not got:
        return None
    return dict(lx=lx, ly=ly, lR=lR, ex=ex, ey=ey, Rrec=rrec)


def limbus_cal_for(clip: str, frame: int):
    """calibrated limbus (x, y, R) px for a clip frame (calib v6: pooled fit + eye shift); (nan, nan, R_rec) in a gap of
    a calibrated recording; None if the source recording has no calibrated limbus."""
    c = _clip_calib(str(clip).replace("\\", "/"))
    if c is None or c["Rrec"] is None or not np.isfinite(c["Rrec"]) or frame < 0 or frame >= len(c["lx"]):
        return None
    if not np.isfinite(c["lx"][frame]):
        return (np.nan, np.nan, float(c["Rrec"]))
    return (float(c["lx"][frame]), float(c["ly"][frame]), float(c["lR"][frame]))


def eye_shift_for(clip: str, frame: int):
    """(dx, dy) px eye shift from the calibration pass's iris-texture registration, or None where absent."""
    c = _clip_calib(str(clip).replace("\\", "/"))
    if c is None or frame < 0 or frame >= len(c["ex"]) or not np.isfinite(c["ex"][frame]):
        return None
    return (float(c["ex"][frame]), float(c["ey"][frame]))


def defects_for(clip: str):
    """stuck-pixel (row, col) list from the source recording's calibration, as the GUI uses it, or None."""
    src = _clip_source(str(clip).replace("\\", "/"))
    if src is None:
        return None
    import calib_pass as cp
    for raw, nraw, a, k, L in src:
        cf = _calib_file(raw, nraw)
        if cf.exists():
            z = np.load(cf)
            hot, dead, _ = cp.defect_blobs(z["pix_mean_dev"], z["pix_std"])
            return np.vstack([hot, dead]).astype(int) if (len(hot) + len(dead)) > 0 else np.zeros((0, 2), int)
    return None
