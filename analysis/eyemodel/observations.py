"""Observations from our frames (Plan 2, Task 3): the data side of the rig and shadow fits.

build(session) -> PLAN2/<session>/observations.json (the pilot payload for fit_rig / fit_shadow) + frames/*.png +
contact_sheet.png. Per frame: clip, frame, lid_src ("hand" | "auto"), lid_coef (upper-lid parabola, frame px),
ellipse, Rr, limbus {x, y, R, src}, eye_shift, glints, darkening {rows, ratio, edge}, use.
Hand-drawn lids are READ ONLY from GUI_RECORDS lidref_f*.npz, with the true-frame recovery of
LID_BENCH/s71_lid_bench.py (the click patch matched against frames f-6..f+6).
build_clip_obs(clip) -> PLAN2/<session>/clip_obs/<clip>.npz (whole clip, every frame; input of the frame_states job).

analyze() is the GUI's, called with the GUI defaults (dark_off 25, glint_th 200, glare_pad 28, gradient boundary,
lid_mode "margin", calibrated limbus, stuck-pixel defects).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

from . import glints as G
from . import sessions as S

GUI_P = dict(dark_off=25, glint_th=200, glare_pad=28, flatten=False, boundary="gradient", spike_px=6.0,
             lid_band=6.0, min_conf=0.55, center="detector", lid_mode="margin")
WARM = 8


def IQ():
    """the GUI module (imported lazily: it pulls in PyQt5)."""
    import iris_inspect_qt
    return iris_inspect_qt


def new_detector():
    from pupil_detectors import Detector2D
    return Detector2D(properties={"pupil_size_min": 20, "pupil_size_max": 250})


# ------------------------------------------------------------------------------------------------------------------
# darkening below the lid
# ------------------------------------------------------------------------------------------------------------------

def observed_darkening(gray, cx, cy, Rr, up_coef, glmask, half_cols=15, gap_px=2):
    """Darkening profile below the upper lid, centre column +-half_cols (glare dropped): for each row from the lid
    margin down to the pupil top, the column mean divided by the iris level at the SAME radius below the pupil (row
    2*cy - row). Returns (rows_px float array, ratio array); empty arrays if the lid is not above the pupil top."""
    g = np.asarray(gray, np.float32)
    H, W = g.shape
    y_lid = float(np.polyval(up_coef, cx))
    top = cy - Rr - gap_px
    r0 = int(np.ceil(max(y_lid, 0)))
    r1 = int(np.floor(top))
    if r1 - r0 < 3:
        return np.zeros(0), np.zeros(0)
    cols = np.arange(int(round(cx - half_cols)), int(round(cx + half_cols)) + 1)
    cols = cols[(cols >= 0) & (cols < W)]
    gm = np.asarray(glmask) > 0 if glmask is not None else np.zeros_like(g, bool)
    rows, ratio = [], []
    for y in range(r0, r1 + 1):
        yr = int(round(2 * cy - y))
        if yr < 0 or yr >= H:
            continue
        a = g[y, cols]; b = g[yr, cols]
        ok = ~gm[y, cols] & ~gm[yr, cols]
        # the lid line itself may bend: only rows below the lid curve at that column
        ok &= y >= np.polyval(up_coef, cols)
        if ok.sum() < max(3, len(cols) // 4):
            continue
        ib = float(np.mean(b[ok]))
        if ib <= 1:
            continue
        rows.append(float(y)); ratio.append(float(np.mean(a[ok])) / ib)
    return np.asarray(rows), np.asarray(ratio)


def band_lower_edge(rows, ratio, n_lit=5):
    """the band's lower edge: going down from the lid, the first row where the ratio rises through half-way between
    the band floor (10th percentile) and the lit level next to the pupil (median of the last n_lit rows); linear
    interpolation between rows. NaN if there is no band."""
    rows = np.asarray(rows, float); ratio = np.asarray(ratio, float)
    if len(rows) < n_lit + 3:
        return float("nan")
    lit = float(np.median(ratio[-n_lit:])); floor = float(np.percentile(ratio, 10))
    if lit - floor < 0.05:
        return float("nan")
    mid = 0.5 * (lit + floor)
    i_floor = int(np.argmin(ratio))
    for i in range(i_floor, len(rows) - 1):
        if ratio[i] < mid <= ratio[i + 1]:
            t = (mid - ratio[i]) / (ratio[i + 1] - ratio[i])
            return float(rows[i] + t * (rows[i + 1] - rows[i]))
    return float("nan")


# ------------------------------------------------------------------------------------------------------------------
# frames
# ------------------------------------------------------------------------------------------------------------------

def read_frames(clip, wanted):
    """{frame: gray} for the wanted frame numbers, read SEQUENTIALLY (cv2 seeking is unreliable on the Cloner H.264)."""
    wanted = set(int(k) for k in wanted if k >= 0)
    if not wanted:
        return {}
    out = {}
    cap = cv2.VideoCapture(clip)
    mx = max(wanted); i = 0
    while i <= mx:
        ok, f = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        i += 1
    cap.release()
    return out


def hand_lids(session):
    """hand-drawn lids of a session: [(clip, claimed frame, pts (n,2), patch, x0, y0, src)] (READ ONLY)."""
    s = S.SESSIONS[session]
    out = []
    for task in s["clips"]:
        clip = S.clip_path(s["subject"], task)
        rec = S.GUI_RECORDS / Path(clip).stem
        for f in sorted(glob.glob(str(rec / "lidref_f*.npz"))):
            z = np.load(f)
            pts = np.array(z["pts"], float)
            if len(pts) >= 3:
                out.append(dict(clip=clip, frame=int(z["frame"]), pts=pts, patch=np.array(z["patch"]),
                                x0=int(z["x0"]), y0=int(z["y0"]), src=os.path.basename(f)))
    return out


def true_frame(h, F):
    """s71_lid_bench.true_frame: the frame (claimed +-6) whose blurred patch matches the click patch best."""
    best = None
    for k in range(max(0, h["frame"] - 6), h["frame"] + 7):
        g = F.get(k)
        if g is None:
            continue
        ph, pw = h["patch"].shape
        r = cv2.GaussianBlur(g, (0, 0), 1.5)[h["y0"]:h["y0"] + ph, h["x0"]:h["x0"] + pw]
        if r.shape != h["patch"].shape:
            continue
        e = float(np.abs(r.astype(float) - h["patch"].astype(float)).mean())
        if best is None or e < best[1]:
            best = (k, e)
    return best


def analyze_at(clip, k, F, manual_up=None, defects=None):
    """analyze() on frame k after warming a fresh Detector2D on the WARM preceding frames (it is stateful)."""
    det = new_detector(); prev = None
    iq = IQ()
    for j in range(k - WARM, k):
        g = F.get(j)
        if g is None:
            continue
        o = iq.analyze(g, det, **GUI_P, prev_el=prev, limbus_cal=S.limbus_cal_for(clip, j), defects=defects)
        prev = o["ellipse"] if o.get("ok") else prev
    return iq.analyze(F[k], det, **GUI_P, prev_el=prev, limbus_cal=S.limbus_cal_for(clip, k), defects=defects,
                      manual_up=manual_up)


def _limbus(clip, k, gray, o):
    L = S.limbus_cal_for(clip, k)
    if L is not None and np.isfinite(L[0]):
        return dict(x=L[0], y=L[1], R=L[2], src="calib")
    F = IQ().limbus_fit(gray, o["cx"], o["cy"], o["Rr"], GUI_P["glint_th"])
    if F is not None:
        return dict(x=F["lx"], y=F["ly"], R=F["R"], src="fit")
    return dict(x=None, y=None, R=(L[2] if L is not None else None), src="none")


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def entry(clip, k, gray, o, lid_src, lid_coef):
    eye = S.clip_eye(clip)
    lim = _limbus(clip, k, gray, o)
    gl = G.detect_glints(gray, o["cx"], o["cy"], o["Rr"], glint_th=GUI_P["glint_th"], eye=eye,
                         limbus=(lim["x"], lim["y"], lim["R"]) if lim["src"] == "calib" else None)
    rows, ratio = (observed_darkening(gray, o["cx"], o["cy"], o["Rr"], lid_coef, o.get("glmask"))
                   if lid_coef is not None else (np.zeros(0), np.zeros(0)))
    el = o["ellipse"]
    return _jsonable(dict(
        clip=clip, frame=int(k), eye=eye, lid_src=lid_src,
        lid_coef=None if lid_coef is None else list(np.asarray(lid_coef, float)),
        ellipse=[list(el[0]), list(el[1]), float(el[2])], cx=o["cx"], cy=o["cy"], Rr=o["Rr"],
        limbus=lim, eye_shift=S.eye_shift_for(clip, k), glints=gl,
        darkening=dict(rows=rows, ratio=ratio, edge=band_lower_edge(rows, ratio)),
        use=bool(lid_coef is not None)))


def draw_entry(gray, e, scale=1.0):
    """crop around the pupil with the observed (red) lid, ellipse, glints; extras magenta."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    (ex, ey), (a, b), ang = e["ellipse"]
    cv2.ellipse(bgr, ((ex, ey), (a, b), ang), (0, 0, 255), 3)
    if e["lid_coef"] is not None:
        xs = np.arange(int(e["cx"] - 2.5 * e["Rr"]), int(e["cx"] + 2.5 * e["Rr"]))
        ys = np.polyval(e["lid_coef"], xs)
        cv2.polylines(bgr, [np.c_[xs, ys].astype(np.int32)], False, (0, 0, 255), 3)
    for side in ("nasal", "temporal"):
        g = e["glints"][side]
        if g:
            cv2.circle(bgr, (int(round(g["u"])), int(round(g["v"]))), 16, (0, 0, 255), 3)
            cv2.putText(bgr, side[0].upper(), (int(g["u"]) + 18, int(g["v"]) - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    for g in e["glints"]["extra"]:
        cv2.circle(bgr, (int(round(g["u"])), int(round(g["v"]))), 9, (255, 0, 255), 2)
    if e["limbus"]["x"] is not None:
        cv2.circle(bgr, (int(e["limbus"]["x"]), int(e["limbus"]["y"])), int(e["limbus"]["R"]), (0, 0, 255), 2)
    d = int(3.2 * e["Rr"])
    x0 = max(0, int(e["cx"]) - d); y0 = max(0, int(e["cy"]) - d)
    crop = bgr[y0:int(e["cy"]) + d, x0:int(e["cx"]) + d]
    label = "%s f%d %s" % (Path(e["clip"]).stem.split("_")[-2] + "_" + Path(e["clip"]).stem.split("_")[-1], e["frame"], e["lid_src"])
    cv2.putText(crop, label + ("" if e.get("use", True) else " USE=FALSE " + e.get("reject", "")), (8, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255) if e.get("use", True) else (0, 0, 255), 3)
    return crop


def contact_sheet(crops, ncol=6, w=300):
    tiles = []
    for c in crops:
        h = int(round(c.shape[0] * w / c.shape[1]))
        t = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
        tiles.append(t)
    if not tiles:
        return np.zeros((10, 10, 3), np.uint8)
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % ncol:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)])


def build(session, n_auto=40, out_root: Path | None = None) -> Path:
    """observations.json for a session: hand-drawn lid frames (true frame), forced frames, and n_auto automatic
    frames spread over the session's clips (GUI margin lid)."""
    s = S.SESSIONS[session]
    out = Path(out_root or S.PLAN2) / session
    (out / "frames").mkdir(parents=True, exist_ok=True)
    clips = S.session_clips(session)
    hands = hand_lids(session)
    forced = [(S.clip_path(s["subject"], t), f) for t, f in s["forced"]]
    # automatic frames: evenly spaced over every clip (2x candidates; failures are skipped)
    nfr = {c: int(cv2.VideoCapture(c).get(cv2.CAP_PROP_FRAME_COUNT)) for c in clips}
    per = max(1, int(np.ceil(2 * n_auto / len(clips))))
    autos = [(c, int(f)) for c in clips for f in np.linspace(WARM + 20, nfr[c] - 20, per).astype(int)]
    need = {}
    for h in hands:
        need.setdefault(h["clip"], set()).update(range(max(0, h["frame"] - 6 - WARM), h["frame"] + 7))
    for c, f in forced + autos:
        need.setdefault(c, set()).update(range(max(0, f - WARM), f + 1))
    frames, crops, seen = [], [], set()
    for clip, ks in need.items():
        F = read_frames(clip, ks)
        dfx = S.defects_for(clip)
        for h in [h for h in hands if h["clip"] == clip]:
            tf = true_frame(h, F); k = tf[0] if tf else h["frame"]
            coef = np.polyfit(h["pts"][:, 0], h["pts"][:, 1], 2)
            o = analyze_at(clip, k, F, manual_up=coef, defects=dfx)
            if not o.get("ok"):
                continue
            e = entry(clip, k, F[k], o, "hand", coef)
            e.update(hand_src=h["src"], claimed_frame=h["frame"], patch_diff=tf[1] if tf else None)
            frames.append(e); seen.add((clip, k))
        cand = [f for c, f in forced if c == clip] + [f for c, f in autos if c == clip]
        n_ok = 0
        for k in cand:
            if (clip, k) in seen or k not in F:
                continue
            is_forced = (clip, k) in forced
            if not is_forced and n_ok >= int(np.ceil(n_auto / len(clips))):
                continue
            o = analyze_at(clip, k, F, defects=dfx)
            if not o.get("ok"):
                continue
            e = entry(clip, k, F[k], o, "auto", o.get("up"))
            e["forced"] = is_forced
            frames.append(e); seen.add((clip, k))
            n_ok += 0 if is_forced else 1
        med = np.median([e["Rr"] for e in frames]) if frames else None
        for e in [e for e in frames if e["clip"] == clip]:
            if med and abs(e["Rr"] - med) > 0.3 * med:
                e["use"] = False; e["reject"] = "pupil radius %.0f px vs session median %.0f (detector failure?)" % (e["Rr"], med)
            crop = draw_entry(F[e["frame"]], e)
            cv2.imwrite(str(out / "frames" / ("%s_f%05d.png" % (Path(clip).stem, e["frame"]))), crop)
            crops.append(crop)
    cv2.imwrite(str(out / "contact_sheet.png"), contact_sheet(crops))
    obs = dict(session=session, eye=s["eye"], analyze_params=GUI_P, frames=frames,
               note="use: set false to reject a frame (Valentin). Observed only; nothing fitted here.")
    p = out / "observations.json"
    p.write_text(json.dumps(obs, indent=1))
    return p


def build_clip_obs(clip, every=1, out_root: Path | None = None, max_frames=None) -> Path:
    """per-frame observations for a whole clip, read sequentially with a carried locator like the GUI:
    pupil cx, cy, Rr, ellipse; limbus x, y, R (calib or NaN) + src; eye shift; main glints; upper-lid coef (margin)."""
    session = S.session_for_clip(clip)
    out = Path(out_root or S.PLAN2) / (session or "other") / "clip_obs"
    out.mkdir(parents=True, exist_ok=True)
    iq = IQ(); det = new_detector(); prev = None; last_ok = -999
    dfx = S.defects_for(clip); eye = S.clip_eye(clip)
    cap = cv2.VideoCapture(clip)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n = min(n, max_frames)
    A = {k: np.full(n, np.nan) for k in ("cx", "cy", "Rr", "ea", "eb", "eang", "lx", "ly", "lR", "ex", "ey",
                                          "gnu", "gnv", "gtu", "gtv")}
    A["lid"] = np.full((n, 3), np.nan); A["lsrc"] = np.zeros(n, np.int8)   # 1 calib, 0 none
    i = 0
    while i < n:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        pe = prev if (i - last_ok) <= 15 else None
        o = iq.analyze(g, det, **GUI_P, prev_el=pe, limbus_cal=S.limbus_cal_for(clip, i), defects=dfx)
        if o.get("ok"):
            prev = o["ellipse"]; last_ok = i
            if i % every == 0:
                (ex_, ey_), (a_, b_), ang_ = o["ellipse"]
                A["cx"][i], A["cy"][i], A["Rr"][i] = o["cx"], o["cy"], o["Rr"]
                A["ea"][i], A["eb"][i], A["eang"][i] = a_, b_, ang_
                if o.get("up") is not None:
                    A["lid"][i] = np.asarray(o["up"], float)
                L = S.limbus_cal_for(clip, i)
                if L is not None and np.isfinite(L[0]):
                    A["lx"][i], A["ly"][i], A["lR"][i] = L; A["lsrc"][i] = 1
                sh = S.eye_shift_for(clip, i)
                if sh is not None:
                    A["ex"][i], A["ey"][i] = sh
                gl = G.detect_glints(g, o["cx"], o["cy"], o["Rr"], glint_th=GUI_P["glint_th"], eye=eye,
                                     limbus=(A["lx"][i], A["ly"][i], A["lR"][i]) if A["lsrc"][i] == 1 else None)
                if gl["nasal"]:
                    A["gnu"][i], A["gnv"][i] = gl["nasal"]["u"], gl["nasal"]["v"]
                if gl["temporal"]:
                    A["gtu"][i], A["gtv"][i] = gl["temporal"]["u"], gl["temporal"]["v"]
        i += 1
    cap.release()
    p = out / (Path(clip).stem + ".npz")
    np.savez_compressed(p, clip=str(clip), eye=eye, n=n, every=every, **A)
    return p


if __name__ == "__main__":
    import sys
    for sess in sys.argv[1:] or list(S.SESSIONS):
        print(build(sess))
