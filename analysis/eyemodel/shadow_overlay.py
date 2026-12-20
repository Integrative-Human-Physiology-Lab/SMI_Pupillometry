"""Shadow / glint overlay from the Unity eye model (Plan 2, Task 10): exclude / undo / no model, per frame.

Only numpy at GUI/batch time: the per-session ShadowLUT (LUT/<session>/lut.npz), the per-clip FrameTable
(PLAN2/<session>/frame_states/<clip>.npz), the session halo (PLAN2/<session>/halo.json) and ambient
(PLAN2/<session>/shadow_fit.json). Unity is never needed here.

model_for_frame(gray, o, clip, frame, settings) -> dict, where o is iris_inspect_qt.analyze()'s output:
  state      FrameState used (None = no model); state.lid_src "gui" when the GUI's lid replaced the table's
  f_edge     (N,) lid shadow factor at o['pts'] (offset 0 from the pupil edge); NaN = no model
  excl       f < excl_below                 -> the point is MISSING (never filled)
  undo       excl_below <= f < undo_below   -> the intensity boundary runs on the undone image
  nomodel    NaN                            -> neither excluded nor undone (grey)
  illum      HxW float32: 1 outside the annulus around the pupil edge, the factor inside, NaN where < excl_below
  glint_pred uint8 predicted glint mask; crossing: edge angles a predicted glint disc meets
  lut_version, message
Angles are frame angles (deg; 0 = image right, 90 = down) about the pupil centre (o['cx'], o['cy']).
"""
from __future__ import annotations

import dataclasses
import functools
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import frame_states as FS
from . import geometry as GE
from . import glint_mask as GM
from . import sessions as S
from . import shadow_lut as SL


@dataclass
class ModelSettings:
    excl_below: float = 0.40
    undo_below: float = 0.98
    ambient: float | None = None          # None = the session's fitted ambient A (0 if none)
    annulus_mm: tuple = (-0.1, 0.6)
    lid_override_px: float = 1.0          # the GUI's lid replaces the table's when they differ by more than this


@functools.lru_cache(maxsize=16)
def _session_lut(session: str, lut_root: str):
    p = Path(lut_root) / session / "lut.npz"
    if not p.exists():
        return None, f"no LUT for this clip ({p} missing)"
    try:
        return SL.ShadowLUT.load(p), ""
    except SL.LutIncomplete as e:
        return None, f"no LUT for this clip (incomplete: {e})"


@functools.lru_cache(maxsize=16)
def _session_extras(session: str, plan2_root: str):
    root = Path(plan2_root) / session
    halo = dict(GM.DEFAULT_HALO)
    try:
        halo.update(json.loads((root / "halo.json").read_text()))
    except (OSError, ValueError):
        pass
    ambient, p1_peak = 0.0, 255.0
    try:
        sf = json.loads((root / "shadow_fit.json").read_text())
        ambient = float(sf.get("ambient", 0.0)); p1_peak = float(sf.get("p1_peak", 255.0))
    except (OSError, ValueError):
        pass
    return halo, ambient, p1_peak


@functools.lru_cache(maxsize=64)
def _table(clip: str, plan2_root: str):
    return FS.load(clip, Path(plan2_root))


def clear_cache():
    _session_lut.cache_clear(); _session_extras.cache_clear(); _table.cache_clear()


def _empty(gray, o, msg):
    n = len(o.get("pts", [])) if o.get("pts") is not None else 0
    return dict(state=None, pts=np.asarray(o.get("pts", np.zeros((0, 2))), float).reshape(-1, 2),
                f_edge=np.full(n, np.nan), excl=np.zeros(n, bool), undo=np.zeros(n, bool), nomodel=np.ones(n, bool),
                illum=np.ones(np.asarray(gray).shape[:2], np.float32), glint_pred=np.zeros(np.asarray(gray).shape[:2], np.uint8),
                crossing=[], lut_version=None, ambient=None, message=msg)


def _resolve_state(st: FS.FrameState, o: dict, table: FS.FrameTable, tol_px: float) -> FS.FrameState:
    """the GUI's lid (o['up']) replaces the table's lid when they differ over the pupil span (hand-drawn lid or another
    lid mode): back-projected onto the eye at this frame's gaze."""
    up = o.get("up")
    if up is None:
        return st
    cx, Rr = float(o["cx"]), float(o["Rr"])
    xs = np.linspace(cx - Rr, cx + Rr, 21)
    same = st.lid_coef is not None and np.all(np.isfinite(st.lid_coef)) and \
        float(np.max(np.abs(np.polyval(up, xs) - np.polyval(st.lid_coef, xs)))) <= tol_px
    if same:
        return st
    y0, c, t, rms = GE.lid_spec_from_curve(up, table.cam, (st.eye_u, st.eye_v), (st.gazeX, st.gazeY), table.spheres,
                                           half_span_px=1.2 * Rr, centre_u=cx)
    if not np.isfinite(y0):
        return st
    return dataclasses.replace(st, lidY0=y0, lidCurv=c, lidTilt=t, lid_rms_mm=rms, lid_coef=np.asarray(up, float),
                               lid_src="gui")


def model_for_frame(gray, o, clip, frame, settings: ModelSettings | None = None, lut=None, table=None, halo=None,
                    plan2_root=None, lut_root=None) -> dict:
    settings = settings or ModelSettings()
    plan2_root = str(plan2_root or S.PLAN2); lut_root = str(lut_root or SL.LUT_ROOT)
    if not o or not o.get("ok"):
        return _empty(gray, o or {}, "no model: no pupil in this frame")
    session = S.session_for_clip(clip)
    ambient, p1_peak = 0.0, 255.0
    if session is not None:
        h_, ambient, p1_peak = _session_extras(session, plan2_root)
        halo = halo or h_
    halo = halo or dict(GM.DEFAULT_HALO)
    if lut is None:
        if session is None:
            return _empty(gray, o, "no LUT for this clip (not a modelled session)")
        lut, why = _session_lut(session, lut_root)
        if lut is None:
            return _empty(gray, o, why)
    if table is None:
        table = _table(str(clip), plan2_root)
        if table is None:
            return _empty(gray, o, "no model: no frame states for this clip")
    st = table.state(int(frame))
    if st is None:
        m = _empty(gray, o, "no model: no state for this frame (lid, pupil or gaze missing)")
        m["lut_version"] = lut.version
        return m
    st = _resolve_state(st, o, table, settings.lid_override_px)
    s = st.as_dict()
    m = _empty(gray, o, "")
    m.update(state=st, lut_version=lut.version,
             ambient=float(settings.ambient if settings.ambient is not None else ambient))
    # predicted glints (independent of the shadow grid)
    gl = table.glints(int(frame))
    if gl:
        m["glint_pred"] = GM.glint_mask(np.asarray(gray).shape, gl, halo, p1_peak)
        if o.get("ellipse") is not None:
            m["crossing"] = GM.edge_crossing(gl, halo, o["ellipse"], p1_peak=p1_peak)
    if not lut.in_grid(s):
        m["message"] = "no model: frame outside the LUT grid (lidY0 %.2f, tilt %.3f, curv %.3f, gaze %.1f/%.1f, pupil %.2f)" % (
            st.lidY0, st.lidTilt, st.lidCurv, st.gazeX, st.gazeY, st.pupilR)
        return m
    pts = m["pts"]
    cx, cy, Rr = float(o["cx"]), float(o["cy"]), float(o["Rr"])
    ang = np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)) % 360
    f = lut.factor_at(s, ang, np.zeros(len(pts)))
    m["f_edge"] = f
    fin = np.isfinite(f)
    m["nomodel"] = ~fin
    m["excl"] = fin & (f < settings.excl_below)
    m["undo"] = fin & (f >= settings.excl_below) & (f < settings.undo_below)
    # illumination map over the annulus about the pupil edge (circle of radius Rr; px per true iris-plane mm =
    # apparent pupil radius px / true pupil radius mm)
    ppm = Rr / st.pupilR if st.pupilR > 0 else float(table.arrays.get("px_per_mm", 66.4))
    a0, a1 = settings.annulus_mm
    H, W = np.asarray(gray).shape[:2]
    R1 = Rr + a1 * ppm + 1
    x0, x1 = max(0, int(cx - R1)), min(W, int(cx + R1) + 1)
    y0, y1 = max(0, int(cy - R1)), min(H, int(cy + R1) + 1)
    if x1 > x0 and y1 > y0:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        r = np.hypot(xx - cx, yy - cy)
        off = (r - Rr) / ppm
        inside = (off >= a0) & (off <= a1)
        sub = np.ones(r.shape, np.float32)
        fv = lut.factor_at(s, (np.degrees(np.arctan2(yy - cy, xx - cx)) % 360)[inside], off[inside])
        fv = np.where(np.isfinite(fv), fv, 1.0)
        fv = np.where(fv < settings.excl_below, np.nan, fv)
        sub[inside] = fv
        m["illum"][y0:y1, x0:x1] = sub
    m["message"] = "model: LUT %s, state from %s gaze, %s lid" % (lut.version, st.src_gaze, st.lid_src)
    return m


def undo_image(gray, illum, ambient, undo_below) -> np.ndarray:
    """A + (I - A) / f where illum is finite and < undo_below; elsewhere unchanged; clipped to [0, 255]."""
    g = np.asarray(gray, np.float32)
    il = np.asarray(illum, np.float32)
    out = g.copy()
    sel = np.isfinite(il) & (il < undo_below) & (il > 0)
    A = float(ambient or 0.0)
    out[sel] = A + (g[sel] - A) / il[sel]
    return np.clip(out, 0, 255)


def draw_overlay(bgr, m) -> np.ndarray:
    """excluded points red x, undone orange, no-model grey; the f = 0.5 contour cyan; predicted glints cyan outline;
    a text line with the LUT version and the state source."""
    out = bgr.copy()
    pts = m["pts"]
    for i, (x, y) in enumerate(pts):
        p = (int(round(x)), int(round(y)))
        if m["excl"][i]:
            cv2.drawMarker(out, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 6, 1)
        elif m["undo"][i]:
            cv2.circle(out, p, 1, (0, 140, 255), -1)
        elif m["nomodel"][i]:
            cv2.circle(out, p, 1, (150, 150, 150), -1)
    il = m["illum"]
    half = (np.nan_to_num(il, nan=0.0) < 0.5).astype(np.uint8) * 255
    cs, _ = cv2.findContours(half, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 255, 0), 1)
    gp = m["glint_pred"]
    if gp is not None and gp.any():
        cs, _ = cv2.findContours(gp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (255, 255, 0), 1)
    cv2.putText(out, m.get("message", ""), (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return out


def analyze_with_model(analyze, gray, det, clip, frame, settings: ModelSettings | None = None, lut=None, table=None,
                       plan2_root=None, lut_root=None, **analyze_kwargs):
    """BATCH entry point, one call per frame (the batch passes iris_inspect_qt.analyze and its usual kwargs):
      1. o = analyze(gray, det, **kw)                          (exactly the run without the model)
      2. m = model_for_frame(gray, o, clip, frame, settings)   (shadow factor per pupil-edge angle, glint mask)
      3. with a model state: o2 = analyze(..., illum=m['illum'], glint_pred=m['glint_pred']) -> excluded points
         MISSING (o2['model_excl']), the boundary on the undone image, predicted glints masked.
    Returns (o_used, m); o_used is the first pass untouched when there is no model for the frame (no LUT, no state,
    out of grid and no predicted glints). o_used['model'] = m when the model was applied."""
    settings = settings or ModelSettings()
    o = analyze(gray, det, **analyze_kwargs)
    m = model_for_frame(gray, o, clip, frame, settings, lut=lut, table=table, plan2_root=plan2_root, lut_root=lut_root)
    has_shadow = m.get("state") is not None and np.isfinite(m["f_edge"]).any()
    has_gl = m["glint_pred"] is not None and m["glint_pred"].any()
    if not (has_shadow or has_gl):
        return o, m
    o2 = analyze(gray, det, **analyze_kwargs, illum=m["illum"] if has_shadow else None,
                 glint_pred=m["glint_pred"] if has_gl else None, model_ambient=m.get("ambient") or 0.0,
                 model_undo_below=settings.undo_below)
    if not o2.get("ok"):
        return o, m
    o2["model"] = m
    return o2, m
