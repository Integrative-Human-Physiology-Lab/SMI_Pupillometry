"""Eye geometry and conventions, Python mirror of unity_eye/.../EyeGeometry.cs (Plan 2, Task 2). Only what the GUI and
the batch need: the camera projection, rays, hits on a two-sphere eye (sclera + cornea), and the lid back-projection.

Conventions (one place, here and in EyeGeometry.cs):
- model frame: eye centre at the origin, gaze 0 along -z toward the virtual camera at z = -distMm, y up, +x = the
  subject's LEFT. Units mm, degrees.
- our frames are mirrored (image left = the subject's left). With mirror=True a model point projects to
  u = eyeU - f*x/(z + dist), v = eyeV - f*y/(z + dist): +x lands at image LEFT. eye_uv = the eye centre's frame pixel.
- gaze: Quaternion.Euler(gazeY, -gazeX, 0) applied to (0, 0, -1) (RigBuilder):
  dir = (cos gy sin gx, sin gy, -cos gy cos gx). +gazeX turns the cornea toward +x (= frame image left).
- the upper-lid margin is head-fixed: y = lidY0 - lidCurv*x^2 - lidTilt*x in model (x, y), on the eye surface
  (LidBuilder.OnSurface: the surface point with that (x, y), front side, + a radial gap).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# fallback eye spheres (mm) until the session_geometry.json from the geometry_probe job is read: sclera = the eyeball
# radius; cornea = a Le Grand anterior radius with the apex where the HDRP eye mesh has it (13.85 mm from the centre)
DEFAULT_SPHERES = dict(sclera_R=12.0, cornea_R=7.8, cornea_centre=13.85 - 7.8)


@dataclass
class Cam:
    fPx: float
    distMm: float
    w: int = 1452
    h: int = 1079


def load_spheres(path) -> dict:
    """sphere params from session_geometry.json (written by the geometry_probe job), else DEFAULT_SPHERES."""
    try:
        j = json.loads(Path(path).read_text())
        return dict(sclera_R=float(j["sclera_R"]), cornea_R=float(j["cornea_R"]), cornea_centre=float(j["cornea_centre"]))
    except (OSError, KeyError, ValueError, TypeError):
        return dict(DEFAULT_SPHERES)


def gaze_dir(gx: float, gy: float) -> np.ndarray:
    a, b = np.radians(gx), np.radians(gy)
    return np.array([np.cos(b) * np.sin(a), np.sin(b), -np.cos(b) * np.cos(a)])


def model_to_frame(p, cam: Cam, eye_uv, mirror: bool = True):
    p = np.asarray(p, float)
    zz = p[..., 2] + cam.distMm
    sx = -1.0 if mirror else 1.0
    u = eye_uv[0] + sx * cam.fPx * p[..., 0] / zz
    v = eye_uv[1] - cam.fPx * p[..., 1] / zz
    return np.stack([u, v], -1)


def frame_to_ray(u, v, cam: Cam, eye_uv, mirror: bool = True):
    """(origin, unit direction) in the model frame through frame pixel (u, v)."""
    sx = -1.0 if mirror else 1.0
    d = np.array([sx * (u - eye_uv[0]) / cam.fPx, -(v - eye_uv[1]) / cam.fPx, 1.0])
    return np.array([0.0, 0.0, -cam.distMm]), d / np.linalg.norm(d)


def _sphere_entry(o, d, c, R):
    oc = o - c
    b = d @ oc
    disc = b * b - (oc @ oc - R * R)
    if disc < 0:
        return None
    t = -b - np.sqrt(disc)
    return t if t > 0 else None


def eye_surface_hit_spheres(ray, gaze, sph: dict = DEFAULT_SPHERES, gap: float = 0.0):
    """first (outermost) hit of a camera ray on sclera sphere U cornea sphere (each grown by `gap`), or None."""
    o, d = ray
    cc = gaze_dir(*gaze) * sph["cornea_centre"]
    ts = [t for t in (_sphere_entry(o, d, np.zeros(3), sph["sclera_R"] + gap),
                      _sphere_entry(o, d, cc, sph["cornea_R"] + gap)) if t is not None]
    return None if not ts else o + min(ts) * d


def eye_radius(dirn, gaze, sph: dict = DEFAULT_SPHERES) -> float:
    """outermost eye-surface distance from the eye centre along unit direction dirn."""
    cc = gaze_dir(*gaze) * sph["cornea_centre"]
    b = dirn @ cc
    disc = b * b - (cc @ cc - sph["cornea_R"] ** 2)
    rc = b + np.sqrt(disc) if disc >= 0 else -np.inf
    return max(sph["sclera_R"], rc)


def surface_point_xy(x, y, gaze, sph: dict = DEFAULT_SPHERES, gap: float = 0.0):
    """LidBuilder.OnSurface: the front surface point with model (x, y), on 'eye + gap' (radial), or None."""
    r = sph["sclera_R"] + gap
    for _ in range(30):
        zz = r * r - x * x - y * y
        if zz <= 0:
            return None
        q = np.array([x, y, -np.sqrt(zz)])
        rn = eye_radius(q / np.linalg.norm(q), gaze, sph) + gap
        if abs(rn - r) < 1e-9:
            break
        r = rn
    zz = r * r - x * x - y * y
    return None if zz <= 0 else np.array([x, y, -np.sqrt(zz)])


def lid_spec_from_curve(up_coef, cam: Cam, eye_uv, gaze, sph: dict = DEFAULT_SPHERES, half_span_px: float = 300.0,
                        gap: float = 0.02, centre_u: float | None = None, n: int = 41):
    """back-project the image lid curve v = polyval(up_coef, u) (u within centre_u +- half_span_px; centre_u defaults
    to eyeU) onto the eye surface at this gaze and fit y = lidY0 - lidCurv*x^2 - lidTilt*x in model mm.
    Returns (lidY0, lidCurv, lidTilt, rms_mm); NaNs if fewer than 5 points hit the eye."""
    cu = eye_uv[0] if centre_u is None else centre_u
    us = np.linspace(cu - half_span_px, cu + half_span_px, n)
    P = []
    for u in us:
        h = eye_surface_hit_spheres(frame_to_ray(u, float(np.polyval(up_coef, u)), cam, eye_uv), gaze, sph, gap)
        if h is not None:
            P.append(h)
    if len(P) < 5:
        return (np.nan, np.nan, np.nan, np.nan)
    P = np.array(P)
    x, y = P[:, 0], P[:, 1]
    A = np.c_[np.ones_like(x), -x * x, -x]
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(np.mean((A @ sol - y) ** 2)))
    return float(sol[0]), float(sol[1]), float(sol[2]), rms
