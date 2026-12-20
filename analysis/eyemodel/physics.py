"""Physics-first starting values for the Plan 2 rig (camera, LEDs), derived from measurements, not swept.
The derivation is written out in docs/superpowers/specs/2026-12-20-plan2-physics-derivation.md.

Model frame (RigParams): eye centre at the origin, gaze 0 along -z toward the virtual camera at z = -camDist, y up,
+x = the subject's LEFT. Frames are mirrored (image left = the subject's left), so +x lands at image LEFT:
u = eyeU - f*x/(z + D), v = eyeV - f*y/(z + D).
"""
from __future__ import annotations

import math

import numpy as np


def camera_from_optics(limbus_R_px=392.0, limbus_R_mm=5.9, f_mm=12.0, sensor_h_mm=3.6, frame_h_px=1080.0,
                       iris_plane_mm=11.85):
    """thin lens: object-side scale s = limbus_R_px / limbus_R_mm px/mm; sensor scale k = frame_h_px / sensor_h_mm
    px/mm (the 4:3 SD picture upscaled to 1080 rows); magnification m = s / k; object distance d_o = f (1 + 1/m);
    image distance d_i = f (1 + m); the pinhole-equivalent focal length in frame pixels is d_i * k. The camera (its
    entrance pupil) is d_o from the focus plane (the pupil/iris plane), so camDist (to the eye centre) =
    d_o + iris_plane_mm."""
    s = limbus_R_px / limbus_R_mm
    k = frame_h_px / sensor_h_mm
    m = s / k
    d_o = f_mm * (1 + 1 / m)
    d_i = f_mm * (1 + m)
    fpx = d_i * k
    return dict(px_per_mm=s, sensor_px_per_mm=k, magnification=m, obj_dist_mm=d_o, img_dist_mm=d_i, fPx=fpx,
                camDist=d_o + iris_plane_mm, fov_v_deg=math.degrees(2 * math.atan(frame_h_px / 2 / fpx)))


def frame_to_ray(u, v, eye_uv, fpx, cam_dist, mirror=True):
    """ray (origin, unit dir) in the model frame through frame pixel (u, v)."""
    du = (u - eye_uv[0]) / fpx
    dv = (v - eye_uv[1]) / fpx
    d = np.array([-du if mirror else du, -dv, 1.0])
    return np.array([0.0, 0.0, -cam_dist]), d / np.linalg.norm(d)


def led_from_glint(glint_uv, eye_uv, fpx, cam_dist, cornea_R=7.8, cornea_centre_z=-5.7, led_dist=20.0):
    """the LED position that makes a first-Purkinje glint at glint_uv (gaze 0), for a spherical cornea of radius
    cornea_R centred at (0, 0, cornea_centre_z) (apex at cornea_centre_z - cornea_R), with the LED at led_dist mm
    from the eye centre. Returns dict(pos, angle_cam_deg (from the cornea centre, off the camera axis -z),
    az_deg, el_deg (from the eye centre), surface point, normal)."""
    o, d = frame_to_ray(glint_uv[0], glint_uv[1], eye_uv, fpx, cam_dist)
    c = np.array([0.0, 0.0, cornea_centre_z])
    oc = o - c
    b = d @ oc
    disc = b * b - (oc @ oc - cornea_R ** 2)
    if disc < 0:
        return None
    t = -b - math.sqrt(disc)
    p = o + t * d
    n = (p - c) / cornea_R
    r = d - 2 * (d @ n) * n                      # reflected toward the LED (reverse of the light path)
    # |p + s r| = led_dist
    pb = p @ r
    s = -pb + math.sqrt(max(pb * pb - (p @ p - led_dist ** 2), 0.0))
    L = p + s * r
    a = L - c
    ang = math.degrees(math.acos(np.clip(-a[2] / np.linalg.norm(a), -1, 1)))
    az = math.degrees(math.atan2(L[0], -L[2])); el = math.degrees(math.atan2(L[1], math.hypot(L[0], L[2])))
    return dict(pos=L, angle_cam_deg=ang, az_deg=az, el_deg=el, surface=p, normal=n)
