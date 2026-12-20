"""Plan 2 pose tracking: back-projection into the eye frame removes the foreshortening of a circular pupil."""
import numpy as np
import pytest

from eyemodel import pose as PO


def test_eye_axes_at_gaze0_match_image():
    e1, e2, e3 = PO.eye_axes(0, 0)
    np.testing.assert_allclose(e1, [-1, 0, 0], atol=1e-12)    # image right (mirrored frames)
    np.testing.assert_allclose(e2, [0, -1, 0], atol=1e-12)    # image down
    np.testing.assert_allclose(e3, [0, 0, -1], atol=1e-12)


@pytest.mark.parametrize("gx,gy", [(0, 0), (15, 0), (-10, 8)])
def test_backproject_circle_is_round(gx, gy):
    fpx, D, eu, ev, r = 4450.0, 78.0, 760.0, 530.0, 2.5
    e1, e2, e3 = PO.eye_axes(gx, gy)
    C = e3 * PO.IRIS_Z
    th = np.radians(np.arange(0, 360, 2.0))
    P3 = C + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    z = P3[:, 2] + D
    pts = np.c_[eu - fpx * P3[:, 0] / z, ev - fpx * P3[:, 1] / z]
    q = PO.backproject(pts, gx, gy, eu, ev, fpx, D)
    np.testing.assert_allclose(np.hypot(q[:, 0], q[:, 1]), r, atol=1e-6)
    dang = (np.degrees(np.arctan2(q[:, 1], q[:, 0])) - np.degrees(th) + 180) % 360 - 180
    assert np.abs(dang).max() < 1e-6
    # the image outline is foreshortened at an oblique gaze; the predicted ellipse matches it
    cx, cy, a, b, ang = PO.predicted_ellipse(gx, gy, eu, ev, fpx, D, r)
    rr = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    assert abs(rr.max() - max(a, b)) < 0.5 and abs(rr.min() - min(a, b)) < 0.5
    if gx or gy:
        assert min(a, b) / max(a, b) < 0.995
