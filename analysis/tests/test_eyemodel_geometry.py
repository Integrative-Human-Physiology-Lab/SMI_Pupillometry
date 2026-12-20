"""Plan 2, Task 2 (Python side): conventions and the lid back-projection. The C# cross-check
(test_geometry_matches_unity) needs the render server and lives at the end of this file."""
import numpy as np
import pytest

from eyemodel import geometry as GE

CAM = GE.Cam(fPx=4400.0, distMm=78.0, w=1452, h=1079)
EYE = (726.0, 540.0)
SPH = GE.DEFAULT_SPHERES


def test_mirror_flip_and_gaze_sign():
    u, v = GE.model_to_frame(np.array([1.0, 0, -10.0]), CAM, EYE)
    assert u < EYE[0] and abs(v - EYE[1]) < 1e-9            # +x (subject's left) -> image LEFT in our frames
    u, v = GE.model_to_frame(np.array([0, 1.0, -10.0]), CAM, EYE)
    assert v < EYE[1]                                        # +y up -> smaller row
    d = GE.gaze_dir(20, 0)
    assert d[0] > 0 and d[2] < 0                             # +gazeX turns the cornea toward +x
    apex = d * 13.0
    assert GE.model_to_frame(apex, CAM, EYE)[0] < EYE[0]     # ... = frame image left
    assert GE.gaze_dir(0, 10)[1] > 0


def test_ray_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = np.r_[rng.uniform(-6, 6, 2), rng.uniform(-14, -8)]
        uv = GE.model_to_frame(p, CAM, EYE)
        o, d = GE.frame_to_ray(uv[0], uv[1], CAM, EYE)
        t = (p - o) @ d
        assert np.linalg.norm(o + t * d - p) < 1e-6


def test_surface_hit_is_outermost():
    o, d = GE.frame_to_ray(EYE[0], EYE[1], CAM, EYE)
    h = GE.eye_surface_hit_spheres((o, d), (0, 0), SPH, gap=0.0)
    apex = SPH["cornea_centre"] + SPH["cornea_R"]
    assert abs(-h[2] - apex) < 1e-6
    h2 = GE.eye_surface_hit_spheres((o, d), (0, 0), SPH, gap=0.02)
    assert abs(-h2[2] - apex - 0.02) < 1e-6
    # far off the cornea: the sclera
    o, d = GE.frame_to_ray(EYE[0], EYE[1] - 9.5 * 4400 / 78 * 0.95, CAM, EYE)
    h = GE.eye_surface_hit_spheres((o, d), (0, 0), SPH, gap=0.0)
    assert abs(np.linalg.norm(h) - SPH["sclera_R"]) < 1e-6


@pytest.mark.parametrize("tilt", [-0.05, 0.0, 0.05])
@pytest.mark.parametrize("gaze", [(0, 0), (8, -4)])
def test_lid_spec_roundtrip(tilt, gaze):
    """a margin curve y = lidY0 - curv x^2 - tilt x on the eye surface, projected (mirror) -> image parabola ->
    lid_spec_from_curve -> the same LidSpec."""
    lidY0, curv = 1.5, 0.02
    xs = np.linspace(-5, 5, 41)
    P = [GE.surface_point_xy(x, lidY0 - curv * x * x - tilt * x, gaze, SPH, gap=0.02) for x in xs]
    uv = np.array([GE.model_to_frame(p, CAM, EYE) for p in P])
    coef = np.polyfit(uv[:, 0], uv[:, 1], 2)
    y0, c, t, rms = GE.lid_spec_from_curve(coef, CAM, EYE, gaze, SPH, half_span_px=4.5 * 4400 / 78)
    assert abs(y0 - lidY0) < 0.05 and abs(c - curv) < 0.1 * curv and abs(t - tilt) < 0.01
    assert rms < 0.05
