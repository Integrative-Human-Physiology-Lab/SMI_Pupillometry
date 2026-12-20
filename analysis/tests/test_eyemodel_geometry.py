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


def test_geometry_matches_unity(tmp_path):
    """integration (render server): Python and C# agree on projections and two-sphere hits; the sphere-vs-mesh gap is
    reported. Also writes session_geometry.json (the measured cornea sphere)."""
    from eyemodel import server_client as SC
    rng = np.random.default_rng(3)
    P = np.c_[rng.uniform(-6, 6, 50), rng.uniform(-6, 6, 50), rng.uniform(-14, -6, 50)]
    U = EYE[0] + rng.uniform(-350, 350, 50); V = EYE[1] + rng.uniform(-350, 350, 50)
    GX = rng.uniform(-20, 20, 50); GY = rng.uniform(-15, 15, 50)
    r = SC.submit("geometry_probe", dict(fPx=CAM.fPx, distMm=CAM.distMm, eyeU=EYE[0], eyeV=EYE[1], gap=0.02,
                                         px=P[:, 0].tolist(), py=P[:, 1].tolist(), pz=P[:, 2].tolist(),
                                         u=U.tolist(), v=V.tolist(), gx=GX.tolist(), gy=GY.tolist(),
                                         outDir=str(tmp_path).replace("\\", "/")), timeout_s=900)
    g = r["geometry"]
    sph = dict(sclera_R=g["sclera_R"], cornea_R=g["cornea_R"], cornea_centre=g["cornea_centre"])
    assert GE.load_spheres(tmp_path / "session_geometry.json") == pytest.approx(sph)
    uv = GE.model_to_frame(P, CAM, EYE)
    assert np.max(np.abs(uv[:, 0] - np.array(r["proj_u"]))) < 1e-3
    assert np.max(np.abs(uv[:, 1] - np.array(r["proj_v"]))) < 1e-3
    hs = np.array(r["hit_sph"], float).reshape(-1, 3); hm = np.array(r["hit_mesh"], float).reshape(-1, 3)
    gaps = []
    for i in range(50):
        h = GE.eye_surface_hit_spheres(GE.frame_to_ray(U[i], V[i], CAM, EYE), (GX[i], GY[i]), sph, 0.02)
        if h is None:
            assert np.isnan(hs[i]).all()
            continue
        assert np.linalg.norm(h - hs[i]) < 0.02
        if np.isfinite(hm[i]).all():
            gaps.append(np.linalg.norm(h - hm[i]))
    print(f"\ncornea sphere R {g['cornea_R']:.3f} mm, centre {g['cornea_centre']:.3f} mm (fit rms {g['cornea_fit_rms']:.3f}); "
          f"sphere-vs-mesh hit gap median {np.median(gaps):.3f} mm, max {np.max(gaps):.3f} mm over {len(gaps)} rays")
