"""Plan 2, Task 9 (Python side): the shadow LUT file format, loader and interpolator. Fake LUTs only; no Unity."""
import numpy as np
import pytest

from eyemodel import shadow_lut as SL

AX = dict(lidY0=[1.0, 2.0, 3.0], lidTilt=[-0.05, 0.0, 0.05], lidCurv=[0.01, 0.03], gazeX=[-10.0, 0.0, 10.0],
          gazeY=[-5.0, 0.0, 5.0], pupilR=[2.0, 3.0])
ANG = np.arange(0, 360, 2.0)
OFF = np.array([-0.1, 0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6])


def _linear_factor():
    """factor = a linear function of every axis (multilinear interpolation must be exact for it)."""
    g = np.meshgrid(*[np.asarray(AX[k]) for k in SL.STATE_AXES], ANG, OFF, indexing="ij")
    lidY0, tilt, curv, gx, gy, pr, ang, off = g
    return (0.5 + 0.1 * lidY0 + 1.0 * tilt + 2.0 * curv + 0.01 * gx - 0.02 * gy + 0.05 * pr
            + 0.001 * ang + 0.3 * off).astype(np.float32)


def _write(tmp_path, complete=True, factor=None):
    f = _linear_factor() if factor is None else factor
    done = np.ones(f.shape[:6], bool)
    if not complete:
        done.flat[3] = False
    p = tmp_path / "lut.npz"
    SL.write_lut(p, dict(axes=AX, angles_deg=ANG.tolist(), offsets_mm=OFF.tolist()), f,
                 pupil_px=np.full(f.shape[:6], 150.0, np.float32), noise=np.full(f.shape[:6], 0.01, np.float32),
                 done=done, meta_extra=dict(session="TEST"))
    return p, f


def _state(**kw):
    s = dict(lidY0=2.0, lidTilt=0.0, lidCurv=0.01, gazeX=0.0, gazeY=0.0, pupilR=2.0)
    s.update(kw)
    return s


def test_lut_exact_at_nodes(tmp_path):
    p, f = _write(tmp_path)
    L = SL.ShadowLUT.load(p)
    st = _state(lidY0=3.0, lidTilt=0.05, lidCurv=0.03, gazeX=-10, gazeY=5, pupilR=3.0)
    r = L.factor(st, ANG[[0, 7, 90]], OFF[[1, 5]])
    exp = f[2, 2, 1, 0, 2, 1][[0, 7, 90]][:, [1, 5]]
    np.testing.assert_allclose(r, exp, atol=1e-6)
    assert isinstance(L.version, str) and len(L.version) >= 8


def test_lut_interpolates_linear(tmp_path):
    p, _ = _write(tmp_path)
    L = SL.ShadowLUT.load(p)
    st = _state(lidY0=1.37, lidTilt=0.021, lidCurv=0.017, gazeX=3.3, gazeY=-1.2, pupilR=2.4)
    ang = np.array([1.0, 13.0, 358.9]); off = np.array([0.025, 0.37])
    r = L.factor(st, ang, off)
    exp = (0.5 + 0.1 * 1.37 + 0.021 + 2 * 0.017 + 0.033 + 0.024 + 0.12)
    # angle is periodic: between 358 and 0 the table wraps (linear in the table's own values)
    for i, a in enumerate(ang):
        for j, o in enumerate(off):
            if a < 358:
                assert abs(r[i, j] - (exp + 0.001 * a + 0.3 * o)) < 1e-5
            else:
                t = (a - 358) / 2
                want = (1 - t) * (exp + 0.001 * 358 + 0.3 * o) + t * (exp + 0.3 * o)
                assert abs(r[i, j] - want) < 1e-5


def test_out_of_grid_is_nan(tmp_path):
    p, _ = _write(tmp_path)
    L = SL.ShadowLUT.load(p)
    for bad in (dict(lidY0=3.2), dict(gazeX=-12), dict(pupilR=1.9), dict(lidCurv=float("nan"))):
        st = _state(**bad)
        assert not L.in_grid(st)
        assert np.isnan(L.factor(st, ANG[:3], OFF[:2])).all()
    assert L.in_grid(_state())
    # offsets beyond the table: NaN (never extrapolated)
    r = L.factor(_state(), np.array([10.0]), np.array([0.0, 0.7, -0.2]))
    assert np.isfinite(r[0, 0]) and np.isnan(r[0, 1]) and np.isnan(r[0, 2])


def test_incomplete_lut_not_loadable(tmp_path):
    p, _ = _write(tmp_path, complete=False)
    with pytest.raises(SL.LutIncomplete):
        SL.ShadowLUT.load(p)


def test_lut_cost_matches_plan():
    g = dict(axes=dict(lidY0=[0] * 5, lidTilt=[0] * 3, lidCurv=[0] * 2, gazeX=[0] * 3, gazeY=[0] * 3, pupilR=[0] * 3),
             angles_deg=list(range(0, 360, 2)), offsets_mm=list(OFF))
    c = SL.lut_cost(g, s_per_render=20)
    assert c["renders"] == 810 + 27
    assert 4.5 < c["hours"] < 4.8


def test_unity_lut_job_and_numpy_reads():
    """integration (render server): the EditMode LutJobTests pass, and numpy/ShadowLUT read the C#-written file:
    the fake sampler's linear factor at every node."""
    from tests.unity_tests import assert_all_passed, run_editmode
    rows = run_editmode("LutJobTests")
    assert_all_passed(rows, ["WritesNpzNumpyCanRead", "ResumeFromCheckpoint", "RefusesOverBudget",
                             "RefusesMetaMismatch", "NolidShared"])
    L = SL.ShadowLUT.load("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/tests/lut/fake_linear.npz")
    ax = L.grid["axes"]
    st = dict(lidY0=2.0, lidTilt=-0.05, lidCurv=0.01, gazeX=5.0, gazeY=0.0, pupilR=3.0)
    r = L.factor(st, [90.0, 270.0], [0.0, 0.3])
    base = 0.5 + 0.2 - 0.05 + 0.02 + 0.05 + 0.15
    np.testing.assert_allclose(r, [[base + 0.09, base + 0.09 + 0.09], [base + 0.27, base + 0.27 + 0.09]], atol=1e-5)
    assert ax["gazeY"] == [0.0]


def test_free_axes_ignored(tmp_path):
    """head-model LUTs: the lid's tilt and curvature are the head's own (single grid values marked free): a frame's
    tilt/curv do not take it out of the grid."""
    ax = dict(AX); ax["lidTilt"] = [0.0]; ax["lidCurv"] = [0.02]
    f = np.ones((3, 1, 1, 3, 3, 2, len(ANG), len(OFF)), np.float32) * 0.7
    p = SL.write_lut(tmp_path / "lut.npz", dict(axes=ax, angles_deg=ANG.tolist(), offsets_mm=OFF.tolist(),
                                                free_axes=["lidTilt", "lidCurv"]), f)
    L = SL.ShadowLUT.load(p)
    st = _state(lidTilt=0.04, lidCurv=0.011)
    assert L.in_grid(st)
    np.testing.assert_allclose(L.factor(st, [0.0], [0.0]), [[0.7]], atol=1e-6)
    assert not L.in_grid(_state(lidY0=3.5))
