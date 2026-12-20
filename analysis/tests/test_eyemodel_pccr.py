"""PCCR numpy mirror: glint law, synthetic rig recovery, slip vs rotation separation."""
import numpy as np

from eyemodel import pccr as PC


def test_glint_reflection_law():
    L = PC.led_pos(-42, 2); D = 78.0
    cc = PC.gaze_dir(np.array([5.0]), np.array([-3.0])) * PC.CORNEA_C
    P = PC.glint_point(L, D, cc)[0]
    n = (P - cc[0]) / PC.CORNEA_R
    u = lambda v: v / np.linalg.norm(v)
    assert abs(n @ u(np.array([0, 0, -D]) - P) - n @ u(L - P)) < 1e-9
    assert abs(np.linalg.norm(np.cross(n, u(u(np.array([0, 0, -D]) - P) + u(L - P))))) < 1e-9


def _synthetic(n=40, noise=0.5, seed=0, slip=None):
    rng = np.random.default_rng(seed)
    gx = rng.uniform(-12, 12, n); gy = rng.uniform(-8, 8, n); gx -= gx.mean() - PC.GAUGE_LEFT[0]; gy -= gy.mean() - PC.GAUGE_LEFT[1]
    eu = 760 + rng.uniform(-30, 30, n); ev = 530 + rng.uniform(-20, 20, n)
    if slip is not None:
        eu = eu + slip
    D, R = 78.0, 392.0; fpx = PC.fpx_for(D, R)
    LN, LT = PC.led_pos(-42, 1), PC.led_pos(52, -3)
    src = np.zeros(n, int)
    pc, pn, pt = PC.predict(gx, gy, eu, ev, D, fpx, LN, LT, src)
    N = lambda: rng.normal(0, noise, (n, 2))
    return pc + N(), pn + N(), pt + N(), src, (gx, gy, eu, ev), (LN, LT, D, fpx)


def test_fit_rig_recovers_leds():
    c, gn, gt, src, truth, (LN, LT, D, fpx) = _synthetic()
    r = PC.fit_rig(c, gn, gt, src, 392.0, D=78.0)
    assert np.allclose(r["led"], [-42, 1, 52, -3], atol=0.3), r["led"]
    assert r["median_px"] < 1.0
    gn[5] = gt[5]                                        # a merged / swapped glint
    r2 = PC.fit_rig(c, gn, gt, src, 392.0, D=78.0)
    assert np.allclose(r2["led"], [-42, 1, 52, -3], atol=0.5) and r2["rejected"] >= 1


def test_pose_separates_slip_from_rotation():
    c, gn, gt, src, (gx, gy, eu, ev), (LN, LT, D, fpx) = _synthetic(n=30, noise=0.3, seed=1)
    P, rms = PC.pose(c, gn, gt, src, LN, LT, D, fpx)
    assert np.abs(P[:, 0] - gx).max() < 0.5 and np.abs(P[:, 1] - gy).max() < 0.5
    assert np.abs(P[:, 2] - eu).max() < 2.0 and np.abs(P[:, 3] - ev).max() < 2.0


def test_pccr_matches_csharp_frame_states():
    """integration (render server): the numpy pose equals the C# frame_states job on the same synthetic frames."""
    from eyemodel import server_client as SC
    c, gn, gt, src, (gx, gy, eu, ev), (LN, LT, D, fpx) = _synthetic(n=12, noise=0.0, seed=3)
    P, _ = PC.pose(c, gn, gt, src, LN, LT, D, fpx)
    r = SC.submit("frame_states", dict(cu=c[:, 0].tolist(), cv=c[:, 1].tolist(), nu=gn[:, 0].tolist(), nv=gn[:, 1].tolist(),
                                       tu=gt[:, 0].tolist(), tv=gt[:, 1].tolist(), src_pupil=src.tolist(), fPx=fpx, distMm=D,
                                       R_limbus_px=392.0, ledN=LN.tolist(), ledT=LT.tolist()), timeout_s=900)
    assert np.abs(np.array(r["gazeX"]) - P[:, 0]).max() < 0.05
    assert np.abs(np.array(r["gazeY"]) - P[:, 1]).max() < 0.05
    assert np.abs(np.array(r["eye_u"]) - P[:, 2]).max() < 0.2
