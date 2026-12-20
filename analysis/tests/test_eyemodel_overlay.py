"""Plan 2, Task 10: the overlay module (exclude / undo / no model), on a FAKE LUT and fake frame table."""
import numpy as np
import pytest

from eyemodel import frame_states as FS
from eyemodel import geometry as GE
from eyemodel import shadow_lut as SL
from eyemodel import shadow_overlay as OV

AX = dict(lidY0=[0.0, 1.0, 2.0, 3.0], lidTilt=[-0.1, 0.1], lidCurv=[0.0, 0.05], gazeX=[-15.0, 15.0],
          gazeY=[-10.0, 10.0], pupilR=[1.5, 4.0])
ANG = np.arange(0, 360, 2.0)
OFF = np.array([-0.1, 0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6])
CAM = GE.Cam(fPx=4400.0, distMm=78.0)
EYE = (700.0, 540.0)
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4"


def _angle_factor():
    """shadow from above: frame angle 270 (up) darkest (0.2), 1 at the bottom; a smooth cosine in angle."""
    f = 0.6 - 0.4 * np.sin(np.radians(ANG - 0.0)) * -1        # sin(270) = -1 -> 0.6 - 0.4 = 0.2 ... at 90: 1.0
    f = np.clip(f, 0, 1)
    shp = tuple(len(AX[k]) for k in SL.STATE_AXES)
    return np.broadcast_to(f[None, None, None, None, None, None, :, None], shp + (len(ANG), len(OFF))).astype(np.float32)


@pytest.fixture
def lut(tmp_path):
    p = SL.write_lut(tmp_path / "lut.npz", dict(axes=AX, angles_deg=ANG.tolist(), offsets_mm=OFF.tolist()),
                     _angle_factor())
    return SL.ShadowLUT.load(p)


def _table(n=10, lidY0=1.5, state=True):
    xs = np.linspace(-5, 5, 41)
    P = [GE.surface_point_xy(x, lidY0 - 0.02 * x * x, (0, 0), GE.DEFAULT_SPHERES, gap=0.02) for x in xs]
    uv = np.array([GE.model_to_frame(p, CAM, EYE) for p in P])
    coef = np.polyfit(uv[:, 0], uv[:, 1], 2)
    nan = np.full(n, np.nan)
    A = dict(gazeX=np.zeros(n), gazeY=np.zeros(n), eye_u=np.full(n, EYE[0]), eye_v=np.full(n, EYE[1]),
             lidY0=np.full(n, lidY0), lidCurv=np.full(n, 0.02), lidTilt=np.zeros(n), lid_rms_mm=np.zeros(n),
             pupilR_mm=np.full(n, 2.5), src_gaze=np.ones(n, np.int8), lid_coef=np.tile(coef, (n, 1)),
             glints=np.full((n, 2, 4), np.nan), fPx=np.float64(CAM.fPx), distMm=np.float64(CAM.distMm),
             px_per_mm=np.float64(66.4))
    A["glints"][:, 0] = [EYE[0] + 120, EYE[1] + 5, 1.0, 0]
    if not state:
        A["lidY0"] = nan
    return FS.FrameTable(A, dict(spheres=GE.DEFAULT_SPHERES)), coef


def _o(coef=None, Rr=160.0):
    t = np.radians(np.arange(0, 360, 1.0))
    pts = np.c_[EYE[0] + Rr * np.cos(t), EYE[1] + Rr * np.sin(t)]
    return dict(ok=True, cx=EYE[0], cy=EYE[1], Rr=Rr, pts=pts, miss=np.zeros(len(pts), bool), up=coef,
                ellipse=((EYE[0], EYE[1]), (2 * Rr, 2 * Rr), 0.0))


GRAY = np.full((1080, 1452), 100, np.uint8)


def test_thresholds_partition(lut):
    tab, coef = _table()
    m = OV.model_for_frame(GRAY, _o(coef), CLIP, 3, OV.ModelSettings(), lut=lut, table=tab)
    f = m["f_edge"]
    assert np.isfinite(f).all()
    assert (m["excl"] == (f < 0.40)).all()
    assert (m["undo"] == ((f >= 0.40) & (f < 0.98))).all()
    assert not m["nomodel"].any()
    assert not (m["excl"] & m["undo"]).any()
    assert m["excl"].any() and m["undo"].any() and (~m["excl"] & ~m["undo"]).any()
    # the darkest points are on top (frame angle ~270)
    ang = np.degrees(np.arctan2(m["pts"][:, 1] - EYE[1], m["pts"][:, 0] - EYE[0])) % 360
    assert np.all(np.abs(ang[m["excl"]] - 270) < 60)
    assert m["lut_version"] == lut.version


def test_undo_identity_when_factor_one():
    g = np.random.default_rng(0).integers(0, 255, (50, 60)).astype(np.uint8)
    out = OV.undo_image(g, np.ones(g.shape, np.float32), ambient=20.0, undo_below=0.98)
    np.testing.assert_array_equal(out, g.astype(np.float32))


def test_undo_bounded():
    g = np.full((10, 10), 200, np.uint8); g[0, 0] = 30
    il = np.full(g.shape, 0.5, np.float32); il[1, 1] = np.nan; il[2, 2] = 0.99
    out = OV.undo_image(g, il, ambient=20.0, undo_below=0.98)
    assert out.max() <= 255 and out.min() >= 0
    assert out[1, 1] == 200 and out[2, 2] == 200                       # NaN and >= undo_below: unchanged
    assert abs(out[0, 0] - (20 + (30 - 20) / 0.5)) < 1e-4
    assert out[5, 5] == 255                                            # 20 + 180/0.5 = 380 -> clipped


def test_nomodel_when_out_of_grid(lut):
    tab, coef = _table(lidY0=3.6)                                      # lid above the LUT's lidY0 range
    m = OV.model_for_frame(GRAY, _o(coef), CLIP, 3, OV.ModelSettings(), lut=lut, table=tab)
    assert m["nomodel"].all() and not m["excl"].any() and not m["undo"].any()
    assert np.all(m["illum"] == 1)


def test_no_state_no_change(lut):
    tab, coef = _table(state=False)
    o = _o(coef)
    m = OV.model_for_frame(GRAY, o, CLIP, 3, OV.ModelSettings(), lut=lut, table=tab)
    assert m["state"] is None and m["nomodel"].all()
    assert np.all(m["illum"] == 1)
    assert m["glint_pred"].max() == 0
    assert "no model" in m["message"]


def test_no_lut_for_clip(tmp_path):
    clip = "D:/x/KC_070222_LEFT_V0215_20780203_171243_03_R_Pupil.mp4"
    m = OV.model_for_frame(GRAY, _o(), clip, 3, OV.ModelSettings(), plan2_root=tmp_path, lut_root=tmp_path)
    assert m["nomodel"].all() and "no LUT" in m["message"]


def test_gui_lid_overrides_table_lid(lut):
    tab, coef = _table(lidY0=1.5)
    m0 = OV.model_for_frame(GRAY, _o(coef), CLIP, 3, OV.ModelSettings(), lut=lut, table=tab)
    assert m0["state"].lid_src == "table" and abs(m0["state"].lidY0 - 1.5) < 1e-9
    gui = coef.copy(); gui[2] += 25.0                                  # the GUI's lid 25 px lower
    m1 = OV.model_for_frame(GRAY, _o(gui), CLIP, 3, OV.ModelSettings(), lut=lut, table=tab)
    assert m1["state"].lid_src == "gui"
    assert m1["state"].lidY0 < 1.5 - 0.25
