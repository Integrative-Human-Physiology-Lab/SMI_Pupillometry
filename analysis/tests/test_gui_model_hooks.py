"""Plan 2, Task 11: the model hooks in iris_inspect_qt.analyze (illum, glint_pred) and the GUI settings keys.
No GUI is started (Valentin's running inspector shares analysis/_live)."""
import inspect
from pathlib import Path

import numpy as np
import pytest

from eyemodel import observations as OB
from eyemodel import sessions as S
from tests.make_golden_bn import FRAMES, golden_inputs

GOLD = Path(__file__).parent / "data" / "analyze_golden_bn.npz"


@pytest.fixture(scope="module")
def inputs():
    return golden_inputs()


def _run(clip, k, F, **kw):
    """analyze_at with extra analyze() kwargs (warm-up identical to the golden run)."""
    iq = OB.IQ(); det = OB.new_detector(); prev = None; dfx = S.defects_for(clip)
    for j in range(k - OB.WARM, k):
        o = iq.analyze(F[j], det, **OB.GUI_P, prev_el=prev, limbus_cal=S.limbus_cal_for(clip, j), defects=dfx)
        prev = o["ellipse"] if o.get("ok") else prev
    return iq.analyze(F[k], det, **OB.GUI_P, prev_el=prev, limbus_cal=S.limbus_cal_for(clip, k), defects=dfx, **kw)


def test_analyze_unchanged_without_model(inputs):
    z = np.load(GOLD)
    for i, (clip, k, F) in enumerate(inputs):
        o = _run(clip, k, F, illum=None, glint_pred=None)
        np.testing.assert_array_equal(o["pts"], z[f"{i}_pts"])
        np.testing.assert_array_equal(o["miss"], z[f"{i}_miss"])
        np.testing.assert_array_equal(np.asarray(o["up"]), z[f"{i}_up"])
        np.testing.assert_array_equal(o["prof"], z[f"{i}_prof"])
        assert (np.isnan(o["nc"]) and np.isnan(z[f"{i}_nc"])) or o["nc"] == z[f"{i}_nc"]


def test_analyze_excludes_nan_illum(inputs):
    clip, k, F = inputs[0]
    o0 = _run(clip, k, F)
    H, W = F[k].shape
    il = np.ones((H, W), np.float32)
    il[: int(o0["cy"]), :] = np.nan                          # everything above the pupil centre: below exclude
    o = _run(clip, k, F, illum=il)
    up_half = o["pts"][:, 1] < o0["cy"] - 2
    assert o["miss"][up_half].all()
    assert o["model_excl"][up_half].all() and not o["model_excl"][o["pts"][:, 1] > o0["cy"] + 2].any()


def test_glint_pred_ors_into_mask(inputs):
    clip, k, F = inputs[1]
    o0 = _run(clip, k, F)
    valid = np.where(~o0["miss"])[0]
    j = valid[len(valid) // 2]
    x, y = o0["pts"][j]
    gp = np.zeros(F[k].shape, np.uint8)
    import cv2
    cv2.circle(gp, (int(x), int(y)), 4, 255, -1)
    o = _run(clip, k, F, glint_pred=gp)
    assert o["glmask"][int(y), int(x)] > 0
    near = np.hypot(o["pts"][:, 0] - x, o["pts"][:, 1] - y) < 2
    assert o["miss"][near].all()


def test_params_dict_has_model_keys():
    iq = OB.IQ()
    keys = ("model_shadow_show", "model_glint_mask_show", "model_apply", "model_excl_below_pct",
            "model_undo_below_pct", "model_ambient", "model_lut_version")
    assert tuple(iq.MODEL_KEYS) == keys
    src = inspect.getsource(iq.Main._modelParams)
    for k in keys:
        assert k in src, k
    assert "MODEL_KEYS" in inspect.getsource(iq.Main._applyModelParams)
    assert "_modelParams" in inspect.getsource(iq.Main._paramsDict)
    assert "_applyModelParams" in inspect.getsource(iq.Main._applyParams)
    # defaults are OFF
    d = iq.MODEL_DEFAULTS
    assert d["model_shadow_show"] is False and d["model_glint_mask_show"] is False and d["model_apply"] is False
    assert d["model_excl_below_pct"] == 40 and d["model_undo_below_pct"] == 98


def test_batch_analyze_with_model_no_state_is_unchanged(inputs, tmp_path):
    """the batch entry: no LUT / no state for the frame -> the first-pass analyze output, untouched."""
    from eyemodel import shadow_overlay as SO
    clip, k, F = inputs[0]
    iq = OB.IQ(); dfx = S.defects_for(clip)
    o_plain = _run(clip, k, F)
    det = OB.new_detector(); prev = None
    for j in range(k - OB.WARM, k):
        o = iq.analyze(F[j], det, **OB.GUI_P, prev_el=prev, limbus_cal=S.limbus_cal_for(clip, j), defects=dfx)
        prev = o["ellipse"] if o.get("ok") else prev
    o, m = SO.analyze_with_model(iq.analyze, F[k], det, clip, k, plan2_root=tmp_path, lut_root=tmp_path,
                                 **OB.GUI_P, prev_el=prev, limbus_cal=S.limbus_cal_for(clip, k), defects=dfx)
    assert m["nomodel"].all() and "no LUT" in m["message"]
    np.testing.assert_array_equal(o["pts"], o_plain["pts"])
    np.testing.assert_array_equal(o["miss"], o_plain["miss"])
    assert "model" not in o
