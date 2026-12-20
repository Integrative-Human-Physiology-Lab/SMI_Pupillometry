"""Tests for the Python driver of the Unity eye rig (eyemodel.unity_render). Real headless renders.
Run from analysis/:  ../.venv/Scripts/python.exe -m pytest tests/test_unity_render.py -v"""
import time
import uuid

import numpy as np
import pytest

from eyemodel import unity_render as ur

OUT = ur.RENDERS / "wrapper_tests"
P = {"width": 480, "height": 360, "lidY0": 2.0,
     "leds": [{"name": "LED_high_a", "x": 5.0, "y": 6.0, "z": -22.5, "size": 1.0, "intensity": 300.0}]}


@pytest.fixture(autouse=True)
def _not_locked():
    if ur.project_locked() and not ur.server_status():
        pytest.skip("unity_eye is open in the Unity Editor: close it to run render tests")


def test_render_returns_paths_and_caches():
    r1 = ur.render(P, "w_basic", out_root=OUT)
    for k in ("lit", "iris_withlid", "iris_nolid"):
        assert r1[k].exists(), k
    assert r1["info"]["shadowMode"] in ("raytraced", "shadowmap")
    t0 = time.time()
    r2 = ur.render(P, "w_basic", out_root=OUT)
    assert time.time() - t0 < 2.0
    assert r2["lit"] == r1["lit"]


def test_timeout_kills_unity():
    p = {**P, "exposureEV": -3.0 - 1e-6 * (uuid.uuid4().int % 1000)}   # unique params: never cached
    with pytest.raises(TimeoutError):
        ur.render(p, "w_timeout", timeout_s=1, out_root=OUT)
    assert ur._unity_pids_for(ur.PROJECT) == []


def test_shadow_factor_range():
    r = ur.render(P, "w_basic", out_root=OUT)
    f = ur.shadow_factor(r["iris_withlid"], r["iris_nolid"])
    assert f.dtype == np.float32
    v = f[np.isfinite(f)]
    assert v.size > 1000
    assert v.min() >= 0.0 and v.max() <= 1.05, (v.min(), v.max())
    assert np.isnan(f[0, 0])
