"""Tests for the persistent Unity render server (RenderServer.Run + eyemodel.unity_render). Real renders.
Run from analysis/:  ../.venv/Scripts/python.exe -m pytest tests/test_render_server.py -v"""
import json
import time
import uuid

import cv2
import numpy as np
import pytest

from eyemodel import unity_render as ur

OUT = ur.RENDERS / "server_tests"
P = {"width": 480, "height": 360, "writeSeg": False,
     "leds": [{"name": "LED_high_a", "x": 5.0, "y": 6.0, "z": -20.0, "size": 1.0, "intensity": 300.0}]}
TIMINGS = OUT / "timings.json"


def uniq(**kw):
    """params never rendered before (so the cache cannot answer)."""
    return {**P, "exposureEV": -3.0 - 1e-6 * (uuid.uuid4().int % 100000), **kw}


def _log_timing(key, value):
    OUT.mkdir(parents=True, exist_ok=True)
    t = json.loads(TIMINGS.read_text()) if TIMINGS.exists() else {}
    t[key] = value
    TIMINGS.write_text(json.dumps(t, indent=1))


@pytest.fixture(autouse=True)
def _not_in_editor():
    if ur.project_locked() and not ur.server_status():
        pytest.skip("unity_eye is open in the Unity Editor: close it to run render tests")


def test_server_starts_once_and_renders_three_jobs():
    ur.stop_server()
    t0 = time.time()
    hb = ur.start_server()
    startup = time.time() - t0
    pids, times = set(), []
    for k in range(3):
        t = time.time()
        r = ur.render(uniq(), f"srv_job{k}", out_root=OUT)
        times.append(time.time() - t)
        assert r["lit"].exists() and r["iris_withlid"].exists()
        pids.add(ur.server_status()["pid"])
    _log_timing("startup_s", startup)
    _log_timing("raytraced_jobs_s", times)
    assert pids == {hb["pid"]}, f"jobs ran on several servers: {pids}"
    assert max(times[1:]) < 0.5 * startup, f"startup {startup:.1f} s, jobs {times}"


def test_render_many_pathtraced_timing():
    pt = dict(eyeModel="geometric", pathTracing=True, ptSamples=1024, illumLook=True, writeIllumination=False,
              emitterRadiance=1.0)
    t = time.time()
    res = ur.render_many([(uniq(**pt), "srv_pt0"), (uniq(**pt), "srv_pt1")], out_root=OUT)
    _log_timing("pathtraced_1024spp_two_jobs_s", time.time() - t)
    assert all(r["info"]["renderer"] == "pathtracer" for r in res)


def test_malformed_job_errors_and_server_survives():
    ur.start_server()
    pid = ur.server_status()["pid"]
    jid = ur.submit_raw("{ this is not json", "malformed")
    with pytest.raises(RuntimeError):
        ur.wait_job(jid, 120)
    assert (ur.SERVER_JOBS / f"{jid}.error").exists()
    r = ur.render(uniq(), "srv_after_error", out_root=OUT)
    assert r["lit"].exists()
    assert ur.server_status()["pid"] == pid


def _gray(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)


def test_server_output_matches_one_shot():
    q = uniq()
    rs = ur.render(q, "cmp", out_root=OUT / "via_server")
    ro = ur.render(q, "cmp", out_root=OUT / "one_shot", one_shot=True)
    a, b = _gray(rs["lit"]), _gray(ro["lit"])
    d = np.abs(a - b)
    _log_timing("server_vs_oneshot_lit_absdiff", {"mean": float(d.mean()), "p999": float(np.percentile(d, 99.9)),
                                                   "max": float(d.max())})
    assert d.mean() < 0.25 and np.percentile(d, 99.9) <= 3, (d.mean(), np.percentile(d, 99.9), d.max())
    fs = ur.shadow_factor(rs["iris_withlid"], rs["iris_nolid"])
    fo = ur.shadow_factor(ro["iris_withlid"], ro["iris_nolid"])
    m = np.isfinite(fs) & np.isfinite(fo)
    df = np.abs(fs[m] - fo[m])
    _log_timing("server_vs_oneshot_shadowfactor_absdiff", {"mean": float(df.mean()), "max": float(df.max())})
    assert np.array_equal(np.isfinite(fs), np.isfinite(fo))
    assert df.mean() < 0.005 and np.percentile(df, 99.9) < 0.05


def test_stop_server_releases_the_project():
    ur.start_server()
    assert ur.stop_server()
    assert ur._unity_pids_for(ur.PROJECT) == []
    assert not ur.project_locked()
    assert ur.server_status() is None
