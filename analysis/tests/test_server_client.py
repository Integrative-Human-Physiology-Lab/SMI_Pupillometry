"""Plan 2, Task 1: job framework in the render server (integration: real Unity server, GPU not needed)."""
import time

import pytest

from eyemodel import server_client as SC
from eyemodel import unity_render as ur
from tests.unity_tests import assert_all_passed, run_editmode


def test_client_echo():
    prog = []
    r = SC.submit("echo", {"a": 1, "sleep_s": 1.0}, timeout_s=900, on_progress=lambda f, m: prog.append((f, m)))
    assert r == {"a": 1, "sleep_s": 1.0}
    assert len(prog) >= 1


def test_client_timeout():
    with pytest.raises(TimeoutError):
        SC.submit("echo", {"sleep_s": 5.0}, timeout_s=1)
    time.sleep(0.5)
    assert ur.server_status() is not None                  # the server survives a client timeout
    assert SC.submit("echo", {"b": 2}, timeout_s=120) == {"b": 2}


def test_unknown_kind_fails():
    with pytest.raises(SC.JobFailed, match="unknown job kind"):
        SC.submit("no_such_kind", {}, timeout_s=120)


def test_run_editmode_reports():
    rows = run_editmode("JobRegistryTests")
    assert_all_passed(rows, ["FindsEchoJob", "EchoJobReturnsInput"])
