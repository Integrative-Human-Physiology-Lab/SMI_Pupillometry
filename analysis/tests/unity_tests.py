"""EditMode test runner for the Unity eye rig (Plan 2, Task 1).

run_editmode(filter) runs the IrisModel.Tests EditMode tests whose full names match `filter` (a regex) INSIDE the
persistent render server (job "run_tests", TestRunnerApi, synchronous): the server usually holds the project, so a
second Unity with -runTests could not open it. Returns [{name, result, message}]. Skips (pytest.skip) when the Unity
Editor, not the server, holds the project.
"""
from __future__ import annotations

import pytest

from eyemodel import server_client as SC
from eyemodel import unity_render as ur


def run_editmode(filter: str = "", timeout_s: float = 1800) -> list[dict]:
    if ur.project_locked() and not ur.server_status():
        pytest.skip("unity_eye is open in the Unity Editor (not the render server): close it to run EditMode tests")
    r = SC.submit("run_tests", {"filter": filter}, timeout_s=timeout_s)
    return list(r.get("tests", []))


def assert_all_passed(rows: list[dict], expect: list[str]):
    names = {r["name"].split(".")[-1]: r for r in rows}
    for e in expect:
        assert e in names, f"EditMode test {e} did not run (ran: {sorted(names)})"
        assert names[e]["result"] == "Passed", f"{e}: {names[e]['result']} {names[e]['message']}"
