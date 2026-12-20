"""Plan 2, Task 6: EditMode frame-state tests, run inside the render server."""
from tests.unity_tests import assert_all_passed, run_editmode


def test_editmode_frame_states():
    rows = run_editmode("FrameStateTests")
    for r in rows:
        print(r["name"], r["result"], r["message"][:300])
    assert_all_passed(rows, ["GazeSignFromLimbus", "LidSpecRoundtrip", "NoLidGivesNaN"])
