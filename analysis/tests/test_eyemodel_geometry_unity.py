"""Plan 2, Task 2: the EditMode geometry tests, run inside the render server."""
from tests.unity_tests import assert_all_passed, run_editmode


def test_editmode_eye_geometry():
    rows = run_editmode("EyeGeometryTests|JobRegistryTests")
    for r in rows:
        print(r["name"], r["result"], r["message"][:200])
    assert_all_passed(rows, ["MirrorFlipAndGazeSign", "CorneaSphereNearLeGrand", "InCupRejectsBehindEye",
                             "ShellLidMatchesLidBuilder", "FindsEchoJob", "EchoJobReturnsInput"])
