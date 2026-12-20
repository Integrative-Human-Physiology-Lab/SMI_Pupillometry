"""Plan 2, Tasks 4-5: EditMode optics / optimiser / rig-fit tests, run inside the render server."""
from tests.unity_tests import assert_all_passed, run_editmode


def test_editmode_optics_and_rig_fit():
    rows = run_editmode("OptimTests|GlintOpticsTests|RigFitTests")
    for r in rows:
        print(r["name"], r["result"], r["message"][:300])
    assert_all_passed(rows, ["LmFitsRosenbrock", "SoftL1DownweightsOutlier", "P1OnAxisAtApex", "P1ObeysReflectionAndSides",
                             "P1OccludedByOccluder", "RecoversSyntheticRig", "RobustToSwappedGlints"])
