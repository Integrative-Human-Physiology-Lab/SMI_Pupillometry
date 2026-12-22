"""Task 2 check on the latest lash-job output (margin_strip/frames.json; skipped if absent): the model lid's posterior edge
(the strip) touches the globe within 0.1 mm, and the model occluding edge is within 3 px of the measured border on >= 80 %
of the columns inside the eye opening (pupil column +- 1.25 limbus radii)."""
import json, os, numpy as np, pytest
J = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_strip/frames.json"
@pytest.mark.skipif(not os.path.exists(J), reason="no lash-job output")
def test_posterior_edge_on_globe_and_border_match():
    for j in json.load(open(J)):
        E = np.array(j["edge"], float); assert E.shape[1] >= 6, "edge diagnostic without the strip flag"
        x, ym, yt, dep, fac, isS = E.T; px = 594.0 if j["frame"] == 531 else 566.0; f = np.abs(x - px) <= 1.25 * 6.12 * 66.8
        s = isS > 0.5
        assert s.sum() >= 20, f"f{j['frame']}: strip hit on only {s.sum()} columns"
        assert np.abs(dep[s]).max() <= 0.1, f"f{j['frame']}: strip posterior edge {np.abs(dep[s]).max():.3f} mm off the globe"
        assert (np.abs(yt - ym)[f] <= 3).mean() >= 0.8, f"f{j['frame']}: only {(np.abs(yt - ym)[f] <= 3).mean():.0%} of opening columns within 3 px"
