"""Plan 2, Task 11 step 1: golden analyze() outputs for 3 BN frames with the GUI defaults, saved BEFORE any edit of
iris_inspect_qt.analyze (the model hooks must leave them unchanged). Run once from analysis/."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyemodel import observations as OB
from eyemodel import sessions as S

FRAMES = [("06_L_Scratch", 530), ("05_R_Scratch", 124), ("01_Start_Baseline", 732)]


def golden_inputs():
    out = []
    for task, k in FRAMES:
        clip = S.clip_path("BN_070622", task)
        F = OB.read_frames(clip, range(k - OB.WARM, k + 1))
        out.append((clip, k, F))
    return out


if __name__ == "__main__":
    arrs = {}
    for i, (clip, k, F) in enumerate(golden_inputs()):
        o = OB.analyze_at(clip, k, F, defects=S.defects_for(clip))
        assert o.get("ok"), (clip, k)
        for key in ("pts", "miss", "up", "prof"):
            arrs[f"{i}_{key}"] = np.asarray(o[key])
        arrs[f"{i}_nc"] = np.float64(o["nc"])
    np.savez("tests/data/analyze_golden_bn.npz", **arrs)
    print({k: v.shape for k, v in arrs.items()})
