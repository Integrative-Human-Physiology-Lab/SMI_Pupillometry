"""Per-frame model states for whole clips (Plan 2, Task 6), Python side: the reader of frame_states/<clip>.npz written
by the Unity frame_states job (and write_table, the same format, for tests and fakes).

npz arrays (n frames): gazeX, gazeY, eye_u, eye_v, lidY0, lidCurv, lidTilt, lid_rms_mm, pupilR_mm, src_gaze
(0 none, 1 limbus, 2 pupil), lid_coef[n, 3] (the image lid curve the state was made from), glints[n, k, 4]
(u, v, rel, kind code; NaN rows = none); scalars fPx, distMm, px_per_mm; meta_json (kinds, sphere params, rig hash).
NaN in gazeX / lidY0 / pupilR_mm = no state for that frame.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import sessions as S

GAZE_SRC = {0: "none", 1: "limbus", 2: "pupil"}
DEFAULT_KINDS = ["P1", "P2", "P3", "P4", "ghost"]


@dataclass
class FrameState:
    gazeX: float
    gazeY: float
    eye_u: float
    eye_v: float
    lidY0: float
    lidCurv: float
    lidTilt: float
    pupilR: float               # true pupil radius, mm (cornea magnification removed)
    lid_rms_mm: float = float("nan")
    src_gaze: str = "limbus"
    lid_coef: np.ndarray | None = None
    lid_src: str = "table"      # "table" | "gui" (the GUI's lid replaced the table's)

    def as_dict(self):
        return dict(lidY0=self.lidY0, lidTilt=self.lidTilt, lidCurv=self.lidCurv, gazeX=self.gazeX, gazeY=self.gazeY,
                    pupilR=self.pupilR)


@dataclass
class FrameTable:
    arrays: dict
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def n(self):
        return len(self.arrays["gazeX"])

    @property
    def cam(self):
        from .geometry import Cam
        return Cam(fPx=float(self.arrays["fPx"]), distMm=float(self.arrays["distMm"]))

    @property
    def spheres(self):
        from .geometry import DEFAULT_SPHERES
        return self.meta.get("spheres", dict(DEFAULT_SPHERES))

    def state(self, frame: int) -> FrameState | None:
        A = self.arrays
        if frame < 0 or frame >= self.n:
            return None
        vals = [A[k][frame] for k in ("gazeX", "gazeY", "eye_u", "eye_v", "lidY0", "lidCurv", "lidTilt", "pupilR_mm")]
        if not np.all(np.isfinite(vals)):
            return None
        return FrameState(*[float(v) for v in vals], lid_rms_mm=float(A["lid_rms_mm"][frame]),
                          src_gaze=GAZE_SRC.get(int(A["src_gaze"][frame]), "none"),
                          lid_coef=np.asarray(A["lid_coef"][frame], float) if "lid_coef" in A else None)

    def glints(self, frame: int) -> list[dict]:
        G = self.arrays.get("glints")
        if G is None or frame < 0 or frame >= len(G):
            return []
        kinds = self.meta.get("kinds", DEFAULT_KINDS)
        out = []
        for u, v, rel, kd in G[frame]:
            if np.isfinite(u) and np.isfinite(v):
                out.append(dict(u=float(u), v=float(v), rel=float(rel), kind=kinds[int(kd)] if int(kd) < len(kinds) else str(int(kd)),
                                peak=None))
        return out


def table_path(clip: str, plan2_root: Path | None = None) -> Path:
    session = S.session_for_clip(clip) or "other"
    return Path(plan2_root or S.PLAN2) / session / "frame_states" / (Path(clip).stem + ".npz")


def load(clip: str, plan2_root: Path | None = None) -> FrameTable | None:
    p = table_path(clip, plan2_root)
    if not p.exists():
        return None
    z = np.load(p)
    A = {k: z[k] for k in z.files if k != "meta_json"}
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
    return FrameTable(A, meta, p)


def write_table(path, arrays: dict, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta_json=json.dumps(meta or {}), **arrays)
    return path
