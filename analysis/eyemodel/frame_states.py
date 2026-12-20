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
        every = int(A["every"]) if "every" in A else 1
        if every > 1 and not np.isfinite(A["gazeX"][frame]):      # tables sampled every k frames: nearest sample
            lo, hi = max(0, frame - every + 1), min(self.n, frame + every)
            cand = [j for j in range(lo, hi) if np.isfinite(A["gazeX"][j])]
            if cand:
                frame = min(cand, key=lambda j: abs(j - frame))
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


# ------------------------------------------------------------------------------------------------------------------
# building the tables in Python (pccr.py mirrors the C# frame_states job; the shared server stays free)
# ------------------------------------------------------------------------------------------------------------------

LEGRAND_SPHERES = None


def _legrand():
    from . import pccr as PC
    return dict(sclera_R=PC.SCLERA_R, cornea_R=PC.CORNEA_R, cornea_centre=PC.CORNEA_C)


def build_session(session: str, every: int = 3, D: float = 78.0, plan2_root: Path | None = None, R_limbus_px=None):
    """frame_states/<clip>.npz for every pilot clip of a session: clip_obs (every `every` frames) -> per-session PCCR
    rig fit (LED directions) -> per-frame pose, LidSpec (Le Grand two-sphere eye), true pupil radius."""
    from . import observations as OB
    from . import pccr as PC
    from .geometry import Cam, lid_spec_from_curve
    root = Path(plan2_root or S.PLAN2) / session
    obs_files = []
    for clip in S.session_clips(session):
        p = root / "clip_obs" / (Path(clip).stem + ".npz")
        if not p.exists():
            p = OB.build_clip_obs(clip, every=every, out_root=Path(plan2_root or S.PLAN2))
        obs_files.append((clip, p))
    Z = [(clip, np.load(p)) for clip, p in obs_files]
    def obs(z):
        has_l = np.isfinite(z["lx"])
        c = np.where(has_l[:, None], np.c_[z["lx"], z["ly"]], np.c_[z["cx"], z["cy"]])
        return c, np.c_[z["gnu"], z["gnv"]], np.c_[z["gtu"], z["gtv"]], (~has_l).astype(int)
    Rl = np.concatenate([z["lR"][np.isfinite(z["lR"])] for _, z in Z])
    if R_limbus_px is None:
        R_limbus_px = float(np.median(Rl)) if len(Rl) else 392.0
    C, GN, GT, SP = [], [], [], []
    for _, z in Z:
        c, gn, gt, sp = obs(z)
        sel = np.where(np.isfinite(c[:, 0]) & np.isfinite(gn[:, 0]) & np.isfinite(gt[:, 0]))[0]
        sel = sel[np.linspace(0, len(sel) - 1, min(len(sel), 60)).astype(int)] if len(sel) else sel
        C.append(c[sel]); GN.append(gn[sel]); GT.append(gt[sel]); SP.append(sp[sel])
    rig = PC.fit_rig(*(np.concatenate(a) for a in (C, GN, GT)), np.concatenate(SP), R_limbus_px, D=D)
    cam = Cam(fPx=rig["fpx"], distMm=D); sph = _legrand()
    outs = []
    for clip, z in Z:
        c, gn, gt, sp = obs(z)
        n = len(c); idx = np.where(np.isfinite(c[:, 0]))[0]
        P, rms = PC.pose(c[idx], gn[idx], gt[idx], sp[idx], rig["LN"], rig["LT"], D, rig["fpx"]) if len(idx) else (np.zeros((0, 4)), np.zeros(0))
        A = {k: np.full(n, np.nan) for k in ("gazeX", "gazeY", "eye_u", "eye_v", "lidY0", "lidCurv", "lidTilt", "lid_rms_mm", "pupilR_mm", "rms_px")}
        A["gazeX"][idx], A["gazeY"][idx], A["eye_u"][idx], A["eye_v"][idx] = P.T
        A["rms_px"][idx] = rms
        A["src_gaze"] = np.where(np.isfinite(c[:, 0]), np.where(sp > 0, 2, 1), 0).astype(np.int8)
        A["lid_coef"] = np.asarray(z["lid"], float)
        ppm = rig["fpx"] / (D - PC.IRIS_Z)
        A["pupilR_mm"] = np.asarray(z["Rr"], float) / ppm / 1.13
        for i in idx:
            if np.all(np.isfinite(A["lid_coef"][i])):
                y0, cv_, t, r = lid_spec_from_curve(A["lid_coef"][i], cam, (A["eye_u"][i], A["eye_v"][i]),
                                                    (A["gazeX"][i], A["gazeY"][i]), sph, half_span_px=1.2 * z["Rr"][i],
                                                    centre_u=z["cx"][i])
                A["lidY0"][i], A["lidCurv"][i], A["lidTilt"][i], A["lid_rms_mm"][i] = y0, cv_, t, r
        G = np.full((n, 2, 4), np.nan)
        _, pn, pt = PC.predict(np.nan_to_num(A["gazeX"]), np.nan_to_num(A["gazeY"]), np.nan_to_num(A["eye_u"]),
                               np.nan_to_num(A["eye_v"]), D, rig["fpx"], rig["LN"], rig["LT"], np.zeros(n, int))
        ok = np.isfinite(A["gazeX"])
        G[ok, 0, :2] = pn[ok]; G[ok, 1, :2] = pt[ok]; G[ok, :, 2] = 1.0; G[ok, :, 3] = 0
        A["glints"] = G; A["fPx"] = np.float64(rig["fpx"]); A["distMm"] = np.float64(D); A["px_per_mm"] = np.float64(ppm)
        A["every"] = np.int64(z["every"]) if "every" in z.files else np.int64(every)
        meta = dict(spheres=sph, kinds=["P1", "P2", "P3", "P4", "ghost"], rig=dict(led_az_el=[float(v) for v in rig["led"]],
                    LN=rig["LN"].tolist(), LT=rig["LT"].tolist(), D=D, fpx=rig["fpx"], R_limbus_px=R_limbus_px,
                    median_px=rig["median_px"], p90_px=rig["p90_px"]), source="pccr.py (Python mirror of the C# frame_states job)")
        outs.append(write_table(root / "frame_states" / (Path(clip).stem + ".npz"), A, meta))
    (root / "rig_pccr.json").write_text(json.dumps(meta["rig"], indent=1))
    return outs
