"""Shadow lookup table (Plan 2, Task 9): file format, grid, cost, loader and interpolator.

One file per session, LUT/<session>/lut.npz, a zip of .npy members (written by the Unity BuildLutJob's NpzWriter, or by
write_lut here for tests):
  factor[lidY0, lidTilt, lidCurv, gazeX, gazeY, pupilR, angle, offset]  float32, the lid shadow factor (withlid/nolid)
  pupil_px[6 state axes], noise[6 state axes]                            float32
  done[6 state axes]                                                    bool (checkpoint: nodes rendered)
  meta.json                                                             complete, grid, hashes, fingerprint, date
Angles are FRAME angles in degrees (image coordinates: 0 = image right, 90 = down), from the apparent pupil centre;
offsets are mm at the iris plane from the pupil edge (+ = outward into the iris).

ShadowLUT.factor() is multilinear over the 6 state axes, periodic-linear in angle and linear in offset. Outside the
grid (any state axis, or an offset beyond the table) the factor is NaN: never extrapolated. A LUT whose
meta.complete is false is never loaded (LutIncomplete).
"""
from __future__ import annotations

import datetime
import glob
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

STATE_AXES = ("lidY0", "lidTilt", "lidCurv", "gazeX", "gazeY", "pupilR")
DEFAULT_OFFSETS = [-0.1, 0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6]
DEFAULT_NAXIS = dict(lidY0=5, lidTilt=3, lidCurv=2, gazeX=3, gazeY=3, pupilR=3)
LUT_ROOT = Path("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/LUT")


class LutIncomplete(RuntimeError):
    pass


def lut_path(session: str) -> Path:
    return LUT_ROOT / session / "lut.npz"


# ------------------------------------------------------------------------------------------------------------------
# grid and cost
# ------------------------------------------------------------------------------------------------------------------

def default_grid(session: str, plan2_root: Path | None = None) -> dict:
    """axes spanning the 5-95 % range of the session's frame states (frame_states/*.npz), with DEFAULT_NAXIS values;
    angles every 2 deg; DEFAULT_OFFSETS."""
    from . import sessions as S
    root = Path(plan2_root or S.PLAN2) / session / "frame_states"
    cols = {k: [] for k in STATE_AXES}
    for f in sorted(glob.glob(str(root / "*.npz"))):
        z = np.load(f)
        for k in STATE_AXES:
            if k in z:
                cols[k].append(np.asarray(z[k], float).ravel())
    axes = {}
    for k in STATE_AXES:
        v = np.concatenate(cols[k]) if cols[k] else np.zeros(0)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            raise ValueError(f"no frame states for {session}: run frame_states first ({root})")
        lo, hi = np.percentile(v, [5, 95])
        n = DEFAULT_NAXIS[k]
        axes[k] = [float(lo)] if n == 1 or hi - lo < 1e-6 else [float(x) for x in np.linspace(lo, hi, n)]
    return dict(axes=axes, angles_deg=[float(a) for a in np.arange(0, 360, 2.0)], offsets_mm=list(DEFAULT_OFFSETS))


def lut_cost(grid: dict, s_per_render: float = 20.0) -> dict:
    """renders = withlid per state node + nolid per (gazeX, gazeY, pupilR) node; hours at s_per_render; disk."""
    n = {k: len(grid["axes"][k]) for k in STATE_AXES}
    withlid = int(np.prod([n[k] for k in STATE_AXES]))
    nolid = n["gazeX"] * n["gazeY"] * n["pupilR"]
    renders = withlid + nolid
    cells = withlid * len(grid["angles_deg"]) * len(grid["offsets_mm"])
    return dict(renders=renders, withlid=withlid, nolid=nolid, hours=renders * s_per_render / 3600.0,
                disk_gb=cells * 4 / 1e9)


# ------------------------------------------------------------------------------------------------------------------
# file format
# ------------------------------------------------------------------------------------------------------------------

def write_lut(path, grid: dict, factor, pupil_px=None, noise=None, done=None, meta_extra=None):
    """write a LUT file atomically (tmp + replace). complete = all done."""
    factor = np.asarray(factor, np.float32)
    shp = factor.shape[:6]
    done = np.ones(shp, bool) if done is None else np.asarray(done, bool)
    meta = dict(complete=bool(done.all()), grid=grid, date=datetime.datetime.now().isoformat(timespec="seconds"))
    meta.update(meta_extra or {})
    arrays = dict(factor=factor, pupil_px=np.zeros(shp, np.float32) if pupil_px is None else np.asarray(pupil_px, np.float32),
                  noise=np.zeros(shp, np.float32) if noise is None else np.asarray(noise, np.float32), done=done)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for k, a in arrays.items():
            b = io.BytesIO(); np.save(b, a); z.writestr(k + ".npy", b.getvalue())
        z.writestr("meta.json", json.dumps(meta, indent=1))
    tmp.replace(path)
    return path


def read_meta(path) -> dict:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("meta.json"))


# ------------------------------------------------------------------------------------------------------------------
# loader / interpolator
# ------------------------------------------------------------------------------------------------------------------

class ShadowLUT:
    def __init__(self, factor, grid, meta, pupil_px=None, noise=None, version="", path=None):
        self.F = np.asarray(factor, np.float32)
        self.grid = grid
        self.meta = meta
        self.axes = [np.asarray(grid["axes"][k], float) for k in STATE_AXES]
        self.free = set(grid.get("free_axes", []))       # single-valued axes that any state matches (head-model lid)
        self.angles = np.asarray(grid["angles_deg"], float)
        self.offsets = np.asarray(grid["offsets_mm"], float)
        self.pupil_px = pupil_px
        self.noise = noise
        self.version = version
        self.path = path

    @classmethod
    def load(cls, path) -> "ShadowLUT":
        path = Path(path)
        meta = read_meta(path)
        if not meta.get("complete"):
            raise LutIncomplete(f"{path}: meta.complete is false (the build is not finished); not loaded")
        z = np.load(path)
        done = z["done"]
        if not done.all():
            raise LutIncomplete(f"{path}: {int((~done).sum())} nodes not rendered")
        h = hashlib.sha1(json.dumps(meta, sort_keys=True).encode())
        h.update(z["factor"].tobytes())
        return cls(z["factor"], meta["grid"], meta, z["pupil_px"], z["noise"], h.hexdigest()[:10], path)

    def _corners(self, state):
        """per state axis: [(index, weight), ...] or None if out of grid."""
        out = []
        for k, ax in zip(STATE_AXES, self.axes):
            if k in self.free and len(ax) == 1:
                out.append([(0, 1.0)]); continue
            x = state.get(k) if isinstance(state, dict) else getattr(state, k, None)
            if x is None or not np.isfinite(x):
                return None
            x = float(x)
            if len(ax) == 1:
                if abs(x - ax[0]) > 1e-9:
                    return None
                out.append([(0, 1.0)]); continue
            if x < ax[0] - 1e-9 or x > ax[-1] + 1e-9:
                return None
            i = int(np.clip(np.searchsorted(ax, x, "right") - 1, 0, len(ax) - 2))
            t = float(np.clip((x - ax[i]) / (ax[i + 1] - ax[i]), 0, 1))
            out.append([(i, 1 - t), (i + 1, t)])
        return out

    def in_grid(self, state) -> bool:
        return self._corners(state) is not None

    def table(self, state):
        """the (n_angles, n_offsets) factor table interpolated at this state, or None out of grid."""
        C = self._corners(state)
        if C is None:
            return None
        T = np.zeros(self.F.shape[6:], np.float64)
        import itertools
        for combo in itertools.product(*C):
            w = 1.0
            idx = []
            for i, wi in combo:
                w *= wi; idx.append(i)
            if w > 0:
                T += w * self.F[tuple(idx)]
        return T

    def factor(self, state, angles_deg, offsets_mm) -> np.ndarray:
        """(len(angles), len(offsets)) factors; NaN out of grid (state or offset)."""
        a = np.atleast_1d(np.asarray(angles_deg, float)); o = np.atleast_1d(np.asarray(offsets_mm, float))
        out = np.full((len(a), len(o)), np.nan)
        T = self.table(state)
        if T is None:
            return out
        # angle: periodic linear over the table's angles (assumed evenly covering 360)
        A = self.angles; na = len(A); step = 360.0 / na
        aa = np.mod(a - A[0], 360.0) / step
        i0 = np.floor(aa).astype(int) % na; i1 = (i0 + 1) % na; ta = aa - np.floor(aa)
        Ta = (1 - ta)[:, None] * T[i0] + ta[:, None] * T[i1]        # (len(a), n_offsets)
        O = self.offsets
        ok = (o >= O[0] - 1e-9) & (o <= O[-1] + 1e-9)
        for j in np.where(ok)[0]:
            k = int(np.clip(np.searchsorted(O, o[j], "right") - 1, 0, len(O) - 2))
            t = float(np.clip((o[j] - O[k]) / (O[k + 1] - O[k]), 0, 1))
            out[:, j] = (1 - t) * Ta[:, k] + t * Ta[:, k + 1]
        return out

    def factor_at(self, state, angles_deg, offsets_mm) -> np.ndarray:
        """pointwise: factor at (angle_i, offset_i) pairs (same length); NaN out of grid."""
        a = np.asarray(angles_deg, float).ravel(); o = np.asarray(offsets_mm, float).ravel()
        res = np.full(len(a), np.nan)
        T = self.table(state) if len(a) else None
        if T is None:
            return res
        A = self.angles; na = len(A); step = 360.0 / na
        aa = np.mod(a - A[0], 360.0) / step
        i0 = np.floor(aa).astype(int) % na; i1 = (i0 + 1) % na; ta = aa - np.floor(aa)
        O = self.offsets
        ok = (o >= O[0] - 1e-9) & (o <= O[-1] + 1e-9)
        k = np.clip(np.searchsorted(O, o, "right") - 1, 0, len(O) - 2)
        to = np.clip((o - O[k]) / (O[k + 1] - O[k]), 0, 1)
        v = ((1 - ta) * ((1 - to) * T[i0, k] + to * T[i0, k + 1]) + ta * ((1 - to) * T[i1, k] + to * T[i1, k + 1]))
        res[ok] = v[ok]
        return res


# ------------------------------------------------------------------------------------------------------------------
# building (client of the Unity job "build_lut", full head + goggle setup)
# ------------------------------------------------------------------------------------------------------------------

def head_grid(session: str, plan2_root: Path | None = None) -> dict:
    """the default grid for the head-model lid: lidY0 / gaze / pupil spans as default_grid; the lid's tilt and
    curvature are the head's own -> single values, marked free."""
    g = default_grid(session, plan2_root)
    for k in ("lidTilt", "lidCurv"):
        g["axes"][k] = [float(np.median(g["axes"][k]))]
    g["free_axes"] = ["lidTilt", "lidCurv"]
    return g


def rig_params(session: str, led_dist_mm: dict | None = None, led_size_mm: float = 2.0, plan2_root: Path | None = None) -> dict:
    """RigParams for the job from the session's PCCR rig (rig_pccr.json): camera distance, LEDs along their fitted
    directions (from the cornea centre) at the given distances (default the nominal 22 mm)."""
    from . import pccr as PC
    from . import sessions as S
    rig = json.loads((Path(plan2_root or S.PLAN2) / session / "rig_pccr.json").read_text())
    az = rig["led_az_el"]; led_dist_mm = led_dist_mm or {}
    leds = []
    for name, (a, e) in (("LED_nasal", az[0:2]), ("LED_temporal", az[2:4])):
        p = PC.led_pos(a, e, led_dist_mm.get(name, PC.LED_DIST))
        leds.append(dict(name=name, x=float(p[0]), y=float(p[1]), z=float(p[2]), size=led_size_mm, intensity=150.0))
    return dict(camDist=float(rig["D"]), leds=leds, lidModel="head")


def build(session: str, led_dist_mm: dict | None = None, max_hours: float = 10.5, force: bool = False,
          s_per_render: float = 40.0, timeout_h: float = 14.0, plan2_root: Path | None = None) -> dict:
    from . import server_client as SC
    grid = head_grid(session, plan2_root)
    rp = rig_params(session, led_dist_mm, plan2_root=plan2_root)
    rh = hashlib.sha1(json.dumps(rp, sort_keys=True).encode()).hexdigest()[:10]
    cost = lut_cost(grid, s_per_render)
    out = lut_path(session)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"build_lut {session}: {cost['renders']} renders, ~{cost['hours']:.1f} h at {s_per_render:.0f} s/render -> {out}", flush=True)
    return SC.submit("build_lut", dict(grid=grid, out=str(out).replace("\\", "/"), max_hours=max_hours, force=force,
                                       s_per_render=s_per_render, rig_hash=rh, shadow_hash="", session=session,
                                       sampler="real", checkpoint_every=5, rig=rp),
                     timeout_s=timeout_h * 3600, on_progress=lambda f, m: print(f"  {f:5.1%} {m}", flush=True))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "build":
        for s in sys.argv[2:]:
            print(build(s))
