"""Rig fit client (Plan 2, Task 5): the camera + LEDs from a session's pilot observations, fitted by the Unity job
"fit_rig" (Le Grand eye, LEDs on the eye-cup rim, glint visibility in the full head + goggle setup).

run(session) -> PLAN2/<session>/rig_fit.json, glint_residuals.csv, glint_fit_sheet.png (observed red, predicted cyan).
Centres: the calibrated limbus (src "limbus"); sessions without one (CL) use the pupil centre (src "pupil", flagged).
R_limbus_px: the median calibrated limbus radius, else the median per-frame limbus_fit radius (flagged).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from . import observations as OB
from . import server_client as SC
from . import sessions as S

MISS = -1e9


def payload(obs: dict) -> dict:
    fr = [f for f in obs["frames"] if f.get("use", True)]
    cu, cv, src, nu, nv, tu, tv, clip, frame, Rl, Rsrc = [], [], [], [], [], [], [], [], [], [], []
    for f in fr:
        L = f["limbus"]
        if L["src"] == "calib":
            cu.append(L["x"]); cv.append(L["y"]); src.append(0); Rl.append(L["R"]); Rsrc.append("calib")
        else:
            cu.append(f["cx"]); cv.append(f["cy"]); src.append(1)
            if L.get("R"):
                Rl.append(L["R"]); Rsrc.append(L["src"])
        for side, (U, V) in (("nasal", (nu, nv)), ("temporal", (tu, tv))):
            g = f["glints"][side]
            U.append(g["u"] if g else MISS); V.append(g["v"] if g else MISS)
        clip.append(Path(f["clip"]).stem); frame.append(int(f["frame"]))
    calibR = [r for r, s in zip(Rl, Rsrc) if s == "calib"]
    R = float(np.median(calibR if calibR else Rl))
    return dict(cu=cu, cv=cv, src_pupil=src, nu=nu, nv=nv, tu=tu, tv=tv, clip=clip, frame=frame, R_limbus_px=R,
                R_limbus_src="calib" if calibR else "limbus_fit (approximate)", dist_bounds=[40.0, 120.0], dist_step=5.0)


# sessions without a calibrated limbus in their clips: the radius from the calibration pass's QC-good segments of
# another part of the same recording (CL: part _1, segments 0 and 3: 409.8 / 420.1 px) -- approximate, flagged
R_LIMBUS_OVERRIDE = {"CL_06012022_LEFT": (415.0, "calib QC-good segments of part _1 (409.8, 420.1 px); approximate")}
# the glint profile over the camera distance is flat (BN: median 0.65-0.87 px over 40-120 mm): D is not identifiable
# from glints, so the fit is reported at the thin-lens value (physics.camera_from_optics: 78 mm) and the profile kept
D_PHYSICS = 86.0   # goggle photos (2026-12-20): optical path ~86 mm; M12 ~15.5-16 mm at m 0.22


def run(session: str, plan2_root: Path | None = None, timeout_s: float = 3600, dist_bounds=None, tag="") -> Path:
    out = Path(plan2_root or S.PLAN2) / session
    obs = json.loads((out / "observations.json").read_text())
    pl = payload(obs)
    if session in R_LIMBUS_OVERRIDE:
        pl["R_limbus_px"], pl["R_limbus_src"] = R_LIMBUS_OVERRIDE[session]
    if dist_bounds is not None:
        pl["dist_bounds"] = list(dist_bounds)
    pl["out_dir"] = str(out / ("_profile" if tag else "")).replace("\\", "/")
    r = SC.submit("fit_rig", pl, timeout_s=timeout_s, on_progress=lambda f, m: print(f"  {f:4.0%} {m}", flush=True))
    r["R_limbus_px"] = pl["R_limbus_px"]; r["R_limbus_src"] = pl["R_limbus_src"]; r["session"] = session
    if tag:                                   # the distance profile run: kept beside, not the session's rig
        (out / f"rig_fit_{tag}.json").write_text(json.dumps(r, indent=1))
        return out / f"rig_fit_{tag}.json"
    prof = out / "rig_fit_profile.json"
    if prof.exists():
        r["dist_profile_full"] = json.loads(prof.read_text())["dist_profile"]
        r["note"] = ("camera distance fixed at the thin-lens value %.0f mm: the glint fit does not identify it "
                     "(see dist_profile_full)" % D_PHYSICS)
    p = out / "rig_fit.json"
    p.write_text(json.dumps(r, indent=1))
    with open(out / "glint_residuals.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "frame", "src", "gazeX", "gazeY", "eye_u", "eye_v", "res_nasal_px", "res_temporal_px", "occl_nasal", "occl_temporal"])
        for f in r["frames"]:
            w.writerow([f["clip"], f["frame"], f["src"], f["gazeX"], f["gazeY"], f["eye_u"], f["eye_v"], f["res_nasal_px"],
                        f["res_temporal_px"], f["occl_nasal"], f["occl_temporal"]])
    sheet(session, obs, r, out)
    return p


def sheet(session, obs, r, out):
    """observed glints red, predicted cyan, on crops of the pilot frames."""
    byk = {(Path(f["clip"]).stem, int(f["frame"])): f for f in obs["frames"]}
    need = {}
    for f in r["frames"]:
        o = byk.get((f["clip"], f["frame"]))
        if o is not None:
            need.setdefault(o["clip"], set()).add(int(f["frame"]))
    crops = []
    for clip, ks in need.items():
        F = OB.read_frames(clip, ks)
        for f in [f for f in r["frames"] if f["clip"] == Path(clip).stem]:
            o = byk[(f["clip"], f["frame"])]
            g = F.get(int(f["frame"]))
            if g is None:
                continue
            bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            for side in ("nasal", "temporal"):
                ob = o["glints"][side]
                if ob:
                    cv2.circle(bgr, (int(ob["u"]), int(ob["v"])), 14, (0, 0, 255), 3)
            for k in ("n", "t"):
                pu, pv = f[f"pred_{k}u"], f[f"pred_{k}v"]
                if pu is not None and np.isfinite(pu):
                    cv2.drawMarker(bgr, (int(pu), int(pv)), (255, 255, 0), cv2.MARKER_CROSS, 30, 3)
            cv2.drawMarker(bgr, (int(f["eye_u"]), int(f["eye_v"])), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 24, 2)
            d = int(2.6 * o["Rr"]); x0 = max(0, int(o["cx"]) - d); y0 = max(0, int(o["cy"]) - d)
            crop = bgr[y0:int(o["cy"]) + d, x0:int(o["cx"]) + d].copy()
            cv2.putText(crop, "%s f%d  N %.1f  T %.1f px" % (f["clip"][-12:], f["frame"], f["res_nasal_px"] or -1, f["res_temporal_px"] or -1),
                        (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            crops.append(crop)
    img = OB.contact_sheet(crops)
    hdr = np.zeros((70, img.shape[1], 3), np.uint8)
    cv2.putText(hdr, "%s rig fit: glints observed RED, predicted CYAN (+); eye centre x. D %.0f mm, fPx %.0f; median %.2f px, p90 %.2f px"
                % (session, r["cam"]["distMm"], r["cam"]["fPx"], r["median_px"], r["p90_px"]), (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.imwrite(str(out / "glint_fit_sheet.png"), np.vstack([hdr, img]))


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:] or list(S.SESSIONS):
        print(run(s, dist_bounds=[40.0, 120.0], tag="profile"))
        print(run(s, dist_bounds=[D_PHYSICS, D_PHYSICS]))
