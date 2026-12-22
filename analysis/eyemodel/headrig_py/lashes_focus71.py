"""Focus-71 variant of the measured 3D lashes (2026-12-22): same roots (anterior margin point A) and picture points as
LASH_MATCH/depth/BN_lashes_3d.json, each point re-placed on its camera ray at the depth of _stageC_focus71.json (lam, defocus
at focus 71 mm; lash index = order in BN_lashes_3d.json frames[f].lashes, checked by count). Camera = the json's meta.camera (the
lash job's camera, picture x mirrored). Check: the same reconstruction with lam_defocus must reproduce polyline_xyz_mm where
lam_combined == lam_defocus. Writes the job format (lash3d_to_job.py). usage: lashes_focus71.py out.json"""
import sys, json, numpy as np
D = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth"; A = json.load(open(D + "/BN_lashes_3d.json")); C71 = json.load(open(D + "/_stageC_focus71.json"))
J70 = {l["id"]: l for l in json.load(open(D + "/BN_lashes_3d_for_job.json"))["lashes"]}
cam = A["meta"]["camera"]; C = np.array(cam["C"]); Fw, Up, Rt = (np.array(cam[k]) for k in ("fwd", "up", "right")); F = cam["f_px"]; W, H = cam["picture"]
def ray(px, py):
    sx, sy = W - 1 - px, H - py; d = Fw + Rt * (sx - W / 2) / F + Up * (sy - H / 2) / F; return d / np.linalg.norm(d)
out, err = [], []
for fr, fd in A["frames"].items():
    ls = fd["lashes"]; st = C71.get(fr, [])
    if len(st) != len(ls): print("count mismatch", fr, len(st), len(ls)); continue
    for l, s in zip(ls, st):
        if not l.get("rooted") or l["id"] not in J70: continue
        pts = l["points"]; lam = s["lam"]
        if len(lam) != len(pts): print("point mismatch", l["id"]); continue
        for p in pts:
            if abs(p["lam_combined"] - p["lam_defocus"]) < 1e-6: err.append(np.linalg.norm(C + ray(*p["px"]) * p["lam_defocus"] - np.array(p["xyz_mm"])))
        P = [l["root_xyz_mm"]] + [list(C + ray(*p["px"]) * lm) for p, lm in zip(pts, lam)]
        j = J70[l["id"]]; out.append(dict(frame=int(fr), id=l["id"] + "_f71", pts=P, width_mm=j.get("width_mm", -1), width_tip=j.get("width_tip", -1), transmit=j.get("transmit", 0.0)))
print("reconstruction check (focus 70): median |dxyz|", float(np.median(err)) if err else None, "mm, max", float(np.max(err)) if err else None, "n", len(err))
json.dump(dict(space="rig", source="lashes_focus71.py from BN_lashes_3d.json + _stageC_focus71.json", lashes=out), open(sys.argv[1], "w")); print(len(out), "lashes")
