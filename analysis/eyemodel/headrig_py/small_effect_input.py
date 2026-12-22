"""Item 4 (2026-12-22): small-effect ground truth sequence. Two lid conditions: NEAR = BN f305 (border ~18 px above the pupil
top) and FAR = BN f80 (~90 px). Per condition 20 'pre' frames (no change) and 20 'post' frames rendered for each injected
size 0 (null), 0.3, 0.5, 1.0 px (peak change of the apparent margin radius in ONE sector; true scale: sectorMm = size / 74.4,
the measured apparent px per TRUE mm of margin, asym_f305/f80.json). Sector: picture angle 60 deg (upper right, near the lid;
Eye-frame phi = 180 - 60 = 120), raised cosine of full width 60 deg. Jitter like the real BN frames (measured): pupil position
SD 1.5 px (x) / 2.0 px (y) (limbus calibration, detrended 40-frame windows), lid border relative to the pupil SD 5.1 px (s90border,
1.4 s windows); the lid weight is refitted per frame, so the lashes move with the lid. The post frames share their jitter draws
across sizes (same 20 poses), independent of the pre draws. Lashes: the shape prior (input_pt2.json fields), raster, full
1451x1080, full shot only. Frame ids: cond*10000 + group*100 + i (cond 1 near / 2 far; group 0 pre, 1 post0, 2 post0.3,
3 post0.5, 4 post1.0). usage: small_effect_input.py out.json"""
import sys, json, numpy as np
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix"
J = json.load(open(B + "/input_pt2.json")); base = {f["frame"]: f for f in J["frames"]}
MPX = 74.4; SIZES = [0.0, 0.3, 0.5, 1.0]; THETA = 60.0; WIDTH = 60.0; rng = np.random.default_rng(7)
frames, meta = [], []
for cond, f0 in ((1, 305), (2, 80)):
    b = base[f0]; draws = {"pre": rng.normal(size=(20, 3)), "post": rng.normal(size=(20, 3))}
    groups = [("pre", 0, 0.0)] + [("post", g + 1, s) for g, s in enumerate(SIZES)]
    for nm, g, size in groups:
        for i in range(20):
            dx, dy, dl = draws[nm][i] * np.array([1.5, 2.0, 5.1])
            fr = dict(frame=cond * 10000 + g * 100 + i, pupilX=b["pupilX"] + dx, pupilY=b["pupilY"] + dy, lidX=b["lidX"], lidY=[y + dy + dl for y in b["lidY"]],
                      pupilRmm=b["pupilRmm"], sectorDeg=180.0 - THETA if size > 0 else 0.0, sectorWidthDeg=WIDTH if size > 0 else 0.0, sectorMm=size / MPX)
            frames.append(fr); meta.append(dict(frame=fr["frame"], cond="near" if cond == 1 else "far", base=f0, group=nm, size_px=size, dx=dx, dy=dy, dlid=dl))
K = {k: J[k] for k in ("refPupilX", "refPupilY", "pxPerMm", "goggleShiftMm", "camMag", "refractIris", "goggleDark", "dof", "focusMm", "anatomicalEye", "irisModel", "irisTexture", "irisBase",
                       "aimPupilX", "aimPupilY", "lowerLidY", "hangFrac", "takeoff", "yaw", "bend", "tubes", "tubeSides")}
K.update(frames=frames, seeds=[0], width=1451, height=1080, ptSpp=0, fullOnly=True, reflections=False, meniscus=False, hideOldMargin=True)
json.dump(K, open(sys.argv[1], "w")); json.dump(dict(theta_deg=THETA, width_deg=WIDTH, mpx=MPX, frames=meta), open(sys.argv[1].replace(".json", "_meta.json"), "w"), indent=1)
print(len(frames), "frames")
