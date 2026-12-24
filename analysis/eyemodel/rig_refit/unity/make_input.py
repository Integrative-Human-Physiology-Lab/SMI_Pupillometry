"""Input for RigRefitDemo.cs (UNITY_VIEW2/rig_refit_input.json): the RIG_REFIT LEFT rig for BN_070622 LEFT f531 in the Unity rig frame.
Frame conversion: the refit's goggle frame (geom_bn / light_model: globe centre origin, mm, +y up, -z toward the camera, +x temporal
for the left eye) IS the Unity rig frame (SMI_Head_Rig local = world, mm, RigParams: x = subject's left = temporal for the left eye,
gaze along -z): identity, no axis flip. The camera basis (FW, UP, RT = UP x FW) is left-handed like Unity's (right = up x forward),
and the refit projection flips x (picture = W-1-sx), i.e. the unflipped VirtualCam image is the real picture mirrored: x_u = 1450 - x.
Pose: camera = geom_bn camera (m 1, roll 0 for BN_070622_L); eye = globe moved by T (joint limbus + both main glints at f531; dz(t)
interpolated); gaze: geom_bn (ax, ay) -> Unity gazeX = -ax (Unity +gazeX turns the cornea to +x; geom_bn +ax to -x), gazeY = ay.
Plate: medium.py convention: front surface through C0 + D FW (D = lens-to-plate along the camera axis, from the virtual lens),
eye-side normal (sin 45, 0, cos 45); D = 20 (RIG_REFIT: BN medium glint 1.6 px at D 20 with the temporal LED at 33 mm).
Plate outline: with the 42 x 48 pentagon CENTRED on the camera axis, the temporal LED's mirror path to the medium glint's corneal
point crosses the plane at u = -24.8 mm (3.8 mm beyond the edge; u = up x n): the medium glint could not exist. The plate's in-plane
position is not measured by anything (no plate edge is in the picture), so the outline is shifted in its own plane by plateShiftU =
-6 mm (nasal / toward the eye): the path then crosses 2.2 mm inside the edge, the camera footprint (u -12.7..+10.6) stays inside,
the nasal LED's direct ray still clears it (u -40), and NO glint position changes (same reflecting plane).
imageRadiusMm: HDRP spreads a sphere light's specular into a GGX lobe ~ its radius / distance: a 0.5 mm LED gives a ~50 px FWHM
blob instead of its true image in the cornea (~1.4 px radius for the mirror image 93 mm away), ~100x dimmer at the peak, so the
mirror image (0.4 % of the direct LED's irradiance) vanishes. The image light gets a near-point emitter (0.02 mm) so its glint keeps
its energy in about its true size; the direct LEDs keep the scene's 0.5 mm (lash-shadow penumbrae)."""

import json, numpy as np
OUT = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"
import sys
# emitter roles (emitter_size.py): diffuse + shadow light = the physical LED radius (<= 0.76 mm from the unsaturated medium glint; 0.5 kept);
# specular-only twin radius GLINT_R (temporal, nasal) = render calibration of HDRP's glint footprint to the real saturated footprint
# (glint_look.py: nasal 0.2 mm -> 375 vs 368 px; temporal: HDRP's footprint peaks at 551 px at 0.33 mm (real 824): the closest it gets)
# ledCd: temporal / nasal on-axis cd = the scene LEDs' 150 / 345 cd scaled to the refit distances for equal apex irradiance (first build,
# 2026-12-23 18:xx); fixed here so the glint footprint calibration does not depend on where the scene's own LEDs happen to sit
LED_R = 0.5; GLINT_R = [float(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0.33, 0.2]   # temporal, nasal
import os
BN = os.environ.get("RR_CORNEA_BN")   # path of a CORNEA_BN fit json -> f531 pose solved with BN's cornea (predict_f531_bn.json) + cornea_bn_input.json
p = json.load(open(OUT + ("predict_f531_bn.json" if BN else "predict_f531.json"))); s = p["solutions"]["limbus+T+N"]; cam = p["camera"]
if BN:
    cj = json.load(open(BN)); c_ = cj["cornea"]
    json.dump(dict(Rx=c_["Rx"], Ry=c_["Ry"], Q=c_["Q"], hMax=-1, source="BN's cornea from BN_070622_L glints (" + os.path.basename(BN) + ", rig_refit/cornea_fit.py)"),
              open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/cornea_bn_input.json", "w"), indent=1)
ax, ay = s["gaze_deg"]
inp = dict(source="RIG_REFIT PROPOSED_RIG_ALL.json (LEFT unit, BN_070622_L pose) + UNITY_CHECK/predict_f531.json (f531 eye pose, plate D 20 mm); analysis/eyemodel/rig_refit/unity/make_input.py",
           camPos=cam["C0"], camFwd=cam["FW"], camUp=cam["UP"], camVfov=cam["vfov_deg"],
           eyeT=s["T_mm"], gazeX=-ax, gazeY=ay,
           ledTemporal=p["LED_temporal"], ledNasal=p["LED_nasal"], platePoint=p["plate_point_mm"], plateNormal=p["plate_normal"], plateD=p["plate_D_mm"], plateShiftU=-6.0, imageRadiusMm=0.02, ledRadiusMm=LED_R, glintRadiusMm=GLINT_R, ledCd=[214.0, 4671.0],
           beamHalfDeg=25.0, mirrorR=0.995, nirTransmission=4e-4,
           predicted_unity_px={k: [1450 - v[0], v[1]] for k, v in s["pred"].items()},
           observed_unity_px={k: [1450 - v["x"], v["y"]] for k, v in p["observed"].items()})
json.dump(inp, open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json", "w"), indent=1)
print(json.dumps(inp, indent=1))
