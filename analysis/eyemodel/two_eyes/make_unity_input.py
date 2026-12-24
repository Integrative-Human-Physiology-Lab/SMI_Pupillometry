"""TWO_EYES -> UNITY_VIEW2/two_eyes_input.json for TwoEyesDemo.cs (Unity rig frame = the LEFT unit's RIG_REFIT frame: mm, -z to
the camera, +x temporal for the left eye; identical axes). Symmetric hardware: the RIGHT unit's LEDs and plate are the mirror images
of the left unit's about the goggle midplane x = -SEP/2; the right (virtual) camera is the mirrored left camera turned by R_rel^T
about the right cornea centre (the right camera's aim differs from the mirrored left one by R_rel, from the LED fits).
The face and the right eye are mirrored about the two eyes' midpoint (f531_pose.py: the right eye sits at the same seat in its unit as
the left eye in its own; IOD = SEP + 2 T_L,x); Gawain's nose ridge is then doubled with a ~3 mm offset (a wider, flat-topped bridge)."""
import json, numpy as np
import te_core as C
rig = C.rig; G = json.load(open(C.OUT + "parts/geometry.json")); SEP = G["S_mm"]; Rr = np.array(G["R_rel"]); O = np.array([0, 0, rig.COR_Z])
def mir(p): return np.array([-SEP - p[0], p[1], p[2]])
def mirv(v): return np.array([-v[0], v[1], v[2]])
def R2Lp(p): return mir(Rr.T @ (np.asarray(p, float) - O) + O)
def R2Lv(v): return mirv(Rr.T @ np.asarray(v, float))
import os
BNR = C.OUT + "parts/bn_rig36.json"   # BN-only LED pair with the nasal LED at r_n (bn_rig36.py): the demo's left unit, so BN's f531 glints fit
if os.path.exists(BNR):
    B = json.load(open(BNR)); LtL, LnL = np.array(B["LED_temporal"]), np.array(B["LED_nasal"]); lab = "bn_rig36"
else: LtL, LnL = np.array(G["LED_temporal_L"]), np.array(G["LED_nasal_L"]); lab = "geometry"
out = dict(left_leds_from=lab, source="TWO_EYES/parts/geometry.json (analysis/eyemodel/two_eyes)", sep=SEP, hardwareMirrorX=-SEP / 2, faceMirrorX=-34.1, rnMm=G["r_nasal_L"],
           leftNasal=LnL.tolist(), leftTemporal=LtL.tolist(),
           rightNasal=mir(LnL).tolist(), rightTemporal=mir(LtL).tolist(),   # symmetric hardware: mirror about x = -SEP/2
           rightCamPos=R2Lp(rig.C0).tolist(), rightCamFwd=R2Lv(rig.FW).tolist(), rightCamUp=R2Lv(rig.UP).tolist(), camVfov=12.93346,
           rRel=Rr.ravel().tolist(), beamHalfDeg=25.0, aim="back", nasalBeamHalfDeg=45.0, nasalAimDeg=47.0,   # N2/N 2.6 %, cd x2.1 (a 25-deg beam needs facing straight back and x72 cd: floods the nasal skin)
           note="aim back: the nasal LEDs face +z (straight back, normal to the goggle front); the N2 brightness (1-5 % of N) needs it, an apex-aimed LED sends ~0 to the other eye. cd rescaled so the own nasal glint keeps its brightness.")
json.dump(out, open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/two_eyes_input.json", "w"), indent=1)
print(json.dumps(out, indent=1))
