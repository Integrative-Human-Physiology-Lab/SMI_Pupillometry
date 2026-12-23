"""Lash-job input for the light-source test (2026-12-22). Frames 305 93 95 98 531 (f305 first = the same render camera as
margin_fix/raster, which geom_bn and the lash 3D use; aimPupil identical to input_basis_own.json).
  305 / 531: the frame entries of margin_fix/input_basis_own.json unchanged (the previous own-frame runs);
  93 / 95 / 98: eye pose (limbus calibration), true pupil radius and blob from lash_fix_input.py (_fix_input.json); lid border =
  the CoTracker border (checked by eye; the frames-dir lidBorder.npy of f93 is in the lash band, _scratch/borders_93_95_98.png).
Lights: the fitted glint LEDs AS THEY ARE (one linear LED-only shot per frame, basisLedShot) + the CoTracker source as an isotropic
goggle-fixed point light at az -1, el +10 (geom_bn rig frame about the globe centre, az + nasal = -x, -z toward the camera; the
frame already includes BN's goggleShiftMm 3, so no extra shift) at r = 150, 364, 1000 mm; each rendered ALONE (basisIsolate) with and
without lashes (basisNolash). Basis shots only: goggle enclosure / temple box / housing / hot mirror / room cast no shadow (they
would block a source beyond the camera; the eye cup, head, lids, lashes still do). Raster, ray-traced shadows, 1 mm source radius; intensity 345 cd x (r / 33 mm)^2 (the nasal LED's irradiance at the eye; only a
render scale - the least squares fits the weight).
usage: make_input.py gamma(0.30|0.45) out.json [width height]"""
import sys, json, numpy as np
gam, outp = sys.argv[1], sys.argv[2]; W, H = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1451, 1080)
D = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_src"
OWN = {f["frame"]: f for f in json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix/input_basis_own.json"))["frames"]}
J = json.load(open(f"{D}/_fix_input.json")); B = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/borders.npz"); X = np.arange(1451.0)
FR = []
for f in J["frames"]:
    if f["frame"] in OWN: FR.append(OWN[f["frame"]]); continue
    b = B[f"b85_f{f['frame']}"].astype(float); f["lidY"] = [float(np.interp(x, X, b)) for x in f["lidX"]]; FR.append(f)
def sdir(a, e):
    a, e = np.radians(a), np.radians(e); return np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
AZ, EL, RS = -1.0, 10.0, (150.0, 364.0, 1000.0); P = np.array([r * sdir(AZ, EL) for r in RS])
BASE = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix/input_basis_own.json"))
J2 = {k: v for k, v in BASE.items() if k not in ("frames", "basisLights", "lashes3dFile")}
J2.update(frames=FR, outDir=f"{D}/render_g{gam}", lashes3dFile=f"{D}/lashes_own_g{gam}.json", basisLights=[float(v) for v in P.ravel()], basisCd=[float(345.0 * (r / 33.0) ** 2) for r in RS], basisRadiusMm=1.0,
          basisOnly=True, basisPT=False, maxShadowDistanceMm=5000.0, basisNolash=True, basisLedShot=True, basisIsolate=True, goggleEnclosure=False, width=W, height=H,
          basisNoShadowFrom="GoggleEnclosure,TempleBox,Housing,HotMirror,Walls,Chair,ExperimentersDesk,Experimenters,Lamp,Floor,Ceiling,Door,Laptop,Person,Bead,BrockString,Seat")
json.dump(J2, open(outp, "w"), indent=0)
json.dump(dict(az=AZ, el=EL, r_mm=list(RS), cd=J2['basisCd'], pos_rig_mm=P.round(3).tolist(), frames=[f["frame"] for f in FR]), open(outp.replace(".json", "_sources.json"), "w"), indent=1)
print([f["frame"] for f in FR], P.round(1).tolist(), {k: J2[k] for k in ("aimPupilX", "aimPupilY", "goggleShiftMm", "hangFrac", "width", "height")})
