"""Input for the lid-margin / PT-lash fix and the Task-3 renders (2026-12-22): BN frames 305 313 322 531 (task 3) + 200 80
(margin check vs real). Per frame from MEASURED data only, as step3_input.py:
  eye pose = limbus calibration (lash_job_input.py; f531 = the calibration reference itself, margin_input.json),
  lid border = the CORRECTED border f*_lidBorder.npy where it exists (80 305 313 322), else margin_input.json's contour (200:
  detector, 531: Valentin's spline),
  true pupil radius = eyesize_derive optics so the model's entrance pupil has the frame's real pupil radius (real r from
  edge_vs_gap_fixedborder.json where present; else the dark-blob radius x the blob->feyn ratio measured on 80/305/313),
  goggleShiftMm 3.0, camera aimed once at the FIRST frame's real pupil-blob centre (f305), lower lid 361 px below it.
usage: lash_fix_input.py out.json [ptSpp] [frames, e.g. 305,313,531,1096,1253]"""
import sys, json, subprocess, numpy as np, cv2
from scipy.optimize import brentq
PY = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe"; S = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py/"
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"; FRN = [305, 313, 322, 80, 200]; ORDER = [305, 313, 322, 531, 200, 80]
out = sys.argv[1]; spp = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if len(sys.argv) > 3: ORDER = [int(v) for v in sys.argv[3].split(",")]; FRN = [v for v in ORDER if v != 531]   # optional frame list (f305 first keeps the aim)
subprocess.run([PY, S + "lash_job_input.py", B + "/frames", out, ",".join(map(str, FRN))], check=True, capture_output=True)
sys.argv = ["x", out + ".deriv.json"]; exec(open(S + "eyesize_derive.py").read().split("out = {")[0])
(rmin, rmax), md = irm("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models_person/person_fe0de3e85a7a.irm"); K = 406.0 / 389.6
real = {d["frame"]: d for d in json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/feynman/edge_vs_gap_fixedborder.json"))}
MI = {f["frame"]: f for f in json.load(open(B + "/margin_input.json"))["frames"]}
def gray(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0), 0, 0
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); return z["gray"].astype(np.uint8), int(z["crop"][0]), int(z["crop"][1])
def blob(f):
    g, x0, y0 = gray(f); m = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4])
    return cen[k][0] + x0, cen[k][1] + y0, float(np.sqrt(st[k, 4] / np.pi))
ratio = 0.9746   # median feyn r / blob r on f80 f305 f313 (measured 2026-12-22, lash_fix_input first run)
J = json.load(open(out)); F = {f["frame"]: f for f in J["frames"]}
F[531] = dict(frame=531, pupilX=MI[531]["pupilX"], pupilY=MI[531]["pupilY"], lidX=MI[531]["lidX"], lidY=MI[531]["lidY"])
for f in (200,):
    if f in F: F[f]["lidX"], F[f]["lidY"] = MI[f]["lidX"], MI[f]["lidY"]
src = {}
for f, d in F.items():
    bx, by, br = blob(f); r = real[f]["r"] if f in real else br * ratio; src[f] = dict(r=r, r_src="feyn" if f in real else f"blob x {ratio:.4f}")
    d["pupilRmm"] = float(brentq(lambda q: K * pic_r_refr(q, md(q)) - r, rmin, rmax)); d["blobX"], d["blobY"] = float(bx), float(by)
    try:
        Bd = np.load(f"{B}/frames/f{f:05d}_lidBorder.npy", allow_pickle=False); d["lidY"] = [float(np.polyval(Bd, x)) for x in d["lidX"]]; src[f]["lid"] = "lidBorder.npy (corrected)"
    except FileNotFoundError:   # 2026-12-22: the margin_input contours were off (f200: the LASH line, 40 px high); two-line BORDER detector instead
        sys.path.insert(0, S); import lid_two_lines as LT
        g, x0, y0 = gray(f); gg = np.full((1080, 1451), 128, np.uint8); gg[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]
        dd = LT.detect(gg); d["lidY"] = [float(np.polyval(dd["border"], x)) for x in d["lidX"]]; src[f]["lid"] = f"lid_two_lines.detect border (measured {dd['border_meas']})"
J["frames"] = [F[f] for f in ORDER]
J.update(width=726, height=540, ptSpp=spp, ptBounces=4, ptNolash=spp > 0, goggleShiftMm=3.0, camMag=1.0, refractIris=True, goggleDark=True, reflections=True, dof=True, focusMm=70,
         anatomicalEye=True, irisModel="D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models_person/person_fe0de3e85a7a.irm",
         irisTexture="D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/iris_BN_stroma.png", irisBase=0.79, hideOldMargin=True,
         aimPupilX=J["frames"][0]["blobX"], aimPupilY=J["frames"][0]["blobY"], lowerLidY=J["frames"][0]["blobY"] + 361.0)
json.dump(J, open(out, "w")); json.dump(src, open(out.replace(".json", "_sources.json"), "w"), indent=1)
print([(f["frame"], round(f["pupilRmm"], 3), round(f["blobX"]), round(f["blobY"]), src[f["frame"]]["lid"]) for f in J["frames"]], "ratio", round(ratio, 4))
