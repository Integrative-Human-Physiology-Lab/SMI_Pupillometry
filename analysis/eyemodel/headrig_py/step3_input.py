"""Step 3 input (2026-12-22): 9 BN frames spanning the real edge-vs-gap bins (0-40: 305 312 790; 40-60: 775 796; 60-90: 800
1100; >90: 75 80). Per frame from MEASURED data only: eye pose (lash_job_input.py) + the CORRECTED lid border f*_lidBorder.npy (as the real curve), the TRUE pupil radius
that puts the model's entrance pupil at the frame's real pupil radius (eyesize_derive.py optics, goggleShiftMm 3.0 =
magnification 1.042 vs the rig), the lower-lid border 361 px below the pupil centre (measured on f200: 865 vs 504), camera
aimed once at the first frame's real pupil-blob centre. usage: step3_input.py out.json"""
import sys, json, subprocess, numpy as np, cv2
from scipy.optimize import brentq
PY = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe"; S = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py/"; B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames"
FR = [75, 80, 305, 312, 775, 790, 796, 800, 1100]; out = sys.argv[1]
subprocess.run([PY, S + "lash_job_input.py", B, out, ",".join(map(str, FR))], check=True, capture_output=True)
sys.argv = ["x", out + ".deriv.json"]; exec(open(S + "eyesize_derive.py").read().split("out = {")[0])
(rmin, rmax), md = irm("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models_person/person_fe0de3e85a7a.irm"); K = 406.0 / 389.6
real = {d["frame"]: d for d in json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/feynman/edge_vs_gap_fixedborder.json"))}
def blob(f):
    z = np.load(f"{B}/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.uint8); x0, y0 = [int(v) for v in z["crop"][:2]]
    m = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); return cen[k][0] + x0, cen[k][1] + y0
J = json.load(open(out))
for f in J["frames"]:
    r = real[f["frame"]]["r"]; f["pupilRmm"] = float(brentq(lambda q: K * pic_r_refr(q, md(q)) - r, rmin, rmax)); bx, by = blob(f["frame"])
    f["blobX"], f["blobY"] = float(bx), float(by)
    Bd = np.load(f"{B}/f{f['frame']:05d}_lidBorder.npy", allow_pickle=False)   # the CORRECTED border (the real curve's feyn.py uses it)
    f["lidY"] = [float(np.polyval(Bd, x)) for x in f["lidX"]]
J.update(width=726, height=540, ptSpp=512, ptBounces=4, goggleShiftMm=3.0, camMag=1.0, refractIris=True, goggleDark=True, reflections=False, dof=True, focusMm=70,
         anatomicalEye=True, irisModel="D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models_person/person_fe0de3e85a7a.irm",
         irisTexture="D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/iris_BN_stroma.png", irisBase=0.79,
         aimPupilX=J["frames"][0]["blobX"], aimPupilY=J["frames"][0]["blobY"], lowerLidY=J["frames"][0]["blobY"] + 361.0)
json.dump(J, open(out, "w")); print([(f["frame"], round(f["pupilRmm"], 3), round(f["blobX"]), round(f["blobY"])) for f in J["frames"]])
