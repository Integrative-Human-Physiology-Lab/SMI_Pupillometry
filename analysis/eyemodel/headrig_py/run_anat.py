"""Anatomical-eye renders (defaults: Pentacam cornea + Meta OCT IrisMorph population mean at the frame's pupil radius, 950 nm),
apex-aimed LEDs, per-frame geometry from the real frame (pupil ellipse, lateral-arc limbus, framing offset in the rig),
N-only and T-only forward-trace renders for the power fit. usage: run_anat.py [frames comma list]"""
import sys, json, time, subprocess, os
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry")
from analysis.eyemodel import server_client as sc
B = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE"; TX = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/unity_eye/Assets/ThirdParty/Reference"; O = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/anat"
PY = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe"; MAG = 1.09
# real-frame geometry (geom_fit.py pupil ellipse; limbus_lateral.py): name, target json, picture, limbus (x, y, r), pupil r, lidY, gazeDown
F = {"BN_f531": (B + "/target_BN_f531.json", B + "/target_BN_f531_picture.png", (551.8, 508.2, 393.7), 241.4, 234, 0),
     "ML_f324": (B + "/target_ML_f324.json", B + "/target_ML_f324_picture.png", (757.3, 338.9, 398.9), 183.9, 100, 0),
     "DB_f530": (B + "/targets/DB_f530.json", B + "/targets/DB_f530_picture.png", (770.8, 478.1, 412.1), 220.3, 181, 0)}
want = sys.argv[1].split(",") if len(sys.argv) > 1 else list(F)
for name in want:
    tj, png, (lx, ly, lr), pr, lid, gd = F[name]; pf = round(pr / lr / MAG, 4); tex = f"{TX}/iris_{name}_anat.png"
    J = json.load(open(tj)); pc = J["pupil_centre_px"]
    subprocess.run([PY, "-I", B + "/scripts/py/make_iris_texture.py", png, tex, str(pc[0]), str(pc[1]), str(pr), str(lx), str(ly), str(lr), str(lid), "0.12", str(pf)], check=False, env=dict(os.environ, IRIS_TEX_RADIAL="0"))
    fr = dict(name=name, subject=name[:2], targetJson=tj, targetPng=png, irisTexture=tex, pupilFrac=pf, limbusR=lr, limbusX=lx, limbusY=ly, lidY=lid, gazeDownDeg=gd)
    for tag, cdn, cdt in (("N", 150, 0.001), ("T", 0.001, 150)):
        j = dict(frames=[fr], photons=500000, d0=24, aim0=3, ledR0=1.4, fixedLash=f'{name[:2]}:8,42,115,0.5', passes=0, thick0=1.88, round0=0.6, mode='margin', lashShape="curlup",
                 marginAlbedo=0.15, marginSmooth=0.9, roomOn=False, menOn=True, menH0=0.25, menR0=0.25, ambGrid="0", cdNasal=cdn, cdTemporal=cdt, beamHalfDeg=25, outDir=f"{O}/{name}/{tag}")
        t = time.time()
        try: print("RUN", name, tag, sc.submit('shadow_fit', j, timeout_s=3600)["total"], round(time.time() - t), flush=True)
        except Exception as e: print("FAIL", name, tag, e, flush=True)
