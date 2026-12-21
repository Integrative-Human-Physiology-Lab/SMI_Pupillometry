"""Transfer test of the BN-fitted emission model (LED sleeve 2 mm / r 1.8 mm, nasal aim x+8 y+3, beam 25 deg) to ML f324,
DB f530, DB f924 (+ BN f531 again with the radial-albedo texture and the pupil fundus return): nasal-only and
temporal-only renders per frame; only cdN/cdT and the iris albedo are refitted afterwards (fan_compose / iris_only_fit)."""
import sys, json, time, subprocess
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry")
from analysis.eyemodel import server_client as sc
B = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE"; TX = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/unity_eye/Assets/ThirdParty/Reference"; O = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/aimfit"; import shutil, os
PY = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe"
F0 = [("BN_f531", B + "/target_BN_f531.json", B + "/target_BN_f531_picture.png", (566.04, 505.91, 392), 234, 0, None),
     ("ML_f324", B + "/target_ML_f324.json", B + "/target_ML_f324_picture.png", (740, 414, 372), 100, 0, None),
     ("DB_f530", B + "/targets/DB_f530.json", B + "/targets/DB_f530_picture.png", (765, 490, 370), 181, 0, None),
     ("DB_f924", B + "/targets/DB_f924.json", B + "/targets/DB_f924_picture.png", (768, 565, 372), 248, 7, None)]
F = [f for f in F0 if f[0] != "DB_f924"]
EM = dict(tubeDepth=2.0, tubeRadius=1.8, aimNasal=dict(x=8, y=3), beamHalfDeg=25)
for name, tj, png, (lx, ly, lr), lid, gd, _ in F:
    J = json.load(open(tj)); pc = J["pupil_centre_px"]; pr = J["pupil_radius_px"]; pf = round(pr / lr / 1.13, 3); tex = f"{TX}/iris_{name}_flat.png"   # detail-only albedo, NO radial profile (the radial profile also carries the real lighting)
    import os; subprocess.run([PY, "-I", B + "/scripts/py/make_iris_texture.py", png, tex, str(pc[0]), str(pc[1]), str(pr), str(lx), str(ly), str(lr), str(lid), "0.12", str(pf)], check=False, env=dict(os.environ, IRIS_TEX_RADIAL="0"))
    fr = dict(name=name, subject=name[:2], targetJson=tj, targetPng=png, irisTexture=tex, pupilFrac=pf, limbusR=lr, limbusX=lx, limbusY=ly, lidY=lid, gazeDownDeg=gd)
    for ax in (0, 4):
      os.makedirs(f"{O}/x{ax}/{name}", exist_ok=True); shutil.copytree(f"D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/transfer2/{name}/T", f"{O}/x{ax}/{name}/T", dirs_exist_ok=True)
      EM["aimNasal"] = dict(x=ax, y=3)
      for tag, cdn, cdt in (("N", 150, 0.001),):
        j = dict(frames=[fr], photons=500000, d0=24, aim0=3, ledR0=1.4, fixedLash=f'{name[:2]}:8,42,115,0.5', passes=0, thick0=1.88, round0=0.6, mode='margin', lashShape="curlup",
                 marginAlbedo=0.15, marginSmooth=0.9, roomOn=False, menOn=True, menH0=0.25, menR0=0.25, ambGrid="0", cdNasal=cdn, cdTemporal=cdt, outDir=f"{O}/x{ax}/{name}/{tag}", **EM)
        t = time.time()
        try: print("RUN", ax, name, tag, sc.submit('shadow_fit', j, timeout_s=3600)["total"], round(time.time() - t), flush=True)
        except Exception as e: print("FAIL", name, tag, e, flush=True)
