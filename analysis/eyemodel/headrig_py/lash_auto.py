"""Automated lash loop (BN f531): small grid over strand count x length x nasal yaw/curl; each combo rendered with 2 lash
seeds, each render measured by lash_matcher (model root line), measurements averaged over seeds; score = number of
in-tolerance checks (length +-0.3 mm, curvature +-15 deg/mm, density +-20 %) over the reliable real segments, ties broken
by the summed normalised error. Writes UNITY_RENDERS/lash_match/auto/summary.md. usage: lash_auto.py [max_combos]"""
import sys, os, json, subprocess, itertools, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry")
from analysis.eyemodel import server_client as sc
B = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE"; TX = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/unity_eye/Assets/ThirdParty/Reference"; O = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash_match/auto"
PY = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe"; M = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/lash_matcher.py"
BN = dict(name="BN_f531", subject="BN", targetJson=B + "/target_BN_f531.json", targetPng=B + "/target_BN_f531_picture.png", irisTexture=TX + "/iris_BN.png", pupilFrac=0.545, limbusR=392, limbusX=566.04, limbusY=505.91)
base = dict(frames=[BN], photons=200000, d0=24, aim0=3, ledR0=1.4, passes=0, thick0=1.88, round0=0.6, mode='margin', lashShape="curlup", marginAlbedo=0.15, marginSmooth=0.9,
            roomOn=False, menOn=False, cdNasal=395, cdTemporal=150, lashTipDeg=50, lashTakeoffDeg=0, lashNasalTakeoffDeg=0, lashCentralBoost=0.8)
REAL = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531.json")); RS = {s["segment"]: s for s in REAL["segments"] if s.get("reliable")}
grid = list(itertools.product([100, 130, 160], [7.0, 8.5], [(-30, 60), (-45, 85)]))
maxc = int(sys.argv[1]) if len(sys.argv) > 1 else len(grid); os.makedirs(O, exist_ok=True); rows = []
for n, L, (yaw, tip) in grid[:maxc]:
    tag = f"n{n}_L{L}_yaw{yaw}_tip{tip}"; meas = []
    for seed in (0, 7):
        od = f"{O}/{tag}_s{seed}"; j = dict(base, fixedLash=f"BN:{L},42,{n},0.5", lashNasalYawDeg=yaw, lashNasalTipDeg=tip, lashSeed=seed, outDir=od)
        try: sc.submit('shadow_fit', j, timeout_s=3600)
        except Exception as e: print("FAIL", tag, seed, e, flush=True); continue
        env = dict(os.environ, R2P_NORM="skin")
        subprocess.run([PY, "-I", B + "/scripts/py/render_to_png.py", f"{od}/final_BN_f531_fw_full.f32", f"{od}.png", B + "/target_BN_f531_picture.png", B + "/target_BN_f531.json"], env=env, check=False, capture_output=True)
        subprocess.run([PY, "-I", B + "/scripts/py/rootline_smooth.py", f"{od}/final_BN_f531_lashroots.json", f"{od}_root.json"], check=False, capture_output=True)
        subprocess.run([PY, M, f"{od}.png", "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531.json", od, "--root-line", f"{od}_root.json", "--black-level", "3"], check=False, capture_output=True)
        if os.path.exists(od + ".json"): meas.append({s["segment"]: s for s in json.load(open(od + ".json"))["segments"] if "length_mm" in s})
    if not meas: continue
    ok = 0; err = 0.0; cells = []
    for k, r in RS.items():
        for q, tol, rel in (("length_mm", 0.3, False), ("curvature_deg_per_mm", 15, False), ("lashes_per_mm", 0.2, True)):
            v = [m[k][q] for m in meas if k in m and m[k].get(q) is not None]
            if not v or r.get(q) is None: continue
            mv = float(np.mean(v)); t = tol * abs(r[q]) if rel else tol; e = abs(mv - r[q]) / max(t, 1e-9); ok += e <= 1; err += min(e, 5)
            cells.append(f"s{k} {q[:4]} {mv:.2f}/{r[q]:.2f}")
    rows.append((ok, -err, tag, "; ".join(cells))); print("DONE", tag, ok, round(err, 2), flush=True)
rows.sort(reverse=True)
with open(f"{O}/summary.md", "w") as f:
    f.write("| combo | checks in tolerance | summed normalised error | per segment (model mean over 2 seeds / real) |\n|---|---|---|---|\n")
    for ok, ne, tag, c in rows: f.write(f"| {tag} | {ok} | {-ne:.2f} | {c} |\n")
print(open(f"{O}/summary.md").read())
