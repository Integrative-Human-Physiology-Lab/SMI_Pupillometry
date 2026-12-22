"""Step 1 render (2026-12-22): BN f200 with the anatomical eye, the person iris model at the DERIVED true pupil radius
(eyesize_derive.py: 3.588 mm puts the entrance pupil at BN's 255.2 px) and the refracted anterior chamber (refractIris).
usage: run_eyesize.py out_dir pupilRmm [refractIris 0/1] [extra json]"""
import sys, json
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry")
from analysis.eyemodel import server_client as sc
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/"
out, rp = sys.argv[1], float(sys.argv[2]); refr = len(sys.argv) < 4 or sys.argv[3] != "0"; extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
m = json.load(open(B + "margin_input.json")); fr = [f for f in m["frames"] if f["frame"] == extra.pop("frame", 200)]
for f in fr: f["pupilRmm"] = rp
job = dict(outDir=out, frames=fr, refPupilX=m["refPupilX"], refPupilY=m["refPupilY"], pxPerMm=m["pxPerMm"], seeds=[0], width=1451, height=1080,
           dof=True, focusMm=70, anatomicalEye=True, refractIris=refr, goggleDark=True, reflections=False,
           irisModel="D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models_person/person_fe0de3e85a7a.irm",
           irisTexture="D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/iris_BN_stroma.png", irisBase=0.79)
job.update(extra)
jid = sc.post("lash_multiframe", job); print("job", jid, flush=True)
print(json.dumps(sc.wait(jid, 3600, on_progress=lambda f, msg: print(f"{f:.2f} {msg}", flush=True)))[:1500])
