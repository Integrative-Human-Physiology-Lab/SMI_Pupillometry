"""BN's posterior corneal radius from the two P2 images (offsets measured by the unity-look agent, contact.py): scan R2 (Q2 -0.31,
CCT 0.55 fixed; and CCT 0.50 / 0.60 as a check). CPU."""
import os, json, copy, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import eyeoptics as EO
eye, sc, _ = EO.bn_eye(); cam = sc.cam; L = {l["name"]: l for l in sc.leds()}
src = {"T": L["LED_temporal [refit]"]["pos"], "N": L["LED_nasal [refit]"]["pos"]}
P1 = {k: EO.find_glint(eye, cam, p, "P1", box=(150, 1000, 350, 750))[0] for k, p in src.items()}
meas = {"N": np.array([-38, 3.0]), "T": np.array([41, -1.0])}
out = []
for cct in (0.50, 0.55, 0.60):
    for R2 in np.arange(6.0, 8.01, 0.2):
        S = copy.deepcopy(EO.SURF); S[1]["R"] = float(R2); S[1]["h0"] = cct; e = EO.Eye(eye.A, eye.a, eye.rp, surf=S)
        rel = {k: EO.find_glint(e, cam, src[k], "P2", box=(150, 1000, 300, 800))[0] - P1[k] for k in src}
        err = float(np.sqrt(np.mean([np.sum((rel[k] - meas[k]) ** 2) for k in src])))
        out.append(dict(cct=cct, R2=float(R2), N=rel["N"].tolist(), T=rel["T"].tolist(), rms_px=err)); print(cct, round(R2, 2), np.round(rel["N"], 1), np.round(rel["T"], 1), round(err, 2), flush=True)
best = min(out, key=lambda r: r["rms_px"]); print("best", best)
json.dump(dict(scan=out, best=best), open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/_scratch/p2_fit.json", "w"), indent=1)
