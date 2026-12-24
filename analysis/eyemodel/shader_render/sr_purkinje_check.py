"""Check of the analytic eye (eyeoptics) on BN f531: P1 glints of the refit LEDs and the mirror image vs real, then the predicted
P2 / P3 / P4 positions vs the unity-look agent's measured offsets (UNITY_HELP/look_fixes_work/contact.py: picture px, relative to
the glint they are rigid with). Writes SHADER_RENDER/_scratch/purkinje_check.json. CPU only."""
import os, json, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import eyeoptics as EO
OUT = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/_scratch/"
REAL = {"T": (293.38, 548.97), "N": (772.53, 519.98), "M": (678.12, 534.53)}
MEAS = {"P2_n": ("N", (-38, 3)), "P2_t": ("T", (41, -1)), "S": ("N", (18, 26.6)), "N2": ("N", (64, -1)), "P4_n": (None, (396, 526))}

eye, sc, fitres = EO.bn_eye()
cam = sc.cam; L = {l["name"]: l for l in sc.leds()}
src = {"T": L["LED_temporal [refit]"]["pos"], "N": L["LED_nasal [refit]"]["pos"], "M": L["LED_temporal [refit] (mirror image)"]["pos"]}
res = dict(cornea_fit=dict(apex=eye.A.tolist(), axis=eye.a.tolist(), resid_median_mm=fitres, pupil_r_true=eye.rp))
print("cornea fit: apex", np.round(eye.A, 3), "axis", np.round(eye.a, 4), "resid median %.4f mm" % fitres)
P1 = {}
for k, p in src.items():
    xy, miss = EO.find_glint(eye, cam, p, "P1", box=(150, 1000, 350, 750))
    P1[k] = xy; e = np.hypot(*(xy - np.array(REAL[k]))); res["P1_" + k] = dict(model=xy.tolist(), real=REAL[k], err_px=float(e), miss_deg=miss)
    print("P1 %s model %s real %s err %.2f px (miss %.3f deg)" % (k, np.round(xy, 2), REAL[k], e, miss))
for kind in ("P2", "P3", "P4"):
    for k in ("T", "N"):
        xy, miss = EO.find_glint(eye, cam, src[k], kind, box=(150, 1000, 300, 800))
        rel = xy - P1[k]; res[f"{kind}_{k}"] = dict(model=xy.tolist(), rel_to_P1=rel.tolist(), miss_deg=miss,
                                                     reflectance=EO.fresnel0(*EO.SURF[{"P2": 1, "P3": 2, "P4": 3}[kind]]["n"]))
        print("%s %s at %s, rel to P1 %s, miss %.3f deg" % (kind, k, np.round(xy, 1), np.round(rel, 1), miss))
res["measured"] = {k: dict(rel_to=v[0], offset=v[1]) for k, v in MEAS.items()}
res["R_P1"] = EO.fresnel0(EO.N_AIR, EO.N_COR)
json.dump(res, open(OUT + "purkinje_check.json", "w"), indent=1)
