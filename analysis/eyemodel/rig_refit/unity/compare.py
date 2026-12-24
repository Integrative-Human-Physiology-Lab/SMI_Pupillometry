"""Glint check: real BN f531 (mirrored to the unflipped VirtualCam frame) vs Unity renders (previous state, rig_refit on, mirror
images off). Same detector for all (glintdet.py). Writes UNITY_CHECK/GLINT_CHECK.json and GLINT_SIDE_BY_SIDE.png."""
import json, numpy as np, cv2, glintdet as G
O = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"
A = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json")); MG = json.load(open(O + "mesh_glints.json"))["glints_unity_px"]
real = cv2.flip(cv2.imread(O + "real_f531_picture.png"), 1)
obs = {k: np.array(v) for k, v in A["observed_unity_px"].items()}
sph = {k: np.array(A["predicted_unity_px"][k]) for k in "TNM"}; mesh = {k: np.array(MG[k]["mesh"]) for k in "TNM"}
def det(img, ref):
    out = {}
    for k in "TN": d = G.main_glint(img, ref[k], win=60); out[k] = np.array([d["x"], d["y"]])
    d = G.medium_glint(img, ref["M"], win=25); out["M"] = np.array([d["x"], d["y"]]); out["M_tophat"] = d["tophat"]
    return out
shots = {"refit": "unity_refit.png", "refit, mirror_leds off": "unity_refit_mirror_leds_off.png", "previous state": "unity_prev_state.png"}
R = {}; imgs = {}
for nm, f in shots.items():
    im = cv2.imread(O + f); imgs[nm] = im; ref = obs if nm != "previous state" else {"T": (1136, 520), "N": (620, 489), "M": (757, 516)}
    d = det(im, ref); R[nm] = {k: dict(px=d[k].round(2).tolist(), err_vs_real_px=round(float(np.linalg.norm(d[k] - obs[k])), 2), dxdy=(d[k] - obs[k]).round(2).tolist(),
                                       err_vs_mesh_px=round(float(np.linalg.norm(d[k] - mesh[k])), 2)) for k in "TNM"}
    R[nm]["M"]["tophat"] = d["M_tophat"]; R[nm]["separation_px"] = round(float(np.linalg.norm(d["T"] - d["N"])), 1); R[nm]["medium_fraction"] = round(float(np.linalg.norm(d["M"] - d["N"]) / np.linalg.norm(d["T"] - d["N"])), 3)
R["real"] = dict({k: obs[k].round(2).tolist() for k in "TNM"}, separation_px=round(float(np.linalg.norm(obs["T"] - obs["N"])), 1), medium_fraction=round(float(np.linalg.norm(obs["M"] - obs["N"]) / np.linalg.norm(obs["T"] - obs["N"])), 3))
R["sphere model (refit, r 7.89 cornea)"] = {k: dict(px=sph[k].round(2).tolist(), err_vs_real_px=round(float(np.linalg.norm(sph[k] - obs[k])), 2)) for k in "TNM"}
R["scan-cornea mesh prediction (Unity geometry)"] = {k: dict(px=mesh[k].round(2).tolist(), err_vs_real_px=round(float(np.linalg.norm(mesh[k] - obs[k])), 2)) for k in "TNM"}
json.dump(R, open(O + "GLINT_CHECK.json", "w"), indent=1); print(json.dumps(R, indent=1))
# ---- picture: full frames + zooms, marks: real (green +), Unity detected (red x), refit sphere model (cyan circle), Unity-cornea mesh (yellow circle)
def mark(im, d, show_models=True):
    im = im.copy()
    for k in "TNM":
        x, y = obs[k]; cv2.drawMarker(im, (int(round(x)), int(round(y))), (0, 255, 0), cv2.MARKER_CROSS, 22, 1)
        if d is not None: cv2.drawMarker(im, (int(round(d[k][0])), int(round(d[k][1]))), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 1)
        if show_models:
            cv2.circle(im, tuple(int(round(v)) for v in sph[k]), 9, (255, 255, 0), 1); cv2.circle(im, tuple(int(round(v)) for v in mesh[k]), 13, (0, 255, 255), 1)
    return im
def zoom(im, c, h=45, s=4): x, y = int(c[0]), int(c[1]); z = im[y - h:y + h, x - h:x + h]; return cv2.resize(z, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
def label(im, t):
    im = im.copy(); cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1); cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA); return im
du = {k: np.array(R["refit"][k]["px"]) for k in "TNM"}; dp = {k: np.array(R["previous state"][k]["px"]) for k in "TNM"}
crop = lambda im: im[330:730, 480:1330]
top = np.hstack([label(crop(mark(real, None)), "REAL BN f531, mirrored (x = 1450 - x_picture)"), label(crop(mark(imgs["refit"], du)), "UNITY rig_refit ON (VirtualCam)")])
mid = np.hstack([label(crop(mark(imgs["previous state"], dp, False)), "UNITY previous state (rig_refit OFF)"), label(crop(mark(imgs["refit, mirror_leds off"], None)), "UNITY rig_refit ON, mirror_leds OFF")])
zr = [zoom(mark(real, None), obs[k]) for k in "NMT"]; zu = [zoom(mark(imgs["refit"], du), obs[k]) for k in "NMT"]
zrow = np.vstack([np.hstack(zr), np.hstack(zu)]); zrow = cv2.resize(zrow, (top.shape[1], int(zrow.shape[0] * top.shape[1] / zrow.shape[1])))
zrow = label(zrow, "zoom x4 around N | medium | T glint: top real, bottom Unity refit")
leg = np.zeros((90, top.shape[1], 3), np.uint8)
txt = ["green + real glint   red x Unity glint (same detector)   cyan o refit model (sphere cornea r 7.89)   yellow o refit LEDs on Unity's SCAN cornea",
       "Unity refit vs real (px): N %.1f  medium %.1f  T %.1f   |  Unity vs Unity-cornea prediction: N %.1f  medium %.1f  T %.1f" % (
           R["refit"]["N"]["err_vs_real_px"], R["refit"]["M"]["err_vs_real_px"], R["refit"]["T"]["err_vs_real_px"], R["refit"]["N"]["err_vs_mesh_px"], R["refit"]["M"]["err_vs_mesh_px"], R["refit"]["T"]["err_vs_mesh_px"]),
       "previous state vs real (px): N %.1f  T %.1f   separation real %.0f / refit %.0f / previous %.0f px" % (R["previous state"]["N"]["err_vs_real_px"], R["previous state"]["T"]["err_vs_real_px"], R["real"]["separation_px"], R["refit"]["separation_px"], R["previous state"]["separation_px"])]
for i, t in enumerate(txt): cv2.putText(leg, t, (8, 24 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(O + "GLINT_SIDE_BY_SIDE.png", np.vstack([top, mid, zrow, leg]))
