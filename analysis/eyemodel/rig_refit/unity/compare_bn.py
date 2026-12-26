"""Glint check with BN's own cornea ('cornea bn', RIG_REFIT/CORNEA_BN joint fit) vs the real BN f531 (mirrored), same detector.
Writes UNITY_CHECK/GLINT_CHECK_BN.json and GLINT_SIDE_BY_SIDE_BN.png (real | Unity BN | Unity BN mirror_leds off | the scan render
before the crash, + x4 zooms)."""
import json, numpy as np, cv2, glintdet as G
O = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"; A = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json"))
obs = {k: np.array(v) for k, v in A["observed_unity_px"].items()}; pred = {k: np.array(A["predicted_unity_px"][k]) for k in "TNM"}
real = cv2.flip(cv2.imread(O + "real_f531_picture.png"), 1)
def det(im):
    d = {k: G.main_glint(im, obs[k], win=60) for k in "TN"}; m = G.medium_glint(im, obs["M"])
    out = {k: np.array([d[k]["x"], d[k]["y"]]) for k in "TN"}; out["M"] = np.array([m["x"], m["y"]]); return out, dict(T_area=d["T"]["area"], N_area=d["N"]["area"], M_tophat=m["tophat"])
R = {"real": {k: obs[k].round(2).tolist() for k in "TNM"}, "BN-cornea model prediction (f531 pose)": {k: dict(px=pred[k].round(2).tolist(), err=round(float(np.linalg.norm(pred[k] - obs[k])), 2)) for k in "TNM"}}
ims = {}
import os
for nm, f in (("Unity cornea bn", "unity_bn.png"), ("Unity cornea bn, mirror_leds off", "unity_bn_mirror_off.png" if os.path.exists(O + "unity_bn_mirror_off.png") else "unity_refit_mirror_leds_off.png"), ("Unity scan cornea (pre-crash v3)", "unity_refit.png")):
    im = cv2.imread(O + f); ims[nm] = im; d, extra = det(im)
    R[nm] = {k: dict(px=d[k].round(2).tolist(), err_vs_real=round(float(np.linalg.norm(d[k] - obs[k])), 2), err_vs_model=round(float(np.linalg.norm(d[k] - pred[k])), 2)) for k in "TNM"}; R[nm].update(extra)
    R[nm]["separation"] = round(float(np.linalg.norm(d["T"] - d["N"])), 1)
R["real"]["separation"] = round(float(np.linalg.norm(obs["T"] - obs["N"])), 1)
json.dump(R, open(O + "GLINT_CHECK_BN.json", "w"), indent=1); print(json.dumps(R, indent=1))
def mark(im, d):
    im = im.copy()
    for k in "TNM":
        cv2.drawMarker(im, tuple(int(round(v)) for v in obs[k]), (0, 255, 0), cv2.MARKER_CROSS, 22, 1)
        cv2.circle(im, tuple(int(round(v)) for v in pred[k]), 11, (255, 255, 0), 1)
        if d is not None: cv2.drawMarker(im, tuple(int(round(v)) for v in d[k]), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 1)
    return im
def label(im, t):
    im = im.copy(); cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1); cv2.putText(im, t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA); return im
def zoom(im, c, h=45, s=4): x, y = int(c[0]), int(c[1]); return cv2.resize(im[y - h:y + h, x - h:x + h], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
crop = lambda im: im[330:730, 480:1330]
dB, _ = det(ims["Unity cornea bn"]); dS, _ = det(ims["Unity scan cornea (pre-crash v3)"])
top = np.hstack([label(crop(mark(real, None)), "REAL BN f531, mirrored"), label(crop(mark(ims["Unity cornea bn"], dB)), "UNITY rig_refit + cornea BN (R 7.80, Q -0.19)")])
mid = np.hstack([label(crop(mark(ims["Unity cornea bn, mirror_leds off"], None)), "UNITY mirror_leds OFF (scan cornea, pre-crash: the BN one was not rendered)"), label(crop(mark(ims["Unity scan cornea (pre-crash v3)"], dS)), "UNITY scan cornea (before the crash)")])
zr = np.hstack([zoom(real, obs[k]) for k in "NMT"]); zu = np.hstack([zoom(ims["Unity cornea bn"], obs[k]) for k in "NMT"])   # unmarked zooms: judge the glints themselves
z = np.vstack([zr, zu]); z = cv2.resize(z, (top.shape[1], int(z.shape[0] * top.shape[1] / z.shape[1]))); z = label(z, "zoom x4, UNMARKED, around N | medium | T: top real, bottom Unity cornea BN")
leg = np.zeros((90, top.shape[1], 3), np.uint8); b = R["Unity cornea bn"]; s_ = R["Unity scan cornea (pre-crash v3)"]
for i, t in enumerate(["green + real   red x Unity (same detector)   cyan o BN-cornea model prediction",
                       "cornea BN vs real (px): N %.1f  medium %.1f  T %.1f   separation %.0f (real %.0f)" % (b["N"]["err_vs_real"], b["M"]["err_vs_real"], b["T"]["err_vs_real"], b["separation"], R["real"]["separation"]),
                       "scan cornea vs real (px): N %.1f  medium %.1f  T %.1f   separation %.0f" % (s_["N"]["err_vs_real"], s_["M"]["err_vs_real"], s_["T"]["err_vs_real"], s_["separation"])]):
    cv2.putText(leg, t, (8, 24 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(O + "GLINT_SIDE_BY_SIDE_BN.png", np.vstack([top, mid, z, leg]))
