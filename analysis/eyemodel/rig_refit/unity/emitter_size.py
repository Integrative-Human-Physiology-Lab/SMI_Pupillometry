"""LED emitter size from the real BN f531 glint profiles (physics: a glint is the LED's image in the convex corneal mirror).
Image of an LED of radius r at distance d from its glint point, corneal mirror focal length f = R/2: a disc of radius r f/(d + f) mm at the
virtual image, x the camera's px/mm there. The MAIN glints are saturated (>= 250 over 824 / 368 px), so their profile only gives their
footprint; the MEDIUM glint (the temporal LED's mirror image, 83 mm away) is the only UNSATURATED image of an LED: its linear profile
(camera grey = 6 + 249 lin^0.4, HOT_MIRROR) is fitted as a uniform disc (radius a) convolved with a Gaussian PSF (sigma), free centre,
flux and background. r <= a_max / (mag_M px/mm). Writes UNITY_CHECK/emitter_size.json. Usage: python emitter_size.py [R_cornea]"""
import sys, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import rrmodel as M
O = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"; A = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json"))
R = float(sys.argv[1]) if len(sys.argv) > 1 else 7.89; f = R / 2
g = cv2.imread(O + "real_f531_picture.png", 0).astype(float); lin = lambda x: np.clip((x - 6) / 249, 0, None) ** 2.5
obs = json.load(open(O + "predict_f531.json"))["observed"]
T = np.array(A["eyeT"]); cam = M.rig.C0; Lt, Ln = np.array(A["ledTemporal"]), np.array(A["ledNasal"]); c, n = np.array(A["platePoint"]), np.array(A["plateNormal"])
V = Lt - 2 * ((Lt - c) @ n) * n; cc = T + np.array([0, 0, -13.85 + R]); geo = {}
for k, L in (("T", Lt), ("N", Ln), ("M", V)):
    S, nn = M.glint_sphere(cc[None], R, L); S = S[0]; d = float(np.linalg.norm(L - S)); mag = f / (d + f); ppm = M.rig.F / ((S - cam) @ M.rig.FW + f * d / (d + f))
    geo[k] = dict(d_mm=d, mag=mag, px_per_mm=float(ppm), image_px_per_mm_of_LED=float(mag * ppm))
# medium glint fit
x0, y0 = int(round(obs["M"]["x"])), int(round(obs["M"]["y"])); h = 10; P = lin(g[y0 - h:y0 + h + 1, x0 - h:x0 + h + 1])
def model(p, a, ss=8):
    s, cx, cy, Aa, b = p; u = (np.arange((2 * h + 1) * ss) + 0.5) / ss - (h + 0.5); X, Y = np.meshgrid(u, u); rr = np.hypot(X - cx, Y - cy)
    D = (rr <= a).astype(float) if a >= 0.3 else np.exp(-0.5 * (rr / 0.15) ** 2); D /= D.sum() / ss ** 2
    k = int(np.ceil(4 * s * ss)) * 2 + 1; return Aa * cv2.GaussianBlur(D, (k, k), s * ss).reshape(2 * h + 1, ss, 2 * h + 1, ss).mean((1, 3)) + b
fits = []
for a in np.arange(0.0, 4.01, 0.25):
    o = least_squares(lambda q: (model(q, a) - P).ravel(), [1.0, 0.1, -0.5, 1.0, 0.003], bounds=([0.3, -2, -2, 0, -0.05], [6, 2, 2, 50, 0.05]))
    fits.append(dict(a_px=float(a), sigma_px=float(o.x[0]), flux=float(o.x[3]), rms=float(np.sqrt(np.mean(o.fun ** 2)))))
rmin = min(q["rms"] for q in fits); ok = [q for q in fits if q["rms"] <= 1.1 * rmin]; a_max = max(q["a_px"] for q in ok)
k = geo["M"]["image_px_per_mm_of_LED"]; r_max = a_max / k
sat = {kk: int((g[int(obs[kk]["y"]) - 40:int(obs[kk]["y"]) + 41, int(obs[kk]["x"]) - 40:int(obs[kk]["x"]) + 41] >= 250).sum()) for kk in ("T", "N")}
out = dict(cornea_R=R, geometry=geo, medium_fits=fits, medium_rms_min=rmin, disc_radius_px_max_within_10pct_rms=a_max, LED_radius_mm_max=r_max,
           LED_radius_mm_best=min(fits, key=lambda q: q["rms"])["a_px"] / k,
           main_saturated_area_px=sat, main_geometric_disc_px_for_r_max={kk: float(r_max * geo[kk]["image_px_per_mm_of_LED"]) for kk in ("T", "N")},
           note="main glints: saturated footprint radius %.1f / %.1f px vs the LED's geometric image <= %.1f / %.1f px -> the footprint is the camera's halo at heavy overexposure, not the emitter" % (
               np.sqrt(sat["T"] / np.pi), np.sqrt(sat["N"] / np.pi), r_max * geo["T"]["image_px_per_mm_of_LED"], r_max * geo["N"]["image_px_per_mm_of_LED"]))
json.dump(out, open(O + "emitter_size.json", "w"), indent=1); print(json.dumps({k_: v for k_, v in out.items() if k_ != "medium_fits"}, indent=1))
for q in fits: print(q)
