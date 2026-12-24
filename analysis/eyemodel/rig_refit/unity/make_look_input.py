"""Input for LookFixes.cs (UNITY_VIEW2/look_fix_input.json): extended LED glint twins and the faint reflections of BN f531.

Unity's raster preview has ONE reflecting surface (the anterior cornea glaze). Every reflection is therefore drawn as an
EQUIVALENT SOURCE: a specular-only rectangle area light (elliptical cookie) placed so that its front-cornea reflection on BN's
cornea (R 7.80, Q -0.19, f531 pose) lands at the target picture position, with a face size and luminance that give the target
image size and radiance. Frame = goggle frame = Unity rig frame (identity, make_input.py).

1. LED glint twins (replace HDRP's isotropic sphere-light lobe): the LED's own face, at the LED position, aimed at the apex.
   Sizes = GLINT_SHAPE 2a deconvolved source ellipses: temporal 2.8 (h) x 3.3 (v) mm, nasal 5.8 x 5.5 mm. Luminance = the
   LED's calibrated on-axis intensity (rig_refit_input ledCd: 214 / 4671 cd, set by the eye's diffuse brightness) / face area.
2. P2 / P4 (PREDICTED, not fitted): targets = BN-conic P1 prediction + (P_k - P1) from the Le Grand trace with the refit
   LEDs and the f531 pose (hot_mirror/hm_optics.trace_purkinje: full refraction). Equivalent source at the LED's distance, face
   = LED face x (P_k / P1 image magnification, traced), luminance = L_LED x R_k T_k / F0_unity, with Le Grand indices:
   R2 = ((1.3771-1.3374)/(1.3771+1.3374))^2 = 2.14e-4, R4 = ((1.420-1.336)/(1.420+1.336))^2 = 9.3e-4, T = (1-0.025)^2 = 0.95
   (front surface crossed twice), F0_unity = 0.04 (HDRP Lit dielectric: the glaze's own reflectance divides out).
3. S (the '8 o'clock' spot + its tail) and N2 (MEASURED, source unidentified): goggle-fixed weak sources rigid with the nasal
   glint (look_fixes.md (d)); targets = the real N glint + the measured hour-median offsets; equivalent source at the nasal
   LED's distance; face from the measured image size; luminance calibrated on the render (scale in the json).
Usage: python make_look_input.py [scale_json]  (scale_json: {"name": factor} multiplies the luminance of the named sources)."""
import sys, json, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/hot_mirror")
import rrmodel as M, cornea_model as CM
import hm_optics as HO
UC = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/"; OUT = "D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/look_fix_input.json"
p = json.load(open(UC + "predict_f531_bn.json")); s = p["solutions"]["limbus+T+N"]; c_ = p["cornea"]
CM.patch(Rx=c_["Rx"], Ry=c_["Ry"], Q=c_["Q"], R=c_["Rx"])
gz = np.array(s["gaze_deg"])[None]; T = np.array(s["T_mm"])[None]; T0 = T[0]
RIN = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_VIEW2/rig_refit_input.json"))
Lt, Ln = np.array(p["LED_temporal"]), np.array(p["LED_nasal"]); cdT, cdN = RIN["ledCd"]
obs = {k: np.array([v["x"], v["y"]]) for k, v in p["observed"].items()}
SCALE = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
F0_UNITY = 0.04; TT = (1 - 0.025) ** 2
R2 = ((1.3771 - 1.3374) / (1.3771 + 1.3374)) ** 2; R4 = ((1.420 - 1.336) / (1.420 + 1.336)) ** 2

def glint_px(L): return M.proj(M.glint_union(gz, T, np.asarray(L, float)))[0]
def basis(L):
    v = (L - T0) / np.linalg.norm(L - T0); h = np.cross([0, 1, 0], v); h /= np.linalg.norm(h); u = np.cross(v, h); return v, h, u
def source_for(target, r, L0):
    """source at distance r from the globe centre whose BN-cornea P1 lands at the picture px target (start: direction of L0)"""
    v0 = (L0 - T0) / np.linalg.norm(L0 - T0); az0, el0 = np.arctan2(v0[0], -v0[2]), np.arcsin(v0[1])
    Lf = lambda q: T0 + r * np.array([np.sin(q[0]) * np.cos(q[1]), np.sin(q[1]), -np.cos(q[0]) * np.cos(q[1])])
    q = least_squares(lambda q: glint_px(Lf(q)) - target, [az0, el0], diff_step=1e-4, xtol=1e-12).x; L = Lf(q)
    return L, float(np.linalg.norm(glint_px(L) - target))
def jac(L):
    """image px per mm of source motion along the source-plane axes h (horizontal) and u (up): 2x2 (picture px)"""
    _, h, u = basis(L); g0 = glint_px(L); return np.c_[(glint_px(L + 0.2 * h) - g0) / 0.2, (glint_px(L + 0.2 * u) - g0) / 0.2]
def hm(L, k, x0):
    r, _ = HO.purkinje_px(L, k, T0, gz[0]); r = np.atleast_2d(r); return r[np.argmin(np.abs(r[:, 0] - x0))]
def mag_ratio(L, k, xk, x1):
    """P_k / P1 image size ratio along h and v (traced, Le Grand)"""
    _, h, u = basis(L); out = []
    for kk, x in ((1, x1), (k, xk)):
        q = hm(L, kk, x); out.append([np.linalg.norm(hm(L + h, kk, q[0]) - q), np.linalg.norm(hm(L + u, kk, q[0]) - q)])
    return np.array(out[1]) / np.array(out[0])

src = []
def add(name, kind, L, w, hgt, up, cd, target=None, err=None, note=""):
    v, _, _ = basis(L); axis = -v   # emit toward the globe centre (area light faces the eye)
    src.append(dict(name=name, kind=kind, pos=L.tolist(), axis=axis.tolist(), up=list(map(float, up)), w=float(w), h=float(hgt),
                    cd=float(cd) * float(SCALE.get(name, 1.0)), target_picture_px=None if target is None else np.round(target, 2).tolist(),
                    target_unity_px=None if target is None else [round(1450 - float(target[0]), 2), round(float(target[1]), 2)], solve_err_px=err, note=note))

# 1. the LED glint twins: LED position, real face size (h x v), up = goggle up
LED = {"T": (Lt, 2.8, 3.3, cdT, "LED_temporal"), "N": (Ln, 5.8, 5.5, cdN, "LED_nasal")}
for k, (L, w, hh, cd, nm) in LED.items():
    _, _, u = basis(L); add(nm + " face", "led_twin", L, w, hh, u, cd, glint_px(L), None, "GLINT_SHAPE 2a face %.1f x %.1f mm; %.0f cd" % (w, hh, cd))
# 2. P2 / P4 (predicted)
p1 = {"T": hm(Lt, 1, 294), "N": hm(Ln, 1, 773)}
for nm, key, k, x0, R_ in (("P2_T", "T", 2, 340, R2), ("P2_N", "N", 2, 732, R2), ("P4_N", "N", 4, 389, R4), ("P4_T", "T", 4, 743, R4)):
    L, w, hh, cd, _ = LED[key]; q = hm(L, k, x0); off = q - p1[key]; target = glint_px(L) + off
    Ls, e = source_for(target, np.linalg.norm(L - T0), L); mr = mag_ratio(L, k, q[0], p1[key][0])
    lum = R_ * TT / F0_UNITY   # luminance relative to the LED's: cd scales with luminance x face area
    _, _, u = basis(Ls)
    add(nm, "purkinje", Ls, w * mr[0], hh * mr[1], u, cd * lum * mr[0] * mr[1], target, round(e, 3),
        "predicted: Le Grand trace offset (%.1f, %.1f) px from P1; size x(%.2f, %.2f); luminance x %.2e of the LED (R %.2e)" % (off[0], off[1], mr[0], mr[1], lum, R_))
# 3. measured goggle-fixed spots, rigid with the nasal glint (hour medians, picture px offsets from N)
rN = float(np.linalg.norm(Ln - T0)); JN = None
for nm, off, sig, ang, rel in (("S core", (19.8, 28.0), (4.0, 2.8), 52.0, 0.9), ("S tail", (31.0, 42.5), (3.0, 2.2), 52.0, 0.45), ("N2", (63.0, -0.6), (2.8, 2.2), 79.0, 25.0)):
    target = obs["N"] + np.array(off); Ls, e = source_for(target, rN, Ln); J = jac(Ls)
    # source-plane directions whose images run along the measured major / minor axes (picture, y down)
    a = np.radians(ang); dmaj = np.linalg.solve(J, [np.cos(a), np.sin(a)]); dmin = np.linalg.solve(J, [-np.sin(a), np.cos(a)])
    _, h, u = basis(Ls); emaj = dmaj[0] * h + dmaj[1] * u; emin = dmin[0] * h + dmin[1] * u
    # uniform-disc image: sigma = D/4 -> face diameter = 4 sigma / (px per mm along that axis)
    wmaj = 4 * sig[0] / np.linalg.norm(emaj) / 1.0; wmin = 4 * sig[1] / np.linalg.norm(emin)
    wmaj = 4 * sig[0] / (np.linalg.norm(J @ (dmaj / np.linalg.norm(dmaj)))); wmin = 4 * sig[1] / (np.linalg.norm(J @ (dmin / np.linalg.norm(dmin))))
    up = emin / np.linalg.norm(emin); up = up - np.dot(up, basis(Ls)[0]) * basis(Ls)[0]; up /= np.linalg.norm(up)
    # rel = luminance relative to P2_N's equivalent luminance (start value; calibrated on the render via SCALE)
    lumP2N = R2 * TT / F0_UNITY * cdN / (5.8 * 5.5)
    add(nm, "measured", Ls, wmaj, wmin, up, rel * lumP2N * wmaj * wmin, target, round(e, 3),
        "measured offset (%.1f, %.1f) px from N, sigma %.1f x %.1f px along %.0f deg (picture); source unidentified (goggle-fixed)" % (off + sig + (ang,)))
json.dump(dict(source="analysis/eyemodel/rig_refit/unity/make_look_input.py", frame="goggle = Unity rig frame (mm)", F0_unity=F0_UNITY, sources=src), open(OUT, "w"), indent=1)
for q in src: print("%-18s %-9s pos %s  face %.2f x %.2f mm  %.3g cd  target unity %s  err %s" % (q["name"], q["kind"], np.round(q["pos"], 2), q["w"], q["h"], q["cd"], q["target_unity_px"], q["solve_err_px"]))
