"""Place the weak goggle-fixed sources N2 and S (+ its smear tail) so that their front-cornea (P1) images land at the measured offsets
from N on BN f531, for a range of source distances D; then test each D by GAZE RIGIDITY: rotate the eye about the globe centre by
+-5 deg and measure the offset change relative to N (measured: S rigid with N, slope 0.02 px/px; N2 slope <= 0.05). Also gives the
LED face ellipses of T and N (GLINT_SHAPE 2a) and the posterior cornea R2 6.45 (sr_p2_fit). CPU. Writes UNITY_PORTS params."""
import os, json, copy, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import eyeoptics as EO
OUT = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/"
eye0, sc, _ = EO.bn_eye(); cam = sc.cam; L = {l["name"]: l for l in sc.leds()}
LN, LT = L["LED_nasal [refit]"], L["LED_temporal [refit]"]
SURF = copy.deepcopy(EO.SURF); SURF[1]["R"] = 6.45
eye0 = EO.Eye(eye0.A, eye0.a, eye0.rp, surf=SURF)
C_globe = np.array(sc.js["eye"]["pos"])
N_real = np.array([772.53, 519.98])
TARGET = {"N2": np.array([64.0, -1.0]), "S": np.array([18.0, 26.6]), "S_tail": np.array([31.0, 43.0])}

def rot(eye, ax_deg, ay_deg):
    """eye rotated about the globe centre: ax about x (pitch), ay about y (yaw)"""
    a, b = np.radians(ax_deg), np.radians(ay_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    R = Ry @ Rx; return EO.Eye(C_globe + R @ (eye.A - C_globe), R @ eye.a, eye.rp, surf=eye.surf)

def P1_point(eye, xy):
    o, d, _, _ = EO.cam_rays(cam, np.array([xy[0]]), np.array([xy[1]])); P, r = eye.trace(o, d, "P1"); return P[0], r[0]

Nm = EO.find_glint(eye0, cam, LN["pos"], "P1", box=(700, 850, 450, 600))[0]
print("model N", Nm, "real", N_real)
res = dict(posterior_cornea_R=6.45, N_model=Nm.tolist(), sources={})
for name, off in TARGET.items():
    q = N_real + off
    P, r = P1_point(eye0, q)
    rows = []
    for D in (20.0, 40.0, 60.0, 90.0, 150.0):
        src = P + D * r
        sl = []; base = EO.find_glint(eye0, cam, src, "P1", box=(500, 1100, 300, 800), step=4)[0] - Nm
        for g in ((0, 5), (0, -5), (5, 0), (-5, 0)):
            e = rot(eye0, *g); n = EO.find_glint(e, cam, LN["pos"], "P1", box=(500, 1000, 300, 750), step=4)[0]
            s = EO.find_glint(e, cam, src, "P1", box=(500, 1100, 300, 800), step=4)[0]
            sl.append(((s - n) - base, n - Nm))
        # offset change per px of N motion (gaze slope)
        dn = np.array([x[1] for x in sl]); do = np.array([x[0] for x in sl])
        slope = float(np.linalg.norm(do) / max(np.linalg.norm(dn), 1e-6))
        rows.append(dict(D=D, src=src.tolist(), offset_at_f531=(base).tolist(), offset_change_px=np.round(do, 2).tolist(), N_motion_px=np.round(dn, 1).tolist(), slope=slope))
        print(name, "D", D, "src", np.round(src, 2), "slope %.3f" % slope, flush=True)
    res["sources"][name] = dict(pixel=q.tolist(), cornea_point=P.tolist(), reflected_dir=r.tolist(), by_D=rows)
json.dump(res, open(OUT + "_scratch/sources_placement.json", "w"), indent=1)
