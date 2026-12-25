"""lid pose of SINGLE frames of other events (f531, reopening steady frames, C1 open frames) for linking (CPU): margin + root edge
terms of lt_pose3 (no skin term: no consecutive frames used), eye translation prior = that frame's own limbus + glints value
(fullrec fr_pose, sd 0.03 mm) where calibrated, else the hour interpolation (sd 0.04 / 0.08). Grid on a_r first (-20..+15 deg).
Writes poses3/single/pose_g<g>.json in lt_pose3's format. usage: lt_pose_single.py g [g ...]"""
import sys, os, json, numpy as np
import lt_common as C, lt_pose as P, lt_pose3 as P3
OD = C.OUT + "poses3/single/"; os.makedirs(OD, exist_ok=True)
Pm, Pr = P.margin_model(); clr = lambda s: [x["offset_px"] for x in s if x["contrast"] >= 5]
for g in map(int, sys.argv[1:]):
    T, src = P.eye_T(g)
    if src.startswith("limbus"): Tp = np.asarray(T[:2]); P3.T_SD = np.array([0.03, 0.03])
    else: Tp = P3.hour_T_prior(g); P3.T_SD = np.array([0.04, 0.08]); src = "hour interpolation of limbus reopenings"
    im = C.frame(g); E = P.edge_map(im); p0, modes = P3.choose_mode(E, Tp)
    p, _ = P3.fit_frame(g, E, None, None, p0, Tp); v = P3.view7(p); qm, _ = C.project(Pm, v); qr, _ = C.project(Pr, v)
    sm = P.segment_offsets(E, qm); sr = P.segment_offsets(E, qr)
    d = dict(g=g, a_r=float(p[0]), roll=float(p[1]), yaw=float(p[2]), c1=float(p[3]), c2=float(p[4]), eyeT=[float(p[5]), float(p[6]), 0.0], cx=801.18, eyeT_src=src,
             skin_n=0, skin_median_px=None, margin_clear=clr(sm), root_clear=clr(sr), segments=[{k: x[k] for k in ("x_mid", "offset_px", "contrast")} for x in sm],
             model="lt_pose_single: margin edge (lowest strong mode) + T prior", modes=modes)
    json.dump(d, open(OD + f"pose_g{g}.json", "w"), indent=1)
    print(g, "a_r %.2f roll %.2f T %.3f %.3f (%s) margin clear %s root clear %s" % (p[0], p[1], p[5], p[6], src[:12], np.round(clr(sm), 1).tolist(), np.round(clr(sr), 1).tolist()), flush=True)
C.log_inputs(OD + "inputs_md5.json")
