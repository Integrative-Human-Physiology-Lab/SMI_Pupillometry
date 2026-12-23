"""Refit the two rig LED positions under the CURRENT camera aim (repo .venv, CPU), v1. Data: glints.npz (glint_collect.py), whole
recording, limbus v6 + both glints. Split: alternate 5-minute blocks (g // 9000; even = TRAIN, odd = HELD-OUT), as fullrec.

Why not a joint fit (v0, led_refit_joint_v0.py, _scratch/led_refit_joint_v0.json): with every frame's pose free, a COMMON rotation
of both LEDs is absorbed by a common gaze offset (the glints sit ~ R/2 along the camera/LED bisector), and the joint cost used the
limbus as a noisy 2-of-6 observation, so it ran to LEDs 17 mm from the globe centre (inside the eye cup) while the held-out
prediction got worse. Fixes:
  1 CRITERION = the test itself (cross-prediction): per frame the pose (gaze 2, T x/y 2) is solved from the limbus centre + ONE
    glint (4 equations, 4 unknowns) and the OTHER glint is predicted; both directions. A glint never enters its own pose, so the
    fit is not circular (fullrec/pose made the pose FROM the glints with the distant-source rule).
  2 ANCHOR = the frame convention every light direction uses: at the L Scratch reference (raw 48685 = clip f530) the eye axis is the
    goggle z axis (gaze 0). There T is solved from the limbus alone and BOTH glints are predicted. Sensitivity to that convention:
    anchor gaze +-2 deg.
  The exact glint (rig.glint_point), not the distant-source rule; camera = geom_bn's current aim, unchanged.
Writes ../PROPOSED_RIG_LEDS.json, ../led_refit.json, ../led_refit_poses.npz. Does NOT touch geom_bn, the shared rig file or Unity."""
import json, time, numpy as np
from scipy.optimize import least_squares
import rig
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"; SIG_G = 1.5; REF = 48685; F_S = 3.0
z = np.load(OUT + "glints.npz"); R = z["rows"]; R = R[np.all(np.isfinite(R[:, 4:8]), 1)]
g = R[:, 0].astype(int); LIM = np.c_[R[:, 1] - rig.OFF, R[:, 2]]; GT = np.c_[R[:, 4] - rig.OFF, R[:, 5]]; GN = np.c_[R[:, 6] - rig.OFF, R[:, 7]]
tr = (g // 9000) % 2 == 0; ho = ~tr; iref = np.where(np.abs(g - REF) <= 40)[0]
print("frames %d (train %d, held-out %d); reference frames %s" % (len(g), tr.sum(), ho.sum(), g[iref].tolist()), flush=True)
def model(P, Lt, Ln):
    gz, T = P[:, :2], np.c_[P[:, 2:4], np.zeros(len(P))]
    return rig.limbus_px(gz, T), rig.glint_px(gz, T, Lt), rig.glint_px(gz, T, Ln)
def solve_pose(Lt, Ln, idx, use, P0=None, it=20, fix_gaze=None):
    """vectorised LM per frame; use = (limbus, temporal, nasal); fix_gaze -> only T x/y is solved (gaze held)"""
    n = len(idx); P = np.zeros((n, 4)) if P0 is None else P0.copy(); free = [0, 1, 2, 3]
    if fix_gaze is not None: P[:, :2] = fix_gaze; free = [2, 3]
    lam = np.full(n, 1e-3)
    def res(P):
        l, a, b = model(P, Lt, Ln); r = []
        if use[0]: r.append(l - LIM[idx])
        if use[1]: r.append(a - GT[idx])
        if use[2]: r.append(b - GN[idx])
        return np.concatenate(r, 1)
    r0 = res(P); h = np.array([1e-3, 1e-3, 1e-4, 1e-4])
    for _ in range(it):
        J = np.zeros(r0.shape + (len(free),))
        for j, k in enumerate(free):
            Pk = P.copy(); Pk[:, k] += h[k]; J[..., j] = (res(Pk) - r0) / h[k]
        A = np.einsum("nri,nrj->nij", J, J) + lam[:, None, None] * np.eye(len(free))[None]; b = -np.einsum("nri,nr->ni", J, r0)
        st = np.linalg.solve(A, b[..., None])[..., 0]; Pn = P.copy(); Pn[:, free] += st; rn = res(Pn)
        better = (rn ** 2).sum(1) < (r0 ** 2).sum(1); P[better] = Pn[better]; r0[better] = rn[better]; lam = np.where(better, lam * 0.3, lam * 10)
    return P
CACHE = {}
def cross(Lt, Ln, idx, key):
    """predict nasal from (limbus + temporal) and temporal from (limbus + nasal); returns error vectors (n, 2) x 2, poses"""
    Pa = solve_pose(Lt, Ln, idx, (1, 1, 0), CACHE.get(key + "a")); Pb = solve_pose(Lt, Ln, idx, (1, 0, 1), CACHE.get(key + "b")); CACHE[key + "a"], CACHE[key + "b"] = Pa, Pb
    en = model(Pa, Lt, Ln)[2] - GN[idx]; et = model(Pb, Lt, Ln)[1] - GT[idx]; return en, et, Pa, Pb
def anchor(Lt, Ln, gz0=(0.0, 0.0)):
    P = solve_pose(Lt, Ln, iref, (1, 0, 0), fix_gaze=np.array(gz0)); _, a, b = model(P, Lt, Ln); return a - GT[iref], b - GN[iref], P
def fit(idx, L0, gz0=(0.0, 0.0), key="tr", fix_r=None):
    def unpack(p):
        if fix_r is None: return p[:3], p[3:]
        return fix_r * dirv(p[0], p[1]), fix_r * dirv(p[2], p[3])
    def res(p):
        Lt, Ln = unpack(p); en, et, _, _ = cross(Lt, Ln, idx, key); at, an, _ = anchor(Lt, Ln, gz0)
        w = np.sqrt(len(idx) / len(iref))   # the anchor carries as much weight as the cross-prediction set
        c = np.concatenate([en.ravel(), et.ravel()]) / SIG_G; c = np.sign(c) * F_S * np.sqrt(2 * (np.sqrt(1 + (c / F_S) ** 2) - 1))   # soft-L1 on the cross terms only
        return np.concatenate([c, w * np.r_[at.ravel(), an.ravel()] / SIG_G])
    p0 = np.r_[L0[0], L0[1]] if fix_r is None else np.r_[rig.azel(L0[0])[:2], rig.azel(L0[1])[:2]]
    o = least_squares(res, p0, diff_step=1e-3, max_nfev=80); return unpack(o.x), o
def dirv(a, e):
    a, e = np.radians(a), np.radians(e); return np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
q = lambda v: dict(median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2), n=int(len(v)))
def score(Lt, Ln, idx, key):
    en, et, Pa, Pb = cross(Lt, Ln, idx, key); at, an, Pr = anchor(Lt, Ln)
    return dict(nasal_from_limbus_temporal_px=q(np.linalg.norm(en, axis=1)), temporal_from_limbus_nasal_px=q(np.linalg.norm(et, axis=1)),
                reference_frames_gaze0_temporal_px=q(np.linalg.norm(at, axis=1)), reference_frames_gaze0_nasal_px=q(np.linalg.norm(an, axis=1)),
                reference_T_mm=np.round(Pr[:, 2:].mean(0), 3).tolist()), Pa, Pb
t0 = time.time(); itr, iho = np.where(tr)[0], np.where(ho)[0]
OLD = (rig.LEDS_OLD["LED_temporal"], rig.LEDS_OLD["LED_nasal"])
res = dict(n_train=int(len(itr)), n_heldout=int(len(iho)), reference_frames=g[iref].tolist(), camera="geom_bn current aim (UNITY_RENDERS/lash3d/BN/margin_fix/raster/frames.json)", sigma_glint_px=SIG_G)
s_old, _, _ = score(*OLD, iho, "ho_old"); res["old_rig_leds"] = dict(temporal=OLD[0].tolist(), nasal=OLD[1].tolist(), temporal_azel=rig.azel(OLD[0]), nasal_azel=rig.azel(OLD[1]), heldout=s_old)
print("OLD LEDs held-out:", s_old, flush=True)
(Lt, Ln), o = fit(itr, OLD); print("fit %.0f s: temporal %s %s | nasal %s %s" % (time.time() - t0, np.round(Lt, 2), np.round(rig.azel(Lt), 1), np.round(Ln, 2), np.round(rig.azel(Ln), 1)), flush=True)
s_tr, _, _ = score(Lt, Ln, itr, "tr"); s_ho, Pa, Pb = score(Lt, Ln, iho, "ho_new")
res["refit"] = dict(temporal=Lt.tolist(), nasal=Ln.tolist(), temporal_azel=rig.azel(Lt), nasal_azel=rig.azel(Ln), train=s_tr, heldout=s_ho)
print("REFIT train:", s_tr, "\nREFIT held-out:", s_ho, flush=True)
# convention sensitivity: anchor gaze +-2 deg
sens = {}
for gz0 in ((2, 0), (-2, 0), (0, 2), (0, -2)):
    (a, b), _ = fit(itr, (Lt, Ln), gz0=gz0, key="s%d%d" % gz0); h, _, _ = score(a, b, iho, "hs%d%d" % gz0)
    sens[str(gz0)] = dict(temporal_azel=rig.azel(a), nasal_azel=rig.azel(b), heldout_nasal_med=h["nasal_from_limbus_temporal_px"]["median"], heldout_temporal_med=h["temporal_from_limbus_nasal_px"]["median"])
    print("  anchor gaze", gz0, "T", np.round(rig.azel(a), 1), "N", np.round(rig.azel(b), 1), "held-out n/t", sens[str(gz0)]["heldout_nasal_med"], sens[str(gz0)]["heldout_temporal_med"], flush=True)
res["anchor_sensitivity"] = sens
prof = []
for rr in (25, 30, 35, 45, 60, 80, 120, 300):
    (a, b), oo = fit(itr, (Lt, Ln), key="r%d" % rr, fix_r=rr); h, _, _ = score(a, b, iho, "hr%d" % rr)
    prof.append(dict(r_mm=rr, train_cost=float(oo.cost), temporal_azel=rig.azel(a)[:2], nasal_azel=rig.azel(b)[:2], heldout_nasal_med=h["nasal_from_limbus_temporal_px"]["median"], heldout_temporal_med=h["temporal_from_limbus_nasal_px"]["median"]))
    print("  r %d: train cost %.1f  T %s  N %s  held-out n/t %.2f/%.2f" % (rr, oo.cost, np.round(rig.azel(a)[:2], 1), np.round(rig.azel(b)[:2], 1), prof[-1]["heldout_nasal_med"], prof[-1]["heldout_temporal_med"]), flush=True)
res["distance_profile"] = prof; res["train_cost"] = float(o.cost)
# per-frame pose (limbus + both glints, refit LEDs) for every frame: the corrected eye pose (H4)
Pall = solve_pose(Lt, Ln, np.arange(len(g)), (1, 1, 1))
np.savez_compressed(OUT + "led_refit_poses.npz", g=g, train=tr, pose_all=Pall, cols=np.array(["gaze_x_deg", "gaze_y_deg", "T_x_mm", "T_y_mm"]), heldout_idx=iho, P_from_temporal=Pa, P_from_nasal=Pb)
json.dump(res, open(OUT + "led_refit.json", "w"), indent=1)
json.dump(dict(status="PROPOSED - not adopted. The shared rig (geom_bn.py, lash_multiframe_geom.json, Unity, UNITY_VIEW2) is unchanged.",
               frame="goggle frame = geom_bn eye frame at the L Scratch reference (raw 48685 = clip f530): globe centre origin, +y up, -z toward the camera, nasal -x; mm. Eye axis = z at the reference (gaze 0 there by convention).",
               camera="geom_bn current aim (margin_fix/raster/frames.json), unchanged", cornea="sphere r 7.89 mm, centre 5.96 mm in front of the globe centre; exact specular glint",
               LED_temporal=dict(pos_mm=Lt.tolist(), az_el_r=rig.azel(Lt)), LED_nasal=dict(pos_mm=Ln.tolist(), az_el_r=rig.azel(Ln)),
               old_shared_rig=dict(LED_temporal=OLD[0].tolist(), LED_nasal=OLD[1].tolist()),
               reference_T_mm=s_ho["reference_T_mm"], validation=dict(heldout=s_ho, old_heldout=s_old, protocol="alternate 5-min blocks; pose from limbus + one glint, the other glint predicted"),
               fitted_by="LASH_MATCH/light_model/code/led_refit.py"), open(OUT + "PROPOSED_RIG_LEDS.json", "w"), indent=1)
print("done %.0f s" % (time.time() - t0), flush=True)
