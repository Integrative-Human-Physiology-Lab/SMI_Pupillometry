"""Refit the two rig LED positions under the CURRENT camera aim (repo .venv, CPU). Data: glints.npz (glint_collect.py), the whole
recording, limbus v6 + both glints. Split: alternate 5-minute blocks (g // 9000; even = TRAIN, odd = HELD-OUT), as fullrec.

No circularity:
  - fullrec/pose builds the eye pose FROM the glints under the distant-source rule (glint = cornea centre); fitting LEDs to the same
    glints then runs to infinity (T8). Here the glint is modelled EXACTLY (rig.glint_point) and the pose is a free unknown per frame.
  - TRAIN: joint least squares, LEDs (6) + per-frame pose (gaze 2, T x/y 2) on limbus centre (2) + both glints (4) per frame.
  - HELD-OUT test (LEDs frozen): per frame the pose is solved from the limbus centre + ONE glint (4 equations, 4 unknowns), and the
    OTHER glint is predicted. The predicted glint never enters its own pose. Both directions. Same protocol for the shared rig LEDs.
  - Also the glint SEPARATION vector (nearly pose-free).
Writes ../PROPOSED_RIG_LEDS.json, ../led_refit.json; does NOT touch geom_bn / the shared rig file."""
import json, time, numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import rig
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"; SIG_L, SIG_G = 3.0, 1.5
z = np.load(OUT + "glints.npz"); R = z["rows"]; ok = np.all(np.isfinite(R[:, 4:8]), 1); R = R[ok]
g = R[:, 0].astype(int); LIM = np.c_[R[:, 1] - rig.OFF, R[:, 2]]; GT = np.c_[R[:, 4] - rig.OFF, R[:, 5]]; GN = np.c_[R[:, 6] - rig.OFF, R[:, 7]]
blk = g // 9000; tr = blk % 2 == 0; ho = ~tr
print("frames with limbus + 2 glints: %d (train %d, held-out %d)" % (len(g), tr.sum(), ho.sum()), flush=True)
def model(P, L_t, L_n):
    gz, T = P[:, :2], np.c_[P[:, 2:4], np.zeros(len(P))]
    return rig.limbus_px(gz, T), rig.glint_px(gz, T, L_t), rig.glint_px(gz, T, L_n)
def solve_pose(L_t, L_n, idx, use=(1, 1, 1), P0=None, it=25):
    """per-frame pose (gaze x, y deg, T x, y mm) by vectorised Gauss-Newton/LM on the chosen observations"""
    n = len(idx); P = np.zeros((n, 4)) if P0 is None else P0.copy(); lam = np.full(n, 1e-2)
    def res(P):
        l, a, b = model(P, L_t, L_n); r = []
        if use[0]: r.append((l - LIM[idx]) / SIG_L)
        if use[1]: r.append((a - GT[idx]) / SIG_G)
        if use[2]: r.append((b - GN[idx]) / SIG_G)
        return np.concatenate(r, 1)
    r0 = res(P)
    for _ in range(it):
        J = np.zeros(r0.shape + (4,)); h = np.array([1e-3, 1e-3, 1e-4, 1e-4])
        for k in range(4):
            Pk = P.copy(); Pk[:, k] += h[k]; J[..., k] = (res(Pk) - r0) / h[k]
        A = np.einsum("nri,nrj->nij", J, J) + lam[:, None, None] * np.eye(4)[None]; b = -np.einsum("nri,nr->ni", J, r0)
        st = np.linalg.solve(A, b[..., None])[..., 0]; Pn = P + st; rn = res(Pn)
        better = (rn ** 2).sum(1) < (r0 ** 2).sum(1); P[better] = Pn[better]; r0[better] = rn[better]; lam = np.where(better, lam * 0.3, lam * 10)
    return P, r0
def joint_fit(L_t0, L_n0, idx, fix_r=None):
    n = len(idx); P0, _ = solve_pose(L_t0, L_n0, idx)
    def unpack(p):
        if fix_r is None: return p[:3], p[3:6], p[6:].reshape(n, 4)
        return fix_r[0] * dirv(p[0], p[1]), fix_r[1] * dirv(p[2], p[3]), p[4:].reshape(n, 4)
    def res(p):
        Lt, Ln, P = unpack(p); l, a, b = model(P, Lt, Ln)
        return np.concatenate([((l - LIM[idx]) / SIG_L).ravel(), ((a - GT[idx]) / SIG_G).ravel(), ((b - GN[idx]) / SIG_G).ravel()])
    nl = 6 if fix_r is None else 4
    p0 = np.r_[L_t0, L_n0, P0.ravel()] if fix_r is None else np.r_[rig.azel(L_t0)[:2], rig.azel(L_n0)[:2], P0.ravel()]
    S = lil_matrix((6 * n, nl + 4 * n), dtype=int)
    for blk_ in range(3):
        for c in range(2):
            rows = blk_ * 2 * n + 2 * np.arange(n) + c; S[rows, :nl] = 1
            for k in range(4): S[rows, nl + 4 * np.arange(n) + k] = 1
    o = least_squares(res, p0, jac_sparsity=S, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=60)
    Lt, Ln, P = unpack(o.x); return Lt, Ln, P, o
def dirv(a, e):
    """unit vector of the az/el convention (az + nasal = -x)"""
    a, e = np.radians(a), np.radians(e); return np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
def heldout(Lt, Ln, idx):
    """pose from limbus + one glint -> predict the other glint; plus separation error with the full 3-observation pose"""
    Pa, ra = solve_pose(Lt, Ln, idx, use=(1, 1, 0)); _, _, pb = model(Pa, Lt, Ln); en = np.linalg.norm(pb - GN[idx], axis=1)
    Pb, rb = solve_pose(Lt, Ln, idx, use=(1, 0, 1)); _, pa, _ = model(Pb, Lt, Ln); et = np.linalg.norm(pa - GT[idx], axis=1)
    Pf, rf = solve_pose(Lt, Ln, idx); _, a, b = model(Pf, Lt, Ln); sep = np.linalg.norm((b - a) - (GN[idx] - GT[idx]), axis=1)
    q = lambda v: dict(median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2))
    return dict(nasal_from_temporal_px=q(en), temporal_from_nasal_px=q(et), separation_px=q(sep), full_pose_rms_sigma=round(float(np.sqrt(np.median((rf ** 2).mean(1)))), 2),
                pose_full=Pf), en, et
t0 = time.time(); itr = np.where(tr)[0]; iho = np.where(ho)[0]
res = dict(n_train=int(len(itr)), n_heldout=int(len(iho)), camera="geom_bn current aim (UNITY_RENDERS/lash3d/BN/margin_fix/raster/frames.json)", sigma_px=dict(limbus=SIG_L, glint=SIG_G))
old = heldout(rig.LEDS_OLD["LED_temporal"], rig.LEDS_OLD["LED_nasal"], iho); res["old_rig_leds"] = dict(temporal=rig.LEDS_OLD["LED_temporal"].tolist(), nasal=rig.LEDS_OLD["LED_nasal"].tolist(),
    temporal_azel=rig.azel(rig.LEDS_OLD["LED_temporal"]), nasal_azel=rig.azel(rig.LEDS_OLD["LED_nasal"]), heldout={k: v for k, v in old[0].items() if k != "pose_full"})
print("OLD rig LEDs, held-out:", res["old_rig_leds"]["heldout"], flush=True)
Lt, Ln, P, o = joint_fit(rig.LEDS_OLD["LED_temporal"], rig.LEDS_OLD["LED_nasal"], itr)
print("joint fit %.0f s, cost %.1f: temporal %s az/el/r %s | nasal %s az/el/r %s" % (time.time() - t0, o.cost, np.round(Lt, 2), np.round(rig.azel(Lt), 1), np.round(Ln, 2), np.round(rig.azel(Ln), 1)), flush=True)
new = heldout(Lt, Ln, iho); res["refit"] = dict(temporal=Lt.tolist(), nasal=Ln.tolist(), temporal_azel=rig.azel(Lt), nasal_azel=rig.azel(Ln), train_cost=float(o.cost), heldout={k: v for k, v in new[0].items() if k != "pose_full"})
print("REFIT held-out:", res["refit"]["heldout"], flush=True)
# distance profile: both LEDs at a common distance r (directions refit)
prof = []
for rr in (20, 25, 30, 35, 40, 50, 70, 100, 300):
    a, b, _, oo = joint_fit(Lt, Ln, itr[::2], fix_r=(rr, rr)); h, _, _ = heldout(a, b, iho)
    prof.append(dict(r_mm=rr, cost_train_half=float(oo.cost), temporal_azel=rig.azel(a)[:2], nasal_azel=rig.azel(b)[:2], heldout_nasal_med=h["nasal_from_temporal_px"]["median"], heldout_temporal_med=h["temporal_from_nasal_px"]["median"], heldout_sep_med=h["separation_px"]["median"]))
    print("  r %d: cost %.1f  T %s  N %s  held-out n/t/sep %.1f/%.1f/%.1f" % (rr, oo.cost, np.round(rig.azel(a)[:2], 1), np.round(rig.azel(b)[:2], 1), prof[-1]["heldout_nasal_med"], prof[-1]["heldout_temporal_med"], prof[-1]["heldout_sep_med"]), flush=True)
res["distance_profile"] = prof
# held-out pose comparison with fullrec's glint-based pose convention (T in the goggle) for later use
Pf = new[0]["pose_full"]; np.savez_compressed(OUT + "led_refit_poses.npz", g=g, train=tr, P_refit_heldout=Pf, idx_heldout=iho, P_train=P, idx_train=itr, P_old_heldout=old[0]["pose_full"],
                                              err_new_nasal=new[1], err_new_temporal=new[2], err_old_nasal=old[1], err_old_temporal=old[2])
json.dump(res, open(OUT + "led_refit.json", "w"), indent=1)
json.dump(dict(status="PROPOSED - not adopted; the shared rig (geom_bn / lash_multiframe_geom.json / Unity) is unchanged",
               frame="goggle frame = geom_bn eye frame at the L Scratch f530 reference (globe centre origin, +y up, -z toward the camera, nasal -x), mm",
               camera="geom_bn current aim (margin_fix/raster/frames.json), unchanged", cornea="sphere r 7.89 about 5.96 mm in front of the globe centre",
               LED_temporal=dict(pos_mm=Lt.tolist(), az_el_r=rig.azel(Lt)), LED_nasal=dict(pos_mm=Ln.tolist(), az_el_r=rig.azel(Ln)),
               old=dict(LED_temporal=rig.LEDS_OLD["LED_temporal"].tolist(), LED_nasal=rig.LEDS_OLD["LED_nasal"].tolist()),
               validation="held-out 5-min blocks: pose from limbus + one glint, the other glint predicted; see led_refit.json", fitted_by="light_model/code/led_refit.py"),
          open(OUT + "PROPOSED_RIG_LEDS.json", "w"), indent=1)
print("done %.0f s" % (time.time() - t0), flush=True)
