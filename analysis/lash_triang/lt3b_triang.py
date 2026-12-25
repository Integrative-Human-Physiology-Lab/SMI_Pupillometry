"""STEP 3b: re-triangulation with the three-cue lid poses (lt_pose3), lashes LINKED across spans / events (lt_link), and the
biology arc prior on the UNOBSERVED part of each lash only (coordinator items 1-3). CPU.
Curve model and residual as lt3_triang (Berthilsson et al. 2001 curve bundle adjustment; root on the root curve + planar clothoid).
Observed part: per frame, each tracked point's arc parameter on the projected 3D lash (nearest of 121 samples); the observed range
[f_lo, f_hi] = the 5th / 95th percentile over all frames. Arc prior (Kerbiriou 2024 via EYELASH_BIOLOGY: total turn 0.36 +- 0.09 rad
over the lash): the turning over the UNOBSERVED fractions must match 0.36 rad x (unobserved fraction), sd 0.09 rad; nothing on the
observed part. Two passes: fit without the prior -> observed range -> refit with it.
Pose gate: margin edge clear in >= 3 segments with median |offset| <= 3 px, AND (skin KLT median residual <= 2.0 px, or no skin term),
AND a_r within 2 deg of its +-3-frame running median.
Modes (env LT_MODE): interleave (every 4th frame held out), block_closed (the most closed quarter held out), shuffle (NULL: poses
permuted among frames), event (fit on the FIRST track group only, all other groups held out = prediction into other spans / events).
usage: lt3b_triang.py name=track[:lo:hi][+track...] ..."""
import sys, os, json, numpy as np
from scipy.optimize import least_squares
import lt_common as C, lt_pose3 as P3
from lt3_triang import lash, pt_to_poly, _s, Pr
OUTD = C.OUT + "step3/"; MODE = os.environ.get("LT_MODE", "interleave"); USE_ARC = os.environ.get("LT_ARC", "1") == "1"
POSE_DIRS = os.environ.get("LT_POSE_DIRS", "poses3/A/,poses3/B/,poses3/single/").split(",")

def load_pose(g, dirs=None):
    for d in (dirs or POSE_DIRS):
        p = C.OUT + d + f"pose_g{g}.json"
        if os.path.exists(p): return json.load(open(p))
    return None
def view(d): return P3.view7([d["a_r"], d["roll"], d["yaw"], d["c1"], d["c2"], d["eyeT"][0], d["eyeT"][1]], d.get("cx", 801.18))

def gate(frames):
    ok = {}
    for g in frames:
        d = load_pose(g)
        if d is None: continue
        mc = d.get("margin_clear", [])
        if os.environ.get("LT_GATE") == "skin":       # margin hidden in lowered frames: skin cue only (NOT the coordinator's acceptance rule)
            if d.get("skin_n", 0) >= 100 and d.get("skin_median_px") is not None and d["skin_median_px"] <= 2.0: ok[g] = d
            continue
        if len(mc) >= 3 and np.median(np.abs(mc)) <= 3 and (d.get("skin_median_px") is None or d["skin_n"] == 0 or d["skin_median_px"] <= 2.0): ok[g] = d
    gs = sorted(ok); keep = {}
    for k, g in enumerate(gs):
        nb = [ok[h]["a_r"] for h in gs[max(0, k - 3):k + 4]]
        if abs(ok[g]["a_r"] - np.median(nb)) <= 2 or len(nb) < 3: keep[g] = ok[g]
    return keep

def arc_params(m, Q, v, n=121):
    X = lash(m); q, _ = C.project(X, v); f = np.linspace(0, 1, len(q)); fi = np.linspace(0, 1, n)
    qd = np.stack([np.interp(fi, f, q[:, k]) for k in range(2)], 1); return fi[np.argmin(np.linalg.norm(Q[:, None] - qd[None], axis=-1), 1)]

def turn(m, a, b, n=60):
    s, dr, dv, L, th, k0, k1, psi = m
    if b <= a: return 0.0
    l = np.linspace(a, b, n) * L; phi = th + k0 * l + (k1 - k0) * l ** 2 / (2 * L); return float(np.radians(np.abs(np.diff(phi)).sum()))

def residuals(m, obs, views, obs_rng):
    X = lash(m); r = []
    for Q, v in zip(obs, views):
        q, _ = C.project(X, v); r.append(pt_to_poly(Q, q))
    pr = [m[1] / 0.3, m[2] / 0.3, max(0, 3 - m[3]) * 5, max(0, m[3] - 12) * 5, (m[5] - m[6]) / 20.0]
    if obs_rng is not None:
        f_lo, f_hi = obs_rng; un = f_lo + (1 - f_hi); tu = turn(m, 0, f_lo) + turn(m, f_hi, 1)
        pr.append((tu - 0.36 * un) / 0.09)
    return np.r_[np.concatenate(r), np.array(pr) * 2.0]

def fit(obs, views, m_init=None, obs_rng=None):
    if m_init is None:
        q, _ = C.project(Pr, views[0]); Q = obs[0]; dA = np.linalg.norm(q[:, None] - Q[[0, -1]][None], axis=-1); j = np.unravel_index(np.argmin(dA), dA.shape); s0 = _s[j[0]]; best = None
        for ds in (-1.5, 0, 1.5):
            for th in (-90, -60, -30, 0, 30, 60):
                for psi in (-90, -45, -15, 15, 45, 90):
                    for L in (5.0, 8.0, 11.0):
                        m0 = np.array([s0 + ds, 0, 0, L, th, 10.0, 10.0, psi]); c = np.sum(np.minimum(residuals(m0, obs[::4], views[::4], None), 30) ** 2)
                        if best is None or c < best[0]: best = (c, m0)
        m_init = best[1]
    r = least_squares(residuals, m_init, args=(obs, views, obs_rng), loss="soft_l1", f_scale=2.0, max_nfev=4000, x_scale=[1, .1, .1, 1, 10, 5, 5, 10]); return r.x

def observed_range(m, obs, views):
    f = np.concatenate([arc_params(m, Q, v) for Q, v in zip(obs, views)]); return [float(np.percentile(f, 5)), float(np.percentile(f, 95))]

def ferr(m, Q, v): q, _ = C.project(lash(m), v); return float(np.median(pt_to_poly(Q, q)))

if __name__ == "__main__":
    T = json.load(open(C.OUT + "step2/tracks.json")); fn = OUTD + f"triang3_{MODE}{'' if USE_ARC else '_noarc'}.json"; R = json.load(open(fn)) if os.path.exists(fn) else {}
    for arg in sys.argv[1:]:
        name, spec = arg.split("="); groups = []
        for part in spec.split("+"):
            nm, lo, hi = (part.split(":") + ["0", "99999999"])[:3]
            groups.append({int(g): np.array(d["poly"]) for g, d in T[nm]["frames"].items() if int(lo) <= int(g) <= int(hi)})
        G = [gate(gr) for gr in groups]; allg = sorted(set().union(*[set(x) for x in G]))
        obs_all = {g: next(gr[g] for gr in groups if g in gr) for g in allg}; poses = {g: next(x[g] for x in G if g in x) for g in allg}
        grp_of = {g: next(i for i, x in enumerate(G) if g in x) for g in allg}
        if MODE == "block_closed":
            ar = np.array([poses[g]["a_r"] for g in allg]); held = [g for g, a in zip(allg, ar) if a <= np.percentile(ar, 25)]
        elif MODE == "event": held = [g for g in allg if grp_of[g] > 0]
        else: held = allg[3::4]
        train = [g for g in allg if g not in held]; vp = dict(poses)
        if MODE == "shuffle":
            perm = np.random.default_rng(0).permutation(len(allg)); vp = {g: poses[allg[k]] for g, k in zip(allg, perm)}
        ot = [obs_all[g] for g in train]; vt = [view(vp[g]) for g in train]
        m1 = fit(ot, vt); rng = observed_range(m1, ot, vt); m = fit(ot, vt, m1, rng if USE_ARC else None) if USE_ARC else m1; rng = observed_range(m, ot, vt)
        etr = {g: ferr(m, obs_all[g], view(vp[g])) for g in train}; eho = {g: ferr(m, obs_all[g], view(vp[g])) for g in held}
        ar = [poses[g]["a_r"] for g in allg]; Lmm = m[3]
        R[name] = dict(mode=MODE, arc_prior=USE_ARC, spec=spec, marks=dict(zip(["s_mm", "dr_mm", "dv_mm", "L_mm", "th_deg", "k0_deg_mm", "k1_deg_mm", "psi_deg"], np.round(m, 3).tolist())),
                       observed_range=[round(x, 3) for x in rng], observed_mm=round((rng[1] - rng[0]) * Lmm, 2), unobserved_root_mm=round(rng[0] * Lmm, 2), unobserved_tip_mm=round((1 - rng[1]) * Lmm, 2),
                       turn_total_rad=round(turn(m, 0, 1), 3), turn_unobserved_rad=round(turn(m, 0, rng[0]) + turn(m, rng[1], 1), 3),
                       n_frames=len(allg), n_per_group=[len(x) for x in G], a_r_range_deg=[round(min(ar), 2), round(max(ar), 2)],
                       a_r_range_train=[round(min(poses[g]["a_r"] for g in train), 2), round(max(poses[g]["a_r"] for g in train), 2)],
                       train_err_px={str(g): round(e, 2) for g, e in etr.items()}, heldout_err_px={str(g): round(e, 2) for g, e in eho.items()},
                       heldout_group={str(g): grp_of[g] for g in held},
                       train_median_px=round(float(np.median(list(etr.values()))), 2), heldout_median_px=round(float(np.median(list(eho.values()))), 2) if eho else None,
                       heldout_p90_px=round(float(np.percentile(list(eho.values()), 90)), 2) if eho else None)
        print(name, MODE, json.dumps({k: R[name][k] for k in ("marks", "observed_range", "observed_mm", "turn_total_rad", "n_per_group", "a_r_range_deg", "train_median_px", "heldout_median_px", "heldout_p90_px")}), flush=True)
        json.dump(R, open(fn, "w"), indent=1)
    C.log_inputs(OUTD + f"inputs_md5_3b_{MODE}.json")
