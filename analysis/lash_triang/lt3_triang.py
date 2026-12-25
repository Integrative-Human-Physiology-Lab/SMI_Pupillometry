"""STEP 3: triangulate each tracked lash as ONE 3D curve rigid in the lid frame (CPU, numpy + scipy).

Method = curve bundle adjustment with KNOWN cameras and closest-point residuals, i.e. reconstruction of a general 3D curve from
its images without point correspondences (Berthilsson, Astrom & Heyden, "Reconstruction of general curves, using factorization
and bundle adjustment", IJCV 41(3) 2001; the same orthogonal-distance curve residual is used for wires by Liu et al., "Image-based
reconstruction of wire art", ACM TOG 36(4) 2017, and for hair strands by Nam et al., CVPR 2019). Here the camera is fixed and the
LID moves: each frame's lid pose (lt_pose, margin-fitted) plays the role of the camera pose, so a lash rigid on the lid is seen
from as many relative poses as there are frames.
Curve model (physical, few parameters; mc_geom's lash): root ON the root curve (arc s along the lid; small offsets dr along the
outward normal and dv across the margin face, sd 0.3 mm), a smooth planar clothoid rod: length L, take-off th, curvature k0 -> k1
(deg / mm), lash-plane yaw psi. 8 numbers per lash, shared by every frame.
Residual: per tracked 2D point, its distance to the projected 3D curve (point-to-polyline; the track may show only part of the lash),
soft-L1 (scale 2 px). Frames: tracked frames that have a lid pose passing the pose gate (>= 3 clear margin segments with median
|offset| <= 3 px, and a_r within 2 deg of its +-3-pose running median); every 4th such frame is HELD OUT.
Outputs: step3/triang.json (per lash: marks, per-frame train / held-out errors), REVIEW/S3_*.png."""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
import lt_common as C, lt_pose as P
OUTD = C.OUT + "step3/"; os.makedirs(OUTD, exist_ok=True)
Pm, Pr = P.margin_model()
# root curve frame: arc table, tangent (toward +index), outward normal, up
_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pr, axis=0), axis=1))]
_t = np.gradient(Pr, axis=0); _t /= np.linalg.norm(_t, axis=1, keepdims=True)
_n = Pr / np.linalg.norm(Pr, axis=1, keepdims=True); _n -= (_n * _t).sum(1, keepdims=True) * _t; _n /= np.linalg.norm(_n, axis=1, keepdims=True)
_u = np.cross(_t, _n); _u = np.where(_u[:, 1:2] < 0, -_u, _u)
NSEG = 30
def root_frame(s):
    i = np.clip(np.searchsorted(_s, s) - 1, 0, len(_s) - 2); w = np.clip((s - _s[i]) / (_s[i + 1] - _s[i]), 0, 1)
    f = lambda A: A[i] * (1 - w) + A[i + 1] * w
    t, n = f(_t), f(_n); t /= np.linalg.norm(t); n -= (n @ t) * t; n /= np.linalg.norm(n); u = np.cross(t, n); u = -u if u[1] < 0 else u
    return f(Pr), t, n, u

def lash(m):
    s, dr, dv, L, th, k0, k1, psi = m
    P0, t, n, u = root_frame(s); P0 = P0 + dr * n + dv * u
    ps = np.radians(psi); n2 = np.cos(ps) * n + np.sin(ps) * t; n2 /= np.linalg.norm(n2); u2 = u - (u @ n2) * n2; u2 /= np.linalg.norm(u2)
    f = np.linspace(0, 1, NSEG + 1); fm = (f[1:] + f[:-1]) / 2; lm = fm * L
    phi = np.radians(th + k0 * lm + (k1 - k0) * lm * fm / 2)
    v = np.cos(phi)[:, None] * n2 + np.sin(phi)[:, None] * u2
    return np.vstack([P0, P0 + np.cumsum(v * (L / NSEG), 0)])

def pt_to_poly(Q, S):
    """distance of each 2D point Q (n, 2) to polyline S (m, 2)"""
    A = S[:-1]; B = S[1:]; AB = B - A; L2 = (AB ** 2).sum(1) + 1e-12
    t = np.clip(((Q[:, None] - A[None]) * AB[None]).sum(-1) / L2[None], 0, 1); X = A[None] + t[..., None] * AB[None]
    return np.linalg.norm(Q[:, None] - X, axis=-1).min(1)

def residuals(m, obs, views):
    X = lash(m); r = []
    for Q, v in zip(obs, views):
        q, _ = C.project(X, v); r.append(pt_to_poly(Q, q))
    prior = np.array([m[1] / 0.3, m[2] / 0.3, max(0, 3 - m[3]) * 5, max(0, m[3] - 12) * 5, (m[5] - m[6]) / 20.0]) * 2.0
    return np.r_[np.concatenate(r), prior]

def pose_gate(frames):
    ok = {}
    for g in frames:
        d = P.load(g)
        if d is None or "segments" not in d: continue
        seg = [x["offset_px"] for x in d["segments"] if x["contrast"] >= 5]
        if len(seg) >= 3 and np.median(np.abs(seg)) <= 3: ok[g] = d
    gs = sorted(ok); keep = {}
    for k, g in enumerate(gs):
        nb = [ok[h]["a_r"] for h in gs[max(0, k - 3):k + 4]]
        if abs(ok[g]["a_r"] - np.median(nb)) <= 2: keep[g] = ok[g]
    gf = os.environ.get("LT_GATE_FROM")              # sensitivity runs: SAME frame set as the gate of another pose set
    if gf:
        old = P.PD; P.PD = C.OUT + gf; del os.environ["LT_GATE_FROM"]
        try: ref = sorted(pose_gate(frames))
        finally: P.PD = old; os.environ["LT_GATE_FROM"] = gf
        keep = {g: P.load(g) for g in ref if P.load(g) is not None}
    return keep

def fit_lash(obs_tr, v_tr):
    # initial root: the root-curve point whose projection (first train view) is nearest the track's end nearer the root curve
    q, _ = C.project(Pr, v_tr[0]); Q = obs_tr[0]
    dA = np.linalg.norm(q[:, None] - Q[[0, -1]][None], axis=-1); j = np.unravel_index(np.argmin(dA), dA.shape)
    s0 = _s[j[0]]; best = None
    for ds in (-1.5, 0, 1.5):
        for th in (-60, -30, 0, 30, 60):
            for psi in (-45, -15, 15, 45):
                for L in (5.0, 8.0, 11.0):
                    m0 = np.array([s0 + ds, 0, 0, L, th, 10.0, 10.0, psi]); c = np.sum(np.minimum(residuals(m0, obs_tr[::3], v_tr[::3]), 30) ** 2)
                    if best is None or c < best[0]: best = (c, m0)
    starts = [best[1]]
    sols = []
    for m0 in starts:
        r = least_squares(residuals, m0, args=(obs_tr, v_tr), loss="soft_l1", f_scale=2.0, max_nfev=4000, x_scale=[1, .1, .1, 1, 10, 5, 5, 10])
        sols.append(r)
    return min(sols, key=lambda r: r.cost).x

def frame_err(m, Q, v):
    q, _ = C.project(lash(m), v); return float(np.median(pt_to_poly(Q, q)))

if __name__ == "__main__":
    T = json.load(open(C.OUT + "step2/tracks.json")); names = sys.argv[1:] or list(T); R = {}
    MODE = os.environ.get("LT_MODE", "interleave"); fn = OUTD + f"triang_{MODE}.json"; R = json.load(open(fn)) if os.path.exists(fn) else {}
    for arg in names:
        nm, lo, hi = (arg.split(":") + ["0", "99999999"])[:3]; lo, hi = int(lo), int(hi)   # frame range accepted by eye on S2_track_<nm>.png
        fr = {int(g): np.array(d["poly"]) for g, d in T[nm]["frames"].items() if lo <= int(g) <= hi}; gate = pose_gate(fr)
        gs = sorted(gate)
        if MODE == "block_closed":           # extrapolation in pose: the most closed quarter of the frames (lowest a_r) is held out
            ar = np.array([gate[g]["a_r"] for g in gs]); held = [g for g, a in zip(gs, ar) if a <= np.percentile(ar, 25)]
        else: held = gs[3::4]
        train = [g for g in gs if g not in held]
        if MODE == "shuffle":                # NULL: the same poses, assigned to the wrong frames (fixed permutation)
            perm = np.random.default_rng(0).permutation(len(gs)); gate = {g: gate[gs[k]] for g, k in zip(gs, perm)}
        if len(train) < 6: print(nm, "too few gated frames", len(gs)); continue
        vt = [P.view(gate[g]) for g in train]; ot = [fr[g] for g in train]
        m = fit_lash(ot, vt)
        etr = {g: frame_err(m, fr[g], P.view(gate[g])) for g in train}; eho = {g: frame_err(m, fr[g], P.view(gate[g])) for g in held}
        a = [gate[g]["a_r"] for g in gs]
        R[nm] = dict(mode=MODE, frame_range_by_eye=[lo, hi], marks=dict(zip(["s_mm", "dr_mm", "dv_mm", "L_mm", "th_deg", "k0_deg_mm", "k1_deg_mm", "psi_deg"], np.round(m, 3).tolist())),
                     n_tracked=len(fr), n_gated=len(gs), a_r_range_deg=[round(min(a), 2), round(max(a), 2)],
                     train_err_px={str(g): round(e, 2) for g, e in etr.items()}, heldout_err_px={str(g): round(e, 2) for g, e in eho.items()},
                     train_median_px=round(float(np.median(list(etr.values()))), 2), heldout_median_px=round(float(np.median(list(eho.values()))), 2),
                     heldout_p90_px=round(float(np.percentile(list(eho.values()), 90)), 2))
        print(nm, json.dumps({k: R[nm][k] for k in ("marks", "n_tracked", "n_gated", "a_r_range_deg", "train_median_px", "heldout_median_px", "heldout_p90_px")}), flush=True)
        json.dump(R, open(fn, "w"), indent=1)
    C.log_inputs(OUTD + "inputs_md5.json")
