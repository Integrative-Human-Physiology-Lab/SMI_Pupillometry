"""Lid pose with THREE cues (coordinator 2026-12-24, item 1), for consecutive frames of a cached window (CPU):
  1. the ROOT curve on the anterior lid edge (skin -> lash line) and 2. the MARGIN on a margin edge (lt_pose two-edge term);
  3. PRETARSAL SKIN TEXTURE MOTION (the closure agent's cue, cl6_pose): KLT point tracks (OpenCV pyramidal Lucas-Kanade, 21 px window,
     forward-backward check < 0.7 px, frame to frame, sequential), seeded on the reference frame in the band 15..110 px above the
     projected root curve (rigid with the tarsus; cl6: skin higher up deforms), sparkle / glints excluded (specular, not lid-rigid).
     Each seed is back-projected through the reference pose onto the lid-skin sphere r 13.36 mm (cl6) and moved into the lid frame;
     in frame t it must project onto its track (soft-L1, 1.5 px).
  Eye translation T (x, y) is a free parameter with a prior from the hour's limbus-calibrated reopenings interpolated to the frame's
  time (fullrec pose/*.json medians; C2: (-0.035, +0.195) mm), sd (0.04, 0.08) mm = the drift between the bracketing reopenings.
Objective per frame: -(mean margin edge + mean root edge) + LAM * mean soft-L1(skin px / 1.5) + priors (yaw 4, roll 6, bend 8 deg; T).
Reference pose = two-edge margin fit with T free under the same prior. Outputs: poses3/<tag>/pose_g<g>.json (+ skin residuals)."""
import os, sys, json, numpy as np, cv2
from scipy.optimize import minimize
import lt_common as C, lt_pose as P
LAM = 6.0; ROOT_W = float(os.environ.get('LT_ROOT_W', '0'));   # root-edge term OFF by default: at f531 it pulls the margin 10-20 px off the checked border (see RESULTS)
T_PRIOR = np.array([-0.035, 0.195]); T_SD = np.array([0.04, 0.08]); R_SKIN = 13.36

def hour_T_prior(g):
    import glob
    rows = []
    for f in glob.glob(C.LM + "fullrec/pose/*.json"):
        d = json.load(open(f))["frames"]; T = np.array([v["T"] for v in d.values() if v.get("src") == "limbus"])
        if len(T) >= 5: rows.append((int(list(d)[0]), *np.median(T, 0)[:2]))
    rows = np.array(sorted(rows)); return np.array([np.interp(g, rows[:, 0], rows[:, 1]), np.interp(g, rows[:, 0], rows[:, 2])])

def view7(p, cx=801.18):
    a_r, roll, yaw, c1, c2, tx, ty = p
    return dict(rig=np.array([a_r, 0, 0, 0, yaw, roll], float), prof=np.array([[0.0, c1, c2]]), sw=np.array([1.0]), eyeT=np.array([tx, ty, 0.0]), cx=cx)

def lift_to_lid(q, v):
    """picture px q (n, 2) seen in view v -> points on the skin sphere r 13.36 (eye frame) -> lid frame (inverse pose, fixed-point on the bend)"""
    Cc = G_C(v); d = ray(q); b = (d * Cc).sum(-1); lam = -b - np.sqrt(np.maximum(b ** 2 - (Cc @ Cc - R_SKIN ** 2), 0)); Xe = Cc + d * lam[:, None]
    r = v["rig"]; X = C.rot_x(C.rot_y(C.rot_z(Xe - r[1:4], -r[5]), -r[4]), -r[0])
    for _ in range(4): X = X - (C.to_view(X, v)[0] - Xe)
    return X, np.isfinite(lam) & (b ** 2 - (Cc @ Cc - R_SKIN ** 2) > 0)
def G_C(v): return C.G.C_REF - np.asarray(v["eyeT"], float)
def ray(q):
    G = C.G; sx = C.W - 1 - q[:, 0]; sy = C.H - q[:, 1]
    d = G.Fw[None] + G.Rt[None] * ((sx - C.W / 2) / C.F_PX)[:, None] + G.Up[None] * ((sy - C.H / 2) / C.F_PX)[:, None]
    return d / np.linalg.norm(d, axis=1, keepdims=True)

def skin_tracks(frames, ref, v_ref, up=(15, 110)):
    """KLT tracks of pretarsal skin texture through consecutive frames (both directions from ref); returns seeds (n, 2), tracks {g: (n, 2) with nan}"""
    Pm, Pr = P.margin_model(); qr, _ = C.project(Pr, v_ref); o = np.argsort(qr[:, 0]); im = C.frame(ref)
    yr = np.interp(np.arange(C.W), qr[o, 0], qr[o, 1], left=np.nan, right=np.nan); yy = np.arange(C.H)[:, None]
    mask = (yy < yr[None] - up[0]) & (yy > yr[None] - up[1]); mask[:, :40] = False; mask[:, -40:] = False
    g8 = C.to_u8(im); th = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mask &= ~(cv2.dilate(((th > 12) | (g8 > 220)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    seeds = cv2.goodFeaturesToTrack(cv2.GaussianBlur(g8, (0, 0), 1.0), 800, 0.005, 7, mask=mask.astype(np.uint8))[:, 0].astype(np.float32)
    tracks = {ref: seeds.copy()}; lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    for direction in (+1, -1):
        prev = g8; pts = seeds.copy().reshape(-1, 1, 2); alive = np.ones(len(seeds), bool); g = ref + direction
        while g in frames:
            cur = C.to_u8(C.frame(g)); nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **lk); back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, **lk)
            fb = np.linalg.norm(back - pts, axis=2)[:, 0]; alive &= (st[:, 0] == 1) & (st2[:, 0] == 1) & (fb < 0.7)
            out = nxt[:, 0].copy(); out[~alive] = np.nan; tracks[g] = out; prev = cur; pts = nxt; g += direction
            if alive.mean() < 0.15: break
    return seeds, tracks

def fit_frame(g, E, Xs, q_obs, p0, Tp):
    Pm, Pr = P.margin_model(); okk = np.isfinite(q_obs[:, 0]) if q_obs is not None else None
    def obj(p):
        v = view7(p); q, _ = C.project(Pm, v); vm, ok = P.sample(E, q); qr, _ = C.project(Pr, v); vr, okr = P.sample(E, qr)
        if ok.sum() < 20: return 1e3
        L = -(vm[ok].mean() + ROOT_W * (vr[okr].mean() if okr.sum() > 20 else 0))
        if q_obs is not None and okk.sum() >= 10:
            qs, _ = C.project(Xs[okk], v); r = np.linalg.norm(qs - q_obs[okk], axis=1); L += LAM * np.mean(np.log1p((r / 1.5) ** 2))
        a_r, roll, yaw, c1, c2, tx, ty = p
        return L + 0.5 * ((yaw / 4) ** 2 + (roll / 6) ** 2 + (c1 / 8) ** 2 + (c2 / 8) ** 2) + 0.5 * (((np.array([tx, ty]) - Tp) / T_SD) ** 2).sum()
    r = minimize(obj, p0, method="Powell", options=dict(xtol=1e-3, ftol=1e-5, maxiter=6000)); return r.x, r.fun

def skin_resid(p, Xs, q_obs):
    ok = np.isfinite(q_obs[:, 0]); qs, _ = C.project(Xs[ok], view7(p)); return np.linalg.norm(qs - q_obs[ok], axis=1)

def choose_mode(E, Tp, a_lo=-30, a_hi=15):
    """the margin-edge objective is BIMODAL in a_r: one mode puts the f531 margin on the posterior border, a second ~6-7 deg more open
    puts it on the lash line / skin edge (verified at f531, where the truth is a_r 0: modes 0.5 and 7.0 deg score equally).
    Rule: among the local maxima of the (a_r, roll-maximised) profile scoring >= 0.6 x the best and within 10 deg of it, take the
    LOWEST a_r (the posterior border lies below the lash line). Returns the init (a_r, roll, 0, 0, 0, Tx, Ty) and the mode list."""
    Pm, _ = P.margin_model(); A = np.arange(a_lo, a_hi + 0.01, 0.5); prof = []; rolls = []
    for a in A:
        best = (-1, 0)
        for r in np.arange(-6, 6.01, 1.5):
            q, _ = C.project(Pm, view7([a, r, 0, 0, 0, *Tp])); v, ok = P.sample(E, q); sc = v[ok].mean() if ok.sum() > 20 else -1
            if sc > best[0]: best = (sc, r)
        prof.append(best[0]); rolls.append(best[1])
    prof = np.array(prof); lm = [k for k in range(1, len(A) - 1) if prof[k] >= prof[k - 1] and prof[k] >= prof[k + 1]]
    top = max(lm, key=lambda k: prof[k]); cand = [k for k in lm if prof[k] >= 0.6 * prof[top] and abs(A[k] - A[top]) <= 10]
    k = min(cand, key=lambda k: A[k]); modes = [(float(A[j]), round(float(prof[j]), 2)) for j in sorted(lm, key=lambda j: -prof[j])[:5]]
    return np.array([A[k], rolls[k], 0, 0, 0, *Tp]), modes

def seed(im, v, up=(15, 110)):
    Pm, Pr = P.margin_model(); qr, _ = C.project(Pr, v); o = np.argsort(qr[:, 0])
    yr = np.interp(np.arange(C.W), qr[o, 0], qr[o, 1], left=np.nan, right=np.nan); yy = np.arange(C.H)[:, None]
    mask = (yy < yr[None] - up[0]) & (yy > yr[None] - up[1]); mask[:, :40] = False; mask[:, -40:] = False
    g8 = C.to_u8(im); th = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mask &= ~(cv2.dilate(((th > 12) | (g8 > 220)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    pts = cv2.goodFeaturesToTrack(cv2.GaussianBlur(g8, (0, 0), 1.0), 800, 0.005, 7, mask=mask.astype(np.uint8))[:, 0].astype(np.float32)
    X, ok = lift_to_lid(pts, v); return pts[ok], X[ok]

LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
def run(tag, ref, g0, g1, reseed_below=250):
    """sequential from ref in both directions; KLT skin points re-seeded (from the current frame and its fitted pose) when fewer than
    reseed_below survive: relative lid motion is chained through overlapping skin point sets (drift reported via the residuals)"""
    OD = C.OUT + f"poses3/{tag}/"; os.makedirs(OD, exist_ok=True); Tp = hour_T_prior(ref); d0 = None
    for dd in ("poses2/", "poses/"):
        p_ = C.OUT + dd + f"pose_g{ref}.json"
        if os.path.exists(p_): d0 = json.load(open(p_)); break
    p0 = np.array([d0["a_r"], d0["roll"], d0["yaw"], d0["c1"], d0["c2"], *Tp]) if d0 else np.array([0, 0, 0, 0, 0, *Tp])
    imr = C.frame(ref); Er = P.edge_map(imr); p0, modes = choose_mode(Er, Tp); print("ref modes (a_r, score):", modes, "-> init", p0[:2], flush=True)
    pref, _ = fit_frame(ref, Er, None, None, p0, Tp)
    Pm, Pr = P.margin_model(); clr = lambda s: [x["offset_px"] for x in s if x["contrast"] >= 5]
    def record(g, p, rs, im, nseed):
        E = P.edge_map(im); v = view7(p); qm, _ = C.project(Pm, v); qr, _ = C.project(Pr, v); sm = P.segment_offsets(E, qm); sr = P.segment_offsets(E, qr)
        d = dict(g=g, ref=ref, a_r=float(p[0]), roll=float(p[1]), yaw=float(p[2]), c1=float(p[3]), c2=float(p[4]), eyeT=[float(p[5]), float(p[6]), 0.0], cx=801.18,
                 eyeT_src=f"free, prior {np.round(Tp, 3).tolist()} +- {T_SD.tolist()} mm (hour limbus reopenings)", skin_n=int(len(rs)),
                 skin_median_px=round(float(np.median(rs)), 2) if len(rs) else None, skin_p90_px=round(float(np.percentile(rs, 90)), 2) if len(rs) else None,
                 skin_reseeded=bool(nseed), margin_clear=clr(sm), root_clear=clr(sr), segments=[{k: x[k] for k in ("x_mid", "offset_px", "contrast")} for x in sm],
                 root_segments=[{k: x[k] for k in ("x_mid", "offset_px", "contrast")} for x in sr], model="lt_pose3: margin + root edges + skin KLT (chained), T free with prior")
        json.dump(d, open(OD + f"pose_g{g}.json", "w"), indent=1)
        print(g, "a_r %.2f roll %.2f T %.3f %.3f | skin n %d med %.2f p90 %.2f%s | margin clear %s | root clear %s" % (p[0], p[1], p[5], p[6], len(rs), d["skin_median_px"] or -1,
              d["skin_p90_px"] or -1, " RESEED" if nseed else "", np.round(clr(sm), 1).tolist(), np.round(clr(sr), 1).tolist()), flush=True)
    record(ref, pref, np.zeros(0), imr, 0)
    for direction in (+1, -1):
        pts, Xs = seed(imr, view7(pref)); prev8 = C.to_u8(imr); p = pref; g = ref + direction
        while g0 <= g <= g1:
            im = C.frame(g); cur8 = C.to_u8(im)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev8, cur8, pts.reshape(-1, 1, 2), None, **LK); bk, st2, _ = cv2.calcOpticalFlowPyrLK(cur8, prev8, nxt, None, **LK)
            ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(bk - pts.reshape(-1, 1, 2), axis=2)[:, 0] < 1.0)
            pts, Xs = nxt[ok, 0], Xs[ok]
            p, _ = fit_frame(g, P.edge_map(im), Xs, pts.astype(float), p, Tp); rs = skin_resid(p, Xs, pts.astype(float))
            keep = rs < 6; pts, Xs = pts[keep], Xs[keep]                       # drop points that left the lid-rigid model (sparkle, lashes)
            ns = 0
            if len(pts) < reseed_below:
                pts, Xs = seed(im, view7(p)); ns = len(pts)
            record(g, p, rs, im, ns); prev8 = cur8; g += direction
            if len(rs) and np.median(rs) > 5: print("stop: skin model lost (blink / fast motion)", flush=True); break
    C.log_inputs(OD + "inputs_md5.json")

if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
