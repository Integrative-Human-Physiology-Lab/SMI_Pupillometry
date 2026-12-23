"""All-subject rig LED refit (repo .venv, CPU). Model: rrmodel.py. Results: D:/Komisaruk_Lab/Iris Study/RIG_REFIT.

Per side (LEFT / RIGHT goggle unit, right handled mirrored):
  RIG   : one LED pair shared by every recording of the side (6 numbers; or constrained variants, below)
  POSE  : per recording = per-session magnification m + dz per TRAIN 5-min block (eye depth along the camera axis; the goggle
          drifts within a wearing: BN_071622_L held-out 7.6 px with one dz, 1.7 px with dz(t)); held-out blocks get dz interpolated
          in time between the neighbouring train blocks (never from their own glints). Per frame: gaze 2 + T x/y 2 from limbus + ONE
          glint, the other glint predicted (rrmodel.cross).
  GAUGE : LEFT = BN L Scratch anchor (gaze 0 at raw 48685; BN_070622_L m = 1 and dz = 0 in that block) when BN_070622_L is fitted;
          otherwise (and RIGHT) the mean over recordings of the mean solved gaze is pinned (right: to the left full-fit value).
  FIT   : alternating rounds: cold multi-start poses -> per-recording POSE (least_squares, block-sparse) -> RIG with POSE fixed.
Tasks: shared | free (per-recording free LEDs) | loso (leave one subject out) | profile <t|n> (LED distance) | lens (LEDs forced to
be mirror images of lens-side LEDs: within LENS_R mm of the camera's virtual position, DE20001763U1 hypothesis).
Usage: python fit.py <L|R> <task> [arg]; writes OUT/parts/<side>_<task>[_arg].json"""
import os, sys, json, time, numpy as np
from scipy.optimize import least_squares
import rrmodel as M
from sessions import REC, OUT
SIG = 1.5; REF_RID, REF_G = "BN_070622_L", 48685; NPB = int(os.environ.get("RR_NPB", 50)); ROUNDS = int(os.environ.get("RR_ROUNDS", 4))
MIN_FRAMES = 300; MIN_BLOCK = 10; LENS_R = 15.0; ROLL_FREE = os.environ.get("RR_ROLL", "1") == "1"
EXCLUDE = {"WT_051822a_R": "only the nasal glint is on the eye; the temporal LED's reflection falls off the eye (canthus/skin); the few 'pairs' are wrong (checked by eye)",
           "WT_051822b_R": "same as WT_051822a_R"}
def usable(r): return r not in EXCLUDE and len(M.prep(M.load(r))["g"]) >= MIN_FRAMES
def recs(side): return [r for r, v in REC.items() if v[0] == side and os.path.exists(OUT + "glints/%s_pairs.npz" % r) and usable(r)]
DATA = {}
def sub(A, m): return {k: v[m] for k, v in A.items()}
def data(rid):
    if rid not in DATA:
        d = M.load(rid); A = M.prep(d); blk = 300; A["block"] = (A["t"] // blk).astype(int); tr = A["block"] % 2 == 0
        if tr.sum() < 100 or (~tr).sum() < 100:   # limbus calibration covers < 2 blocks (NS_071322_R: last 3 min only) -> 30-s blocks
            blk = 30; A["block"] = (A["t"] // blk).astype(int); tr = A["block"] % 2 == 0
        T = sub(A, tr); keep = np.zeros(len(T["g"]), bool)
        for b in np.unique(T["block"]):
            i = np.where(T["block"] == b)[0]; keep[i[np.linspace(0, len(i) - 1, min(NPB, len(i))).astype(int)]] = True
        pb = [int(b) for b in np.unique(T["block"]) if (T["block"] == b).sum() >= MIN_BLOCK]   # blocks with their own dz
        tb = np.array([np.median(T["t"][T["block"] == b]) for b in pb])
        D = dict(block_s=blk, all=A, train=sub(T, keep), train_full=T, held=sub(A, ~tr), pblocks=pb, ptimes=tb, LRmed=float(np.median(A["LR"])))
        if rid == REF_RID:
            D["ref"] = sub(A, np.abs(A["g"] - REF_G) <= 40); D["ref_block"] = int(A["block"][np.argmin(np.abs(A["g"] - REF_G))])
        DATA[rid] = D
    return DATA[rid]
def dz_frames(rid, D, dzb):
    """per-frame dz: own block value for parameter blocks, time interpolation otherwise (held-out blocks, tiny blocks)"""
    d = data(rid); z = np.array([dzb[str(b)] for b in d["pblocks"]], float)
    out = np.interp(D["t"], d["ptimes"], z); own = {b: z[i] for i, b in enumerate(d["pblocks"])}
    for b, v in own.items(): out[D["block"] == b] = v
    return out
def evalrec(rid, pose, Lt, Ln, D, cache=None, key=None, it=12):
    M.MAG = pose["m"]; M.ROLL = pose.get("roll", 0.0)
    try: return M.cross(dz_frames(rid, D, pose["dz"]), Lt, Ln, D, cache, key, it=it)
    finally: M.MAG = 1.0; M.ROLL = 0.0
def anchor(pose, Lt, Ln):
    d = data(REF_RID); Dref = d["ref"]; M.MAG = pose["m"]; M.ROLL = 0.0
    try:
        dz = dz_frames(REF_RID, Dref, pose["dz"]); P = M.solve_pose(dz, Lt, Ln, Dref, (1, 0, 0), fix_gaze=np.zeros(2)); _, a, b = M.model(P, dz, Lt, Ln)
    finally: M.MAG = 1.0
    return a - Dref["GT"], b - Dref["GN"]
def pose0(rid, dz=None):
    d = data(rid); z = dz_limbus(rid) if dz is None else dz; return dict(m=1.0, dz={str(b): z for b in d["pblocks"]})
def dz_limbus(rid): return 0.0 if rid == REF_RID else M.dz_from_limbus(data(rid)["LRmed"], data(REF_RID)["LRmed"])
def res_rec(rid, pose, Lt, Ln, cache, part="train"):
    en, et, Pa, Pb = evalrec(rid, pose, Lt, Ln, data(rid)[part], cache, (rid, part)); return M.soft(np.r_[en.ravel(), et.ravel()] / SIG), np.r_[Pa[:, :2], Pb[:, :2]].mean(0)
def fit_pose(rid, Lt, Ln, pose, cache, fix_m=False):
    """per-recording m + dz per train block (BN_070622_L: m 1 and dz 0 in the reference block are fixed)"""
    d = data(rid); bl = [str(b) for b in d["pblocks"]]; fixed = {str(d["ref_block"])} if rid == REF_RID else set(); fb = [b for b in bl if b not in fixed]
    fm = fix_m or rid == REF_RID; fr = (not ROLL_FREE) or rid == REF_RID; nh = (0 if fm else 1) + (0 if fr else 1)
    def unpack(x):
        p = dict(m=pose["m"] if fm else float(x[0]), roll=pose.get("roll", 0.0) if fr else float(x[0 if fm else 1]), dz=dict(pose["dz"])); off = nh
        for i, b in enumerate(fb): p["dz"][b] = float(x[off + i])
        return p
    x0 = ([] if fm else [pose["m"]]) + ([] if fr else [pose.get("roll", 0.0)]) + [pose["dz"][b] for b in fb]
    if not x0: return pose
    # coarse dz scan (common shift) first: the per-block LM is local
    base = np.array(x0, float); off = nh; best = (np.inf, 0.0)
    for s in np.arange(-6, 6.1, 1.5):
        xx = base.copy(); xx[off:] += s; c = (res_rec(rid, unpack(xx), Lt, Ln, cache)[0] ** 2).sum()
        if c < best[0]: best = (c, s)
    base[off:] += best[1]; cache.pop((rid, "train", "a"), None); cache.pop((rid, "train", "b"), None); cache.pop(((rid, "train"), "a"), None); cache.pop(((rid, "train"), "b"), None)
    lo = ([] if fm else [0.8]) + ([] if fr else [-20.0]) + [-8.0] * len(fb); hi = ([] if fm else [1.25]) + ([] if fr else [20.0]) + [15.0] * len(fb); base = np.clip(base, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    o = least_squares(lambda x: res_rec(rid, unpack(x), Lt, Ln, cache)[0], base, diff_step=1e-3, max_nfev=20, bounds=(lo, hi)); return unpack(o.x)
# ---- rig parametrisations ----
def rig_param(kind, L0):
    """kind: 'free' (6 Cartesian), ('r', rt, rn) (az/el at fixed distance, None = free Cartesian), 'lens' (2 x (u, v, w) about the camera)"""
    if kind == "free": return np.r_[L0[0], L0[1]], lambda x: (x[:3], x[3:])
    if kind == "lens":
        # mirror image of a lens-side LED: lies near the camera's (virtual) position; offset (u, v) in the image plane squashed into
        # a disc of radius LENS_R (tanh), w along the camera axis within +-10 mm
        def unpack(x):
            out = []
            for k in (0, 3):
                u, v, w = x[k:k + 3]; rr = np.hypot(u, v) + 1e-9; s = LENS_R * np.tanh(rr / LENS_R) / rr
                out.append(M.rig.C0 + s * (u * M.rig.RT + v * M.rig.UP) + 10 * np.tanh(w / 10) * FWU)
            return out[0], out[1]
        return np.array([5.0, 0, 0, -5.0, 0, 0]), unpack
    _, rt, rn = kind; parts = []; x0 = []
    for L, r in ((L0[0], rt), (L0[1], rn)):
        if r is None: parts.append(3); x0 += list(L)
        else: parts.append(2); x0 += list(M.rig.azel(L)[:2])
    def unpack(x):
        out = []; k = 0
        for n, r in zip(parts, (rt, rn)):
            out.append(x[k:k + 3] if n == 3 else M.from_azel(x[k], x[k + 1], r)); k += n
        return out[0], out[1]
    return np.array(x0, float), unpack
FWU = M.rig.FW / np.linalg.norm(M.rig.FW)
def fit_rig(side, rids, L0, poses, gauge, kind="free", fix_m=False, fit_poses=True, tag=""):
    """alternating fit; returns Lt, Ln, poses, info"""
    x, unpack = rig_param(kind, L0); poses = {r: dict(poses[r]) for r in rids}; hist = []; t0 = time.time(); cache = {}
    def res(x):
        Lt, Ln = unpack(x); out = []; gz = []
        for r in rids:
            rr, g = res_rec(r, poses[r], Lt, Ln, cache); out.append(rr); gz.append(g)
        if gauge[0] == "anchor":
            at, an = anchor(poses[REF_RID], Lt, Ln); w = np.sqrt(len(data(REF_RID)["train"]["GT"]) / len(data(REF_RID)["ref"]["GT"])); out.append(w * np.r_[at.ravel(), an.ravel()] / SIG)
        else: out.append(np.sqrt(sum(len(data(r)["train"]["GT"]) for r in rids)) * (np.mean(gz, 0) - gauge[1]) / 0.05)
        return np.concatenate(out)
    for rnd in range(ROUNDS):
        Lt, Ln = unpack(x); cache.clear()
        if fit_poses:
            for r in rids: poses[r] = fit_pose(r, Lt, Ln, poses[r], cache, fix_m=fix_m)
        cache.clear()
        for r in rids: res_rec(r, poses[r], Lt, Ln, cache)
        o = least_squares(res, x, diff_step=1e-3, max_nfev=40); step = float(np.abs(o.x - x).max()); x = o.x
        Lt, Ln = unpack(x); hist.append(dict(round=rnd, cost=float(o.cost), step=step, m={r: round(poses[r]["m"], 4) for r in rids}))
        print("  %s round %d cost %.1f step %.3f T %s N %s (%.0f s)" % (tag, rnd, o.cost, step, np.round(M.rig.azel(Lt), 1), np.round(M.rig.azel(Ln), 1), time.time() - t0), flush=True)
        if rnd > 0 and step < 0.05 and abs(hist[-2]["cost"] - hist[-1]["cost"]) < 2e-3 * hist[-1]["cost"]: break
    return Lt, Ln, poses, dict(cost=float(o.cost), rounds=hist, s=round(time.time() - t0, 1), kind=str(kind))
def score(rid, pose, Lt, Ln, part="held"):
    D = data(rid)[part]
    if len(D["GT"]) == 0: return dict(both_median=None)
    en, et, Pa, Pb = evalrec(rid, pose, Lt, Ln, D); ga = np.r_[Pa[:, :2], Pb[:, :2]]; e = np.r_[np.linalg.norm(en, axis=1), np.linalg.norm(et, axis=1)]
    return dict(nasal=M.q(np.linalg.norm(en, axis=1)), temporal=M.q(np.linalg.norm(et, axis=1)), both_median=round(float(np.median(e)), 2), both_p90=round(float(np.percentile(e, 90)), 2),
                gaze_mean=np.round(ga.mean(0), 2).tolist(), gaze_p5_p95_x=np.round(np.percentile(ga[:, 0], [5, 95]), 1).tolist(), gaze_p5_p95_y=np.round(np.percentile(ga[:, 1], [5, 95]), 1).tolist())
def mean_gaze(rids, poses, Lt, Ln): return {r: res_rec(r, poses[r], Lt, Ln, None)[1] for r in rids}
def js(o): return json.loads(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else (float(v) if np.isscalar(v) else str(v))))
def save(name, o): os.makedirs(OUT + "parts", exist_ok=True); json.dump(js(o), open(OUT + "parts/%s.json" % name, "w"), indent=1)
def load_part(name): return json.load(open(OUT + "parts/%s.json" % name))
def bn_leds():
    P = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/PROPOSED_RIG_LEDS.json")); return np.array(P["LED_temporal"]["pos_mm"]), np.array(P["LED_nasal"]["pos_mm"])
def geom(Lt, Ln):
    """gauge-invariant + hypothesis-relevant numbers: angle between the LEDs (from the globe centre), each LED's angle from the
    camera direction (from the cornea centre at gaze 0) and its offset from the camera axis in mm (a mirror image of a lens-side LED
    would sit within a lens radius (< ~15 mm) of the camera axis, i.e. < ~10 deg from the camera direction)"""
    cc = np.array([0, 0, M.rig.COR_Z]); cam = M.rig.C0 - cc; out = dict(inter_led_deg=float(np.degrees(np.arccos(Lt @ Ln / np.linalg.norm(Lt) / np.linalg.norm(Ln)))))
    for nm, L in (("temporal", Lt), ("nasal", Ln)):
        v = L - cc; a = np.degrees(np.arccos(v @ cam / np.linalg.norm(v) / np.linalg.norm(cam))); w = L - M.rig.C0; perp = w - (w @ FWU) * FWU
        out[nm] = dict(az_el_r=M.rig.azel(L), deg_from_camera_direction=float(a), mm_off_camera_axis=float(np.linalg.norm(perp)), mm_along_axis_from_camera=float(w @ FWU))
    return out
def gauge_full(side, rids):
    if side == "L" and REF_RID in rids: return ("anchor",)
    Lf = load_part("L_shared"); return ("mean", np.mean([Lf["mean_gaze_train"][r] for r in Lf["rids"]], 0))
def gauge_sub(side, rids, full):
    if side == "L" and REF_RID in rids: return ("anchor",)
    return ("mean", np.mean([full["mean_gaze_train"][r] for r in rids], 0))
def full_state(side):
    S = load_part(side + "_shared"); return S, (np.array(S["LED_temporal"]), np.array(S["LED_nasal"])), S["poses"]
# ---------------- tasks ----------------
def task_shared(side):
    rids = recs(side); g = gauge_full(side, rids); L0 = bn_leds(); poses = {r: pose0(r) for r in rids}
    print(side, "recordings", rids, "gauge", g[0], flush=True)
    Lt, Ln, poses, info = fit_rig(side, rids, L0, poses, g, tag="shared")
    out = dict(side=side, rids=rids, gauge=g[0], gauge_target=(g[1] if len(g) > 1 else None), LED_temporal=Lt, LED_nasal=Ln, geometry=geom(Lt, Ln), poses=poses, info=info,
               mean_gaze_train=mean_gaze(rids, poses, Lt, Ln), LRmed={r: data(r)["LRmed"] for r in rids}, blocks={r: dict(block_s=data(r)["block_s"], pblocks=data(r)["pblocks"]) for r in rids},
               n_frames={r: dict(train=len(data(r)["train_full"]["g"]), train_used=len(data(r)["train"]["g"]), held=len(data(r)["held"]["g"])) for r in rids})
    out["heldout"] = {r: score(r, poses[r], Lt, Ln) for r in rids}
    for r in rids: print(r, "held-out", out["heldout"][r]["both_median"], "m %.4f" % poses[r]["m"], "dz", poses[r]["dz"], flush=True)
    save(side + "_shared", out)
    # comparisons: OLD shared rig and BN-only LEDs, each with its own per-recording POSE fitted (m, dz(t)) = fair to them
    for nm, LL in (("old_rig", M.LEDS_OLD), ("bn_only", bn_leds())):
        c = {}; ps = {r: fit_pose(r, *LL, pose0(r, out["poses"][r]["dz"][str(data(r)["pblocks"][0])]), c) for r in rids}
        out["heldout_" + nm] = {r: score(r, ps[r], *LL) for r in rids}; out["poses_" + nm] = ps
        out["heldout_%s_one_dz_limbus" % nm] = {r: score(r, pose0(r), *LL) for r in rids}   # no per-recording fit at all
        print(nm, {r: out["heldout_" + nm][r]["both_median"] for r in rids}, flush=True); save(side + "_shared", out)
    task_m1(side, out)
def task_m1(side, out=None):
    """magnification fixed at 1: shared LEDs kept, each recording's dz(t) refit with m = 1 (does the per-session px/mm matter?)"""
    out = out or load_part(side + "_shared"); rids = out["rids"]; Lt, Ln = np.array(out["LED_temporal"]), np.array(out["LED_nasal"]); c = {}
    p1 = {r: fit_pose(r, Lt, Ln, dict(out["poses"][r], m=1.0), c, fix_m=True) for r in rids}
    out["m_fixed_1"] = dict(note="shared LEDs, dz(t) refit with m = 1", poses=p1, heldout={r: score(r, p1[r], Lt, Ln) for r in rids})
    print("m=1", {r: out["m_fixed_1"]["heldout"][r]["both_median"] for r in rids}, flush=True); save(side + "_shared", out); print("done", flush=True)
def task_free(side):
    S, L, P = full_state(side); out = {}
    for r in S["rids"]:
        g = ("anchor",) if r == REF_RID else ("mean", np.array(S["mean_gaze_train"][r]))
        Lt, Ln, ps, info = fit_rig(side, [r], L, {r: P[r]}, g, tag="free " + r)
        out[r] = dict(LED_temporal=Lt, LED_nasal=Ln, geometry=geom(Lt, Ln), pose=ps[r], heldout=score(r, ps[r], Lt, Ln), shared_heldout=S["heldout"][r]["both_median"], info=info)
        print("FREE", r, out[r]["heldout"]["both_median"], "(shared %.2f)" % S["heldout"][r]["both_median"], np.round(M.rig.azel(Lt), 1), np.round(M.rig.azel(Ln), 1), flush=True); save(side + "_free", out)
def task_loso(side):
    S, L, P = full_state(side); rids = S["rids"]; out = {}
    for s in sorted({REC[r][1] for r in rids}):
        keep = [r for r in rids if REC[r][1] != s]; left = [r for r in rids if REC[r][1] == s]
        Lt, Ln, ps, info = fit_rig(side, keep, L, {r: P[r] for r in keep}, gauge_sub(side, keep, S), tag="loso-" + s)
        o = dict(fit_on=keep, LED_temporal=Lt, LED_nasal=Ln, geometry=geom(Lt, Ln), info=info, rec={})
        for r in left:
            c = {}; pf = fit_pose(r, Lt, Ln, pose0(r), c)    # new subject: its own m + dz(t) from its TRAIN blocks; LEDs from the others
            o["rec"][r] = dict(heldout_pose_from_train=score(r, pf, Lt, Ln), heldout_limbus_only=score(r, pose0(r), Lt, Ln), pose=pf, full_shared=S["heldout"][r]["both_median"])
            print("LOSO", s, r, "pose-from-train %.2f  limbus-only %.2f  (full shared %.2f)" % (o["rec"][r]["heldout_pose_from_train"]["both_median"], o["rec"][r]["heldout_limbus_only"]["both_median"], S["heldout"][r]["both_median"]), flush=True)
        out[s] = o; save(side + "_loso", out)
def task_profile(side, which, grid=(18, 24, 33, 50, 90)):
    """LED distance profile, standalone (start: BN-only LEDs, limbus poses): that LED's distance fixed at each r (direction, the other
    LED and every recording's POSE refit). Per point: train cost and held-out per recording."""
    rids = recs(side); g = ("anchor",) if side == "L" else ("mean", np.zeros(2)); out = []
    global ROUNDS; ROUNDS = 2; poses = {r: pose0(r) for r in rids}; Lc = bn_leds()
    for rr in grid:
        kind = ("r", rr if which == "t" else None, rr if which == "n" else None)
        Lt, Ln, poses, info = fit_rig(side, rids, Lc, poses, g, kind=kind, tag="%s r=%d" % (which, rr)); Lc = (Lt, Ln)
        out.append(dict(r_mm=rr, cost=info["cost"], geometry=geom(Lt, Ln), poses=poses, heldout={r: score(r, poses[r], Lt, Ln)["both_median"] for r in rids},
                        train={r: score(r, poses[r], Lt, Ln, "train")["both_median"] for r in rids}))
        print("PROFILE", side, which, rr, "cost %.1f" % info["cost"], "held-out", out[-1]["heldout"], flush=True)
        save("%s_profile_%s_%s" % (side, which, "-".join(str(v) for v in grid)), dict(note="standalone profile; NPB %d, 2 rounds per point" % NPB, profile=out))
def task_lens(side):
    """LEDs forced to be mirror images of lens-side LEDs (within LENS_R of the camera axis, +-10 mm along it); every recording's
    POSE (m, dz(t)) refit. Independent of the shared fit (starts from the BN-only poses); left gauge = BN anchor, right = mean 0"""
    rids = recs(side); g = ("anchor",) if side == "L" else ("mean", np.zeros(2))
    Lt, Ln, ps, info = fit_rig(side, rids, bn_leds(), {r: pose0(r) for r in rids}, g, kind="lens", tag="lens")
    out = dict(LENS_R_mm=LENS_R, LED_temporal=Lt, LED_nasal=Ln, geometry=geom(Lt, Ln), cost=info["cost"], heldout={r: score(r, ps[r], Lt, Ln) for r in rids}, poses=ps, info=info)
    print("LENS", {r: out["heldout"][r]["both_median"] for r in rids}, flush=True); save(side + "_lens", out)
if __name__ == "__main__":
    side, task = sys.argv[1], sys.argv[2]
    dict(shared=lambda: task_shared(side), free=lambda: task_free(side), loso=lambda: task_loso(side), profile=lambda: task_profile(side, sys.argv[3], tuple(int(v) for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else (18, 24, 33, 50, 90)), lens=lambda: task_lens(side), m1=lambda: task_m1(side))[task]()
