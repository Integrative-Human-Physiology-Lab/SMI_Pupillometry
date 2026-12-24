"""BN's anterior cornea from BN's glints over the whole hour (LEDs FIXED at the shared LEFT refit; cornea model: cornea_model.py).
Data / validation exactly as RIG_REFIT (fit.py): BN_070622_L, alternate 5-min blocks (even = train, odd = held-out), per frame gaze 2 +
T x/y 2 from the limbus centre + ONE glint, the OTHER glint predicted (cross-prediction; a glint never enters its own pose).
Free: cornea (R, Q) [or (Rx, Ry, Q) toric] + BN_070622_L dz per train block (m 1, roll 0, dz 0 in the reference block = the gauge,
as the refit). Independent check: BN_071622_L (other day, other wearing): cornea FIXED, its own m / roll / dz(t) refit on its train
blocks, held-out scored. Also the medium glint (temporal LED mirror image, plate D 20) on BN_070622_L, never fitted.
Usage: python cornea_fit.py [sym|toric|profile|baseline <sphere|scan|R,Q>|grid "R,Q;..." tag]  -> RIG_REFIT/CORNEA_BN/<task>.json"""
import sys, os, json, time, numpy as np
from scipy.optimize import least_squares
import rrmodel as M, fit as F, cornea_model as C, medium as MD
OUT = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/CORNEA_BN/"
S = F.load_part("L_shared"); Lt, Ln = np.array(S["LED_temporal"]), np.array(S["LED_nasal"]); P0 = S["poses"]
REF = "BN_070622_L"; OTHER = "BN_071622_L"
def _held_sub():   # held-out blocks subsampled like the train set (F.NPB frames per block, spread over the block): fast grid scoring
    d = F.data(REF)
    if "held_sub" not in d:
        H = d["held"]; keep = np.zeros(len(H["g"]), bool)
        for b in np.unique(H["block"]):
            i = np.where(H["block"] == b)[0]; keep[i[np.linspace(0, len(i) - 1, min(F.NPB, len(i))).astype(int)]] = True
        d["held_sub"] = F.sub(H, keep)
    return "held_sub"
def unpack(x, toric, pose):
    d = F.data(REF); fixed = str(d["ref_block"]); fb = [str(b) for b in d["pblocks"] if str(b) != fixed]
    nc = 3 if toric else 2; cor = dict(Rx=x[0], Ry=x[1], Q=x[2]) if toric else dict(Rx=x[0], Ry=x[0], Q=x[1])
    p = dict(pose, dz=dict(pose["dz"])); p["dz"][fixed] = 0.0
    for i, b in enumerate(fb): p["dz"][b] = float(x[nc + i])
    return cor, p, fb
def set_cor(cor): C.patch(Rx=cor["Rx"], Ry=cor["Ry"], Q=cor["Q"], R=cor["Rx"])
def score_all(cor, pose_ref, other=True, fast=False):
    set_cor(cor); out = dict(BN_070622_L=dict(train=F.score(REF, pose_ref, Lt, Ln, "train")["both_median"], held=F.score(REF, pose_ref, Lt, Ln, _held_sub() if fast else "held")))
    if other:
        c = {}; po = F.fit_pose(OTHER, Lt, Ln, dict(P0[OTHER]), c)      # other day: own m/roll/dz(t) from its train blocks, cornea fixed
        out[OTHER] = dict(pose=po, held=F.score(OTHER, po, Lt, Ln, "held"))
    out["medium_BN_070622_L"] = medium(pose_ref, 3 if fast else 1); return out
def medium(pose, step=1):
    if not os.path.exists(M.OUT + "glints/%s_med.npz" % REF): return None
    D = MD.med_data(REF); D = {k: v[::step] for k, v in D.items()}; held = D["block"] % 2 == 1; res = {}
    for nm, m in (("train_blocks", ~held), ("held_blocks", held)):
        if m.sum() < 5: continue
        ea, eb, _, _ = MD.predict(REF, pose, Lt, Ln, {k: v[m] for k, v in D.items()}, "L", 20.0); e = np.r_[np.linalg.norm(ea, axis=1), np.linalg.norm(eb, axis=1)]
        res[nm] = dict(n=int(m.sum()), median_px=round(float(np.median(e)), 2), p90=round(float(np.percentile(e, 90)), 2))
    return res
MED = {}
def med_res(p, step=2):
    """medium-glint residuals on the TRAIN blocks (soft-L1 / SIG, as the main glints); pose per frame from limbus + one main glint"""
    if "D" not in MED: D = MD.med_data(REF); D = {k: v[::step] for k, v in D.items()}; MED["D"] = {k: v[D["block"] % 2 == 0] for k, v in D.items()}
    D = MED["D"]; c, n = MD.plate("L", 20.0); V = MD.reflect(Lt, c, n); M.MAG = p["m"]; M.ROLL = p.get("roll", 0.0)
    try:
        dz = F.dz_frames(REF, D, p["dz"]); _, _, Pa, Pb = M.cross(dz, Lt, Ln, D, MED.setdefault("cache", {}), "med"); out = []
        for P in (Pa, Pb):
            gz = P[:, :2]; T = np.c_[P[:, 2:4], np.zeros(len(P))] + dz.reshape(-1, 1) * M.FW[None]; out.append(M.proj(M.glint_union(gz, T, V)) - D["GM"])
    finally: M.MAG = 1.0; M.ROLL = 0.0
    return M.soft(np.r_[out[0].ravel(), out[1].ravel()] / F.SIG)
def fit(toric, x0=None, fix=None, fixall=None, with_medium=False):
    d = F.data(REF); pose = dict(P0[REF]); cor0 = dict(Rx=7.89, Ry=7.89, Q=0.0)
    fb = [str(b) for b in d["pblocks"] if b != d["ref_block"]]
    x = np.array(([7.89, 7.89, 0.0] if toric else [7.89, 0.0]) + [pose["dz"][b] for b in fb]) if x0 is None else np.array(x0, float)
    lo = ([6.5, 6.5, -1.2] if toric else [6.5, -1.2]) + [-8.0] * len(fb); hi = ([9.5, 9.5, 0.8] if toric else [9.5, 0.8]) + [8.0] * len(fb)
    if fix is not None:   # profile: Q fixed
        free = [i for i in range(len(x)) if i != (2 if toric else 1)]; x[2 if toric else 1] = fix
    else: free = list(range(len(x)))
    if fixall is not None:   # cornea fixed, dz only
        nc = 3 if toric else 2; x[:nc] = [fixall["Rx"], fixall["Ry"], fixall["Q"]] if toric else [fixall["Rx"], fixall["Q"]]; free = list(range(nc, len(x)))
    cache = {}; t0 = time.time()
    def res(xf):
        xx = x.copy(); xx[free] = xf; cor, p, _ = unpack(xx, toric, pose); set_cor(cor); r = F.res_rec(REF, p, Lt, Ln, cache)[0]
        return np.r_[r, med_res(p)] if with_medium else r
    # cold start poses at the start point (multi-start), then warm LS
    res(x[free])
    o = least_squares(res, x[free], diff_step=1e-3, max_nfev=60, bounds=(np.array(lo)[free], np.array(hi)[free])); x[free] = o.x
    cor, p, _ = unpack(x, toric, pose); print("fit toric=%s fix=%s cost %.1f cor %s (%.0f s)" % (toric, fix, o.cost, {k: round(v, 3) for k, v in cor.items()}, time.time() - t0), flush=True)
    return x, cor, p, float(o.cost)
def js(o): return json.loads(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else (float(v) if np.isscalar(v) else str(v))))
if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "sym"; os.makedirs(OUT, exist_ok=True)
    if task == "baseline":   # a fixed cornea (sphere 7.89 / the Unity scan as a conic / given R Q [Rx Ry]): BN_070622_L dz refit, then scored
        nm = sys.argv[2]; cor = dict(sphere=dict(Rx=7.89, Ry=7.89, Q=0.0), scan=dict(Rx=7.404, Ry=7.404, Q=-0.673)).get(nm)
        if cor is None: v = [float(t) for t in nm.split(",")]; cor = dict(Rx=v[0], Ry=v[0], Q=v[1]) if len(v) == 2 else dict(Rx=v[0], Ry=v[1], Q=v[2])
        x, cor, p, cost = fit(cor["Rx"] != cor["Ry"], fixall=cor); out = dict(cornea=cor, pose_BN_070622_L=p, train_cost=cost, scores=score_all(cor, p))
        print(nm, json.dumps(js(out["scores"]))[:1500], flush=True); json.dump(js(out), open(OUT + "baseline_%s.json" % nm.replace(",", "_"), "w"), indent=1)
    if task in ("sym", "toric", "joint", "joint_toric"):
        x0 = None
        if len(sys.argv) > 2: c0 = [float(v) for v in sys.argv[2].split(",")]; d0 = F.data(REF); x0 = c0 + [P0[REF]["dz"][str(b)] for b in d0["pblocks"] if b != d0["ref_block"]]
        x, cor, p, cost = fit(task.endswith("toric"), x0=x0, with_medium=task.startswith("joint")); out = dict(cornea=cor, pose_BN_070622_L=p, train_cost=cost, x=x, scores=score_all(cor, p))
        print(task, json.dumps(js(out["scores"]), indent=0)[:1500], flush=True); json.dump(js(out), open(OUT + task + ".json", "w"), indent=1)
    if task in ("limbusdz", "limbusdz_toric"):   # eye depth per block FIXED from the limbus size (dz = dist (LR_ref / LR - 1), ref = the f531 block):
        # the absolute scale comes from the limbus, not from the glints (with dz free, R trades against depth); cornea from the main glints only
        d = F.data(REF); A_ = d["all"]; LRref = float(np.median(A_["LR"][A_["block"] == d["ref_block"]])); pose = dict(P0[REF], dz=dict(P0[REF]["dz"]))
        for b in d["pblocks"]: pose["dz"][str(b)] = float(M.dz_from_limbus(np.median(A_["LR"][A_["block"] == b]), LRref))
        toric = task.endswith("toric"); cache = {}; x0 = np.array([7.89, 7.89, -0.2] if toric else [7.89, -0.2])
        def cor_of(x): return dict(Rx=x[0], Ry=x[1], Q=x[2]) if toric else dict(Rx=x[0], Ry=x[0], Q=x[1])
        def res(x): set_cor(cor_of(x)); return F.res_rec(REF, pose, Lt, Ln, cache)[0]
        res(x0); o = least_squares(res, x0, diff_step=1e-3, max_nfev=40, bounds=([6.5, 6.5, -1.2][:len(x0)] if toric else [6.5, -1.2], [9.5, 9.5, 0.8] if toric else [9.5, 0.8]))
        J = o.jac; cov = np.linalg.inv(J.T @ J) * (2 * o.cost / max(1, len(o.fun) - len(o.x)))
        cor = cor_of(o.x); print("limbus-dz fit", cor, "cost %.1f" % o.cost, "sd", np.sqrt(np.diag(cov)), "dz", pose["dz"], flush=True)
        out = dict(cornea=cor, sd=np.sqrt(np.diag(cov)).tolist(), corr=(cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))).tolist(), train_cost=float(o.cost), pose_BN_070622_L=pose, LR_ref_px=LRref, scores=score_all(cor, pose))
        print(task, json.dumps(js(out["scores"]))[:1500], flush=True); json.dump(js(out), open(OUT + task + ".json", "w"), indent=1)
    if task == "grid":   # python cornea_fit.py grid "R,Q;R,Q;..." tag : dz refit at each fixed cornea; train cost, held-out, medium
        pts = [tuple(float(v) for v in q.split(",")) for q in sys.argv[2].split(";")]; fn = OUT + "grid_%s.jsonl" % sys.argv[3]
        for R_, Q_ in pts:
            cor = dict(Rx=R_, Ry=R_, Q=Q_); x, cor, p, cost = fit(False, fixall=cor); sc = score_all(cor, p, other=False, fast=True)
            row = dict(R=R_, Q=Q_, train_cost=cost, train_med=sc["BN_070622_L"]["train"], held_med=sc["BN_070622_L"]["held"]["both_median"], held_p90=sc["BN_070622_L"]["held"]["both_p90"],
                       medium=sc["medium_BN_070622_L"], dz=p["dz"])
            open(fn, "a").write(json.dumps(js(row)) + "\n"); print("GRID", row, flush=True)
    if task == "profile":   # Q profile (R + dz refit at each Q): is Q identified?
        rows = []
        for q in (-0.6, -0.4, -0.2, 0.0, 0.2):
            x, cor, p, cost = fit(False, fix=q); sc = score_all(cor, p, other=False)
            rows.append(dict(Q=q, R=cor["Rx"], train_cost=cost, held_BN_070622=sc["BN_070622_L"]["held"]["both_median"], medium=sc["medium_BN_070622_L"]))
            print("PROFILE", rows[-1], flush=True); json.dump(js(rows), open(OUT + "profile_Q.json", "w"), indent=1)
