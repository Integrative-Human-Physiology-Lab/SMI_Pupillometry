"""Lid pose of a view relative to the f531 lid frame, from the ANCHOR lashes (detector v6.1, curated edits excluded) rendered by the
forward model (repo .venv, GPU via the shared lock).

Objective: high-pass correlation (image minus a mask-normalised Gaussian sigma 3 half px = 6 full px: blur_model's fine-structure
metric) between the rendered anchors and the view, over the union box of the projected anchors. Derivative-free: a 1-D grid over the
rigid lid rotation a_r (other parameters 0), then Nelder-Mead over (a_r, dx, dy, dz, c1, c2) with priors sd 0.5 mm (dx, dy, dz) and
10 deg (c1, c2) on the slide / angle profile. The anchors are only ~2/3 of the lashes: the high-pass correlation is used because it
does not punish the missing lashes as much as the pixel likelihood does.
usage: mc_pose.py check | fit <group or view names,...>"""
import sys, os, json, time, numpy as np, torch, cv2
from scipy.optimize import minimize
import mc_geom as MG, mc_render as MR, mc_views as MV, mc_gpu
H2, W2, PAD = MR.H2, MR.W2, MR.PAD

def anchor_marks():
    z = np.load(MG.OUT + "anchor_marks.npz"); M = z["marks"].copy()
    M[:, 6] = 0.10; M[:, 7] = 0.85                                  # 0.1 mm hair, dark core (refined by the sampler)
    return MG.T64(M), list(z["ids"])

def hp(img, m, sig=3.0):
    w = cv2.GaussianBlur(m, (0, 0), sig) + 1e-6; return img - cv2.GaussianBlur(img * m, (0, 0), sig) / w
def hp_corr(a, b, m):
    a = hp(a, m); b = hp(b, m); k = m > 0; a, b = a[k] - a[k].mean(), b[k] - b[k].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))

class PoseFit:
    def __init__(s, v, RL, M):
        """M = (P, wv, rho) anchor polylines (the detector strands)"""
        s.v = dict(v); s.RL, s.M = RL, M
        s.v.setdefault("mask", np.ones((H2, W2), np.float32)); s.VS = MR.ViewSet([s.v]); s.glint = v["glint"]
    def render(s, x):
        a, dx, dy, dz, c1, c2 = x; s.VS.rig[0] = MG.T64([a, dx, dy, dz, 0.0, 0.0]); s.VS.prof[0, :, 0] = 0.0; s.VS.prof[0, :, 1] = float(c1); s.VS.prof[0, :, 2] = float(c2)
        with torch.no_grad():
            g = s.VS.geom_poly(*s.M); s.VS.rebuild_geom(g); lo, hi = s.VS.boxes(g)
        S = s.VS.S[0, PAD:PAD + H2, PAD:PAD + W2]
        box = (lo[:, 0].amin(0) - PAD).clamp(0).int().tolist(), (hi[:, 0].amax(0) - PAD).int().tolist()
        T = torch.exp(S); pred = MG.enc(s.VS.B[0, PAD:PAD + H2, PAD:PAD + W2] * T + s.VS.l_lash * (1 - T)).cpu().numpy()
        return pred, box
    def score(s, x):
        pred, ((x0, y0), (x1, y1)) = s.render(x); x0, x1 = max(0, x0 - 15), min(W2, x1 + 15); y0, y1 = max(0, y0 - 15), min(H2, y1 + 15)
        if x1 - x0 < 30 or y1 - y0 < 30: return -1.0
        m = (~s.glint[y0:y1, x0:x1]).astype(np.float32); return hp_corr(pred[y0:y1, x0:x1], s.v["obs"][y0:y1, x0:x1], m)
    def fit(s, a_grid, x0=None, xref=None, sd=None):
        """xref / sd: optional reference pose and prior sds (a, dx, dy, dz, c1, c2): penalty 0.01 sum ((x - xref) / sd)^2 (a constrained
        refit for frames whose unconstrained fit disagreed with the closure agent's lid angle)"""
        x0 = (np.zeros(6) if xref is None else np.asarray(xref, float).copy()) if x0 is None else np.asarray(x0, float); best = (-2, None)
        for a in a_grid:
            x = x0.copy(); x[0] = a; c = s.score(x)
            if c > best[0]: best = (c, x)
        if xref is None: f = lambda x: -s.score(x) + 0.5 * (np.sum((x[1:4] / 0.5) ** 2) + np.sum((x[4:6] / 10.0) ** 2)) * 1e-3
        else: f = lambda x: -s.score(x) + 0.01 * np.sum(((x - xref) / sd) ** 2)
        r = minimize(f, best[1], method="Nelder-Mead", options=dict(maxfev=260, xatol=0.02, fatol=1e-4, initial_simplex=best[1] + np.vstack([np.zeros(6), np.diag([1.0, 0.3, 0.3, 0.3, 3.0, 3.0])])))
        return r.x, s.score(r.x), best[0]

def main():
    mc_gpu.acquire(); A = MG.anchors(); RL = MG.RootLine(A); P, wv, rho, ids = MG.anchor_polylines(A); M = (P, wv, rho)
    if sys.argv[1] == "check":
        for nm in ["f531", "R16_t18", "R16_t08"]:
            v = MV.load_view(nm); P = PoseFit(v, RL, M); x = np.r_[v["rig"], 0, 0]
            t0 = time.time(); c = P.score(x) if nm == "f531" else None
            P.VS.rig[0] = MG.T64(v["rig"]); P.VS.prof[0] = MG.T64(v["prof"]) if len(v["sw"]) == 1 else P.VS.prof[0]
            print(nm, "hp corr at stored pose", None if c is None else round(c, 3), "%.2f s" % (time.time() - t0), flush=True)
        v = MV.load_view("f531"); P = PoseFit(v, RL, M); pred, _ = P.render(np.zeros(6))
        sheet = np.vstack([v["obs"][:300], pred[:300], np.clip(128 + 3 * (pred - v["obs"])[:300], 0, 255)])
        cv2.imwrite(MG.OUT + "_scratch/f531_render_check.png", sheet.astype(np.uint8)); return
    if sys.argv[1] == "refit":
        # usage: mc_pose.py refit NAMES REFVIEW a_lo a_hi
        res = json.load(open(MG.OUT + "poses.json")); xref = np.array(res[sys.argv[3]]["x"]); lo, hi = float(sys.argv[4]), float(sys.argv[5])
        for nm in sys.argv[2].split(","):
            v = MV.load_view(nm); P = PoseFit(v, RL, M); t0 = time.time()
            x, c, c0 = P.fit(np.arange(lo, hi + 0.01, 1.0), xref=xref, sd=np.array([6.0, 0.5, 0.5, 0.5, 5.0, 5.0]))
            res[nm] = dict(x=x.tolist(), hp=c, hp_grid=c0, secs=time.time() - t0, constrained=dict(ref=sys.argv[3], a_range=[lo, hi]), unconstrained=res.get(nm, {}).get("x"))
            print(nm, "constrained pose", np.round(x, 2).tolist(), "hp %.3f (unconstrained %s)" % (c, None if res[nm]["unconstrained"] is None else round(res.get(nm, {}).get("hp", np.nan), 3)), flush=True)
            json.dump(res, open(MG.OUT + "poses.json", "w"), indent=1); apply_pose(nm, x)
        return
    names = []
    for a in sys.argv[2].split(","): names += MV.list_views(a) if a in ("A", "B", "HO") else [a]
    res = json.load(open(MG.OUT + "poses.json")) if os.path.exists(MG.OUT + "poses.json") else {}
    for nm in names:
        v = MV.load_view(nm)
        if nm == "f531": continue
        if v["kind"] in ("reopen", "reopen_ho") and not int(v["steady"]): continue
        t0 = time.time(); P = PoseFit(v, RL, M)
        if "cl_angle" in v: ac = float(v["cl_angle"]) - 38.4; grid = np.arange(ac - 12, ac + 12.1, 1.0)
        elif v["kind"] in ("reopen", "reopen_ho"): grid = np.arange(-8, 8.1, 0.5)
        elif v["kind"] == "open2": grid = np.arange(-10, 10.1, 1.0)
        else: grid = np.arange(-40, 6.1, 1.0)
        x, c, c0 = P.fit(grid); res[nm] = dict(x=x.tolist(), hp=c, hp_grid=c0, secs=time.time() - t0)
        print(nm, "pose", np.round(x, 2).tolist(), "hp %.3f (grid %.3f) %.0f s" % (c, c0, time.time() - t0), flush=True)
        json.dump(res, open(MG.OUT + "poses.json", "w"), indent=1)
        apply_pose(nm, x)

def apply_pose(nm, x):
    """write the fitted pose into the view (and, for a reopening's steady frame, the rigid part into every frame of that reopening:
    their per-frame angle profile stays fullrec's, relative to the steady frame); recompute the ROI mask"""
    A = MG.anchors(); RL = MG.RootLine(A); v = MV.load_view(nm)
    if v["kind"] in ("reopen", "reopen_ho"):
        for n2 in MV.list_views():
            if n2.startswith(str(v["rid"]) + "_t"):
                w = MV.load_view(n2); w["rig"] = np.asarray(x[:4], float); w["pose_src"] = "mc_pose steady " + nm; w["mask"] = MV.roi_mask(w, RL); MV.save(w)
    else:
        v["rig"] = np.asarray(x[:4], float); v["prof"] = np.array([[0.0, x[4], x[5]]]); v["pose_src"] = "mc_pose"; v["mask"] = MV.roi_mask(v, RL); MV.save(v)

if __name__ == "__main__": main()
