"""Held-out prediction (posterior predictive) vs baselines (repo .venv, GPU via the lock).

Held-out frames:
  (1) the blur_model reopenings R19, LS784, R53 (never in any training group): every frame of the valid run before the steady frame,
      scored on EXACTLY blur_model's pixels (its box and mask from runs/<rid>_<fold>_K4_pred_t<t>.npz; both folds -> every frame
      once), full resolution;
  (2) the other group's closure views (group A predicts C2 / the 17:14 closures, group B predicts C1 / the 7:21 closure), scored on
      the view's ROI mask.
Predictors, all with the SAME test-time fit on the held-out frame (blur_model's protocol: only the frame's pose refinement - lid
angle offset and slide dy, dz - is fitted, everything else frozen; here by Nelder-Mead on the fine-structure correlation):
  POST  posterior predictive: mean predicted image over posterior samples of the configuration (pose refit on one sample, shared)
  DET   detector v6.1 strands (bundle 3D, curated edits excluded) moved rigidly with the lid (baseline)
  BG    background only (the held-out frame smoothed sigma 15 px, no lashes): structure-free control (all predictors share it)
  K4    blur_model K4 (its own held-out predictions, read from disk; only for (1))
Metric: blur_model's fine-structure correlation: image minus a mask-normalised Gaussian sigma 6 full px, correlation in the mask.
usage: mc_eval.py RUN_DIR [n_samples]"""
import sys, os, json, glob, time, numpy as np, torch, cv2
from scipy.optimize import minimize
import mc_geom as MG, mc_render as MR, mc_views as MV, mc_gpu
BMR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model/runs/"
H2, W2, PAD = MR.H2, MR.W2, MR.PAD

def hp_full(img, m, sig=6.0):
    w = cv2.GaussianBlur(m, (0, 0), sig) + 1e-6; return img - cv2.GaussianBlur(img * m, (0, 0), sig) / w
def fs_corr(pred, obs, m):
    m = m.astype(np.float32); a = hp_full(pred.astype(np.float32), m); b = hp_full(obs.astype(np.float32), m); k = m > 0
    a, b = a[k] - a[k].mean(), b[k] - b[k].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
def up(img): return cv2.resize(img.astype(np.float32), (2 * W2, 2 * H2), interpolation=cv2.INTER_LINEAR)[:MG.HPIC, :MG.WPIC]

class Pred:
    """renders a set of geometries (marks or polylines) into one view with a pose offset (da, dy, dz)"""
    def __init__(s, v, RL):
        """held-out background: FLAT (default). The training background (grey closing of the frame) keeps every structure wider than a
        hair and leaks the held-out frame's fine structure (background alone scored 0.59, as high as the lash models); even the frame
        smoothed sigma 15 px leaks the mid band (0.25-0.34, the correlation is scale-free). With a flat background the score is the
        lashes' fine structure only; K4 keeps its own background (it also models skin texture: an advantage for K4)."""
        s.v = dict(v); s.v.setdefault("mask", np.ones((H2, W2), np.float32))
        mode = os.environ.get("MC_EVAL_BG", "flat")
        if mode == "smooth": s.v["bg"] = MG.dec(cv2.GaussianBlur(np.asarray(v["obs"], np.float32), (0, 0), 7.5))
        elif mode == "flat":       # FLAT background (the frame's median grey in the ROI): the prediction's fine structure is the lashes' only;
            m = np.asarray(s.v["mask"]) > 0; g = float(np.median(np.asarray(v["obs"])[m])) if m.any() else 128.0   # BG control = 0 by construction
            s.v["bg"] = np.full_like(np.asarray(v["obs"], np.float32), float(MG.dec(g)))
        s.VS = MR.ViewSet([s.v]); s.RL = RL
        s.rig0 = s.VS.rig[0].clone(); s.prof0 = s.VS.prof.clone()
    def image(s, geoms_fn, x):
        s.VS.rig[0] = s.rig0 + MG.T64([0.0, 0.0, x[1], x[2], 0.0, 0.0]); s.VS.prof[0] = s.prof0[0]; s.VS.prof[0, :, 0] += float(x[0])
        with torch.no_grad():
            s.VS.S.zero_()
            for g in geoms_fn(s.VS):
                if g is None: continue
                org, Ph, Pw = s.VS.union_patch([g]); idx = s.VS.patch_index(org, Ph, Pw)
                s.VS.S.view(-1).index_add_(0, idx.reshape(-1), torch.log1p(-s.VS.alpha_patch(g, org, Ph, Pw)).sum(0).reshape(-1))
            return s.VS.predict(0)

def chunks_marks(M, RL, c=1):
    def f(VS): return [VS.geom(RL, MG.T64(M[i:i + c])) for i in range(0, len(M), c)] if len(M) else [None]
    return f
def chunks_poly(P, wv, rho, c=1):
    def f(VS): return [VS.geom_poly(P[i:i + c], wv[i:i + c], rho[i:i + c]) for i in range(0, len(P), c)]
    return f

def score_frame(pr, fns, obs_full, m_full, box, fit=True):
    """box (X0, X1, Y0, Y1) picture px; returns {name: corr}; pose refit (da, dy, dz) per predictor family on its own image"""
    X0, X1, Y0, Y1 = box; out = {}
    for name, fn in fns.items():
        if name == "BG":
            p = up(pr.image(lambda VS: [None], np.zeros(3)))[Y0:Y1, X0:X1]; out[name] = fs_corr(p, obs_full, m_full) if np.std(p) > 1e-3 else 0.0; continue   # flat: 0 by construction (float32 rounding noise otherwise)
        if isinstance(fn, list):                                   # posterior: list of chunk-fns; pose refit on the first, mean image
            f0 = fn[0]
        else: f0 = fn; fn = [fn]
        obj = lambda x: -fs_corr(up(pr.image(f0, x))[Y0:Y1, X0:X1], obs_full, m_full) + 0.001 * (x[0] ** 2 / 4 + x[1] ** 2 / 0.25 + x[2] ** 2 / 0.25)
        if fit:
            best = min(((obj(np.array([a, 0, 0])), a) for a in np.arange(-6, 6.01, 1.0)))
            r = minimize(obj, np.array([best[1], 0, 0]), method="Nelder-Mead", options=dict(maxfev=70, xatol=0.02, initial_simplex=np.array([[best[1], 0, 0], [best[1] + 0.7, 0, 0], [best[1], 0.2, 0], [best[1], 0, 0.2]])))
            x = r.x
        else: x = np.zeros(3)
        img = np.mean([up(pr.image(f, x)) for f in fn], 0)[Y0:Y1, X0:X1]; out[name] = fs_corr(img, obs_full, m_full); out[name + "_pose"] = x.tolist()
    return out

def main():
    run = sys.argv[1]; ns = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    mc_gpu.acquire(); A = MG.anchors(); RL = MG.RootLine(A); P, wv, rho, ids = MG.anchor_polylines(A)
    if run.endswith(".json"):                                                  # a spatial-SMC sweep: its top particles (+ the anchors)
        sw = json.load(open(run)); group = sw["group"]; z = np.load(MG.OUT + "anchor_marks.npz"); MA = z["marks_refined"]
        o = np.argsort(sw["weights"])[::-1][:ns]; post = [chunks_marks(np.r_[MA, np.array(sw["particles"][int(k)]).reshape(-1, MA.shape[1])], RL) for k in o]
        run = run[:-5] + "_eval"; os.makedirs(run, exist_ok=True)
    else:
        tr = json.load(open(run + "/trace.json")); smp = json.load(open(run + "/samples.json"))["samples"]; group = tr["group"]
        post_tr = [t for t in tr["trace"] if t["T"] == 1.0 and "focus" in t]
        if post_tr:                                                      # render with the run's posterior-median optics (sampled)
            MG.FOCUS = float(np.median([t["focus"] for t in post_tr])); MG.APER = float(np.median([t["aperture"] for t in post_tr]))
        print("optics for this run: focus %.2f mm, aperture %.2f mm" % (MG.FOCUS, MG.APER), flush=True)
        pick = [smp[int(i)] for i in np.linspace(0, len(smp) - 1, min(ns, len(smp))).round().astype(int)]
        post = [chunks_marks(np.array(sp["marks"]), RL) for sp in pick]
    only = set(os.environ["MC_EVAL_FRAMES"].split(",")) if os.environ.get("MC_EVAL_FRAMES") else None
    fns = dict(POST=post, DET=chunks_poly(P, wv, rho), BG=None)
    res = json.load(open(run + "/heldout.json")) if os.path.exists(run + "/heldout.json") else {}
    # (1) blur_model reopenings
    for rid in ("R19", "LS784", "R53"):
        for fold in ("A", "B"):
            for f in sorted(glob.glob(BMR + f"{rid}_{fold}_K4_pred_t*.npz")):
                t = int(f.rsplit("_t", 1)[1][:-4]); key = f"{rid}_t{t:02d}"
                if key in res or (only is not None and key not in only): continue
                z = np.load(f); X0, X1, Y0, Y1 = [int(v) for v in z["box"]]; obs = z["obs"].astype(np.float32); m = z["mask"]
                vn = f"{rid}_t{t:02d}"
                if not os.path.exists(MV.OUTV + vn + ".npz"): continue
                peak = mc_gpu.guard(key); v = MV.load_view(vn); pr = Pred(v, RL); t0 = time.time()
                sc = score_frame(pr, fns, obs, m, (X0, X1, Y0, Y1)); sc["K4"] = fs_corr(z["pred"].astype(np.float32), obs, m)
                sc["speed"] = float(v["speed"]); sc["peak_vram_mib_prev"] = peak; res[key] = sc
                print(key, "speed %.2f" % v["speed"], {k: round(x, 3) for k, x in sc.items() if isinstance(x, float)}, "%.0f s" % (time.time() - t0), flush=True)
                json.dump(res, open(run + "/heldout.json", "w"), indent=1)
    # (2) the other group's closure views
    other = "B" if group == "A" else "A"
    for vn in MV.list_views(other):
        if not (vn.startswith("C1_") or vn.startswith("C2_")) or vn in res or (only is not None and vn not in only): continue
        v = MV.load_view(vn)
        if "mask" not in v: continue
        mc_gpu.guard(vn); pr = Pred(v, RL); obs = MV.load_view(vn)["obs"]; t0 = time.time()
        full_obs = up(obs); m = (up(v["mask"]) > 0.5).astype(np.float32)
        sc = score_frame(pr, fns, full_obs, m, (0, MG.WPIC, 0, MG.HPIC)); sc["kind"] = v["kind"]; res[vn] = sc
        print(vn, {k: round(x, 3) for k, x in sc.items() if isinstance(x, float)}, "%.0f s" % (time.time() - t0), flush=True)
        json.dump(res, open(run + "/heldout.json", "w"), indent=1)

if __name__ == "__main__": main()
