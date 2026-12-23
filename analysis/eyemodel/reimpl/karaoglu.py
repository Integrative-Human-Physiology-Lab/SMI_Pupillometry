"""Karaoglu, Liu, Gevers, Smeulders, "Point Light Source Position Estimation From RGB-D Images by Learning Surface Attributes",
IEEE TIP 26(11) 2017 (papers/karaoglu_TIP2017.pdf), re-implemented for BN_070622 LEFT (T8; repo .venv; my code only).

NOTE on the method (read in full): it is a SHADING method, not a cast-shadow method. Cast shadows are treated as a nuisance
(Sec. III-B "Invariant response": "the light source position cannot be derived from a shadow region"), and segments with
shadows are down-weighted. What it does:
  Eq. (1): Lambert  I(u) = rho(u) max(n(u) . (L - p(u)) / |L - p(u)|, 0) i,  i = 1, no inverse-square (Sec. III).
  Eq. (2): per image segment s_i and hypothesised L: rho = median of I / (n . l)  (uniform albedo per segment).
  Eq. (3): reconstruction Ir = rho_si max(n . l, 0).
  Eq. (4)-(5): E = sum_i f(s_i) sum_{u in s_i} |I(u) - Ir(u)|, minimised over L by downhill simplex (Sec. III-D, [39]).
  Sec. III-B, Table II: 11 surface attributes per segment; Sec. III-C Eq. (7)-(8): f(s) = w^T phi(s) learned by RankSVM
        (pairwise hinge, C = 1) from labels = angular error of each segment's own LSP to the ground-truth light;
        segments with negative score are filtered out.
  Sec. III-D Eq. (9): geometry initialisation h = d cos(a) / sqrt(1 - cos(a)^2), L0 = O + h n(O) (O = brightest point).
  Sec. IV Eq. (10)-(15): video: camera pose T per frame (ICP), the light is fixed in the world, E summed over frames with TL.
  Segmentation: Felzenszwalb graph segmentation [18].
SUBSTITUTIONS (all in RESULTS.md):
  K1 depth / normals: no RGB-D. The receiving surface is the SCLERA SPHERE (r 12 mm) of geom_bn with the per-frame eye pose
     (fullrec/pose: limbus v6 + glints, fallback pupil): p = the sclera hit of each pixel's camera ray, n = p / |p|.
     Only sclera pixels are used (cornea is specular; lid skin has no validated surface): below the lid border + 40 px
     (band_physics' lid-lip shadow band), outside the cornea (geom_bn.globe_hit), above y 860 (lower lid), not saturated.
  K2 temporal constraint (Sec. IV): the "camera pose" is the eye pose in the goggle: light fixed in the GOGGLE frame,
     Le = L - T_frame (as fullrec / fair_eval), so Eq. (11)-(15) become a sum over frames of all reopenings used.
  K3 intensity: NIR grey, linearised like T4/band_physics: ((grey - 14) / 241)^(1 / 0.40).
  K4 attributes (Table II) on a single grey channel: colour-based ones (colorfulness, saturation part of photometric
     stability, the RGB normaliser of invariant response) cannot be computed. Kept: interface reflectance (skew, std, kurtosis
     of O3 = grey), softness (sd of gradient orientation and magnitude), texturedness (Weibull shape/scale of the gradient
     magnitude), micro-texture (mean |bilateral(O3) - O3|), smoothness (sd of normals, mean |grad n|), area, surface
     consistency (|L_i - mean L|), curvedness (sd |grad n|), photometric stability (mean O3), invariant response replaced by
     mean |grad O3| / mean O3 (shadow / highlight edges).
  K5 ground truth for RankSVM labels: there is none (GT-S cancelled). Labels = angular error of each segment's LSP to the
     shadow-BA light fitted on the TRAIN reopenings (fullrec model_result: az -5.6, el +11.0, r 103 mm). The weighted variant
     is therefore NOT independent of the BA; the unweighted variant (f = 1, = Boom et al. [7], the paper's baseline) is.
     RankSVM: linear, squared pairwise hinge (L2-loss), C = 1, pairs within the same frame, solved by L-BFGS.
  K6 Eq. (9) prints cos(a) = I(O)/I(A); with O the brightest point that is > 1, so the ratio I(A)/I(O) is used.
Coordinates: picture px (full = picture + 235); light az + nasal, el + up about the globe centre, goggle frame (bundle.sdir).
usage: karaoglu.py prep | fit | eval"""
import os, sys, json, pickle, numpy as np, cv2
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/code")
import geom_bn as G
from bundle import sdir, az_el
from scipy.optimize import minimize
from scipy import stats
FR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"; OUT = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T8_reimpl/karaoglu"; os.makedirs(OUT, exist_ok=True)
GT_TRAIN = 103.20681717803546 * sdir(-5.606207798876327, 10.997815681380043)   # fullrec model_result light (train reopenings)
REFS = {"BA L Scratch (-1.0, +8.5, 364)": 364 * sdir(-1.0, 8.5), "fullrec train (-5.6, +11.0, 103)": GT_TRAIN, "lash3d train (-8.4, +14.3, 150)": 150 * sdir(-8.4, 14.3),
        "camera (0, 0, 150)": 150 * sdir(0, 0), "rig nasal LED": None, "rig temporal LED": None}
NLAST = 5; DS = 2   # frames per reopening (the last 5 = open, near-steady); pixel subsampling for segmentation
def lin(g): return np.clip((np.asarray(g, np.float32) - 14) / 241, 1e-4, 1) ** (1 / 0.40)
def frames():
    acc = json.load(open(f"{FR}/borders_checked.json"))["accepted"]; REO = {r["id"]: r for r in json.load(open(f"{FR}/reopenings.json"))["reopenings"]}
    for rid in acc:
        z = np.load(f"{FR}/classified/{rid}.npz", allow_pickle=True); P = json.load(open(f"{FR}/pose/{rid}.json"))["frames"]; Wn = np.load(f"{FR}/windows/{rid}.npy", mmap_mode="r")
        for t in range(len(z["frames"]) - NLAST, len(z["frames"])):
            v = P.get(str(int(z["frames"][t])), {})
            if v.get("T") is None or v.get("gaze") is None or not np.isfinite(z["border"][t]).any(): continue
            lim = v.get("limbus_full")
            if lim is not None: lim = (lim[0] - 235, lim[1], lim[2])
            else: lim = (float(z["pupil_full"][0]) - 235, float(z["pupil_full"][1]), 392.0)   # steady pupil centre + the f531 limbus radius (calib v6)
            yield rid, REO[rid]["split"], int(z["frames"][t]), np.array(Wn[t]), z["border"][t], np.array(v["T"], float), v["gaze"], lim
def sclera_hit(xs, ys):
    """first entry of each pixel's camera ray into the sclera sphere r 12 (eye frame; current eye translation)"""
    d = G.ray(xs, ys); oc = G.C; b = d @ oc; c = oc @ oc - G.SCL_R ** 2; disc = b * b - c; t = -b - np.sqrt(np.maximum(disc, 0))
    P = G.C + d * t[:, None]; return P, P / G.SCL_R, disc > 0
def segments_of(g, border, T, gaze, limbus):
    """K1: sclera pixels (outside the MEASURED limbus circle + 15 px, below the border + 40 px, above y 860) with their 3D point
    on the sclera sphere (goggle frame) + normal; Felzenszwalb segments [18]"""
    from skimage.segmentation import felzenszwalb
    G.set_eye_translation(T); H, W = g.shape; ys, xs = np.mgrid[0:H:DS, 0:W:DS]; xs = xs.ravel().astype(float); ys = ys.ravel().astype(float)
    bx = np.interp(xs, np.arange(W), np.nan_to_num(border, nan=1e4)); m = (ys > bx + 40) & (ys < 860) & (np.hypot(xs - limbus[0], ys - limbus[1]) > limbus[2] + 15)
    xs, ys = xs[m], ys[m]; P, n, hit = sclera_hit(xs, ys)
    gv = g[ys.astype(int), xs.astype(int)].astype(np.float32); sat = cv2.dilate((g > 230).astype(np.uint8), np.ones((15, 15), np.uint8))[ys.astype(int), xs.astype(int)] > 0
    keep = hit & ~sat & (gv > 25); xs, ys, P, n, gv = xs[keep], ys[keep], P[keep], n[keep], gv[keep]
    small = cv2.resize(g, (W // DS, H // DS), interpolation=cv2.INTER_AREA); lab = felzenszwalb(small, scale=40, sigma=0.8, min_size=120)
    sl = lab[(ys // DS).astype(int), (xs // DS).astype(int)]; segs = []
    gx = cv2.Sobel(small.astype(np.float32), cv2.CV_32F, 1, 0); gy = cv2.Sobel(small.astype(np.float32), cv2.CV_32F, 0, 1); bil = cv2.bilateralFilter(small, 7, 20, 5).astype(np.float32)
    for s in np.unique(sl):
        k = sl == s
        if k.sum() < 60: continue
        iy, ix = (ys[k] // DS).astype(int), (xs[k] // DS).astype(int)
        segs.append(dict(px=np.c_[xs[k], ys[k]], P=P[k] + T, n=n[k], I=lin(gv[k]), O3=gv[k], gm=np.hypot(gx[iy, ix], gy[iy, ix]), go=np.arctan2(gy[iy, ix], gx[iy, ix]), bil=bil[iy, ix]))
    return segs
def recon_err(seg, L):
    """Eqs. (2)-(4) for one segment (f = 1): rho = median I / (n.l), Ir = rho max(n.l, 0), sum |I - Ir| (normalised per pixel)"""
    v = L[None] - seg["P"]; l = v / np.linalg.norm(v, axis=1, keepdims=True); c = (seg["n"] * l).sum(1); ok = c > 0.05
    if ok.sum() < 10: return float(np.mean(seg["I"]))     # unlit segment: everything unexplained
    rho = np.median(seg["I"][ok] / c[ok]); Ir = rho * np.maximum(c, 0); return float(np.mean(np.abs(seg["I"] - Ir)))
def total_err(segs, L, f=None):
    return sum((1.0 if f is None else f[i]) * recon_err(s, L) * len(s["I"]) for i, s in enumerate(segs) if (f is None or f[i] > 0)) / max(1, sum(len(s["I"]) for i, s in enumerate(segs) if (f is None or f[i] > 0)))
def init_eq9(seg, rng):
    """Sec. III-D, Eq. (9) (K6: cos a = I(A) / I(O))"""
    o = int(np.argmax(seg["I"])); a = int(rng.integers(len(seg["I"]))); ca = np.clip(seg["I"][a] / max(seg["I"][o], 1e-6), 0.05, 0.995)
    d = np.linalg.norm(seg["P"][o] - seg["P"][a]); h = d * ca / np.sqrt(1 - ca ** 2); return seg["P"][o] + max(h, 20.0) * seg["n"][o]
def fit_L(segs, f=None, L0=None, maxfev=600):
    """downhill simplex (Sec. III-D) over (az, el, log r) of the goggle-frame light"""
    if L0 is None: L0 = 150 * sdir(0, 5)
    a, e, r = az_el(L0); q0 = np.array([a, e, np.log(np.clip(r, 30, 3000))])
    fun = lambda q: total_err(segs, np.exp(np.clip(q[2], np.log(30), np.log(5000))) * sdir(q[0], np.clip(q[1], -89, 89)), f)
    o = minimize(fun, q0, method="Nelder-Mead", options=dict(maxfev=maxfev, initial_simplex=np.array([q0, q0 + [15, 0, 0], q0 + [0, 15, 0], q0 + [0, 0, 0.7]]), xatol=0.2, fatol=1e-6))
    q = o.x; return np.exp(np.clip(q[2], np.log(30), np.log(5000))) * sdir(q[0], np.clip(q[1], -89, 89)), float(o.fun)
def ang(L1, L2): return float(np.degrees(np.arccos(np.clip((L1 / np.linalg.norm(L1)) @ (L2 / np.linalg.norm(L2)), -1, 1))))
def attributes(seg, Li, Lmean):
    """Table II (K4)"""
    O3 = seg["O3"]; gm = seg["gm"] + 1e-3
    try: wsh, _, wsc = stats.weibull_min.fit(gm, floc=0)
    except Exception: wsh, wsc = np.nan, np.nan
    n = seg["n"]; dn = np.linalg.norm(n - n.mean(0), axis=1)
    return np.array([gm.mean() / max(O3.mean(), 1), O3.mean(), stats.skew(O3), O3.std(), stats.kurtosis(O3), np.std(seg["go"]), np.std(gm), wsh, wsc,
                     np.mean(np.abs(seg["bil"] - O3)), np.sqrt(np.mean(dn ** 2)), np.mean(dn), np.log(len(O3)), np.linalg.norm(Li - Lmean) / 100.0, np.std(dn)], float)
ATTR_NAMES = ["invariant response (|grad O3|/O3, K4)", "photometric stability mu(O3)", "skew O3", "sd O3", "kurt O3", "softness sd grad orient", "softness sd |grad|", "Weibull shape", "Weibull scale",
              "micro-texture", "smoothness sd n", "smoothness mean |n - mean|", "log area", "surface consistency", "curvedness"]
def prep():
    rng = np.random.default_rng(0); D = []
    for rid, split, f, g, border, T, gaze, lim in frames():
        segs = segments_of(g, border, T, gaze, lim)
        if len(segs) < 3: continue
        # per-segment LSP (Sec. III-B surface consistency needs it; RankSVM labels need it), initialised by Eq. (9)
        Li = []
        for s in segs:
            L0 = np.mean([init_eq9(s, rng) for _ in range(5)], 0); L, e = fit_L([s], L0=L0, maxfev=250); Li.append(L)
        Li = np.array(Li); Lm = np.median(Li, 0)
        phi = np.array([attributes(s, Li[i], Lm) for i, s in enumerate(segs)]); lab = np.array([ang(Li[i], GT_TRAIN) for i in range(len(segs))])
        for s in segs:
            for k in ("O3", "gm", "go", "bil"): s.pop(k)
        D.append(dict(rid=rid, split=split, frame=f, T=T, gaze=gaze, segs=segs, Li=Li, phi=phi, label=lab))
        print(rid, split, f, len(segs), "segments; per-segment LSP median angle to train-BA %.1f" % np.median(lab), flush=True)
    pickle.dump(D, open(f"{OUT}/prep.pkl", "wb"))
def ranksvm(X, y, groups, C=1.0):
    """Sec. III-C Eq. (8), RankSVM [37] (K5): pairs within a frame, segment i preferred over j if its label (angular error) is lower"""
    from scipy.optimize import minimize as mz
    A = []
    for gidx in np.unique(groups):
        ii = np.where(groups == gidx)[0]
        for a in ii:
            for b in ii:
                if y[a] + 2.0 < y[b]: A.append(X[a] - X[b])
    A = np.array(A); fn = lambda w: 0.5 * w @ w + C * np.sum(np.maximum(0, 1 - A @ w) ** 2)
    gr = lambda w: w - 2 * C * A.T @ np.maximum(0, 1 - A @ w)
    return mz(fn, np.zeros(X.shape[1]), jac=gr, method="L-BFGS-B").x, len(A)
def fit():
    D = pickle.load(open(f"{OUT}/prep.pkl", "rb")); tr = [d for d in D if d["split"] == "train"]; ho = [d for d in D if d["split"] == "heldout"]
    X = np.vstack([d["phi"] for d in tr]); mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9; Z = lambda x: np.nan_to_num((x - mu) / sd)
    y = np.concatenate([d["label"] for d in tr]); grp = np.concatenate([[i] * len(d["label"]) for i, d in enumerate(tr)])
    w, npairs = ranksvm(Z(X), y, grp); print("RankSVM pairs", npairs, "weights", dict(zip(ATTR_NAMES, np.round(w, 3))), flush=True)
    def segs_f(DD, weighted):
        S, F = [], []
        for d in DD:
            sc = Z(d["phi"]) @ w if weighted else np.ones(len(d["segs"]))
            S += d["segs"]; F += list(sc)
        F = np.array(F)
        if weighted: F = np.where(F > 0, F, 0.0)                     # negative scores filtered out (Sec. III-C)
        return S, F
    res = {}
    for name, DD in (("train reopenings (for the fair held-out test)", tr), ("held-out reopenings (shading of the test frames themselves)", ho), ("all", D)):
        for weighted in (False, True):
            S, F = segs_f(DD, weighted); key = f"{name} | {'weighted RankSVM (labels = train BA light)' if weighted else 'unweighted f = 1 (Boom et al. [7])'}"
            starts = [150 * sdir(a, e) for a, e in ((0, 5), (-30, 20), (30, 20), (0, 40), (0, -20))]; best = None
            for L0 in starts:
                L, e = fit_L(S, F if weighted else None, L0=L0, maxfev=400)
                if best is None or e < best[1]: best = (L, e)
            L, e = best; a, el, r = az_el(L); res[key] = dict(L_goggle_mm=np.round(L, 2).tolist(), az=round(a, 2), el=round(el, 2), r_mm=round(r, 1), E=e, n_frames=len(DD), n_segments=int((F > 0).sum()) if weighted else len(S),
                                                         angle_to_BA_LScratch=round(ang(L, REFS["BA L Scratch (-1.0, +8.5, 364)"]), 2), angle_to_fullrec_train=round(ang(L, GT_TRAIN), 2))
            print(key, res[key], flush=True)
    # per-frame single-frame LSP (paper Table IV 'single frame') vs the temporal fit, held-out frames, unweighted
    single = []
    for d in ho:
        L, e = fit_L(d["segs"], L0=150 * sdir(0, 5), maxfev=300); a, el, r = az_el(L); single.append((d["rid"], d["frame"], round(a, 1), round(el, 1), round(r)))
    res["single_frame_heldout_unweighted"] = single
    # reference lights scored by the method's own objective on the held-out frames (Eq. 15, f = 1)
    S, _ = segs_f(ho, False); refs = {}
    for nm, L in REFS.items():
        if L is None: L = G.LEDS_REF["LED_nasal" if "nasal" in nm else "LED_temporal"]
        refs[nm] = total_err(S, L)
    rnd = []
    rng = np.random.default_rng(1)
    for _ in range(60): rnd.append(total_err(S, 150 * sdir(rng.uniform(-60, 60), rng.uniform(-30, 45))))
    res["heldout_objective_refs"] = refs; res["heldout_objective_random_lights"] = dict(median=float(np.median(rnd)), p10=float(np.percentile(rnd, 10)), min=float(np.min(rnd)))
    res["ranksvm_weights"] = dict(zip(ATTR_NAMES, np.round(w, 4).tolist())); res["ranksvm_pairs"] = npairs
    json.dump(res, open(f"{OUT}/karaoglu_result.json", "w"), indent=1)
if __name__ == "__main__":
    {"prep": prep, "fit": fit}[sys.argv[1]]()
