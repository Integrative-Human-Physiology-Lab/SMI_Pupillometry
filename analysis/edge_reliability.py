"""How far off is each pupil-edge point? Expected error in px for every edge point of analyze() (GUI panel 5), from things seen in the SAME frame: distance to the upper lid, how dark the
iris beside the edge is and how sharp the edge is compared with the clear lower edge of that frame, how dark the pupil side is, disagreement of the two boundary methods, local roughness.
Learnt from the GUI's own gradient edge: points near the lid against the same person's edge in the open frames just before / after (centre and size taken from the points far from the lid).
usage (training): build | fit"""
import os, sys, json, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = os.path.join(HERE, "edge_reliability_model.json"); NAMES = ("gap", "iris", "sharp", "inside", "methods", "rough", "contrast")
def _at(g, x, y): return cv2.remap(g, x.astype(np.float32)[None], y.astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
def features(raw, a, lid_eval):
    """-> (n points x 7) features of a = analyze(raw, ...); NaN-free"""
    P = np.asarray(a["pts"], float); g = cv2.GaussianBlur(cv2.medianBlur(raw, 3).astype(np.float32), (0, 0), 1.5); d = P - (a["cx"], a["cy"]); r = np.hypot(*d.T) + 1e-9; u = d / r[:, None]; L = lambda k: _at(g, P[:, 0] + k * u[:, 0], P[:, 1] + k * u[:, 1])
    out, ins = np.mean([L(k) for k in range(9, 19, 2)], 0), np.mean([L(-k) for k in range(9, 19, 2)], 0); slope = L(2) - L(-2); gap = P[:, 1] - np.asarray(lid_eval(a["up"], P[:, 0]), float) if a.get("up") is not None else np.full(len(P), 200.); clear = ~a["miss"] & (u[:, 1] > .2) & (gap > 80)
    if clear.sum() < 20: clear = ~a["miss"] & (u[:, 1] > .3)
    if clear.sum() < 10: clear = np.ones(len(P), bool)
    m = lambda v: float(np.median(v[clear])); lev = out - ins; th = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360; me = np.full(len(P), 6.); al = a.get("alt")
    if al is not None and (~al["miss"]).any():
        q = np.asarray(al["pts"], float)[~al["miss"]] - (a["cx"], a["cy"]); t2, r2 = np.degrees(np.arctan2(q[:, 1], q[:, 0])) % 360, np.hypot(*q.T); o = np.argsort(t2); t2, r2 = t2[o], r2[o]; ri = np.interp(th, np.r_[t2 - 360, t2, t2 + 360], np.tile(r2, 3)); near = np.abs(((th[:, None] - t2[None] + 180) % 360) - 180).min(1) < 3; off = np.median((ri - r)[clear & near]) if (clear & near).sum() > 5 else 0.; me = np.where(near, np.abs(ri - r - off), 6.)
    o = np.argsort(th); rs = r[o]; k = len(rs); med = np.median(np.stack([np.roll(rs, s) for s in range(-6, 7)]), 0) if k > 13 else rs; ro = np.empty(k); ro[o] = np.abs(rs - med)
    return np.c_[np.clip(gap, -20, 200), np.clip((out - m(ins)) / max(m(out) - m(ins), 5), 0, 2), np.clip(slope / max(m(slope), 1), 0, 2), np.clip((ins - m(ins)) / max(m(lev), 5), -.5, 1), np.clip(me, 0, 6), np.clip(ro, 0, 6), np.clip(lev, 0, 120)]
def basis(X, which=None):
    f = np.c_[np.exp(-np.maximum(X[:, 0], 0) / 25), np.exp(-np.maximum(X[:, 0], 0) / 8), X[:, 1] - 1, X[:, 2] - 1, X[:, 3], X[:, 4] / 3, X[:, 5] / 3]
    if which == "gap": f = f[:, :2]
    if which == "contrast": return np.c_[np.ones(len(X)), X[:, 6] / 50, (X[:, 6] / 50) ** 2]
    n = f.shape[1]; return np.c_[np.ones(len(f)), f, np.stack([f[:, i] * f[:, j] for i in range(n) for j in range(i, n)], 1)]
_M = {}
MODELS = {"gradient": MODEL, "shadow-proof": MODEL.replace("model.json", "model_shadow_proof.json")}
def expected_px(raw, a, lid_eval):
    """expected error (px) of every edge point; None when no model is on disk"""
    k = a.get("method", "gradient")
    if k not in _M: f = MODELS.get(k); _M[k] = np.array(json.load(open(f))["coef"]) if f and os.path.exists(f) else None
    return None if _M[k] is None else np.clip(basis(features(raw, a, lid_eval)) @ _M[k], .3, 12.)
# ------------------------------------------------------------------ training
PH = os.path.join(HERE, "eyemodel", "goal95_physics"); OUT = "D:/Komisaruk_Lab/Iris Study/EDGE_RELIABILITY/"; _S = {}
SET = dict(dark_off=25, glint_th=200, glare_pad=28, defect_pad=6, lid_mode="margin", grad_win=28, grad_min=1.5, spike_px=4., lid_band=2., min_conf=.55, limbus=False, lower="off", boundary=os.environ.get("BOUNDARY", "gradient")); SFX = "" if SET["boundary"] == "gradient" else "_shadow_proof"
def _run(tag, i):
    import iris_inspect_qt as Q; from pupil_detectors import Detector2D
    if tag not in _S: _S[tag] = np.load(_S["DAT"] + ("cover_BNL.npy" if tag == "BNL" else f"local_cache_{tag}.npy"), mmap_mode="r")
    im = np.asarray(_S[tag][i]).copy(); im[:, np.percentile(im, 90, 0) < 6] = 90
    det = Detector2D(dict(pupil_size_min=20, pupil_size_max=250))
    for _ in range(8): z = det.detect(cv2.resize(im, None, fx=Q.SCALE, fy=Q.SCALE, interpolation=cv2.INTER_AREA))      # warm, as in a playing video
    pe = None
    if z.get("confidence", 0) < SET["min_conf"]:
        if "start" not in _S: c_ = os.getcwd(); sys.path.insert(0, PH); os.chdir(PH); from px_local_start import start; os.chdir(c_); _S["start"] = start
        t = _S["start"](im); pe = (t[0], (2 * t[1][0], 2 * t[1][1]), 0.) if t else None
    a = Q.analyze(im, det, compare=True, prev_el=pe, **SET)
    return (im, a, Q.lid_eval) if a["ok"] and len(a["pts"]) > 200 else None
def _prof(a, le):
    p = np.asarray(a["pts"], float); gap = p[:, 1] - np.asarray(le(a["up"], p[:, 0]), float) if a.get("up") is not None else np.full(len(p), 200.); return p, gap
def moment(j):
    """covered frame f with open frames b, c -> per point error, features"""
    tag, f, b, c = j; cv2.setNumThreads(1)
    try: F, B, C = _run(tag, f), _run(tag, b), _run(tag, c)
    except Exception as e: return "error " + repr(e)[:90]
    if not (F and B and C): return "no pupil"
    im, a, le = F; p, gap = _prof(a, le); ok = ~a["miss"]; far = ok & (gap > 80)
    if far.sum() < 110 or (ok & (gap < 70)).sum() < 15: return "nothing near lid"
    TH = np.radians(np.arange(360) + .5); A = np.c_[np.ones(360), np.cos(TH), np.sin(TH)]; c0 = p[far].mean(0); R = []
    def pro(q, m, g, use=None):
        """profile about a circle centre fitted to the far points only; the same angles are used in all three frames"""
        cc = np.median(q[m], 0)
        for _ in range(8):
            d = q - cc; t = np.arctan2(d[:, 1], d[:, 0]); r = np.hypot(*d.T); v = np.full(360, np.nan); k = (np.degrees(t) % 360).astype(int); v[k[m]] = r[m]; w = np.isfinite(v) if use is None else np.isfinite(v) & use; x = np.linalg.lstsq(A[w], v[w], rcond=None)[0]; cc = cc + x[1:]
            if np.hypot(*x[1:]) < .02: break
        return v - A @ x, cc, k
    e, cc, k = pro(p, far, gap); use = np.isfinite(e); E = []
    for im2, a2, le2 in (B, C):
        q, g2 = _prof(a2, le2); m2 = ~a2["miss"] & (g2 > 60)
        if m2.sum() < 150: return "neighbour not open"
        E.append(pro(q, m2, g2, use)[0])
    va, _, _ = pro(p, ok, gap, use); ref = np.nanmean(E, 0); base = np.nanstd(E[0] - E[1]) if np.isfinite(E[0] - E[1]).sum() > 100 else 99.
    if base > 3: return "open frames differ"
    err = (va - ref)[k]; dis = (np.abs(E[0] - E[1]))[k]; s = ok & np.isfinite(err) & (dis < 3); return dict(tag=tag, f=f, X=features(im, a, le)[s], e=err[s], gap=gap[s], floor=float(np.nanmedian(np.abs(E[0] - E[1]))))
def jobs(dat):
    J = []; z = np.load(dat + "cover_BNL_meta.npz"); ix = {int(f): i for i, f in enumerate(z["W"])}; J += [("BNL", ix[int(q[1])], ix[int(q[2])], ix[int(q[3])]) for q in z["PK"]]
    for t in "BNR CLL CLR DBR KCR LUR MLL MLR NSR WTL".split():
        g = np.load(dat + f"local_cache_{t}_g.npy"); K = [i for i in range(1, len(g) - 1) if g[i + 1] - g[i] <= 45 and g[i] - g[i - 1] <= 45]; J += [(t, K[int(i)], K[int(i)] - 1, K[int(i)] + 1) for i in np.linspace(0, len(K) - 1, min(400, len(K)))]
    return J
def _init(d): _S["DAT"] = d
if __name__ == "__main__":
    from multiprocessing import Pool; from collections import Counter; sys.path.insert(0, HERE); os.makedirs(OUT, exist_ok=True); PERS = lambda t: t[:2]
    sys.path.insert(0, PH); cwd = os.getcwd(); os.chdir(PH); from px_common import DAT; DAT = os.path.abspath(DAT) + "/"; os.chdir(cwd)
    if sys.argv[1] == "build":
        import random; J = jobs(DAT); random.Random(0).shuffle(J); J = J[:int(sys.argv[2])] if len(sys.argv) > 2 else J
        with Pool(12, _init, (DAT,)) as p: D = p.map(moment, J, chunksize=4)
        print(Counter(d if isinstance(d, str) else "used" for d in D)); D = [d for d in D if not isinstance(d, str)]; np.save(OUT + f"points{SFX}.npy", np.array(D, object), allow_pickle=True); print(Counter(d["tag"] for d in D))
    else:
        D = list(np.load(OUT + f"points{SFX}.npy", allow_pickle=True)); P = np.array([PERS(d["tag"]) for d in D]); lam = 3e-3; near = [d["gap"] < 70 for d in D]
        def fit(T, w_):
            G = np.zeros((basis(D[0]["X"][:2], w_).shape[1],) * 2); h = 0; n = Counter(P[T])
            for i in T: w = 1. / len(D[i]["e"]) / n[P[i]]; b = basis(D[i]["X"], w_); G += w * b.T @ b; h = h + w * b.T @ np.clip(np.abs(D[i]["e"]), 0, 12)
            return np.linalg.solve(G / len(n) + lam * np.eye(len(G)), h / len(n))
        S = {}
        for w_ in (None, "gap", "contrast"):
            for q in np.unique(P):
                c = fit(np.flatnonzero(P != q), w_)
                for i in np.flatnonzero(P == q): S[w_, i] = np.clip(basis(D[i]["X"], w_) @ c, .3, 12)
        cat = lambda f: np.concatenate([f(i)[near[i]] for i in range(len(D))]); e = cat(lambda i: np.abs(D[i]["e"])); who = np.concatenate([np.full(near[i].sum(), P[i]) for i in range(len(D))]); print(len(D), "moments,", len(e), "points < 70 px from the lid, people", dict(Counter(P)), "| mean error %.2f median %.2f px, floor (open against open) %.2f" % (e.mean(), np.median(e), np.median([d["floor"] for d in D])))
        for w_ in (None, "gap", "contrast"):
            s = cat(lambda i: S[w_, i]); r = lambda x: np.argsort(np.argsort(x)); a_ = [(e[who == q].mean(), e[(who == q)][s[who == q] <= np.quantile(s[who == q], .6)].mean(), np.corrcoef(r(s[who == q]), r(e[who == q]))[0, 1]) for q in np.unique(P)]; print("%-9s unseen people, trusted 60 %%: %.2f -> %.2f px, better in %d of %d, rank corr %.2f" % (w_ or "FULL", *np.mean(a_, 0)[:2], sum(y < x for x, y, _ in a_), len(a_), np.mean(a_, 0)[2]))
        s = cat(lambda i: S[None, i])
        for lo, hi in ((0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6), (6, 13)):
            m = (s >= lo) & (s < hi)
            if m.sum() > 30: print("  said %.1f-%.1f px: %6d points, really %.2f mean, %.2f median, %2.0f %% off by > 3 px" % (lo, hi, m.sum(), e[m].mean(), np.median(e[m]), 100 * (e[m] > 3).mean()))
        json.dump(dict(coef=fit(np.arange(len(D)), None).tolist(), names=NAMES, moments=len(D), people=len(np.unique(P)), made="2026-12-28"), open(MODELS[SET["boundary"]], "w")); print("model saved")
