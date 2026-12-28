"""SHADOW REMOVAL at the pupil edge, scored like edge_reliability (same moments, GUI edge of the open frames as truth): 'now' = GUI gradient edge; 'even' = the picture divided by its own smooth
brightness outside the edge along the pupil rim (shadow taken out), then the same GUI edge search; 'log' = GUI log-gradient; 'half' = local half level (px_local_start). Same angles for all."""
import edge_reliability as E, sys, os, numpy as np, cv2
def even(im, a, s=9.):
    """divide each ray by the iris brightness just outside the edge there / its median: the shadow along the rim goes, the pupil edge stays"""
    p = np.asarray(a["pts"], float); g = cv2.GaussianBlur(cv2.medianBlur(im, 3).astype(np.float32), (0, 0), 1.5); d = p - (a["cx"], a["cy"]); r = np.hypot(*d.T); u = d / r[:, None]; k = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360).astype(int); med = np.median(r)
    O = np.mean([E._at(g, a["cx"] + (r + q) * u[:, 0], a["cy"] + (r + q) * u[:, 1]) for q in range(12, 26, 2)], 0); I = np.median([E._at(g, a["cx"] + (r - q) * u[:, 0], a["cy"] + (r - q) * u[:, 1]) for q in range(12, 26, 2)]); v = np.full(360, np.nan); v[k] = np.maximum(O - I, 4); x = np.flatnonzero(np.isfinite(v)); v = np.interp(np.arange(360), x, v[x], period=360); w = np.exp(-.5 * (np.arange(-30, 31) / s) ** 2); v = np.convolve(np.r_[v[-30:], v, v[:30]], w / w.sum(), "valid"); f = np.median(v) / v
    Y, X = np.mgrid[:im.shape[0], :im.shape[1]].astype(np.float32); t = (np.degrees(np.arctan2(Y - a["cy"], X - a["cx"])) % 360).astype(np.float32); F = cv2.remap(np.r_[f, f[:1]].astype(np.float32)[None], t, np.zeros_like(t), cv2.INTER_LINEAR); return np.clip(np.round(I + (im - I) * np.clip(F, .4, 4)), 0, 255).astype(np.uint8)
def one(j):
    import iris_inspect_qt as Q; tag, f, b, c = j; cv2.setNumThreads(1)
    try:
        F = E._run(tag, f); N = [E._run(tag, x) for x in (b, c)]
        if F is None or None in N: return None
        im, a, le = F; TH = np.radians(np.arange(360) + .5); A = np.c_[np.ones(360), np.cos(TH), np.sin(TH)]; el = a["ellipse"]; o = []
        def edges(im, a, z):
            G = dict(cx=el_[0][0], cy=el_[0][1], A=el_[1][0] / 2, B=el_[1][1] / 2, phi=np.radians(el_[2]), glint_th=200, win=28); P = {}; P["now"] = Q.grad_edge_boundary(im, **G, min_grad=1.5)
            if z: P["even"] = Q.grad_edge_boundary(even(im, a), **G, min_grad=1.5); P["log"] = Q.grad_edge_boundary(im, **G, min_grad=1.5, log=True)
            q = _H()(im, el_[0], (el_[1][0] / 2, el_[1][1] / 2), np.radians(el_[2])); t = TH; P["half"] = (np.c_[q[1][0] + q[0] * np.cos(t), q[1][1] + q[0] * np.sin(t)], ~np.isfinite(q[0])); return P
        def prof(P, cc): p, m = P; d = np.nan_to_num(np.asarray(p, float), nan=-1e4) - cc; k = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360).astype(int); v = np.full(360, np.nan); ok = ~np.asarray(m, bool); v[k[ok]] = np.hypot(*d[ok].T); return v
        def flat(v, u): x = np.linalg.lstsq(A[u], v[u], rcond=None)[0]; return v - A @ x
        S = {}
        for n, (i2, a2, _) in enumerate((F, *N)):
            sm = lambda v: np.array([np.nanmedian(np.take(v, np.arange(i - 5, i + 6), mode="wrap")) if np.isfinite(v[i]) else np.nan for i in range(360)])      # control: same smoothing for both, so a smoother method cannot win by smoothness alone
            el_ = a2["ellipse"]; P = edges(i2, a2, True); cc = np.array(el_[0]); p, g = E._prof(a2, le); k = (np.degrees(np.arctan2(p[:, 1] - cc[1], p[:, 0] - cc[0])) % 360).astype(int); gap = np.full(360, np.nan); gap[k] = np.where(a2["miss"], np.nan, g); V = {q: prof(x, cc) for q, x in P.items()}; V["now_smooth"] = sm(V["now"]); V["half_smooth"] = sm(V["half"]); S[n] = (V, gap)
        far = (S[0][1] > 80) & (S[1][1] > 60) & (S[2][1] > 60); near = (S[0][1] < 70) & (S[0][1] > 2) & (S[1][1] > 60) & (S[2][1] > 60)
        for n in range(3):
            for v in S[n][0].values(): far &= np.isfinite(v)
        if far.sum() < 90 or near.sum() < 10: return None
        R = {q: [flat(S[n][0][q], far) for n in range(3)] for q in S[0][0]}; near &= np.abs(R["now"][1] - R["now"][2]) < 3; near &= np.all([np.isfinite(R[q][n]) for q in R for n in range(3)], 0)
        if near.sum() < 8: return None
        return dict(tag=tag, n=int(near.sum()), **{q: float(np.abs(R[q][0] - (R[q][1] + R[q][2]) / 2)[near].mean()) for q in R}, **{q + "_truth_now": float(np.abs(R[q][0] - (R["now"][1] + R["now"][2]) / 2)[near].mean()) for q in R}, **{q + "_far": float(np.abs(R[q][0] - (R[q][1] + R[q][2]) / 2)[far].mean()) for q in R})
    except Exception as e: return repr(e)[:120]
def _H():
    if "half" not in E._S: c = os.getcwd(); sys.path.insert(0, E.PH); os.chdir(E.PH); from px_ride_local_iter import local_iter; os.chdir(c); E._S["half"] = local_iter
    return E._S["half"]
if __name__ == "__main__":
    from multiprocessing import Pool; from collections import Counter; sys.path.insert(0, E.HERE); c = os.getcwd(); sys.path.insert(0, E.PH); os.chdir(E.PH); from px_common import DAT; DAT = os.path.abspath(DAT) + "/"; os.chdir(c); used = {(d["tag"], int(d["f"])) for d in np.load(E.OUT + "points.npy", allow_pickle=True)}; J = [j for j in E.jobs(DAT) if (j[0], int(j[1])) in used]; J = J[::int(sys.argv[1])]
    with Pool(12, E._init, (DAT,)) as p: D = p.map(one, J, chunksize=2)
    print(Counter(d if isinstance(d, str) else "none" if d is None else "used" for d in D)); D = [d for d in D if isinstance(d, dict)]; np.save(E.OUT + "removal.npy", np.array(D, object), allow_pickle=True); P = np.array([d["tag"][:2] for d in D])
    for q in ("now", "even", "log", "half", "now_smooth", "half_smooth"):
        v, t, f, b = (np.array([d[k] for d in D]) for k in (q, q + "_truth_now", q + "_far", "now")); print("%-5s near the lid %.2f px (against today's GUI edge %.2f), far %.2f | better than now in %d of %d moments, %d of %d people" % (q, np.mean([v[P == x].mean() for x in np.unique(P)]), np.mean([t[P == x].mean() for x in np.unique(P)]), np.mean([f[P == x].mean() for x in np.unique(P)]), (v < b).sum(), len(v), sum(v[P == x].mean() < b[P == x].mean() for x in np.unique(P)), len(np.unique(P))))
