"""Backgrounds and line statistics for planted known-truth items (PREREG section 9 g). Decodes RAW once (sequential, read-only).
Backgrounds: odd-block frames a model job has ALREADY used or seen (exclusions.json), so no test frame is spent; >= 60 frames from every
drawn test clip. Statistics: contrast, width and spacing of real dark lines on EVEN-block (training) frames. -> _work/plant.pkl"""
import sys, json, pickle, numpy as np
sys.path.insert(0, "../goal95_physics"); sys.path.insert(0, "../closure")
from rt_common import *
import rt_frames as FR, rt_round1 as R1, rt_exclude as EX
WORK = ROOT + "_work/"
def margins(gs):
    """upper-lid contact line per frame, picture px (physics job's lid track, read-only; closed frames: the closure job's margin filter)"""
    import px_lidtrack as PL; from px_common import DAT, Pose
    Z = np.load(DAT + "lidtrack.npz"); m = np.load(DAT + "hour_meta.npz")["g"]; Q = np.load(DAT + "hour_pose.npz"); out = {}
    for g in gs:
        i = int(np.argmin(np.abs(m - g)))
        if abs(m[i] - g) <= 6 and np.isfinite(Z["pose"][i, 0]): y = np.interp(np.arange(W), PL.XS, PL.curve(Z["pose"][i], Pose(*Q["P"][i]))); k = np.isfinite(y); out[g] = np.interp(np.arange(W), np.where(k)[0], y[k]) if k.sum() > 700 else None
    return out
def fit(im, P, smax=5.0, half=13):
    """depth (grey) and sigma (px) of a dark line: Gaussian on a sloping background, profile averaged along the line"""
    P = resample(P, 1.0); T = tang(P); N = np.c_[-T[:, 1], T[:, 0]]; x = np.arange(-half, half + .1, .5); q = P[:, None] + x[None, :, None] * N[:, None]; p = cv2.remap(im.astype(np.float32), q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), 1); p = np.median(p, 0); best = (1e9, 0, 0)
    for s in np.arange(.9, smax, .3):
        for c in (-1.5, -.75, 0, .75, 1.5):
            A = np.c_[np.ones(len(x)), x, -np.exp(-(x - c)**2 / 2 / s / s)]; k, r, *_ = np.linalg.lstsq(A, p, rcond=None); e = ((A @ k - p)**2).sum()
            if e < best[0] and k[2] > 0: best = (e, k[2], s)
    return best[1], best[2]
def inside_eye(im, P): q = im[P[:, 1].astype(int).clip(0, H - 1), P[:, 0].astype(int).clip(0, W - 1)]; return 45 < np.median(q) < 150
def spacing(P, L):
    c = resample(P, 2); T = tang(c); d = [np.inf]
    for C in L:
        if C is P: continue
        D = np.linalg.norm(c[:, None] - resample(C, 2)[None], axis=2); j = D.argmin(1); a = np.abs((T * tang(resample(C, 2))[j]).sum(1)) > .82
        if a.mean() > .4: d.append(float(np.median(D.min(1)[a])))
    return min(d)
if __name__ == "__main__":
    op, st = FR.states(); g = np.arange(len(op)); X = json.load(open(KEYDIR + "exclusions.json")); used = np.zeros(len(op), bool)
    for a, b, w in X["ranges"]: used[a:b + 1] = True
    drawn = [f["frame"] for r in (1, 2, 3) for f in json.load(open(KEYDIR + f"frames_round{r}.json"))["frames"]]; far = np.ones(len(op), bool)
    for d in drawn: far[max(0, d - 90):d + 91] = False
    st2 = st.copy(); st2[(st == -1) & (op >= .92)] = 0
    bg = FR.pick(used & far & (g // 9000 % 2 == 1) & (g > 40) & (g < len(op) - 40) & (np.abs(g - FR.N0) > 40), st2, np.random.default_rng(9200), n=30, gap=30)
    tr = FR.pick(np.isin(g // 9000, [2, 4, 6]) & ~((g > 62500)), st, np.random.default_rng(9201), n=10, gap=60); print("backgrounds", {s: sum(b == s for _, b in bg) for s in FR.STATES}, "measured", len(tr))
    V = FR.clips([a for a, _ in bg + tr]); import cl_margin as CM; M = margins([a for a, s in bg + tr if s != "closed"])
    for a, s in bg + tr:
        if s == "closed": xs, y, *_ = CM.margin(V[a]); k = np.isfinite(y); M[a] = np.interp(np.arange(W), xs[k], y[k]) if k.sum() > 200 else None
    print("with a lid line", sum(M.get(a) is not None for a, _ in bg), "of", len(bg)); S = dict(lash=[], streak=[], shapes=[])
    dom = np.array([[70, 60], [W - 70, 60], [W - 70, H - 60], [70, H - 60]], float)
    for a, s in tr:
        y = M.get(a)
        if y is None: continue
        L = R1.ridges(V[a], dom, pct=65)
        for P in L:
            dy = float(np.median(P[:, 1] - y[np.clip(P[:, 0].astype(int), 0, W - 1)])); A, sg = fit(V[a], P)
            if sg > 4.5 or sg < 1: continue                       # not a single line
            if (-190 < dy < 10) if s != "closed" else (-20 < dy < 260): S["lash"].append((A, sg, spacing(P, L), a)); S["shapes"].append(P - P[0]) if length(P) > 60 else None
        if s == "closed": continue
        c = np.full((H, W), 90, np.uint8); z = cv2.resize(V[a], None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA); c[:z.shape[0], :z.shape[1]] = z          # soft streaks on the eye: the same filter at 2.5 x its scale
        for P in R1.ridges(c, dom * .4, 22, 65):
            P = P / .4; dy = np.median(P[:, 1] - y[np.clip(P[:, 0].astype(int), 0, W - 1)]); T = np.abs(tang(smooth(P))[:, 1]).mean()
            if 25 < dy < 230 and (P[:, 0].mean() < 300 or P[:, 0].mean() > 850) and T > .5 and inside_eye(V[a], P): A, sg = fit(V[a], P, 14., 34); S["streak"].append((A, sg, np.nan, a))
    for k in ("lash", "streak"): q = np.array(S[k]); print(k, len(q), "depth p10/50/90", np.round(np.nanpercentile(q[:, 0], [10, 50, 90]), 1), "sigma", np.round(np.nanpercentile(q[:, 1], [10, 50, 90]), 2), "spacing", np.round(np.percentile(q[:, 2][np.isfinite(q[:, 2])], [10, 50, 90]), 1) if k == "lash" else "")
    pickle.dump(dict(bg=[(a, s) for a, s in bg if M.get(a) is not None], V={k: v for k, v in V.items() if any(abs(k - a) <= FR.HALF for a, _ in bg)}, M=M, S=S), open(WORK + "plant.pkl", "wb"))
