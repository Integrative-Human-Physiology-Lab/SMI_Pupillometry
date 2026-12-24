"""GLINT_SHAPE step 6: exposure time from glint smear (BN_070622 LEFT and others).
Physics. A glint moving at v px/frame is, during an exposure of e frames, swept along a segment of length L = e |v|. The glint core
is over-exposed many times (Phi >> 1), so a pixel is saturated if the core covers it for any appreciable part of the exposure: the
SATURATED region of a moving glint is the static saturated region swept along the segment, i.e. its extent ALONG the motion
grows by ~L (by L (1 - O(1/Phi)), so the estimate is a slight lower bound) while the extent across the motion is unchanged.
Velocity = the glint's own displacement (saturated centroid = mid-exposure position), central difference over the 3 frames, kept
only when the motion is near-uniform (one-sided displacements within 50 % and 20 deg of each other), BOTH glints move together
(|v_N - v_T| < 0.5 |v_T|: a real eye rotation, not a detection jump), and no blink-flagged frame within +-3 frames.
Extents: 1-99 % range of the saturated (>= 250) pixel coordinates of the glint's own component, projected on the motion
direction u and on its normal; static reference = median over the still frames (|v| < 0.5) within +-2 s, projected on the same u.
L = ext_along - ext_along_static; control: ext_across - ext_across_static (should be ~0). e = slope of L on |v| (robust).
Medium glint M (unsaturated): its linear second moment along u grows by L^2 / 12 exactly (reported as a second estimate).
Rolling shutter: a rolling readout would stretch along y in proportion to SIGNED v_y; tested by regressing the across-free y
extent change on signed v_y.  Usage: python gs06_exposure.py <rid>"""
import sys, json, numpy as np, cv2
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"

def extents(cr, u):
    m = (cr >= 250).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return np.nan, np.nan, np.nan
    h = cr.shape[0] / 2; i = 1 + int(np.argmin(np.hypot(cen[1:, 0] - h, cen[1:, 1] - h) - 0.01 * st[1:, 4]))
    yy, xx = np.nonzero(lab == i)
    if len(xx) < 12: return np.nan, np.nan, np.nan
    a = xx * u[0] + yy * u[1]; b = -xx * u[1] + yy * u[0]
    q = lambda z: np.percentile(z, 99) - np.percentile(z, 1) + 1.0
    return q(a), q(b), np.percentile(yy, 99) - np.percentile(yy, 1) + 1.0

def run(rid, maxn=3000):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); c = lambda k: M[:, cols.index(k)]; fps = float(z["fps"]); n = len(M)
    CT = np.load(D + rid + "_T.npy", mmap_mode="r")
    g = c("g").astype(int)
    def vel(x, y):
        p = np.c_[x, y]; d1 = p[1:-1] - p[:-2]; d2 = p[2:] - p[1:-1]; v = np.full((n, 2), np.nan); v[1:-1] = (d1 + d2) / 2
        s1, s2 = np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1); ca = (d1 * d2).sum(1) / np.maximum(s1 * s2, 1e-9)
        u = np.zeros(n, bool); u[1:-1] = (np.abs(s1 - s2) <= 0.5 * np.maximum(s1, s2)) & (ca > np.cos(np.radians(20))); return v, u
    vT, uT = vel(c("t_x"), c("t_y")); vN, _ = vel(c("n_x"), c("n_y")); sp = np.linalg.norm(vT, axis=1)
    contig = np.zeros(n, bool); contig[1:-1] = (g[2:] - g[:-2]) == 2 * int(np.median(np.diff(g)))
    bl = c("blink") != 0; near_bl = np.convolve(bl.astype(float), np.ones(7), "same") > 0
    together = np.linalg.norm(vN - vT, axis=1) < 0.5 * sp
    mov = np.where(uT & contig & together & ~near_bl & (sp >= 3) & (sp < 45))[0]
    if len(mov) > maxn: mov = mov[np.linspace(0, len(mov) - 1, maxn).astype(int)]
    still = np.where((sp < 0.5) & ~bl & np.isfinite(sp))[0]
    rows = []
    for i in mov:
        u = vT[i] / sp[i]; nb = still[np.abs(still - i) < 2 * fps]
        if len(nb) < 5: continue
        nb = nb[np.linspace(0, len(nb) - 1, min(len(nb), 12)).astype(int)]
        st = np.array([extents(np.asarray(CT[j]), u) for j in nb]); st = np.nanmedian(st, 0)
        e1 = extents(np.asarray(CT[i]), u)
        if not np.all(np.isfinite(e1)) or not np.all(np.isfinite(st)): continue
        rows.append([g[i], vT[i, 0], vT[i, 1], sp[i], e1[0] - st[0], e1[1] - st[1], e1[2] - st[2]])
    R = np.array(rows)
    out = dict(rid=rid, n=int(len(R)))
    if len(R) > 20:
        s = R[:, 3]; L = R[:, 4]
        # robust through-origin slope (Theil-Sen on L / v ratios weighted to fast frames) and an OLS with intercept
        ratio = L / s; fast = s >= 8
        out["e_median_ratio_fast"] = float(np.median(ratio[fast])) if fast.sum() > 5 else None
        X = np.c_[np.ones(len(s)), s]; b = np.linalg.lstsq(X, L, rcond=None)[0]; res_ = L - X @ b; se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * res_.var())
        out["ols_L_on_v"] = dict(intercept=float(b[0]), slope_e=float(b[1]), se=se.tolist())
        bins = [3, 5, 8, 12, 18, 26, 45]
        out["by_speed"] = [dict(v=[a, c_], n=int(((s >= a) & (s < c_)).sum()), L_med=float(np.median(L[(s >= a) & (s < c_)])) if ((s >= a) & (s < c_)).sum() else None,
                                across_med=float(np.median(R[(s >= a) & (s < c_), 5])) if ((s >= a) & (s < c_)).sum() else None) for a, c_ in zip(bins[:-1], bins[1:])]
        vy = R[:, 2]; hor = np.abs(R[:, 1]) < 0.3 * s   # mostly vertical motion: y-extent change vs signed vy
        if hor.sum() > 10:
            Xv = np.c_[np.ones(hor.sum()), np.abs(vy[~hor]) if False else np.abs(vy[hor]), vy[hor]]
        ver = np.abs(R[:, 2]) > 0.7 * s
        if ver.sum() > 10:
            Xv = np.c_[np.ones(ver.sum()), np.abs(vy[ver]), vy[ver]]; bv = np.linalg.lstsq(Xv, R[ver, 6], rcond=None)[0]
            rv = R[ver, 6] - Xv @ bv; sev = np.sqrt(np.diag(np.linalg.inv(Xv.T @ Xv)) * rv.var())
            out["rolling_shutter"] = dict(n=int(ver.sum()), coef_abs_vy=float(bv[1]), coef_signed_vy=float(bv[2]), se=sev.tolist(),
                                          note="y-extent change = a + b|vy| + c vy; smear -> b ~ e, rolling readout -> c != 0 (c = readout time per frame height x glint height / frame height)")
    np.save(D + rid + "_exposure_rows.npy", R); json.dump(out, open("D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/EXPOSURE_%s.json" % rid, "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    run(sys.argv[1])

def run_model(rid, maxn=150):
    """second estimate: the convolved-source model with a motion segment. Per moving frame: the source ellipse (A, B, phi) = median of
    full fits of up to 8 still frames within +-2 s; then centre, c, log radiance and L (along v) free. L = 0 refit for the cost gain."""
    import gs_model as m, gs03_fit as gf
    R = np.load(D + rid + "_exposure_rows.npy"); z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); g = M[:, 0].astype(int)
    fps = float(z["fps"]); CT = np.load(D + rid + "_T.npy", mmap_mode="r"); pos = {int(gg): k for k, gg in enumerate(g)}
    p = np.c_[M[:, cols.index("t_x")], M[:, cols.index("t_y")]]; n = len(M); v = np.full(n, np.nan); v[1:-1] = np.linalg.norm((p[2:] - p[:-2]) / 2, axis=1)
    still = np.where((v < 0.5) & (M[:, cols.index("blink")] == 0))[0]; Rr = m.Renderer(64, ss=1); out = []
    sel = R[np.argsort(-R[:, 3])][:maxn]
    for r in sel:
        i = pos[int(r[0])]; u = np.array([r[1], r[2]]) / r[3]; nb = still[np.abs(still - i) < 2 * fps]
        nb = nb[np.linspace(0, len(nb) - 1, min(len(nb), 8)).astype(int)] if len(nb) else nb; shp = []
        for j in nb:
            P = gf.prep(np.asarray(CT[j]), 64, m.GAMMA)
            if P is None: continue
            q, _ = m.fit(P[0], Rr, P[3], P[1], weight=P[2]); shp.append([q["A"], q["B"], q["phi"], q["c"], q["lphi"]])
        if len(shp) < 3: continue
        shp = np.median(np.array(shp), 0); P = gf.prep(np.asarray(CT[i]), 64, m.GAMMA)
        if P is None: continue
        cr, bg, w, pp = P; p0 = dict(x0=pp["x0"], y0=pp["y0"], A=shp[0], B=shp[1], phi=shp[2], c=shp[3], lphi=shp[4], L=0.35 * r[3])
        q1, _ = m.fit(cr, Rr, p0, bg, fix=["A", "B", "phi"], weight=w, motion=True, m_dir=u)
        q0, _ = m.fit(cr, Rr, dict(p0, L=0.0), bg, fix=["A", "B", "phi", "L"], weight=w, motion=True, m_dir=u)
        ur = np.array([-u[1], u[0]]); qp, _ = m.fit(cr, Rr, dict(p0, L=0.35 * r[3]), bg, fix=["A", "B", "phi"], weight=w, motion=True, m_dir=ur)
        out.append([r[0], r[3], q1["L"], q1["cost"], q0["cost"], qp["L"], qp["cost"], q1["c"], shp[3], q1["rms"]])
        print(rid, "frame", int(r[0]), "v %.1f L %.2f (perp-direction L %.2f) c %.1f vs still %.1f cost L/0/perp %.0f %.0f %.0f" % (r[3], q1["L"], qp["L"], q1["c"], shp[3], q1["cost"], q0["cost"], qp["cost"]), flush=True)
    np.save(D + rid + "_exposure_model.npy", np.array(out))
