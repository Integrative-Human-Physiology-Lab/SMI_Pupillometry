"""Hair-strand orientation maps + strand tracing re-implemented from the papers and run on the lash detector's lid-registered
block stacks (T8; repo .venv; my code only; READ-ONLY use of LASH_MATCH/detector/_cache).

Papers (papers/):
  [C12] M. Chai, L. Wang, Y. Weng, Y. Yu, B. Guo, K. Zhou, "Single-View Hair Modeling for Portrait Manipulation", ACM TOG 31(4)
        2012 (the brief calls it "Luo et al. SIGGRAPH Asia 2012"; the PDF at the given URL is Chai et al., SIGGRAPH 2012).
        Sec. 3.2.1 Eq. (2): 32 even (cosine) Gabor kernels, theta in [0, 180):
              K_theta(u, v) = exp(-1/2 [u~^2/su^2 + v~^2/sv^2]) cos(2 pi u~ / lambda),  u~ = u cos t + v sin t, v~ = -u sin t + v cos t
              paper values su 1.8, sv 2.4, lambda 4 ("should be proportional to the size of visible strand features").
        Sec. 3.2.1 Eq. (3): confidence  w(x, y) = sum_theta ( d(theta, theta~) * (F(theta) - F(theta~))^2 )^0.5   (as printed:
              the 0.5 power is inside the sum), d = minimal angle between orientations, theta~ = argmax_theta F.
        Sec. 3.2.1 "Iterative refinement": the confidence map w is filtered again with the same bank -> w', theta~' (1-2 iter.).
        Sec. 3.2.2 Eq. (4): seed if w(p) > w_high and (w(p) - max(w(pL), w(pR))) / w(p) > eps (pL, pR across the orientation);
              w_high 0.3, w_low 0.05, eps 0.2.
        Sec. 3.2.2 tracing: both directions from the seed, step delta = 0.75 px, direction = the one of +-v(p) with the smaller
              bend; "health point" 5: certain -> refill, uncertain -> -1 per step, stop at 0; status rules 1-5 (w_low,
              theta_max = pi/6); rule 3 marks the vertex (and following uncertain ones) as OCCLUDED; uncertain steps keep the
              curvature of the previous vertices; seeds along the curve are removed; uncertain ends trimmed.
        Sec. 3.2.2 re-centering (Fig. 4): tent function through w(pL), w(p), w(pR) -> move p to its argmax along the normal.
  [L13] L. Luo, C. Zhang, Z. Zhang, S. Rusinkiewicz, "Wide-baseline Hair Capture using Strand-based Refinement", CVPR 2013.
        Sec. 4: orientation map as [L12]/[C12] with 3 passes of iterative refinement; low-confidence orientations filled by the
              bilateral diffusion of Paris et al. 2004 (high-confidence orientations diffused); strands = confidence ridges
              tracked with hysteresis as in [C12].
        Sec. 5, Eq. (1)/(4)/(5)/(8)/(9): strand refinement minimising  a_orient E_orient + a_strand E_strand (+ wisp/global/silh.)
              e_orient(p^V) = min(1 - <p^V_{+1} - p^V, O_V(p^V_{+0.5})>^2, T_orient), T_orient 0.5   (Eq. 4)
              E_orient = sum_p sum_{V in V(p)} w_V(p) e_orient                                     (Eq. 5)
              E_strand = D^2 sum_p curv(p)^2, curv(p) = 2 | (p+1 - p)/l+1 - (p - p-1)/l-1 | / (l+1 + l-1)   (Eq. 8, 9)
              a_orient 2e-2, a_strand 1e-4 (Sec. 6), Levenberg-Marquardt.
SUBSTITUTIONS (documented in RESULTS.md):
  S1 input image: lashes are DARK lines; the cosine Gabor of Eq. (2) responds to BRIGHT ridges, so the filtered image is the
     darkness log(Bg + 12) - log(img + 12) of the detector's background-clipped stack (clip_bg: glints carry nothing) - the
     same preprocessing the detector uses, so only the method differs.
  S2 scale: lashes are 3-11 px wide (FWHM median ~7) vs hair 1-2 px: Eq. (2) parameters scaled by k (su 1.8k, sv 2.4k,
     lambda 4k), k = 2.5 by default (the paper says to scale); kernels made zero-mean (a cosine Gabor has a DC term that
     would respond to the background level).
  S3 confidence normalisation: w_high / w_low are absolute in the paper (hair photos, [0, 1] intensities); here w is divided
     by its 99.5th percentile inside the lash zone so the thresholds keep their meaning.
  S4 health: the paper's 5 steps x 0.75 px = 3.75 px bridges a 1-2 px hair crossing; a lash crossing is ~6-10 px, so the
     health is scaled with k (5k steps). The literal value is run as an ablation (variant 'chai_literal').
  S5 [L13] multi-view: the 'views' are the 18 lid-registered block stacks, all in the SAME f531 geometry (mapped by the
     detector's flow U_to), so a vertex cannot move along its reference camera ray (no depth parallax between stacks); the
     refinement moves each vertex along its 2D normal instead, with Eq. (4)/(5) over the 18 stacks and Eq. (8)/(9);
     visibility weight w_V = 1; wisp/global/silhouette terms (Eq. 6, 10, 11) need 3D and are not used.
  S6 classification / persistence / count: the strands go through the DETECTOR's own consensus + rule code (d5_classify:
     consensus, classify, persistence; d8 per_mm) unchanged, so recall per third and repeatability are measured the same way.
usage: hair.py run <variant>  |  hair.py compare"""
import os, sys, json, pickle, time, numpy as np, cv2
os.environ.setdefault("OMP_NUM_THREADS", "4")
DET = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector"; sys.path.insert(0, f"{DET}/code"); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code")
from scipy.ndimage import map_coordinates
from common import CACHE, W, HB, fill, border531
import d4c_link as DL, d5_classify as D5
from d4b_trace import clip_bg, lash_line_model, samp
OUT = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T8_reimpl/hair"; os.makedirs(f"{OUT}/_cache", exist_ok=True)
NT = 32; THETA = np.arange(NT) * np.pi / NT
VARIANTS = {
    "chai2012": dict(k=2.5, refine=1, health_per_k=5, diffuse=False, xview=False),
    "chai_literal": dict(k=1.0, refine=1, health_per_k=5, diffuse=False, xview=False, literal_health=True),
    "luo2013": dict(k=2.5, refine=3, health_per_k=5, diffuse=True, xview=True),
    "chai2012_hairstep": dict(k=2.5, refine=1, health_per_k=5, diffuse=False, xview=False, hairstep=True),
}
# ---------------- HairStep (Zheng et al. CVPR 2023, arXiv 2303.02700) Sec. 3.1 Eq. (1): directed strand map ----------------
_DF = None
def directed_field(sig=25.0):
    """HairStep's strand map O = (M, O2D): a DIRECTED (root -> tip, 360 deg) 2D growth direction per pixel. HairStep learns it from
    1,250 hand-annotated portraits (HiSa); we have no training set, so the directed map is built from the detector v4 lashes
    (snapshot; root -> tip polylines = our 'annotated vector strokes', HairStep Sec. 3.2) by Gaussian interpolation (sigma 25 px,
    the HairStep 'interpolate the colorized strokes within the mask' step). Returns unit field (2, H, W) and coherence."""
    global _DF
    if _DF is None:
        E = json.load(open("D:/Komisaruk_Lab/Iris Study/BENCHMARK/T8_reimpl/baseline_snapshot/BN_f531_lashes.json"))["lashes"]
        ax = np.zeros((HB, W), np.float32); ay = ax.copy(); n = ax.copy()
        for e in E:
            P = np.asarray(e["points_picture_px"], float); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            for (x, y), (tx, ty) in zip(P[::2], t[::2]):
                xi, yi = int(round(x)), int(round(y))
                if 0 <= xi < W and 0 <= yi < HB: ax[yi, xi] += tx; ay[yi, xi] += ty; n[yi, xi] += 1
        gx = cv2.GaussianBlur(ax, (0, 0), sig); gy = cv2.GaussianBlur(ay, (0, 0), sig); gn = cv2.GaussianBlur(n, (0, 0), sig)
        mag = np.hypot(gx, gy); _DF = (np.stack([gx, gy]) / np.maximum(mag, 1e-9), mag / np.maximum(gn, 1e-9))
    return _DF
# ---------------- [C12] Sec. 3.2.1 ----------------
def gabor(theta, k):
    su, sv, lam = 1.8 * k, 2.4 * k, 4.0 * k; r = int(np.ceil(3 * max(su, sv))); v, u = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)   # u = x, v = y
    ut = u * np.cos(theta) + v * np.sin(theta); vt = -u * np.sin(theta) + v * np.cos(theta)
    K = np.exp(-0.5 * (ut ** 2 / su ** 2 + vt ** 2 / sv ** 2)) * np.cos(2 * np.pi * ut / lam)       # Eq. (2)
    K -= K.mean(); return (K / np.abs(K).sum()).astype(np.float32)                                     # S2: zero-mean, L1
def orientation(I, k):
    """Eq. (2) bank -> theta~ (index; the Gabor's u~ axis is ACROSS the strand: strand direction = theta + 90 deg) and Eq. (3) w"""
    F = np.stack([cv2.filter2D(I, cv2.CV_32F, gabor(t, k), borderType=cv2.BORDER_REFLECT) for t in THETA])
    it = F.argmax(0); Fm = np.take_along_axis(F, it[None], 0)[0]
    dth = np.abs(THETA[:, None, None] - THETA[it][None]); dth = np.minimum(dth, np.pi - dth)                # d(theta, theta~)
    w = np.sqrt(dth * (F - Fm[None]) ** 2).sum(0)                                                       # Eq. (3) as printed
    return it, w.astype(np.float32), Fm
def orientation_refined(I, k, n_iter):
    it, w, Fm = orientation(I, k)
    for _ in range(n_iter): it, w, Fm = orientation(w, k)                                               # "Iterative refinement"
    return it, w
# ---------------- [L13] Sec. 4: bilateral diffusion of high-confidence orientations (Paris et al. 2004 style) ----------------
def diffuse(it, wn, sig=4.0, wmin=0.2):
    """orientation as a doubled-angle vector field weighted by confidence (only w >= wmin contributes), Gaussian-diffused,
    renormalised: returns the diffused strand-normal angle theta_d and its coherence (|mean vector|)"""
    a = 2 * THETA[it]; m = (wn >= wmin).astype(np.float32) * wn
    cx = cv2.GaussianBlur(np.cos(a) * m, (0, 0), sig); sx = cv2.GaussianBlur(np.sin(a) * m, (0, 0), sig); n = cv2.GaussianBlur(m, (0, 0), sig)
    th = (0.5 * np.arctan2(sx, cx)) % np.pi; coh = np.hypot(cx, sx) / np.maximum(n, 1e-6); return th.astype(np.float32), coh.astype(np.float32)
# ---------------- [C12] Sec. 3.2.2 ----------------
def bil(A, x, y):
    H_, W_ = A.shape; x = min(max(x, 0.0), W_ - 1.001); y = min(max(y, 0.0), H_ - 1.001); x0 = int(x); y0 = int(y); fx = x - x0; fy = y - y0
    return float((A[y0, x0] * (1 - fx) + A[y0, x0 + 1] * fx) * (1 - fy) + (A[y0 + 1, x0] * (1 - fx) + A[y0 + 1, x0 + 1] * fx) * fy)
def seeds_eq4(wn, it, zone, w_high=0.3, eps=0.2):
    th = THETA[it]; nx, ny = np.cos(th), np.sin(th)          # the across-strand direction = the Gabor u~ axis
    Y, X = np.mgrid[0:wn.shape[0], 0:wn.shape[1]].astype(np.float32)
    a = map_coordinates(wn, [Y + ny, X + nx], order=1, mode="nearest"); b = map_coordinates(wn, [Y - ny, X - nx], order=1, mode="nearest")
    S = (wn > w_high) & ((wn - np.maximum(a, b)) / np.maximum(wn, 1e-6) > eps) & zone   # Eq. (4)
    ys, xs = np.nonzero(S); o = np.argsort(-wn[ys, xs]); return np.c_[xs[o], ys[o]].astype(float)
def recenter(wn, p, d):
    """Fig. 4: tent through w(pL), w(p), w(pR) (+-1 px along the normal) -> shift p to the tent's peak"""
    n = np.array([-d[1], d[0]]); a = bil(wn, *(p - n)); b = bil(wn, *p); c = bil(wn, *(p + n))
    if b >= a and b >= c and b > min(a, c):
        t0 = (c - a) / (2 * (b - a)) if c >= a else (c - a) / (2 * (b - c))
    else: t0 = 1.0 if c > a else -1.0
    return p + float(np.clip(t0, -1, 1)) * n
def trace_dir(wn, it, zone, p0, d0, health0, w_low=0.05, step=0.75, th_max=np.pi / 6, maxlen=900, thd=None, coh=None, dmap=None, sign=0):
    H, W_ = wn.shape; P = [np.array(p0, float)]; D = [np.array(d0, float)]; cert = [True]; occ = [False]; health = health0; status = True   # rule 1
    for i in range(int(maxlen / step)):
        p = P[-1]; xi, yi = int(round(p[0])), int(round(p[1]))
        if not (2 <= xi < W_ - 2 and 2 <= yi < H - 2) or not zone[yi, xi]: break
        wl = bil(wn, *p); t = THETA[it[yi, xi]] + np.pi / 2; v = np.array([np.cos(t), np.sin(t)])
        h = np.mean(D[-4:], 0); h /= np.linalg.norm(h) + 1e-9                                          # heading: last 4 steps (re-centring jitter)
        if v @ h < 0: v = -v                                                                            # smaller bend of +-v(p)
        bend = np.arccos(np.clip(v @ h, -1, 1))
        if wl < w_low: status = False                                                                   # rule 2
        elif bend > th_max: status = False; occ[-1] = True                                             # rule 3 (occluded)
        else: status = True                                                                             # rule 4
        if status: d = v; health = health0
        else:
            # uncertain: keep the curvature of the previous vertices ([C12]); [L13]: follow the diffused orientation if coherent
            if len(D) >= 10:   # mean turn per step over the last 8 steps, applied to the heading (curvature maintained)
                ang = np.unwrap(np.arctan2([q[1] for q in D[-9:]], [q[0] for q in D[-9:]])); a_ = np.arctan2(h[1], h[0]) + np.mean(np.diff(ang)); d = np.array([np.cos(a_), np.sin(a_)])
            else: d = h
            if thd is not None and coh[yi, xi] > 0.6:
                td = thd[yi, xi] + np.pi / 2; vd = np.array([np.cos(td), np.sin(td)]); vd = vd if vd @ h >= 0 else -vd
                if np.arccos(np.clip(vd @ h, -1, 1)) <= th_max: d = vd
            health -= 1
            if occ[-1] or (len(occ) > 1 and occ[-2] and not cert[-1]): occ[-1] = True
            if health <= 0: break
        q = p + step * d
        if status: q = recenter(wn, q, d)                                                              # re-centering correction
        nd = q - p; nd /= np.linalg.norm(nd) + 1e-9
        if dmap is not None and sign != 0:   # HairStep direction: the tipward trace may not turn back toward the root (and vice versa)
            F, cf = dmap
            if cf[yi, xi] > 0.5 and sign * (nd[0] * F[0, yi, xi] + nd[1] * F[1, yi, xi]) < -0.5: break
        P.append(q); D.append(nd); cert.append(status); occ.append(occ[-1] and not status)
    P = np.array(P); cert = np.array(cert); good = np.nonzero(cert)[0]                                   # trim uncertain ends
    if not len(good): return P[:1], cert[:1], np.array(occ)[:1]
    return P[:good[-1] + 1], cert[:good[-1] + 1], np.array(occ)[:good[-1] + 1]
def resample(P, s=1.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if d[-1] < 2: return P
    u = np.arange(0, d[-1] + 1e-6, s); return np.c_[np.interp(u, d, P[:, 0]), np.interp(u, d, P[:, 1])]
def zone_mask(imgf, valid, b, yl):
    """the detector's lash zone (d4c_link.detect), unchanged"""
    xs = np.arange(W, dtype=float); yb = b(xs); YY, XX = np.mgrid[0:imgf.shape[0], 0:imgf.shape[1]]
    dark = cv2.dilate((cv2.GaussianBlur(imgf, (0, 0), 3) < 40).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    sat = cv2.dilate((imgf > 225).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    inval = cv2.dilate((~valid).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return (YY > yl[None] - 330) & (YY < np.maximum(yb, yl)[None] + 170) & ~dark & ~inval & ~sat & (YY < imgf.shape[0] - 4) & (XX > 3) & (XX < W - 4) & (YY > 3)
def detect(img, var, MIN_LEN=18):
    V = VARIANTS[var]; k = V["k"]; b = border531()
    imgf = fill(np.asarray(img, np.float32)); valid = np.isfinite(np.asarray(img, np.float32))
    dg, Bg = clip_bg(imgf); I = (np.log(Bg + 12.0) - np.log(dg + 12.0)).astype(np.float32)            # S1
    yl = lash_line_model(imgf, b); zone = zone_mask(imgf, valid, b, yl)
    it, w = orientation_refined(I, k, V["refine"]); wn = w / np.percentile(w[zone], 99.5)               # S3
    thd, coh = diffuse(it, wn) if V["diffuse"] else (None, None)
    health = 5 if V.get("literal_health") else int(round(V["health_per_k"] * k))                        # S4
    seeds = seeds_eq4(wn, it, zone); avail = np.ones(len(seeds), bool); occmap = np.zeros(wn.shape, bool); out = []
    from scipy.spatial import cKDTree
    tree = cKDTree(seeds) if len(seeds) else None
    xs = np.arange(W, dtype=float)
    for si in range(len(seeds)):
        if not avail[si]: continue
        p0 = seeds[si]; t = THETA[it[int(p0[1]), int(p0[0])]] + np.pi / 2; d0 = np.array([np.cos(t), np.sin(t)])
        dm = directed_field() if V.get("hairstep") else None; sg = 0
        if dm is not None:
            xi, yi = int(p0[0]), int(p0[1]); sg = 1 if (d0[0] * dm[0][0, yi, xi] + d0[1] * dm[0][1, yi, xi]) >= 0 else -1   # +1: d0 is tipward
        A, ca, oa = trace_dir(wn, it, zone, p0, d0, health, thd=thd, coh=coh, dmap=dm, sign=sg); B, cb, ob = trace_dir(wn, it, zone, p0, -d0, health, thd=thd, coh=coh, dmap=dm, sign=-sg)
        P = np.vstack([B[::-1], A[1:]]); occ = np.r_[ob[::-1], oa[1:]]
        for q in P[::2]:                                                                                 # seeds along the curve removed
            for j in tree.query_ball_point(q, 1.5): avail[j] = False
        P = resample(P)
        if len(P) < 3: continue
        arc = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        if arc < MIN_LEN: continue
        d0_ = P[0, 1] - np.interp(P[0, 0], xs, yl); d1_ = P[-1, 1] - np.interp(P[-1, 0], xs, yl)
        if abs(d1_) < abs(d0_): P = P[::-1]; d0_ = d1_
        tg = np.gradient(P, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; wd = DL.profile_vec(imgf, P, tg)
        out.append(dict(P=P, strength=samp(wn, P[:, 0], P[:, 1]) * 10, width=wd[:, 0], dark=wd[:, 1], sigma=np.full(len(P), np.nan), root_dy=float(d0_), arc=arc, occluded_frac=float(np.mean(occ)) if len(occ) else 0.0))
    return out, dict(wn=wn, it=it, thd=thd, coh=coh, zone=zone, yl=yl, I=I)
# ---------------- [L13] Sec. 5 adapted (S5): cross-stack orientation consistency refinement ----------------
def xview_refine(strands_main, ori_maps, a_orient=2e-2, a_strand=1e-4, D=1500.0, T_orient=0.5, step=4):
    """per strand (main geometry): vertices every `step` px move along their normal (one offset each) to minimise
    a_orient * sum_V e_orient (Eq. 4-5, all stacks, O_V = the stack's (diffused) orientation mapped to the main geometry) +
    a_strand * D^2 * curv^2 (Eq. 8-9); returns refined strands and their E_orient per segment-view before / after"""
    from scipy.optimize import least_squares
    res_out = []
    for s in strands_main:
        P = s["P"][::step].copy()
        if len(P) < 4: res_out.append((s, np.nan, np.nan)); continue
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; Nn = np.c_[-T[:, 1], T[:, 0]]
        def resid(o):
            Q = P + o[:, None] * Nn; seg = np.diff(Q, axis=0); L = np.linalg.norm(seg, axis=1) + 1e-9; mid = 0.5 * (Q[1:] + Q[:-1]); r = []
            for (Ox, Oy) in ori_maps:
                ox = samp(Ox, mid[:, 0], mid[:, 1]); oy = samp(Oy, mid[:, 0], mid[:, 1]); on = np.hypot(ox, oy) + 1e-9
                c = (seg[:, 0] * ox + seg[:, 1] * oy) / (L * on); e = np.minimum(1 - c ** 2, T_orient); r.append(np.sqrt(a_orient * e))   # Eq. (4)
            lp, lm = L[1:], L[:-1]; cv = 2 * np.linalg.norm(seg[1:] / lp[:, None] - seg[:-1] / lm[:, None], axis=1) / (lp + lm)          # Eq. (9)
            return np.r_[np.concatenate(r), np.sqrt(a_strand) * D * cv]                                                                  # Eq. (1),(5),(8)
        r0 = resid(np.zeros(len(P))); sol = least_squares(resid, np.zeros(len(P)), method="lm", max_nfev=200)
        nv = len(ori_maps) * (len(P) - 1); e0 = float(np.mean(r0[:nv] ** 2) / a_orient); e1 = float(np.mean(sol.fun[:nv] ** 2) / a_orient)
        Q = P + sol.x[:, None] * Nn; s2 = dict(s); s2["P"] = resample(Q); s2["xview_E_before"] = e0; s2["xview_E_after"] = e1; s2["xview_shift_px_med"] = float(np.median(np.abs(sol.x)))
        res_out.append((s2, e0, e1))
    return res_out
# ---------------- driver: detector consensus + rules unchanged (S6) ----------------
def blocks(): return sorted([f[:-4] for f in os.listdir(CACHE) if f.startswith("blk_") and f.endswith(".npz")], key=lambda s: int(s.split("_")[1]))
def run_blocks(var):
    R = {}
    for nm in blocks():
        cp = f"{OUT}/_cache/{var}_{nm}.pkl"; det = pickle.load(open(f"{CACHE}/d5_det_{nm}_v2.pkl", "rb"))   # detector cache: READ ONLY (U, Sn, yl)
        if os.path.exists(cp): r = pickle.load(open(cp, "rb"))
        else:
            d = np.load(f"{CACHE}/{nm}.npz"); t0 = time.time(); st, info = detect(d["median"], var); U = d["U_to"].astype(np.float32)
            for s in st: s["P_main"] = D5.to_main(s["P"], U)
            o = info["it"]; th = THETA[o] + np.pi / 2
            if info["thd"] is not None: th = np.where(info["wn"] >= 0.2, th, info["thd"] + np.pi / 2)
            r = dict(strands=st, wn=info["wn"].astype(np.float16), ori=np.stack([np.cos(th), np.sin(th)]).astype(np.float16), seconds=time.time() - t0)
            pickle.dump(r, open(cp, "wb"))
        r["Sn"] = det["Sn"].astype(np.float32); r["U"] = det["U"].astype(np.float32); r["yl"] = det["yl"]; r["ncc_to_main"] = det["ncc_to_main"]; r["stretch"] = det["stretch"]; r["frames"] = det["frames"]
        R[nm] = r; print(var, nm, len(r["strands"]), "strands %.0f s" % r.get("seconds", 0), flush=True)
    return R
def per_mm(lashes):
    """d8_finalize.per_mm, copied verbatim (importing d8 would load the detector's pickles at import)"""
    import lash_detect as LD
    xs = np.arange(W, dtype=float); _, A, _ = LD.lash_line(border531(), xs); ok = np.all(np.isfinite(A), 1); x0, x1 = xs[ok].min(), xs[ok].max()
    seg = np.linalg.norm(np.diff(A[ok], axis=0), axis=1); L = float(seg.sum()); cum = np.r_[0, np.cumsum(seg)]
    roots = np.array([s["P"][0][0] for s in lashes]); inr = (roots >= x0) & (roots <= x1)
    thirds = np.interp(np.linspace(0, L, 4), cum, xs[ok]); per3 = [int(((roots >= a) & (roots < b)).sum()) for a, b in zip(thirds[:-1], thirds[1:])]
    return dict(lash_line_mm=round(L, 2), lashes_rooted_in_range=int(inr.sum()), per_mm=round(inr.sum() / L, 2), per_mm_by_third_temporal_to_nasal=[round(n / (L / 3), 2) for n in per3], thirds_x_px=np.round(thirds, 1).tolist())
def consensus_and_rules(R, tag):
    """d5_classify.main + the d8 persistence / globe rules, clip blocks only, no motion test, no raw hour (same for every method)"""
    from d4_detect import profile
    MAIN = D5.MAIN; names = list(R); M = R[MAIN]; d = np.load(f"{CACHE}/{MAIN}.npz"); img = fill(d["median"]); yb = border531()(np.arange(W, dtype=float))
    info = D5.make_info(img, M["yl"], yb); good = [nm for nm in names if R[nm]["ncc_to_main"] >= 0.6]; pool, cl = D5.consensus(R, good, MAIN); reps = []
    for c in cl:
        p = pool[c["rep"]]; s = dict(p["src"]); P = p["P"]; T = D5.tangents(P); xs = np.arange(W, dtype=float)
        d0 = P[0, 1] - np.interp(P[0, 0], xs, M["yl"]); d1 = P[-1, 1] - np.interp(P[-1, 0], xs, M["yl"])
        if abs(d1) < abs(d0): P = P[::-1]; T = -T[::-1]; d0 = d1
        wd = np.array([profile(img, q, t) for q, t in zip(P, T)])
        s.update(P=P, width=wd[:, 0], dark=wd[:, 1], strength=samp(M["Sn"], P[:, 0], P[:, 1]), sigma=np.full(len(P), np.nan), root_dy=float(d0), rep_block=p["block"],
                 support_blocks=sorted({pool[i]["block"] for i in c["members"]}), support_clip=len({pool[i]["block"] for i in c["members"]}))
        s.pop("P_main", None); reps.append(s)
    cls, why, F = D5.classify(reps, info, yb); others = {nm: R[nm] for nm in good if nm != MAIN}; per = D5.persistence(reps, others)
    final = []
    for i, s in enumerate(reps):
        c = cls[i]
        if c in ("rejected", "merged"): final.append(c); continue
        if s["support_clip"] < 3: final.append("rejected"); why[i] = "persistence"; continue
        final.append(c)
    lashes = [s for s, c in zip(reps, final) if c == "lash"]
    foundL = [np.mean(list(per[i][0].values())) for i, c in enumerate(final) if c == "lash"]; ridgeL = [np.mean(list(per[i][1].values())) for i, c in enumerate(final) if c == "lash"]
    from collections import Counter
    res = dict(n_consensus=len(reps), classes=dict(Counter(final)), lash_count=per_mm(lashes), repeat_found_again_mean=round(float(np.mean(foundL)), 3), repeat_ridge_again_mean=round(float(np.mean(ridgeL)), 3),
               support_median=float(np.median([s["support_clip"] for s in lashes])), n_blocks=len(good))
    pickle.dump(dict(reps=reps, cls=final, why=why, F=F, per=per, res=res), open(f"{OUT}/_cache/final_{tag}.pkl", "wb")); print(tag, json.dumps(res), flush=True); return res
def detector_blocks():
    """the detector's own v2 strands for the same clip blocks (cached pickles, read-only): the apples-to-apples baseline"""
    R = {}
    for nm in blocks():
        r = pickle.load(open(f"{CACHE}/d5_det_{nm}_v2.pkl", "rb")); r["Sn"] = r["Sn"].astype(np.float32); r["U"] = r["U"].astype(np.float32); R[nm] = r
    return R
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        var = sys.argv[2]; R = run_blocks(var); consensus_and_rules(R, var)
    elif cmd == "baseline": consensus_and_rules(detector_blocks(), "detector_v2_clip")
