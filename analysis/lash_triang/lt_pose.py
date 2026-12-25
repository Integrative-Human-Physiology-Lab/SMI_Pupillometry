"""Lid pose per frame from the VISIBLE MARGIN (model-based edge alignment; CPU, numpy + scipy).

Why: step 1 showed that the montecarlo v1 view poses (fitted by correlating the f531 detector strands, mc_pose) put the f531 lid
margin 25-125 px off the visible margin (REVIEW/S1_geometry_*_v1pose.png). A lash triangulation through those poses cannot work.

Model (physical: the posterior lid margin slides ON the globe, so the lid moves by rotations about the globe centre):
   X = Rx(c0 + c1 u + c2 u^2) Rz(roll) Ry(yaw) Rx(a_r) X_lid,   u = (full column - cx) / 400    (lt_common.to_view, slide = 0)
   camera = geom_bn camera moved by the eye translation eyeT of the frame (fullrec fr_pose: limbus v6 + glints where calibrated;
   otherwise the f531 value, flagged 'eyeT_src').
   Rotations about the globe centre keep the margin on the sclera sphere, which removes the a_r <-> vertical-slide trade-off
   the closure agent and v1 met (a slide moves the margin off the globe).
Data term: the margin edge as seen = bright lid margin above -> dark band below (the band is the lid-lip shadow, minimum ~8 px
below the border: band_physics). E(x, y) = mean(I[y-7..y-1]) - mean(I[y+1..y+7]) on the frame smoothed sigma 3 px along x,
1 px across; glints / sparkle replaced by the local median; clipped to [0, 30] grey (robust). Objective = mean E along the
projected margin (picture x 40..1410) + weak priors (yaw sd 4 deg, c1 / c2 sd 3 deg, roll sd 6 deg).
Search: grid a_r -40..+12 deg (0.5) x roll -8..8 (2), then Powell on (a_r, roll, yaw, c1, c2).
Check (lt1_geometry): per column the nearest local maximum of E within +-12 px of the projected margin; the fit uses the
CENTRAL 70 % of the visible margin only, the outer 15 % at each end are HELD OUT."""
import os, json, numpy as np, cv2, importlib.util as iu
from scipy.optimize import minimize
import lt_common as C
PRIOR_W = 0.5; BEND_SD = 3.0; TWO_EDGE = False
PD = C.OUT + os.environ.get("LT_POSE_DIR", "poses/"); os.makedirs(PD, exist_ok=True)
_FP = None
def eye_T(g):
    """eye translation of frame g (fullrec fr_pose); falls back to the f531 value when only the pupil fallback is available (it is
    corrupted by the lid over the pupil in lowered-lid frames: e.g. T 9 mm at 31130)"""
    global _FP
    if _FP is None:
        import sys; sys.path.insert(0, C.LM + "fullrec/code"); sys.path.insert(0, C.LM + "depth/code")
        sp = iu.spec_from_file_location("fr_pose", C.LM + "fullrec/code/fr_pose.py"); _FP = iu.module_from_spec(sp); sp.loader.exec_module(_FP)
    r = _FP.pose(g, C.raw_frame(g))
    if r.get("src") == "limbus": return np.asarray(r["T"], float), "limbus+glints (fullrec fr_pose)"
    return np.array([-6.92017054e-03, -8.47441651e-05, 0.0]), f"f531 value (fr_pose gave '{r.get('src')}' only)"

_MC = None
def margin_model():
    """smooth margin + root curves in the f531 lid frame: the lifted f531 border (posterior margin) and border + 1.36 mm along the
    globe normal (roots), each smoothed as y(x), z(x) cubic in eye x (mc_geom.RootLine's smoothing; the raw lift has kinks where
    the normal switches between cornea and sclera)"""
    global _MC
    if _MC is None:
        X, Pb, Pr = C.margin_curve(); out = []
        for P in (Pb, Pr):
            x = P[:, 0]; V = np.vander(x, 4); cy = np.linalg.lstsq(V, P[:, 1], rcond=None)[0]; cz = np.linalg.lstsq(V, P[:, 2], rcond=None)[0]
            xs = np.linspace(x.min(), x.max(), 400); out.append(np.stack([xs, np.polyval(cy, xs), np.polyval(cz, xs)], -1))
        _MC = tuple(out)
    return _MC

def edge_map(im):
    g = np.clip(im, 0, 255).astype(np.uint8)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    sp = cv2.dilate(((th > 18) | (g > 230)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    f = im.astype(np.float32).copy(); f[sp] = cv2.medianBlur(g, 11)[sp]
    sm = cv2.GaussianBlur(f, (0, 0), sigmaX=3, sigmaY=1.0); c = np.vstack([np.zeros((1, C.W), np.float32), np.cumsum(sm, 0)])
    y = np.arange(C.H); lo1 = np.clip(y - 7, 0, C.H); hi1 = np.clip(y, 0, C.H); lo2 = np.clip(y + 1, 0, C.H); hi2 = np.clip(y + 8, 0, C.H)
    A = (c[hi1] - c[lo1]) / np.maximum(hi1 - lo1, 1)[:, None]; B = (c[hi2] - c[lo2]) / np.maximum(hi2 - lo2, 1)[:, None]
    return np.clip(A - B, 0, 30).astype(np.float32)

def sample(E, q):
    x = np.clip(q[:, 0], 0, C.W - 1.001); y = np.clip(q[:, 1], 0, C.H - 1.001); x0 = x.astype(int); y0 = y.astype(int); ax = x - x0; ay = y - y0
    v = E[y0, x0] * (1 - ax) * (1 - ay) + E[y0, x0 + 1] * ax * (1 - ay) + E[y0 + 1, x0] * (1 - ax) * ay + E[y0 + 1, x0 + 1] * ax * ay
    ok = (q[:, 0] > 40) & (q[:, 0] < C.W - 40) & (q[:, 1] > 2) & (q[:, 1] < C.H - 10)
    return v, ok

def view_of(p, eyeT, cx):
    a_r, roll, yaw, c1, c2 = p
    return dict(rig=np.array([a_r, 0, 0, 0, yaw, roll], float), prof=np.array([[0.0, c1, c2]]), sw=np.array([1.0]), eyeT=eyeT, cx=cx)

def fit(g, use_frac=(0.15, 0.85), init=None, a_grid=np.arange(-40, 12.01, 0.5)):
    im = C.frame(g); E = edge_map(im); Pm, Pr = margin_model(); eyeT, esrc = eye_T(g); cx = 801.18
    n = len(Pm)
    def visible_range(p):
        q, _ = C.project(Pm, view_of(p, eyeT, cx)); _, ok = sample(E, q); idx = np.where(ok)[0]
        return (idx.min(), idx.max()) if len(idx) > 20 else (0, n - 1)
    def obj(p, sel):
        vw = view_of(p, eyeT, cx); q, _ = C.project(Pm[sel], vw); v, ok = sample(E, q)
        if ok.sum() < 20: return 1e3
        a_r, roll, yaw, c1, c2 = p; data = -v[ok].mean()
        if TWO_EDGE:                             # the ANTERIOR lid edge (skin -> lash line) must sit on the ROOT curve as well
            qr, _ = C.project(Pr[sel], vw); vr, okr = sample(E, qr); data = data - (vr[okr].mean() if okr.sum() >= 20 else 0.0)
        return data + PRIOR_W * ((yaw / 4) ** 2 + (c1 / BEND_SD) ** 2 + (c2 / BEND_SD) ** 2 + (roll / 6) ** 2)
    best = None; allsel = np.arange(n)
    grid = [(a, r) for a in a_grid for r in np.arange(-8, 8.01, 2)] if init is None else [(init[0], init[1])]
    for a, r in grid:
        p = np.array([a, r, 0, 0, 0.]); L = obj(p, allsel)
        if best is None or L < best[0]: best = (L, p)
    p0 = best[1]
    for it in range(2):                          # fit columns: central part of the margin visible under the current pose
        i0, i1 = visible_range(p0); L = i1 - i0; sel = np.arange(int(i0 + use_frac[0] * L), int(i0 + use_frac[1] * L) + 1)
        r = minimize(obj, p0, args=(sel,), method="Powell", options=dict(xtol=1e-3, ftol=1e-4, maxiter=4000)); p0 = r.x
    i0, i1 = visible_range(p0); L = i1 - i0; fit_sel = np.arange(int(i0 + use_frac[0] * L), int(i0 + use_frac[1] * L) + 1)
    out = dict(g=int(g), a_r=float(p0[0]), roll=float(p0[1]), yaw=float(p0[2]), c1=float(p0[3]), c2=float(p0[4]), eyeT=eyeT.tolist(), eyeT_src=esrc, cx=cx,
               edge_mean_fit=float(-obj(p0, fit_sel)), fit_index_range=[int(fit_sel[0]), int(fit_sel[-1])], visible_index_range=[int(i0), int(i1)],
               model="Rx(c1 u + c2 u^2) Rz(roll) Ry(yaw) Rx(a_r), no slide; eyeT camera shift")
    json.dump(out, open(PD + f"pose_g{g}.json", "w"), indent=1)
    return out

def load(g):
    p = PD + f"pose_g{g}.json"
    if not os.path.exists(p): return None
    d = json.load(open(p)); C.INPUTS[p] = C.md5(p, log=False); return d

def view(d):
    """lt_common view dict from a fitted pose"""
    v = view_of([d["a_r"], d["roll"], d["yaw"], d["c1"], d["c2"]], np.asarray(d["eyeT"], float), d["cx"]); v["name"] = f"g{d['g']}"; v["g"] = d["g"]; return v

def peak_offsets(E, q, half=12, thr=3.0):
    """per projected margin point: offset (px) to the nearest local maximum of E along its column within +-half (nan if none > thr)"""
    off = np.full(len(q), np.nan)
    for i, (x, y) in enumerate(q):
        xi = int(round(x)); yi = int(round(y))
        if not (2 <= xi < C.W - 2 and half + 1 <= yi < C.H - half - 1): continue
        col = E[yi - half - 1:yi + half + 2, xi]; ys = np.arange(-half - 1, half + 2)
        m = (col[1:-1] > col[:-2]) & (col[1:-1] >= col[2:]) & (col[1:-1] > thr)
        if m.any():
            cand = ys[1:-1][m] + (y - yi) * 0; k = np.argmin(np.abs(cand - (y - yi))); off[i] = cand[k] - (y - yi)
    return off

def segment_offsets(E, q, nseg=8, half=25):
    """matched-filter check of a projected margin q (N, 2): the visible margin is an edge PARALLEL to the curve, lashes cross it
    obliquely. Per segment (nseg equal pieces of the in-picture part), the mean edge strength along the curve shifted by d px along
    its normal, d = -half..half; the segment's offset = the d of the peak (parabolic sub-px), contrast = peak - median of profile.
    Returns list of dict(i0, i1, x_mid, offset_px, contrast, profile)."""
    _, ok = sample(E, q); idx = np.where(ok)[0]
    if len(idx) < 40: return []
    tg = np.gradient(q, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    nr = np.where(nr[:, 1:2] < 0, -nr, nr)                                 # normal pointing DOWN (+y)
    out = []; edges = np.linspace(idx.min(), idx.max(), nseg + 1).astype(int); ds = np.arange(-half, half + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        sel = np.arange(a, b + 1); prof = []
        for d in ds:
            v, okk = sample(E, q[sel] + d * nr[sel]); prof.append(v[okk].mean() if okk.sum() > 5 else np.nan)
        prof = np.array(prof)
        if not np.isfinite(prof).any(): continue
        k = int(np.nanargmax(prof)); off = float(ds[k])
        if 0 < k < len(ds) - 1 and np.all(np.isfinite(prof[k - 1:k + 2])):
            y0, y1, y2 = prof[k - 1:k + 2]; den = y0 - 2 * y1 + y2; off += 0.5 * (y0 - y2) / den if den < 0 else 0
        out.append(dict(i0=int(a), i1=int(b), x_mid=float(q[(a + b) // 2, 0]), offset_px=round(off, 2), contrast=round(float(prof[k] - np.nanmedian(prof)), 2), profile=np.round(prof, 2).tolist()))
    return out
