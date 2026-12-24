"""PUPIL_LASHAWARE strands: the lashes that cross the pupil-edge annulus, per frame.

(1) MODEL lashes (BN_070622 LEFT only: the only eye with a lash model).
    Detector v6.1 lashes (88) + the 7 'defocused lash (seen directly)' (LASH_MATCH/detector/BN_f531_lashes.json; Valentin's curated
    file is NOT read, as in the detector's v6). Geometry = clip frame 531 (raw 48686). Placement in another frame = the
    lid-border-registered placement: every strand point moves vertically with the lid border at its own x,
    dy(x) = border_k(x) - border_f531(x) (s90border, the same tracker at both frames, so its biases cancel).
    Depth of each point: the v6.1 bundle depths (LASH_MATCH/fullrec/motionlash_model.npz detector_Q, re-linked on the v6.1
    strands), as camera depth along the Unity-export camera axis (montecarlo_v2/unity_export/scene.json); strands without a
    3D point get the median depth. Width w = w_mm F / z (F 4764.1 px), blur sigma = thin-lens defocus at the chosen optics
    (+) PSF, opacity rho: the shader renderer's image model (sr_lash.LashRenderer.segments), evaluated by la_render.
(2) DATA strands (every eye): thin lines crossing the edge annulus that the model does not contain.
    Candidates: Hessian ridges (sigma 2 px), |lambda1| sigma^2 > 4 grey, anisotropy > 3, >= 40 deg from the local pupil tangent, in
    the upper half (lashes hang from the upper lid), bright over the pupil (lash highlight) or dark over the iris (lash body),
    components >= 15 px; collinear pieces merged (a lash is bright over the pupil and dark over the iris on ONE line);
    a straight centre line by PCA, extended through the annulus (r0 -+ 34 px, at most 40 px past the detected pixels).
    Appearance from perpendicular profiles AWAY from the edge (|r - r0| > 6 px, where the background is flat): line sigma,
    the centre transmission Tc in linear light over the iris (dark lash), the additive highlight over the pupil (kappa0).
    Presence prior p from MOTION (motion is data): the strand's displacement along its normal between this frame and its
    neighbouring analysis frames (NCC of perpendicular profiles, +-10 px) against the lid's displacement there (s90border) and
    the globe's (pupil centre): lid-borne -> lash (p up), globe-borne -> iris texture (p down), lid ~ globe -> uninformative
    (p = 0.5). Position uncertainty dpos = 1.5 px."""
import json, numpy as np, cv2

DET = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector/BN_f531_lashes.json"
QML = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/motionlash_model.npz"
SCENE = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/unity_export/scene.json"
F_PX = 4764.1
F531_RAW = 48686
# optics: (focus mm, aperture mm, PSF px) and the MC v2 single-view look fitted at each (step2/<run>/fit1.json results.model.look)
OPTICS = {
    "measured": dict(focus=81.7, aper=0.50, psf=1.06, src="LASH_MATCH/montecarlo_v2/blur/blur.json (sparkles + lash sections + pupil/lid edges)"),
    "brk_A1.0": dict(focus=73.0, aper=1.0, psf=1.1, src="bracket: montecarlo_v2 step2/aper_1.0"),
    "brk_A3.2": dict(focus=73.0, aper=3.2, psf=1.1, src="bracket: the earlier assumed optics (73 mm / 3.2 mm), montecarlo_v2 step2/aper_3.2"),
}

def _look(name):
    run = {"measured": "measured", "brk_A1.0": "aper_1.0", "brk_A3.2": "aper_3.2"}[name]
    d = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/step2/%s/fit1.json" % run))
    lk = d['results']['model'].get('look', {}); return float(lk.get('w_med', 0.13)), float(lk.get('rho_med', 0.72))

def _cam_depth(Q):
    import re   # scene.json is not strict JSON further down (an unquoted value); read the camera line only
    s = open(SCENE).read(); i = s.index('"camera"')
    pos = np.array(json.loads(re.search(r'"camera": \{"pos": (\[[^\]]+\])', s).group(1)))
    fwd = np.array(json.loads(re.search(r'"forward": (\[[^\]]+\])', s[i:]).group(1))); fwd /= np.linalg.norm(fwd)
    return (Q - pos) @ fwd

_BN = None
def bn_lashes_f531():
    """the f531 lash set: list of dict(id, cls, P (K, 2) full px root->tip, z (K) camera depth mm)"""
    global _BN
    if _BN is not None: return _BN
    d = json.load(open(DET)); z = np.load(QML)
    Q = z['detector_Q']; sid = z['detector_sid']; zc = _cam_depth(Q); zmed = float(np.median(zc))
    out = []
    for key in ("lashes", "lashes_defocused"):
        for l in d.get(key, []):
            if l.get('curated'): continue
            P = np.asarray(l['points_full_px'], float)[::3]
            m = sid == l['id']
            if m.sum() >= 1:   # bundle points are root -> tip in order: map by arc fraction
                zz = zc[m]; fr = np.linspace(0, 1, len(zz)); zp = np.interp(np.linspace(0, 1, len(P)), fr, zz) if len(zz) > 1 else np.full(len(P), zz[0])
            else: zp = np.full(len(P), zmed)
            out.append(dict(id=l['id'], cls=key, P=P, z=zp, has3d=bool(m.sum() >= 1), support=int(l.get('support_clip_blocks', 0))))
    _BN = out; return out

def bn_model_strands(border_k, border_ref, x0, y0, optics="measured", cstar=None, r0=None, keep_r=60.0, weak=True):
    """model strands for one frame, in crop coords. border_*: s90border polynomial (full px) at this frame and at f531.
    Only strands with a point within keep_r of the edge annulus (|r - r0| < 34 + keep_r) are returned.
    weak=True (the secondary variant; Valentin 2026-12-24: the global lash detection is not reliable): only CONFIDENT strands
    (a bundle 3D depth, support in >= 9 of the 18 clip blocks, not 'defocused'), presence prior 0.6, position +-4 px."""
    o = OPTICS[optics]; wmm, rho = _look(optics); out = []
    for L in bn_lashes_f531():
        if weak and not (L['has3d'] and L['support'] >= 9 and L['cls'] == 'lashes'): continue
        P = L['P'].copy()
        if border_k is not None and border_ref is not None and np.all(np.isfinite(border_k)) and np.all(np.isfinite(border_ref)):
            P[:, 1] += np.polyval(border_k, P[:, 0]) - np.polyval(border_ref, P[:, 0])
        P = P - [x0, y0]
        if cstar is not None:
            r = np.hypot(P[:, 0] - cstar[0], P[:, 1] - cstar[1])
            if np.min(np.abs(r - r0_at(cstar, np.broadcast_to(r0, (360,)), P[:, 0], P[:, 1]))) > 34 + keep_r: continue
        z = L['z']; w = wmm * F_PX / z
        sd = o['aper'] * F_PX * np.abs(z - o['focus']) / (z * o['focus']) / 4.0; s = np.sqrt(sd ** 2 + o['psf'] ** 2)
        out.append(dict(P=P, w=w, s=s, rho=rho, kind='model', kappa0=0.0, kappa_sd=4.0, p=0.6 if weak else 0.9, dpos=4.0 if weak else 3.0, id=L['id'], cls=L['cls']))
    return out

# ----------------------------------------------------------------------------------------------------- data-driven strands
def _hessian_lines(g):
    gs = cv2.GaussianBlur(g, (0, 0), 2.0)
    Ixx = cv2.Sobel(gs, cv2.CV_32F, 2, 0, ksize=3); Iyy = cv2.Sobel(gs, cv2.CV_32F, 0, 2, ksize=3); Ixy = cv2.Sobel(gs, cv2.CV_32F, 1, 1, ksize=3)
    tr = (Ixx + Iyy) / 2; dt = np.sqrt(((Ixx - Iyy) / 2) ** 2 + Ixy ** 2); l1 = tr + dt; l2 = tr - dt
    big = np.where(np.abs(l1) > np.abs(l2), l1, l2); small = np.where(np.abs(l1) > np.abs(l2), l2, l1)
    ang_n = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy); ang_big = np.where(np.abs(l1) > np.abs(l2), ang_n, ang_n + np.pi / 2)
    return big, small, ang_big + np.pi / 2

def r0_at(cstar, rho0, X, Y):
    th = np.degrees(np.arctan2(Y - cstar[1], X - cstar[0])) % 360; j = np.clip((th - 0.5).astype(int), 0, 359)
    return rho0[j]

SECTOR = (200.0, 340.0)   # crossing angle (image coords, 270 = up): lashes hang from the UPPER lid
MIN_CROSS_DEG = 40.0      # the fitted strand must cross the local edge tangent at >= this angle (v2, 2026-12-24)
GLINT_CLEAR = 20          # px: no candidate pixel within this distance of a saturated glint (v2)

LIDBAND_DEG, LIDBAND_PX = 15.0, 60.0   # v3: a strand this parallel to the lid border and this close below it is the lid-lip band edge

def detect(gray, cstar, rho0, pi_static, border_crop_y=None, ann=34.0, ann_det=15.0, speck=None, border=None, x0=0, y0=0):
    """data strands of one frame (crop coords). pi_static: the lid / glint occluder map (pixels there are not lash evidence).
    v2 (after the production eye check: glint-side ridges at 0/180 deg and speck rows parallel to the edge were taken as strands):
    candidates must lie in the upper-lid sector, clear of saturated glints by GLINT_CLEAR px and off bright specks; the fitted
    strand must cross the edge in SECTOR at >= MIN_CROSS_DEG to the tangent.
    v3 (production eye check, DB LEFT / CL LEFT): no candidate within 15 px of the black picture padding; a strand within
    LIDBAND_DEG of the lid border's direction and within LIDBAND_PX below it is the lid-lip band edge, not a lash."""
    g = gray.astype(np.float32); H, W = g.shape; ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.hypot(xs - cstar[0], ys - cstar[1]); R0 = r0_at(cstar, rho0, xs, ys)
    big, small, ang_line = _hessian_lines(g)
    tang = np.arctan2(ys - cstar[1], xs - cstar[0]) + np.pi / 2
    dang = np.abs(((ang_line - tang) + np.pi / 2) % np.pi - np.pi / 2)
    line = (np.abs(big) > 4.0) & (np.abs(big) > 3 * np.abs(small)) & (dang > np.radians(40))
    th_ = np.degrees(np.arctan2(ys - cstar[1], xs - cstar[0])) % 360
    band = np.abs(rr - R0) < ann_det + 3; upper = (th_ > SECTOR[0] - 10) & (th_ < SECTOR[1] + 10); free = pi_static < 0.5
    sat = cv2.dilate((gray > 200).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GLINT_CLEAR + 1, 2 * GLINT_CLEAR + 1))) > 0
    free &= ~sat
    free &= ~(cv2.dilate((gray < 4).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)   # v3: picture padding
    if speck is not None:   # compact bright specks only (elongated top-hat responses are lash highlights, not specks)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats((speck > 0.5).astype(np.uint8), 8); comp = np.zeros(n_, bool)
        for i in range(1, n_):
            yy, xx = np.nonzero(lab_ == i)
            if len(xx) < 3: comp[i] = True; continue
            ev = np.linalg.eigvalsh(np.cov(np.c_[xx, yy].T) + 1e-6 * np.eye(2)); comp[i] = np.sqrt(ev[1] / ev[0]) < 2.5
        free &= ~(cv2.dilate(comp[lab_].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    inside = rr < R0 - 3
    # over the dark pupil: bright OR dark thin bands; over the iris: dark bands (the lash body)
    cand = line & band & upper & free & (inside | ((big > 0) & ~inside))
    lab_img = cv2.dilate(cand.astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(lab_img, 8)
    pieces = []
    for i in range(1, n):
        m = (lab == i) & cand; npx = int(m.sum())
        if npx < 10: continue
        py, px = np.nonzero(m); wgt = np.abs(big[py, px]); c = np.array([np.average(px, weights=wgt), np.average(py, weights=wgt)])
        X = np.c_[px - c[0], py - c[1]]; ev, evec = np.linalg.eigh((X * wgt[:, None]).T @ X / wgt.sum()); d = evec[:, 1]
        t = X @ d; L = t.max() - t.min(); wid = 2 * np.sqrt(max(ev[0], 1e-6))
        if L < 15 or L < 3 * wid: continue
        pieces.append(dict(c=c, d=d, t0=t.min(), t1=t.max(), px=px, py=py, w=wgt))
    # merge collinear pieces (one lash: bright over the pupil, dark over the iris)
    used = [False] * len(pieces); strands = []
    for i, a in enumerate(pieces):
        if used[i]: continue
        grp = [a]; used[i] = True
        for j in range(i + 1, len(pieces)):
            if used[j]: continue
            b = pieces[j]
            if abs(abs(a['d'] @ b['d']) - 1) > 1 - np.cos(np.radians(15)): continue
            off = b['c'] - a['c']; perp = abs(off @ np.array([-a['d'][1], a['d'][0]]))
            tb = off @ a['d']; gap = max(0, max(a['t0'], tb + min(b['t0'], -b['t1'])) - min(a['t1'], tb + max(b['t1'], -b['t0'])))
            if perp < 3.0 and gap < 30: grp.append(b); used[j] = True
        px = np.concatenate([p['px'] for p in grp]); py = np.concatenate([p['py'] for p in grp]); wgt = np.concatenate([p['w'] for p in grp])
        c = np.array([np.average(px, weights=wgt), np.average(py, weights=wgt)]); X = np.c_[px - c[0], py - c[1]]
        ev, evec = np.linalg.eigh((X * wgt[:, None]).T @ X / wgt.sum()); d = evec[:, 1]; t = X @ d
        strands.append(dict(c=c, d=d, t0=float(t.min()), t1=float(t.max()), npx=int(len(px))))
    out = []
    for s_ in strands:
        # extend through the annulus (at most 40 px past the detected pixels)
        ts = np.arange(s_['t0'] - 40, s_['t1'] + 40.01, 1.0); P = s_['c'][None] + ts[:, None] * s_['d'][None]
        rP = np.hypot(P[:, 0] - cstar[0], P[:, 1] - cstar[1]); R0P = r0_at(cstar, rho0, P[:, 0], P[:, 1])
        inn = (np.abs(rP - R0P) < ann + 4) & (P[:, 0] > 2) & (P[:, 0] < W - 3) & (P[:, 1] > 2) & (P[:, 1] < H - 3)
        if inn.sum() < 8: continue
        k = np.where(inn)[0]; P = P[k.min():k.max() + 1]
        if np.min(np.abs(rP[k] - R0P[k])) > 6: continue        # it must actually cross (or touch) the edge
        jx = k[np.argmin(np.abs(rP[k] - R0P[k]))]; thx = np.arctan2(P[jx, 1] - cstar[1], P[jx, 0] - cstar[0])
        if not (SECTOR[0] <= np.degrees(thx) % 360 <= SECTOR[1]): continue
        tg = np.array([-np.sin(thx), np.cos(thx)])
        if np.degrees(np.arccos(min(1.0, abs(float(s_['d'] @ tg))))) < MIN_CROSS_DEG: continue
        if border is not None and np.all(np.isfinite(border)):    # v3: the lid-lip band edge
            xm = s_['c'][0] + x0; by = np.polyval(border, xm) - y0; slope = np.polyval(np.polyder(border), xm)
            bd = np.array([1.0, slope]) / np.hypot(1.0, slope)
            if np.degrees(np.arccos(min(1.0, abs(float(s_['d'] @ bd))))) < LIDBAND_DEG and -10 < s_['c'][1] - by < LIDBAND_PX: continue
        ap = appearance(g, P, s_['d'], cstar, rho0)
        if ap is None: continue
        out.append(dict(P=P[::4] if len(P) > 8 else P, w=None, s=np.full(len(P[::4] if len(P) > 8 else P), ap['sigma']), Tc=ap['Tc'],
                        kappa0=ap['kappa0'], kappa_sd=max(4.0, 0.5 * abs(ap['kappa0'])), p=0.5, dpos=1.5, kind='data',
                        d=s_['d'], c=s_['c'], npx=s_['npx'], n_iris=ap['n_iris'], n_pupil=ap['n_pupil'], contrast=ap['contrast']))
    return out

def appearance(g, P, d, cstar, rho0, step=2):
    """per-strand line sigma, centre transmission over the iris (linear light) and additive highlight over the pupil,
    from perpendicular profiles away from the edge"""
    n = np.array([-d[1], d[0]]); u = np.arange(-10, 10.01, 0.5); Q = P[::step]
    rQ = np.hypot(Q[:, 0] - cstar[0], Q[:, 1] - cstar[1]); R0 = r0_at(cstar, rho0, Q[:, 0], Q[:, 1]); dz = rQ - R0
    X = (Q[:, 0:1] + u[None] * n[0]).astype(np.float32); Y = (Q[:, 1:2] + u[None] * n[1]).astype(np.float32)
    prof = cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    best = None
    for sg in (1.0, 1.5, 2.0, 2.5, 3.5):
        G_ = np.exp(-0.5 * (u / sg) ** 2); A = np.c_[np.ones_like(u), u, G_]
        res = []
        for i in range(len(Q)):
            y = prof[i]
            if not np.all(np.isfinite(y)) or abs(dz[i]) < 6: res.append(None); continue
            co, rs, *_ = np.linalg.lstsq(A, y, rcond=None); res.append((co, float(np.sum((A @ co - y) ** 2))))
        tot = sum(r[1] for r in res if r is not None)
        if best is None or tot < best[0]: best = (tot, sg, res)
    if best is None: return None
    _, sg, res = best; Tc = []; kp = []; con = []
    for i, r in enumerate(res):
        if r is None: continue
        a0, a1, A_ = r[0]; con.append(A_)
        if dz[i] > 6 and A_ < 0 and a0 - 14 > 10:            # dark over the iris: multiplicative
            Tc.append(np.clip((max(a0 + A_ - 14, 0.5) / (a0 - 14)) ** (1 / 0.45), 0.05, 1.0))
        if dz[i] < -6 and A_ > 0: kp.append(A_)               # bright over the pupil: additive
    if not con: return None
    return dict(sigma=sg, Tc=float(np.median(Tc)) if Tc else 1.0, kappa0=float(np.median(kp)) if kp else 0.0, n_iris=len(Tc), n_pupil=len(kp),
                contrast=float(np.median(con)))

def _profiles(g, P, nrm, shift):
    u = np.arange(-6, 6.01, 0.5); X = (P[:, 0:1] + (u[None] + shift) * nrm[0]).astype(np.float32); Y = (P[:, 1:2] + (u[None] + shift) * nrm[1]).astype(np.float32)
    return cv2.remap(g.astype(np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)

def _shift(a, b):
    """displacement of patch b relative to a (phase correlation, Hann window); response as a quality"""
    a = a.astype(np.float32); b = b.astype(np.float32)
    if a.shape[0] < 16 or a.shape[1] < 16: return None, 0.0
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a - a.mean(), b - b.mean(), win)
    return np.array([dx, dy]), float(resp)

def motions(g_k, g_j, cstar, rref, border_k, x0, y0, xs_c):
    """lid and globe displacement from frame k to frame j MEASURED IN THE IMAGE (the 5-Hz s90border track is too noisy for
    this: its interpolated border moved 4.5 px on WT frames where the lid and the lash did not move):
    lid = a lid-skin patch above the border around the strand's x; globe = a lower-iris / lower-pupil-edge patch."""
    H, W = g_k.shape; out = {}
    if border_k is not None and np.all(np.isfinite(border_k)):
        by = int(np.polyval(border_k, xs_c + x0) - y0); ya, yb = max(0, by - 90), max(0, by - 8)
        xa, xb = int(max(0, xs_c - 120)), int(min(W, xs_c + 120))
        out['lid'] = _shift(g_k[ya:yb, xa:xb], g_j[ya:yb, xa:xb]) if yb - ya >= 24 else (None, 0.0)
    else: out['lid'] = (None, 0.0)
    ya, yb = int(cstar[1] + 0.4 * rref), int(min(H, cstar[1] + rref + 40)); xa, xb = int(max(0, cstar[0] - 0.7 * rref)), int(min(W, cstar[0] + 0.7 * rref))
    out['globe'] = _shift(g_k[ya:yb, xa:xb], g_j[ya:yb, xa:xb])
    return out

def presence(st, g_k, nbrs, cstar_k, rho0, border_k, x0, y0=0, sd_px=1.0):
    """motion evidence -> prior probability of a lash. nbrs: list of gray_j (neighbouring analysis frames).
    The strand's own displacement along its normal (NCC of perpendicular profiles, its part away from the edge) is compared
    with the lid's and the globe's displacement there, both measured in the image. Returns p and the measurements."""
    P = np.asarray(st['P'], float); d = st['d']; nrm = np.array([-d[1], d[0]])
    rP = np.hypot(P[:, 0] - cstar_k[0], P[:, 1] - cstar_k[1]); R0 = r0_at(cstar_k, rho0, P[:, 0], P[:, 1]); Pa = P[np.abs(rP - R0) > 6]
    if len(Pa) < 3: Pa = P
    ref = _profiles(g_k, Pa, nrm, 0.0); logl = 0.0; info = []; rref = float(np.median(rho0))
    for g_j in nbrs:
        sh = np.arange(-10, 10.01, 0.25); best = (-2, 0)
        for s in sh:
            pr = _profiles(g_j, Pa, nrm, s); m = np.isfinite(pr) & np.isfinite(ref)
            if m.sum() < 20: continue
            a = ref[m] - ref[m].mean(); b = pr[m] - pr[m].mean(); ncc = float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-9))
            if ncc > best[0]: best = (ncc, s)
        mo = motions(g_k, g_j, cstar_k, rref, border_k, x0, y0, float(Pa[:, 0].mean()))
        (vl, ql), (vg, qg) = mo['lid'], mo['globe']
        d_lid = float(vl @ nrm) if vl is not None and ql > 0.05 else np.nan
        d_g = float(vg @ nrm) if vg is not None and qg > 0.05 else np.nan
        rec = dict(ncc=best[0], d=float(best[1]), d_lid=d_lid, d_globe=d_g, q_lid=ql, q_globe=qg)
        if best[0] < 0.5 or not np.isfinite(d_lid) or not np.isfinite(d_g) or abs(d_lid - d_g) < 1.0:
            rec['inf'] = 0.0                                    # no relative motion (or not found): uninformative
        else:
            rec['inf'] = float(-0.5 * ((best[1] - d_lid) / sd_px) ** 2 + 0.5 * ((best[1] - d_g) / sd_px) ** 2); logl += rec['inf']
        info.append(rec)
    p = 1.0 / (1.0 + np.exp(-np.clip(logl, -30, 30)))
    return float(np.clip(p, 0.05, 0.95)), info
