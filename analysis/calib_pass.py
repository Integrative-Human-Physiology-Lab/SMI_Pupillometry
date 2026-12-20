"""
calib_pass.py -- per-recording CALIBRATION PASS (run once per video, cached).

One forward, sequential decode of the whole video (cv2 seeking is unreliable on the Cloner H.264, so we
never seek). Builds what is FIXED for a recording and that per-frame analysis relies on:

  1. Blink features per frame -> blink EVENTS (full / partial), independent of the pupil detector:
       - eye-region brightness: a closed lid is bright skin in NIR (BN: ~54 -> ~100)
       - dark (pupil) area fraction: collapses when the lid covers the pupil
     Detector2D confidence is NOT used: it gives confident fake pupils on near-closed lids and conf 0 on
     open eyes. A blink is a TRANSIENT dip that recovers; a pupil constriction (light reflex) is a
     sustained step, so a candidate must return to its pre-event level (rejects light responses).
  2. Dead / hot pixel map from whole-recording per-pixel statistics: eye motion decorrelates the scene,
     so a sensor defect is a persistent offset from the local median; in H.264 it is a small smeared,
     flickering BLOB (see defect_blobs). Replaces the 40-frame, SEEK-based detect_stuck_pixels.

Usage:  python calib_pass.py <video> <out.npz> [progress.json]
Output npz: bright, dark (per frame), base_bright, base_dark, blink (per frame: 0 open, 1 partial,
2 full), events (start, end, kind), pix_mean_dev, pix_std, hot, dead, warm, n_pix_frames, fps.
"""
import sys, os, json, time, cv2, numpy as np
from scipy.ndimage import median_filter

PIX_STEP = 3            # pixel statistics on every 3rd frame (thousands of frames is plenty)
DARK_T = 40             # quarter-scale grey level counted as "pupil dark"
PAD = 3                 # frames added before/after each blink (the lid moves before/after the flagged span)

def _roi(g4):
    """Central eye region at quarter scale (the eye fills the frame in these recordings)."""
    h, w = g4.shape
    return g4[int(0.12*h):int(0.88*h), int(0.15*w):int(0.85*w)]

def blink_events(bright, dark, fps=30.0):
    """Blink frames from brightness + dark-area, with partial blinks as their own class.
    Returns (per-frame label 0/1/2, events [(start, end, kind)], baselines)."""
    n = len(bright); w = int(round(2.0*fps)) | 1                       # 2 s running-median baseline
    bb = median_filter(bright, size=w, mode='nearest'); db = median_filter(dark, size=w, mode='nearest')
    mad = 1.4826*np.median(np.abs(bright-bb)) + 1e-6
    full = ((bright-bb) > 6*mad+3) | (dark < 0.5*db)
    part = (dark < 0.85*db) & ~full
    cand = full | part
    # contiguous candidates, merge gaps <= 2 frames
    ev = []; k = 0
    while k < n:
        if cand[k]:
            j = k
            while j+1 < n and (cand[j+1] or (j+2 < n and cand[j+2]) or (j+3 < n and cand[j+3])): j += 1
            while not cand[j]: j -= 1
            ev.append([k, j]); k = j+1
        else: k += 1
    lab = np.zeros(n, np.uint8); out = []
    rec = int(round(1.0*fps))                                         # must recover within ~1 s
    for a, b in ev:
        isfull = bool(full[a:b+1].any())
        if not isfull:
            if b-a+1 < 2: continue                                    # 1-frame partial dips = noise
            pre = np.median(dark[max(0, a-8):max(1, a-2)]) if a > 2 else db[a]
            post = dark[min(n-1, b+2):min(n, b+rec)]
            if post.size == 0 or post.max() < 0.9*pre: continue      # no recovery = step (constriction)
        s, e = max(0, a-PAD), min(n-1, b+PAD)
        lab[s:e+1] = np.maximum(lab[s:e+1], 2 if isfull else 1)
        out.append((s, e, 2 if isfull else 1))
    return lab, np.array(out, int).reshape(-1, 3), bb, db

def stuck_pixels(mean_dev, std, n):
    """First-version classification (kept for the cache format): hot/dead = offset AND ~no variation."""
    stuck = std < 4.0
    hot = np.argwhere(stuck & (mean_dev > 20)); dead = np.argwhere(stuck & (mean_dev < -20))
    warm = np.argwhere(~stuck & (np.abs(mean_dev) > 15) & (std < 3*np.abs(mean_dev)))
    return hot, dead, warm

def defect_blobs(mean_dev, std, thr=15.0, border=6):
    """Sensor defects as BLOBS. In the H.264 video a defective pixel is smeared into a small blob and
    flickers with compression noise, so 'stuck = zero variance' misses them (v1 classified all BN defects
    as 'warm'). A defect = pixels whose mean offset from their local median over the whole recording is
    large (|mean_dev| > thr) and persistent (std < 3|mean_dev|), grouped into connected blobs; the sign of
    the blob's peak gives hot/dead. The edges of the black side bars (constant-black columns) are excluded.
    Returns hot_yx, dead_yx (all blob pixels, for repair) and a list of blobs (cy, cx, n_px, peak_dev)."""
    md = np.asarray(mean_dev, np.float32); sd = np.asarray(std, np.float32)
    cand = (np.abs(md) > thr) & (sd < 3*np.abs(md))
    blackcol = np.median(sd, axis=0) < 1.0                       # constant-black side bars
    bad = np.zeros_like(blackcol)
    for x in np.where(blackcol)[0]: bad[max(0, x-border):x+border+1] = True
    cand[:, bad] = False; cand[:border, :] = cand[-border:, :] = False; cand[:, :border] = cand[:, -border:] = False
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    hot = []; dead = []; blobs = []
    for k in range(1, nlab):
        ys, xs = np.where(lab == k); pk = md[ys, xs][np.argmax(np.abs(md[ys, xs]))]
        blobs.append((float(cent[k][1]), float(cent[k][0]), int(len(ys)), float(pk)))
        (hot if pk > 0 else dead).extend(zip(ys, xs))
    return np.array(hot, int).reshape(-1, 2), np.array(dead, int).reshape(-1, 2), blobs

# ---------------- calibrated LIMBUS (eye model, built across the video) ----------------
# The camera was focused on the pupil, so the limbus is soft and per-frame fits are noisy (BN 2400-5000:
# per-frame fixed-R centre scattered +-23 px x / +-85 px y). It is RIGID, though: register frames on the outer
# iris (= eye-movement track), average the aligned frames of a stable segment, fit the limbus ONCE on the
# average from the SIDE arcs only (the lower arc catches the lower lid). Two interleaved halves of BN
# 2400-5000 then agree within 0.5 px (x) / 2.3 px (y), R 390.3 vs 390.6. Each frame's limbus = segment fit +
# that frame's eye shift. A new segment starts when registration fails for a sustained stretch.
#
# v5 (2026-12-18): the registration is now on the IRIS TEXTURE (crypts/striations), not on blurred intensity.
# The v4 mask was two SIDE bands (rows cut above/below), blurred: their main feature, the side limbus edge,
# is near-VERTICAL, so it fixes x but barely constrains y (aperture problem) and y drifted: BN 2400-3000 was
# wrong by up to 22 px in y (red/cyan overlay of frames 4695/2850: the
# v4 alignment doubles the pupil and glints vertically, the texture alignment leaves only the even dilation
# ring). Now: high-pass texture, mask = the iris INSIDE the limbus (0.72-0.97 R, outer band: stretches
# least with dilation), upper-lid sector (200-335 deg, image angles) and glints removed, Euclidean motion
# (shift + roll). Two independent texture methods (band ECC, 12 crypt patches) and the pupil centre agreed.
REG_STEP = 5            # register every 5th frame
REG_S = 0.5             # registration scale
REG_HP = 6.0            # high-pass sigma (registration-scale px): keeps texture, drops illumination/shading
REG_OK = 0.45           # ECC correlation (on high-passed texture) needed to trust a registration (NaN fails)
SEG_BREAK = 12          # consecutive failed samples (~2 s) that end a segment
LID_SECTOR = (200, 335) # image angles (0 = right, 90 = down) excluded from registration: upper lid/lashes

def limbus_side_points(img, c, Rp, up=15, down=40, glint_pad=12, rmin=1.2, rmax=2.0):
    """Side-arc limbus edge points: the STRONGEST dark->bright step outward along each ray (v5). The v4 rule
    (first step >= half the max) stopped on an inner iris ring and the glints once texture alignment made the
    pooled average sharp (BN 3385-5000: R 330, residual 45 px; strongest-edge: R 388.7, residual 1.4 px).
    Arcs run from `up` deg above horizontal to `down` deg below it: the lid comes from ABOVE, and +-35 deg arcs
    reached the upper lid fold when the eye sat high (BN seg 170-1165: R 420). Rays are blanked within
    glint_pad px of a glint, which can sit right on the limbus (BN seg 4900-5520: R 366). With both: the three
    BN 0-6000 segments fit R 390 / 392 / 390, residual ~1 px (pooled averages checked by eye)."""
    gb = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.5); H, W = img.shape; P = []; rr = np.arange(rmin*Rp, rmax*Rp, 0.5)
    glint = (cv2.dilate((img > 175).astype(np.uint8), np.ones((2*glint_pad+1, 2*glint_pad+1), np.uint8)) > 0).astype(np.float32)
    for a0, a1 in ((-up, down), (180-down, 180+up)):
        for a in np.radians(np.arange(a0, a1+1, 1.0)):
            xs = c[0]+rr*np.cos(a); ys = c[1]+rr*np.sin(a); ok = (xs > 1) & (xs < W-2) & (ys > 1) & (ys < H-2)
            if ok.sum() < 20: continue
            X = xs[ok].astype(np.float32).reshape(1, -1); Y = ys[ok].astype(np.float32).reshape(1, -1)
            v = cv2.remap(gb, X, Y, cv2.INTER_LINEAR)[0]; gm = cv2.remap(glint, X, Y, cv2.INTER_NEAREST)[0] > 0
            gr = np.gradient(v); gr[gm] = 0
            if gr.max() < 0.3: continue
            k = int(np.argmax(gr))
            P.append((xs[ok][k], ys[ok][k]))
    return np.array(P, float).reshape(-1, 2)

def fit_circle(P):
    """Algebraic circle fit with outlier rejection -> (x, y, R, median residual, n inliers) or None."""
    if len(P) < 20: return None
    x, y = P[:, 0], P[:, 1]; inl = np.ones(len(x), bool)
    for _ in range(4):
        M = np.c_[2*x[inl], 2*y[inl], np.ones(inl.sum())]; (a, b, c), *_ = np.linalg.lstsq(M, x[inl]**2+y[inl]**2, rcond=None)
        R = np.sqrt(max(c+a*a+b*b, 1.0)); r = np.abs(np.hypot(x-a, y-b)-R); inl = r < max(2.5*np.median(r[inl]), 1.0)
        if inl.sum() < 15: return None
    side = np.sign(x[inl]-a)
    if min((side < 0).sum(), (side > 0).sum()) < 8: return None      # need BOTH side arcs
    return float(a), float(b), float(R), float(np.median(r[inl])), int(inl.sum())

# v6 (2026-12-20): limbus by RADIUS PRIOR, not by a band tied to the pupil. The v5 band (1.2-2.0 x pupil radius)
# missed the limbus whenever the pupil was small: the limbus is 350-415 px in every subject (same camera, same
# iris size), so any pupil under ~195 px radius put it outside the band (CL, NS, WT, ML-R, KC-R), and the fit
# then landed on an inner iris ring. Now: the strongest 3 dark->bright steps per ray (rays still cast from the
# pupil centre over the side arcs), RANSAC circle with R in LIMBUS_R px, then the v5 least-squares refit on the
# inliers. Gate: the pupil centre must be dark and inside the circle (drops closed-eye segments). Pooled-image
# test, 772 segments: good fits 336 -> 471; Valentin checked the disputed ones by eye (new as good or better).
LIMBUS_R = (330.0, 430.0)
def limbus_cand_points(img, c, Rp, up=15, down=40, glint_pad=12, k=3):
    gb = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.5); H, W = img.shape; P = []
    glint = (cv2.dilate((img > 175).astype(np.uint8), np.ones((2*glint_pad+1,)*2, np.uint8)) > 0).astype(np.float32)
    rr = np.arange(max(1.15*Rp, 40), LIMBUS_R[1]+300, 0.5)
    for a0, a1 in ((-up, down), (180-down, 180+up)):
        for a in np.radians(np.arange(a0, a1+1, 1.0)):
            xs = c[0]+rr*np.cos(a); ys = c[1]+rr*np.sin(a); ok = (xs > 1) & (xs < W-2) & (ys > 1) & (ys < H-2)
            if ok.sum() < 20: continue
            X = xs[ok].astype(np.float32).reshape(1, -1); Y = ys[ok].astype(np.float32).reshape(1, -1)
            v = cv2.remap(gb, X, Y, cv2.INTER_LINEAR)[0]; gm = cv2.remap(glint, X, Y, cv2.INTER_NEAREST)[0] > 0
            gr = np.gradient(v); gr[gm] = 0
            pk = np.where((gr[1:-1] > gr[:-2]) & (gr[1:-1] >= gr[2:]) & (gr[1:-1] > 0.3))[0]+1
            for j in pk[np.argsort(gr[pk])[::-1][:k]]: P.append((xs[ok][j], ys[ok][j], gr[j]))
    return np.array(P, float).reshape(-1, 3)
def fit_limbus(img, c, Rp, it=3000, tol=3.0, seed=0):
    """-> (x, y, R, median residual, n inliers) or None (see v6 note)."""
    P = limbus_cand_points(img, c, Rp)
    if len(P) < 20: return None
    rng = np.random.default_rng(seed); x, y, w = P[:, 0], P[:, 1], P[:, 2]; best = None; bs = 0
    for _ in range(it):
        i = rng.choice(len(P), 3, replace=False); M = np.c_[2*x[i], 2*y[i], np.ones(3)]
        try: a, b, cc = np.linalg.solve(M, x[i]**2+y[i]**2)
        except np.linalg.LinAlgError: continue
        R = np.sqrt(max(cc+a*a+b*b, 0))
        if not LIMBUS_R[0] <= R <= LIMBUS_R[1]: continue
        inl = np.abs(np.hypot(x-a, y-b)-R) < tol; sc = w[inl].sum()
        if sc > bs: bs = sc; best = inl
    if best is None: return None
    F = fit_circle(P[best, :2])
    if F is None or not (LIMBUS_R[0]-20 <= F[2] <= LIMBUS_R[1]+20): return None
    H, W = img.shape; px = img[int(np.clip(c[1], 0, H-1)), int(np.clip(c[0], 0, W-1))]
    if np.hypot(c[0]-F[0], c[1]-F[1]) >= 0.6*F[2] or px >= 80: return None
    return F

def limbus_good_segments(seg_tab, max_res=5.0, max_half=5.0, max_dR=0.04):
    """Quality gate for pooled-limbus segments: fit residual, agreement of the two interleaved halves, and radius
    within max_dR of the recording's median radius (the limbus is rigid). BN: 14/16 pass; the 2 failures had
    residual ~45 px and R 335/354 vs ~389. Returns (good mask, recording radius)."""
    T = np.asarray(seg_tab, float).reshape(-1, 11)
    if not len(T): return np.zeros(0, bool), np.nan
    base = (T[:, 7] <= max_res) & np.nan_to_num(np.maximum(T[:, 8], T[:, 9]) <= max_half)
    Rrec = float(np.median(T[base, 6])) if base.any() else float(np.median(T[:, 6]))
    return base & (np.abs(T[:, 6]-Rrec) <= max_dR*Rrec), Rrec

class _Seg:
    def __init__(self, g, c, Rp, first):
        L = fit_limbus(g, c, Rp); RL = L[2] if L else 1.53*Rp
        self.Lc = np.array([L[0], L[1]] if L else [c[0], c[1]], float)   # motion is reported at the limbus centre
        H, W = g.shape; yy, xx = np.mgrid[0:H, 0:W]; X = xx-self.Lc[0]; Y = yy-self.Lc[1]
        r = np.hypot(X, Y); a = np.degrees(np.arctan2(Y, X)) % 360
        m = ((r > max(0.72*RL, 1.15*Rp)) & (r < 0.97*RL) & ~((a > LID_SECTOR[0]) & (a < LID_SECTOR[1]))).astype(np.uint8)*255
        m[cv2.dilate((g > 180).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0] = 0
        self.mask = cv2.resize(m, None, fx=REG_S, fy=REG_S, interpolation=cv2.INTER_NEAREST)
        self.ref = _regprep(g); self.c = c; self.Rp = Rp; self.first = first; self.last = first
        self.acc = [np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)]; self.n = [0, 0]
        self.warp = np.eye(2, 3, dtype=np.float32); self.samples = []   # (frame, ex, ey, corr, roll_deg)
def _regprep(g):
    s = cv2.resize(g, None, fx=REG_S, fy=REG_S, interpolation=cv2.INTER_AREA).astype(np.float32)
    return s-cv2.GaussianBlur(s, (0, 0), REG_HP)

def run(path, out, prog=None, max_frames=None):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if max_frames: n = min(n, int(max_frames))                       # testing on the start of a video
    bright = np.zeros(n, np.float32); dark = np.zeros(n, np.float32)
    pup = np.full((n, 4), np.nan, np.float32)                        # pupil x, y, radius (mean semi-axis), conf
    S = Sd = Sd2 = None; m = 0; i = 0; t0 = time.time()
    from pupil_detectors import Detector2D
    det = Detector2D(properties={"pupil_size_min": 20, "pupil_size_max": 250})   # every frame: stays warm (stateful)
    seg = None; segs = []; fails = 0; recent_d = []; recent_b = []; blink_run = 0
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
    while True:
        if max_frames and i >= n: break
        ok, fr = cap.read()
        if not ok: break
        if i >= n:                                                    # container under-reported its length
            bright = np.append(bright, 0); dark = np.append(dark, 0); pup = np.vstack([pup, np.full((1, 4), np.nan, np.float32)]); n += 1
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); g4 = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        r = _roi(g4)
        bright[i] = r.mean(); dark[i] = (r < DARK_T).mean()
        dr = det.detect(g4)
        _e = dr.get('ellipse') or {}
        if min(_e.get('axes', (0, 0))) > 0:
            pup[i] = (_e['center'][0]*4, _e['center'][1]*4, (_e['axes'][0]+_e['axes'][1]), dr.get('confidence', 0))
        # online blink check (the final blink events are computed after the pass): a closed or closing lid makes
        # the eye region brighter and the dark pupil area smaller than the recent open-eye baseline. Blink
        # samples are SKIPPED by the registration - not counted as failures (BN: 35 % of the frames outside a
        # calibrated segment were blinks; streaks of them ended segments)
        # baseline = median of ALL of the last ~10 s (blinks are brief, so the median ignores them). A baseline
        # updated only on 'open' frames locked out after a lighting change (BN ~min 11: 54 -> 88) and flagged the
        # rest of the video as blink. Anything lasting > 1.5 s is not a blink.
        if len(recent_d) >= 20:
            md, mb = np.median(recent_d), np.median(recent_b)
            cand = dark[i] < 0.6*md or bright[i] > mb+8
        else: cand = False
        blink_run = blink_run+1 if cand else 0
        is_blink = cand and blink_run <= int(1.5*fps)
        recent_d.append(dark[i]); recent_b.append(bright[i])
        if len(recent_d) > 300: recent_d.pop(0); recent_b.pop(0)
        if i % REG_STEP == 0 and is_blink and seg is not None:
            pass                                                      # skip: neither a sample nor a failure
        elif i % REG_STEP == 0:                                       # ---- eye-movement registration + pooling
            if seg is None:
                el = dr.get('ellipse') or {}
                if dr.get('confidence', 0) > 0.8 and min(el.get('axes', (0, 0))) > 5:
                    c = (el['center'][0]*4, el['center'][1]*4); Rp = max(el['axes'])*2
                    seg = _Seg(g, c, Rp, i); seg.samples.append((i, 0.0, 0.0, 1.0, 0.0)); seg.acc[0] += g; seg.n[0] += 1; fails = 0
            else:
                try:
                    cc, w = cv2.findTransformECC(seg.ref, _regprep(g), seg.warp.copy(), cv2.MOTION_EUCLIDEAN, crit, seg.mask, 5)
                except cv2.error:
                    cc, w = float('nan'), None
                if cc >= REG_OK:                                      # (NaN fails this test)
                    # ECC: frame(Wf x) ~ ref(x). Full-res warp Wf = [A | t/REG_S]; the eye's shift is reported
                    # at the limbus centre (rotation about the crop origin would otherwise leak into it)
                    seg.warp = w; Wf = w.astype(np.float64).copy(); Wf[:, 2] /= REG_S
                    d = Wf[:, :2]@seg.Lc+Wf[:, 2]-seg.Lc; roll = float(np.degrees(np.arctan2(Wf[1, 0], Wf[0, 0])))
                    seg.samples.append((i, float(d[0]), float(d[1]), cc, roll)); seg.last = i; fails = 0
                    al = cv2.warpAffine(g.astype(np.float32), Wf.astype(np.float32), (g.shape[1], g.shape[0]),
                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                    h = len(seg.samples) % 2; seg.acc[h] += al; seg.n[h] += 1
                else:
                    seg.samples.append((i, float('nan'), float('nan'), cc, float('nan'))); fails += 1
                    if fails >= SEG_BREAK: segs.append(seg); seg = None
        if i % PIX_STEP == 0:
            gf = g.astype(np.float32); dev = gf - cv2.medianBlur(g, 5).astype(np.float32)
            if S is None: S = np.zeros_like(gf); S2 = np.zeros_like(gf); Sd = np.zeros_like(gf)
            S += gf; S2 += gf*gf; Sd += dev; m += 1
        if prog and i % 500 == 0:
            el = time.time()-t0
            json.dump(dict(frame=i, n=n, elapsed=el, eta=el/max(i, 1)*(n-i)), open(prog, 'w'))
        i += 1
    cap.release(); n = i; bright = bright[:n]; dark = dark[:n]; pup = pup[:n]
    if seg is not None: segs.append(seg)
    # ---- per segment: fit the limbus ONCE on the pooled average (side arcs), check with the two halves,
    # then each frame's limbus = fit + that frame's eye shift (linear between registered samples)
    lim_x = np.full(n, np.nan, np.float32); lim_y = np.full(n, np.nan, np.float32); lim_R = np.full(n, np.nan, np.float32)
    eye_dx = np.full(n, np.nan, np.float32); eye_dy = np.full(n, np.nan, np.float32); eye_roll = np.full(n, np.nan, np.float32); seg_tab = []
    seg_img = []; seg_pts = []                                       # pooled average (1/2 scale) + edge points, for a human check
    for k, sg in enumerate(segs):
        npool = sg.n[0]+sg.n[1]
        if npool < 60 or min(sg.n) < 20: continue
        avg = (sg.acc[0]+sg.acc[1])/npool
        Pts = limbus_cand_points(avg, sg.c, sg.Rp)[:, :2]; F = fit_limbus(avg, sg.c, sg.Rp)
        seg_img.append(cv2.resize(np.clip(avg, 0, 255), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.uint8))
        seg_pts.append(np.c_[np.full(len(Pts), k), Pts, np.full(len(Pts), sg.c[0]), np.full(len(Pts), sg.c[1]), np.full(len(Pts), sg.Rp)])
        if F is None: continue
        hA = fit_limbus(sg.acc[0]/sg.n[0], sg.c, sg.Rp); hB = fit_limbus(sg.acc[1]/sg.n[1], sg.c, sg.Rp)
        dxy = (abs(hA[0]-hB[0]), abs(hA[1]-hB[1]), abs(hA[2]-hB[2])) if hA and hB else (np.nan,)*3
        S_ = np.array([s for s in sg.samples if np.isfinite(s[1])], float)
        if len(S_) < 2: continue
        fr_ = np.arange(int(S_[0, 0]), int(S_[-1, 0])+1)
        ex = np.interp(fr_, S_[:, 0], S_[:, 1]); ey = np.interp(fr_, S_[:, 0], S_[:, 2])
        eye_dx[fr_] = ex; eye_dy[fr_] = ey; eye_roll[fr_] = np.interp(fr_, S_[:, 0], S_[:, 4]); lim_x[fr_] = F[0]+ex; lim_y[fr_] = F[1]+ey; lim_R[fr_] = F[2]
        seg_tab.append((k, int(fr_[0]), int(fr_[-1]), npool, F[0], F[1], F[2], F[3], *dxy))
    good, _ = limbus_good_segments(seg_tab)                         # failed segments -> no calibrated limbus
    for row, gd in zip(seg_tab, good):
        if not gd: lim_x[row[1]:row[2]+1] = np.nan; lim_y[row[1]:row[2]+1] = np.nan; lim_R[row[1]:row[2]+1] = np.nan
    lab, ev, bb, db = blink_events(bright, dark, fps)
    mean_dev = Sd/m; std = np.sqrt(np.maximum(S2/m-(S/m)**2, 0))
    hot, dead, blobs = defect_blobs(mean_dev, std); warm = np.zeros((0, 2), int)
    np.savez_compressed(out, bright=bright, dark=dark, base_bright=bb, base_dark=db, blink=lab, events=ev, pad=PAD,
                        pix_mean_dev=mean_dev.astype(np.float16), pix_std=std.astype(np.float16),
                        hot=hot, dead=dead, warm=warm, n_pix_frames=m, fps=fps, n=n, version=6,
                        limbus_x=lim_x, limbus_y=lim_y, limbus_R=lim_R, eye_dx=eye_dx, eye_dy=eye_dy, eye_roll=eye_roll,
                        pupil=pup, limbus_seg_img=np.array(seg_img, np.uint8) if seg_img else np.zeros((0, 1, 1), np.uint8),
                        limbus_seg_pts=np.vstack(seg_pts) if seg_pts else np.zeros((0, 6)),
                        limbus_segments=np.array(seg_tab, float).reshape(-1, 11))
    if prog: json.dump(dict(frame=n, n=n, elapsed=time.time()-t0, eta=0, done=True), open(prog, 'w'))
    return dict(n=n, events=len(ev), full=int((ev[:, 2] == 2).sum()) if len(ev) else 0,
                partial=int((ev[:, 2] == 1).sum()) if len(ev) else 0, hot_px=len(hot), dead_px=len(dead), defects=len(blobs),
                limbus_segments=len(seg_tab), limbus_frames=int(np.isfinite(lim_x).sum()),
                seconds=time.time()-t0)

if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None,
              int(sys.argv[4]) if len(sys.argv) > 4 else None))
