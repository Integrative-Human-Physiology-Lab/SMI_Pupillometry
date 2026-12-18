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

def run(path, out, prog=None):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    bright = np.zeros(n, np.float32); dark = np.zeros(n, np.float32)
    S = Sd = Sd2 = None; m = 0; i = 0; t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i >= n:                                                    # container under-reported its length
            bright = np.append(bright, 0); dark = np.append(dark, 0); n += 1
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        r = _roi(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
        bright[i] = r.mean(); dark[i] = (r < DARK_T).mean()
        if i % PIX_STEP == 0:
            gf = g.astype(np.float32); dev = gf - cv2.medianBlur(g, 5).astype(np.float32)
            if S is None: S = np.zeros_like(gf); S2 = np.zeros_like(gf); Sd = np.zeros_like(gf)
            S += gf; S2 += gf*gf; Sd += dev; m += 1
        if prog and i % 500 == 0:
            el = time.time()-t0
            json.dump(dict(frame=i, n=n, elapsed=el, eta=el/max(i, 1)*(n-i)), open(prog, 'w'))
        i += 1
    cap.release(); n = i; bright = bright[:n]; dark = dark[:n]
    lab, ev, bb, db = blink_events(bright, dark, fps)
    mean_dev = Sd/m; std = np.sqrt(np.maximum(S2/m-(S/m)**2, 0))
    hot, dead, blobs = defect_blobs(mean_dev, std); warm = np.zeros((0, 2), int)
    np.savez_compressed(out, bright=bright, dark=dark, base_bright=bb, base_dark=db, blink=lab, events=ev, pad=PAD,
                        pix_mean_dev=mean_dev.astype(np.float16), pix_std=std.astype(np.float16),
                        hot=hot, dead=dead, warm=warm, n_pix_frames=m, fps=fps, n=n, version=1)
    if prog: json.dump(dict(frame=n, n=n, elapsed=time.time()-t0, eta=0, done=True), open(prog, 'w'))
    return dict(n=n, events=len(ev), full=int((ev[:, 2] == 2).sum()) if len(ev) else 0,
                partial=int((ev[:, 2] == 1).sum()) if len(ev) else 0, hot_px=len(hot), dead_px=len(dead), defects=len(blobs),
                seconds=time.time()-t0)

if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
