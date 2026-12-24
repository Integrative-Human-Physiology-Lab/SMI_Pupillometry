"""lash_synth/ls_pilot_crops.py -- REAL NIR eye crops from the approved PILOT DVD video (Valentin, 2026-12-24), for LashNet v3 domain
adaptation and as real lash examples for the diffusion prior. 2D appearance only: different camera / framing / magnification from the
study, no rig geometry is assumed.
  - originals are read-only (ffmpeg reads the VOBs; nothing is written next to them); .adicht / notes are never touched;
  - decode: yadif=1 (field rate, 59.94 fields/s: consecutive outputs are 16.7 ms apart, a real motion triplet), square pixels 640 x 480;
  - scale: px/mm per source from the iris diameter (11.7 mm population value; limbus found on radial profiles from the pupil centre,
    median over 15 frames), then resampled to the study's ~65 px/mm (BN: pupil ~240 px radius in 1451-wide picture px);
  - every 5 s: one triplet (t, t + 1 field, t + 2 fields), two 384 x 384 crops: on the pupil, and on the upper lash band; blinks skipped;
  - output: LASH_SYNTH/pilot/crops/P<k>_shard<j>.npz (uint8 (n, 3, 384, 384)) named P1..P5 (no names / IDs), manifest.json.
    python ls_pilot_crops.py [--every 5]"""
import os, sys, json, math, argparse, subprocess, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("--every", type=float, default=5.0); ap.add_argument("--size", type=int, default=384); a = ap.parse_args()
FF = "ffmpeg"; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/pilot/crops/"; os.makedirs(OUT, exist_ok=True)
H = "C:/Komisaruk_Lab/Projects/Barry_Autonomic_Pupil/Data/IRIS_PILOT_HIBA/"; V = "C:/Komisaruk_Lab/Projects/Barry_Autonomic_Pupil/Data/IRIS_PILOT_Valentin_Siderskiy/"
I = "C:/Komisaruk_Lab/Studies/Iris Study/iris/PILOT/iris study/"
SOURCES = {"P1": [H + "Left/VIDEO_TS/VTS_01_%d.VOB" % i for i in (1, 2, 3)], "P2": [H + "Right/VIDEO_TS/VTS_01_1.VOB"],
           "P3": [V + "Right/VIDEO_TS/VTS_01_1.VOB"], "P4": [I + "VTS_01_1_A.VOB"], "P5": [I + "VTS_01_1_B.VOB"]}
STUDY_PX_PER_MM = 65.0; IRIS_MM = 11.7
def dur(f): return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]).decode().split()[0])
def grab(f, t, n=3):
    """n consecutive FIELD-rate frames at t (yadif=1), square pixels 640 x 480, grey"""
    r = subprocess.run([FF, "-v", "error", "-ss", f"{t:.3f}", "-i", f, "-vf", "yadif=1,scale=640:480,setsar=1,format=gray", "-frames:v", str(n), "-f", "rawvideo", "-"],
                       capture_output=True)
    b = np.frombuffer(r.stdout, np.uint8)
    return b.reshape(-1, 480, 640) if b.size >= n * 480 * 640 else None
def pupil(img):
    """the most CIRCULAR compact dark blob (the lash band and dark corners are dark too, but elongated / touching the border)"""
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 3); best = None
    for dthr in (10, 16, 24):
        m = (g < np.percentile(g, 1.0) + dthr).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c_ in cs:
            A_ = cv2.contourArea(c_)
            if A_ < 300: continue
            x, y, w, h = cv2.boundingRect(c_)
            if x <= 2 or y <= 2 or x + w >= img.shape[1] - 2 or y + h >= img.shape[0] - 2: continue
            (cx, cy), rr = cv2.minEnclosingCircle(c_); fill = A_ / (math.pi * rr * rr)
            if fill < 0.6 or not (0.6 < w / max(h, 1) < 1.6): continue
            score = fill * math.sqrt(A_)
            if best is None or score > best[0]: best = (score, np.array([cx, cy]), math.sqrt(A_ / math.pi))
    return (best[1], best[2]) if best is not None and 8 < best[2] < 150 else None
def iris_radius(img, c, rp):
    """limbus on horizontal radial profiles (left / right, +-15 deg): the strongest dark->bright step between 1.6 rp and 6 rp"""
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2); out = []
    for ang in np.deg2rad(np.r_[np.arange(-15, 16, 5), 180 + np.arange(-15, 16, 5)]):
        r = np.arange(max(1.6 * rp, 50.0), min(4.5 * rp, 230.0), 1.0)
        if len(r) < 10: continue
        x = (c[0] + np.cos(ang) * r).astype(np.float32); y = (c[1] + np.sin(ang) * r).astype(np.float32)
        ok = (x > 1) & (x < img.shape[1] - 2) & (y > 1) & (y < img.shape[0] - 2)
        if ok.sum() < 10: continue
        s = cv2.remap(g, x[ok][None], y[ok][None], cv2.INTER_LINEAR)[0]; d = np.gradient(cv2.GaussianBlur(s[None], (0, 0), 2)[0]); out.append(r[ok][int(np.argmax(d))])
    return float(np.median(out)) if out else None
def limbus_fit(img, c, R0):
    """refined limbus: on LATERAL rays only (+-40 deg about horizontal, both sides; the lids cover the top / bottom), the strongest
    dark->bright step (iris -> sclera) of the smoothed profile within 0.6-1.0 x R0; algebraic (Kasa) circle fit of those edge points,
    two passes with 1.5 MAD trimming. Returns (centre, radius) or None"""
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2); pts = []
    for ang in np.deg2rad(np.r_[np.arange(-40, 41, 4), 180 + np.arange(-40, 41, 4)]):
        r = np.arange(0.6 * R0, 1.0 * R0, 0.5); x = (c[0] + np.cos(ang) * r).astype(np.float32); y = (c[1] + np.sin(ang) * r).astype(np.float32)
        ok = (x > 1) & (x < img.shape[1] - 2) & (y > 1) & (y < img.shape[0] - 2)
        if ok.sum() < 20: continue
        s = cv2.remap(g, x[ok][None], y[ok][None], cv2.INTER_LINEAR)[0]; d = np.gradient(cv2.GaussianBlur(s[None], (0, 0), 1.5)[0])
        j = int(np.argmax(d))
        if d[j] > 0.5: pts.append((x[ok][j], y[ok][j]))
    if len(pts) < 8: return None
    P_ = np.array(pts, float)
    for _ in range(2):
        A_ = np.c_[2 * P_[:, 0], 2 * P_[:, 1], np.ones(len(P_))]; b_ = (P_ ** 2).sum(1); cx, cy, k = np.linalg.lstsq(A_, b_, rcond=None)[0]; R = math.sqrt(k + cx * cx + cy * cy)
        res = np.abs(np.hypot(P_[:, 0] - cx, P_[:, 1] - cy) - R); mad = np.median(res) + 1e-6; keep = res < 1.5 * mad + 2
        if keep.sum() < 6: break
        P_ = P_[keep]
    return np.array([cx, cy]), R

man = {"note": "approved pilot DVD video (2026-12-24); 2D appearance only; crops only, no .adicht / notes; names anonymised P1-P5",
       "decode": "ffmpeg yadif=1 (field rate), scale 640x480 square pixels, grey", "sources": {}}
for key, files in SOURCES.items():
    files = [f for f in files if os.path.exists(f)]
    if not files: continue
    # px/mm from the iris diameter: 15 frames spread over the first file
    d0 = dur(files[0]); est = []
    for t in np.linspace(10, d0 - 10, 15):
        fr = grab(files[0], t, 1)
        if fr is None: continue
        pr = pupil(fr[0])
        if pr is None: continue
        ri = iris_radius(fr[0], pr[0], pr[1])
        if ri: est.append((fr[0], pr[0], ri))
    R0 = float(np.median([e[2] for e in est]))                                                # first pass (over-estimates: Valentin / coordinator check)
    fits = [limbus_fit(im_, c_, R0) for im_, c_, _ in est]; fits = [f_ for f_ in fits if f_ is not None]
    ri = float(np.median([f_[1] for f_ in fits])) if fits else R0
    pxmm = 2 * ri / IRIS_MM; s = STUDY_PX_PER_MM / pxmm
    print(key, "iris radius %.1f px (n %d) -> %.1f px/mm, scale x%.2f to study" % (ri, len(est), pxmm, s), flush=True)
    crops, meta, shard, n_tot, n_skip = [], [], 0, 0, 0
    def flush():
        global shard
        if crops: np.savez_compressed(OUT + f"{key}_shard{shard}.npz", x=np.stack(crops)); shard += 1; crops.clear()
    for f in files:
        D = dur(f)
        for t in np.arange(2.0, D - 2.0, a.every):
            fr = grab(f, t, 3)
            if fr is None or fr.shape[0] < 3: n_skip += 1; continue
            pr = pupil(fr[1])
            if pr is None: n_skip += 1; continue
            big = np.stack([cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) for x in fr[:3]])
            (cx, cy), rp = pr; cx, cy = cx * s, cy * s; S = a.size
            for (ox, oy) in ((0.0, -0.25 * S), (0.0, -ri * s * 0.95)):                         # pupil (+ upper edge), upper lash band
                if big.shape[1] < S or big.shape[2] < S: continue
                x0 = int(np.clip(cx - S / 2 + ox, 0, big.shape[2] - S)); y0 = int(np.clip(cy - S / 2 + oy, 0, big.shape[1] - S))   # shifted inside the frame
                crops.append(big[:, y0:y0 + S, x0:x0 + S].copy()); n_tot += 1
                if len(crops) >= 200: flush()
    flush()
    man["sources"][key] = dict(n_files=len(files), px_per_mm_native=pxmm, scale_to_study=s, iris_radius_px=ri, n_crops=n_tot, n_skipped_samples=n_skip, shards=shard)
    print(key, "crops", n_tot, "skipped samples", n_skip, flush=True)
json.dump(man, open(OUT + "manifest.json", "w"), indent=1); print(json.dumps(man, indent=1))
