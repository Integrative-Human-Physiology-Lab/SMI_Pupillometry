"""Puzzle 7 (breathing-locked shape wobble), artefact channels on the SAME frames as the pupil shape of record.

For every FINALFIX trial (LEFT: FINALFIX_LEFT, RIGHT: FINALFIX_RIGHT) the frames on-16..on-1 s are decoded with s90_final.py's own
ffmpeg call (-ss a -t ... select every STEP-th frame, -vsync 0: frame-exact for both recorders, AUDIT a5), so frame k here is frame k
of the FINALFIX window (checked: x reproduces FINALFIX x to 1e-9 s). Per frame:
  limbus   (seeded at the FINALFIX detector pupil centre + the recording's median limbus - pupil offset, R = median v6 limbus R;
           centre and R then refined 3x from the edge itself) radial edge profile r_L(theta), 360 rays averaged in 5-deg sectors (theta as in grad_edge_boundary: x = cx + r cos,
           y = cy + r sin, image coords), steepest dark->bright step (> 0.25 grey/px) in 0.82..1.18 R about the v6 calibration limbus (cache; the nearest finite
           cache frame within 2 s seeds the search: the cache is finite on only 37-50 % of frames), Gaussian blur 3 px, bilinear,
           sub-pixel parabola; rays touching a glint (> 200 grey) are invalid; robust k<=3 fit, |res| > 4 px rejected.
  glints   RIG_REFIT's pair rule (pairs.py) about the pupil centre, saturated-pixel centroids; separation.
  lid      upper-lid margin height: per column in cx +- 0.35 R, strongest bright->dark step going down in cy - 1.35 R .. cy - 0.8 R (above any pupil)
           (blur 2 px, sub-pixel), median over columns.
  defects  6 sensor-defect blobs (HOT_MIRROR fixed_pattern 'fine' map, image-fixed): |dev|-weighted centroid in 15x15 px, peak dev.
RAW read-only. usage: python pz07_collect.py <subject> <LEFT|RIGHT>  -> PUZZLES/p7/chan_<sub>_<eye>.npz"""
import sys, os, json, glob, subprocess, numpy as np, cv2
A = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis"
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
FF = "D:/Komisaruk_Lab/Iris Study/FINALFIX"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p7/"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
SB = os.environ.get("P7MODE") == "SB"      # 7(d): Start Baseline + Slow Breathing blocks, pupil from pz07_sbwin (PUZZLES/p7/SB_<eye>)
if SB: LABELS = ['Start Baseline', 'Slow Breathing']
san = lambda s: "".join(c if c.isalnum() else "_" for c in s)
TH = np.radians(np.arange(360) + 0.5); RF = np.arange(0.82, 1.18, 0.0025)
HK = np.column_stack([np.ones(360)] + [f(k * TH) for k in (1, 2, 3) for f in (np.cos, np.sin)])
def defect_sites(n=6):
    F = np.abs(np.load("D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/fixed_pattern.npz")["fine"].astype(float)); F = np.nan_to_num(F)
    out = []
    for _ in range(n * 4):
        y, x = np.unravel_index(np.argmax(F), F.shape); v = F[y, x]
        F[max(0, y - 40):y + 40, max(0, x - 40):x + 40] = 0
        if 20 < y < 1060 and 20 < x < 1431: out.append((x + 235.0, float(y), v))
        if len(out) == n: break
    return out
DEF = defect_sites()
def limbus_profile(B, G, cx, cy, R):
    """5-degree sectors: rays touching a glint (> 200 grey within the search band) dropped, the remaining radial profiles averaged,
    smoothed along r (sigma 3 samples ~ 3 px), steepest dark->bright step (sub-pixel); each sector's radius is written to its 5 rays"""
    rr = R * RF; X = (cx + rr[None, :] * np.cos(TH)[:, None]).astype(np.float32); Y = (cy + rr[None, :] * np.sin(TH)[:, None]).astype(np.float32)
    V = cv2.remap(B, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan); Vr = cv2.remap(G, X, Y, cv2.INTER_NEAREST, borderValue=0)
    inb = (X >= 1) & (X < G.shape[1] - 1) & (Y >= 1) & (Y < G.shape[0] - 1)
    V[(Vr > 200).any(1)] = np.nan; V[~inb.all(1)] = np.nan
    V5 = np.nanmean(V.reshape(72, 5, -1), 1) if np.isfinite(V).any() else np.full((72, V.shape[1]), np.nan)
    ok5 = np.isfinite(V.reshape(72, 5, -1)[:, :, 0]).sum(1) >= 3
    V5 = cv2.GaussianBlur(np.nan_to_num(V5).astype(np.float32), (0, 0), sigmaX=3, sigmaY=1e-3)
    D = np.gradient(V5, axis=1) / (R * 0.0025)
    K = np.argmax(D, 1); i = np.arange(72); gk = D[i, K]
    ok = ok5 & (gk > 0.25) & (K > 1) & (K < len(RF) - 2)
    Km, Kp = np.clip(K - 1, 0, len(RF) - 1), np.clip(K + 1, 0, len(RF) - 1); den = D[i, Km] - 2 * gk + D[i, Kp]
    d = np.where(np.abs(den) > 1e-9, 0.5 * (D[i, Km] - D[i, Kp]) / np.where(np.abs(den) > 1e-9, den, 1), 0)
    r5 = np.where(ok, rr[K] + np.clip(d, -1, 1) * R * 0.0025, np.nan); r = np.repeat(r5, 5)
    for tol in (8.0, 4.0):
        m = np.isfinite(r)
        if m.sum() < 60: return np.full(360, np.nan)
        c, *_ = np.linalg.lstsq(HK[m], r[m], rcond=None); res = r - HK @ c; r[np.abs(res) > tol] = np.nan
    return r
def sector_profiles(B, G, cx, cy, R0):
    """(72, nr) 5-deg-sector mean radial profiles on the fixed absolute grid R0 * RF about (cx, cy); glint rays dropped"""
    rr = R0 * RF; X = (cx + rr[None, :] * np.cos(TH)[:, None]).astype(np.float32); Y = (cy + rr[None, :] * np.sin(TH)[:, None]).astype(np.float32)
    V = cv2.remap(B, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan); Vr = cv2.remap(G, X, Y, cv2.INTER_NEAREST, borderValue=0)
    inb = (X >= 1) & (X < G.shape[1] - 1) & (Y >= 1) & (Y < G.shape[0] - 1); V[(Vr > 200).any(1)] = np.nan; V[~inb.all(1)] = np.nan
    V = V.reshape(72, 5, -1); n = np.isfinite(V[:, :, 0]).sum(1); out = np.full((72, V.shape[2]), np.nan, np.float32)
    out[n >= 3] = np.nanmean(V[n >= 3], 1); return out
def glints(G, cx, cy, R, pc):
    """corneal glint pair, RIG_REFIT pairs.py rule about the PUPIL centre pc: saturated (> 235) components >= 12 px (not > 3000 px or
    > 120 px wide/tall: skin glare); pairs with dx 0.8..2.3 R, |dy| < 0.25 R, both within 0.7 R vertically of pc; the pair maximising
    log(saturated px) - |midpoint - pc| / 0.35 R. Saturated-pixel centroids, sorted by x."""
    x0, y0 = int(max(pc[0] - 1.8 * R, 0)), int(max(pc[1] - 0.9 * R, 0)); sub = G[y0:int(pc[1] + 0.9 * R), x0:int(pc[0] + 1.8 * R)]
    if sub.size == 0: return [np.nan] * 6
    n, lab, st, cen = cv2.connectedComponentsWithStats((sub > 235).astype(np.uint8)); cs = []
    for k in range(1, n):
        if st[k, 4] < 12 or st[k, 4] > 3000 or st[k, 2] > 120 or st[k, 3] > 120: continue
        yy, xx = np.nonzero(lab[st[k, 1]:st[k, 1] + st[k, 3], st[k, 0]:st[k, 0] + st[k, 2]] == k); cs.append((st[k, 4], xx.mean() + st[k, 0] + x0, yy.mean() + st[k, 1] + y0))
    best, bs = None, -np.inf
    for p in cs:
        for q in cs:
            dx, dy = q[1] - p[1], q[2] - p[2]
            if not (0.8 * R < dx < 2.3 * R and abs(dy) < 0.25 * R and abs(p[2] - pc[1]) < 0.7 * R and abs(q[2] - pc[1]) < 0.7 * R): continue
            sc = np.log(p[0] + q[0]) - np.hypot((p[1] + q[1]) / 2 - pc[0], (p[2] + q[2]) / 2 - pc[1]) / (0.35 * R)
            if sc > bs: bs, best = sc, (p, q)
    if best is None: return [np.nan] * 6
    (a1, x1, y1), (a2, x2, y2) = best; return [x1, y1, x2, y2, a1, a2]
def lid(B, cx, cy, R):
    ys = np.arange(cy - 1.35 * R, cy - 0.8 * R, 0.5); hs = []
    for x in np.arange(cx - 0.35 * R, cx + 0.35 * R, 3.0):
        v = cv2.remap(B, np.full((1, len(ys)), x, np.float32), ys[None, :].astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan)[0]
        if not np.isfinite(v).all(): continue
        g = np.gradient(v); k = int(np.argmin(g))
        if 0 < k < len(g) - 1 and g[k] < -1.0:
            den = g[k - 1] - 2 * g[k] + g[k + 1]; d = 0.5 * (g[k - 1] - g[k + 1]) / den if abs(den) > 1e-9 else 0; hs.append(ys[k] + 0.5 * np.clip(d, -1, 1))
    return float(np.median(hs)) if len(hs) >= 5 else np.nan
def defects(G):
    out = []
    for x, y, _ in DEF:
        xi, yi = int(round(x)), int(round(y)); p = G[yi - 7:yi + 8, xi - 7:xi + 8].astype(float)
        if p.shape != (15, 15): out += [np.nan] * 3; continue
        w = np.abs(p - np.median(p)); s = w.sum(); yy, xx = np.mgrid[-7:8, -7:8]
        out += [float((w * xx).sum() / s) if s > 0 else np.nan, float((w * yy).sum() / s) if s > 0 else np.nan, float(w.max())]
    return out
def run(sub, eye):
    M = json.load(open(os.path.join(MAN, sub + ".json"))); fpw = os.path.join(FF, "FINALFIX_" + eye, "gradient_gated", sub + "_windows.npy") if not SB else OUT + "SB_%s/gradient/%s_windows.npy" % (eye, sub)
    W = np.load(fpw, allow_pickle=True).item(); res = {}
    # seed: limbus R = median of the v6 cache over the recording; limbus - pupil-centre offset = median over cached frames
    Rs, dO = [], []
    for Rr in M['recordings']:
        if Rr['eye'] != eye: continue
        for p in Rr['parts']:
            cc = glob.glob(A + "/_cache/calib_" + san(p['file']) + "_*.npz")
            if not cc: continue
            Z = np.load(cc[0]); m = np.isfinite(Z['limbus_x']) & np.isfinite(Z['pupil'][:, 0]) & (Z['blink'] == 0)
            Rs.append(Z['limbus_R'][m]); dO.append(np.c_[Z['limbus_x'][m] - Z['pupil'][m, 0], Z['limbus_y'][m] - Z['pupil'][m, 1]])
    Rmed = float(np.median(np.concatenate(Rs))) if Rs and len(np.concatenate(Rs)) else np.nan
    dOff = np.median(np.vstack(dO), 0) if dO and len(np.vstack(dO)) else np.zeros(2)
    print(sub, eye, "seed R %.1f, limbus - pupil offset (%.1f, %.1f)" % (Rmed, *dOff), flush=True)
    for Rr in M['recordings']:
        if Rr['eye'] != eye or not Rr['blocks']: continue
        fps = Rr['fps']; STEP = int(round(fps / (2.5 if SB else 5)))
        for b in Rr['blocks']:
            if b['name'] not in LABELS or not b['on_video'] or b['name'] not in W: continue
            if W[b['name']]['block']['label_frame'] != b['label_frame']: continue     # the block FINALFIX used (duplicates)
            on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
            x0, x1 = on - 16, (on - 1 if not SB else (b['end_s'] if b['end_s'] else on + 300) + 1)
            v0, v1 = b['label_frame'] / fps + (x0 - b['label_s']), b['label_frame'] / fps + (x1 - b['label_s'])
            T, Lp, Gl, Ld, Df, LC, SP = [], [], [], [], [], [], []; Cff = W[b['name']]['C']; xff = W[b['name']]['x']
            for p in Rr['parts']:
                a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
                if e <= a: continue
                f = os.path.join(RAW, sub, p['file']); cc = glob.glob(A + "/_cache/calib_" + san(p['file']) + "_*.npz")
                Z = np.load(cc[0]) if cc else None
                Wd = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f], capture_output=True, text=True).stdout.split()[0])
                pr = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", "%.6f" % (a - p['first_frame'] / fps), "-t", "%.6f" % (e - a), "-i", f,
                                       "-vf", "select=not(mod(n\\,%d))" % STEP, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
                k = 0
                while True:
                    buf = pr.stdout.read(Wd * 1080)
                    if len(buf) < Wd * 1080: break
                    G = np.frombuffer(buf, np.uint8).reshape(1080, Wd).copy(); t = a + k * STEP / fps; k += 1
                    fr = int(round((t - p['first_frame'] / fps) * fps)); T.append(t)
                    i_ff = len(T) - 1; cpx = Cff[i_ff] if i_ff < len(Cff) else (np.nan, np.nan, 0)
                    if not np.isfinite(cpx[0]) or not np.isfinite(Rmed):
                        Lp.append(np.full(360, np.nan)); Gl.append([np.nan] * 6); Ld.append(np.nan); Df.append(defects(G)); LC.append([np.nan] * 3); SP.append(np.full((72, len(RF)), np.nan, np.float32)); continue
                    cx, cy, R = float(cpx[0]) + dOff[0], float(cpx[1]) + dOff[1], Rmed
                    B = cv2.GaussianBlur(G, (0, 0), 2.0).astype(np.float32); B3 = cv2.GaussianBlur(G, (0, 0), 3.0).astype(np.float32)
                    for _ in range(3):      # refine the limbus circle from its own edge: r = R + dx cos + dy sin (+ k>=2)
                        r = limbus_profile(B3, G, cx, cy, R); m = np.isfinite(r)
                        if m.sum() < 60: break
                        c, *_ = np.linalg.lstsq(HK[m], r[m], rcond=None); cx, cy, R = cx + c[1], cy + c[2], c[0]
                    r = limbus_profile(B3, G, cx, cy, R); SP.append(sector_profiles(B3, G, cx, cy, Rmed))
                    Lp.append(r); Gl.append(glints(G, cx, cy, R, (float(cpx[0]), float(cpx[1])))); Ld.append(lid(B, cx, cy, R)); Df.append(defects(G)); LC.append([cx, cy, R] if np.isfinite(r).sum() >= 60 else [np.nan] * 3)
                pr.wait()
            if not T: continue
            T = np.array(T); x = b['label_s'] + (T - b['label_frame'] / fps)
            n_ = min(len(x), len(xff)); assert np.allclose(x[:n_], xff[:n_], atol=1e-6), (sub, b['name'])   # same frames as FINALFIX
            res[b['name']] = dict(x=x, limb=np.array(Lp, np.float32), glint=np.array(Gl), lid=np.array(Ld), defect=np.array(Df), limb_cal=np.array(LC), sect=np.array(SP, np.float16), R0=Rmed, block=b)
            print(sub, eye, b['name'], len(T), "frames; limbus valid %.2f glints %.2f lid %.2f" % (np.mean(np.isfinite(res[b['name']]['limb']).sum(1) > 60),
                  np.mean(np.isfinite(res[b['name']]['glint'][:, 0])), np.mean(np.isfinite(res[b['name']]['lid']))), flush=True)
    os.makedirs(OUT, exist_ok=True); np.save(OUT + ("chanSB_%s_%s.npy" if SB else "chan_%s_%s.npy") % (sub, eye), res, allow_pickle=True)
if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
