"""LID_COVARIATE step 1c: the upper-lid BORDER (posterior edge on the eyeball) from the Task-1 two-line detector
(lid_two_lines.two_lines, validated vs Valentin's tracings: 13.8 px mean on his trusted independent tracings) on EXACTLY the
frames of s90lid (same manifest windows, per-part ffmpeg -ss/-t, every STEP-th frame; x must match FINAL), with the pupil
taken from s90lid (cx, cy, Rr: the analysis detector of record) - no re-detection. Per block, TEMPORAL CONSISTENCY on open
frames (not blink-flagged, and not within 2 samples of one): a border more than 30 px from the median of its open neighbours
(+-3 samples, 0.6 s) at the pupil column is re-searched within +-25 px of the neighbours' median curve ('relocated').
Never writes s90lid. Raw data read-only.
Per frame (cols): cx, cy, Rr (from s90lid), border a,b,c (full-frame px parabola), lash a,b,c, border_meas, lash_meas,
relocated, closed, border_y (at x = cx), open_px = cy - border_y, open_rel = open_px / Rr, occl (fraction of the pupil
CIRCLE outline above border + 6 px), blink (s90lid flag).
usage: python lid_s90border.py <subject> <LEFT|RIGHT>  -> s90border/<subject>_<eye>.npy"""
import sys, os, json, glob, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import lid_two_lines as LT
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
FIN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/analysis/results_2026-12-19_corrected_sync/FINAL_%s/gradient/%s_windows.npy"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
sub, EYE = sys.argv[1], sys.argv[2]
M = json.load(open(os.path.join(MAN, sub + ".json")))
ref = np.load(FIN % (EYE, sub), allow_pickle=True).item() if os.path.exists(FIN % (EYE, sub)) else {}
L90 = np.load(os.path.join(HERE, "s90lid", "%s_%s.npy" % (sub, EYE)), allow_pickle=True).item()
COLS = ["cx", "cy", "Rr", "ba", "bb", "bc", "la", "lb", "lc", "border_meas", "lash_meas", "relocated", "closed", "border_y", "open_px", "open_rel", "occl", "blink"]
TH = np.linspace(0, 2 * np.pi, 180, endpoint=False); R = LT.R
def detect(g, cx, cy, rr):
    """two_lines on a crop around the eye (speed), coefficients returned in full-frame px"""
    x0 = int(max(cx - 1.8 * R, 0)); x1 = int(min(cx + 1.8 * R, g.shape[1])); y0 = int(max(cy - 2.4 * R, 0)); y1 = int(min(cy + 0.9 * R, g.shape[0]))
    c = g[y0:y1, x0:x1]; D = LT.two_lines(c, (cx - x0, cy - y0, rr))
    if D["border"] is None: return None
    xs = D["xs"] + x0
    return (np.polyfit(xs, D["border"](D["xs"]) + y0, 2), np.polyfit(xs, D["lash"](D["xs"]) + y0, 2), D["measured"]["border"], D["measured"]["lash"])
def relocate(g, cx, ref_c):
    """re-search the border within +-25 px of a reference curve (column-wise smooth path on the same score map)"""
    x0 = int(max(cx - 1.8 * R, 0)); x1 = int(min(cx + 1.8 * R, g.shape[1])); yr = np.polyval(ref_c, cx)
    y0 = int(max(yr - 0.9 * R, 0)); y1 = int(min(yr + 0.9 * R, g.shape[0])); M_, _ = LT.maps(g[y0:y1, x0:x1])
    xs = np.linspace(cx - 1.3 * R, cx + 1.3 * R, 61); xc = np.clip(xs - x0, 0, M_.shape[1] - 1); rc = np.polyval(ref_c, xs) - y0
    y, _ = LT.viterbi(M_, xc, rc - 25, rc + 25); return np.polyfit(xs, y + y0, 2)
res = {}
for Rec in M['recordings']:
    if Rec['eye'] != EYE or not Rec['blocks']: continue
    fps = Rec['fps']; STEP = int(round(fps / 5))
    for b in Rec['blocks']:
        if b['name'] not in LABELS or not b['on_video'] or b['name'] not in L90: continue
        on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
        off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
        xa, xb = on - 16, off + 1
        v0, v1 = b['label_frame'] / fps + (xa - b['label_s']), b['label_frame'] / fps + (xb - b['label_s'])
        Lb = L90[b['name']]; Mi = Lb['M']; ci = {c: k for k, c in enumerate(Lb['cols'])}
        T, ROWS, FR = [], [], []
        for p in Rec['parts']:
            a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
            if e <= a: continue
            f = os.path.join(RAW, sub, p['file'])
            W = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f], capture_output=True, text=True).stdout.split()[0])
            pr = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-ss", "%.6f" % (a - p['first_frame'] / fps), "-t", "%.6f" % (e - a), "-i", f,
                                   "-vf", "select=not(mod(n\\,%d))" % STEP, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
            k = 0
            while True:
                buf = pr.stdout.read(W * 1080)
                if len(buf) < W * 1080: break
                g = np.frombuffer(buf, np.uint8).reshape(1080, W).copy(); t = a + k * STEP / fps; k += 1
                n = len(T); row = [np.nan] * len(COLS)
                if n < len(Mi):
                    cx, cy, rr = Mi[n, ci['cx']], Mi[n, ci['cy']], Mi[n, ci['Rr']]; row[COLS.index("blink")] = Mi[n, ci['blink']]; row[0:3] = [cx, cy, rr]
                    if np.isfinite(rr) and rr > 20:
                        D = detect(g, cx, cy, rr)
                        if D is None: row[COLS.index("closed")] = 1.0
                        else:
                            row[3:6] = list(D[0]); row[6:9] = list(D[1]); row[9] = float(D[2]); row[10] = float(D[3]); row[11] = 0.0; row[12] = 0.0
                    else: row[COLS.index("closed")] = 1.0
                T.append(t); ROWS.append(row); FR.append(g if False else None)
                if n < len(Mi): FR[-1] = g   # kept for the relocation pass of this block (freed after)
            pr.wait()
        if not T: continue
        T = np.array(T); x = b['label_s'] + (T - b['label_frame'] / fps); Mt = np.array(ROWS, float)
        match = len(Lb['x']) == len(x) and np.allclose(Lb['x'], x)
        # temporal consistency on open frames
        bl = np.nan_to_num(Mt[:, COLS.index("blink")]) >= 1; nearb = np.convolve(bl.astype(int), np.ones(5, int), "same") > 0
        okb = np.isfinite(Mt[:, 3]) & ~nearb; nrel = 0
        by = np.array([np.polyval(Mt[k, 3:6], Mt[k, 0]) if okb[k] else np.nan for k in range(len(Mt))])
        for k in np.where(okb)[0]:
            nb = [j for j in range(max(k - 3, 0), min(k + 4, len(Mt))) if j != k and okb[j]]
            if len(nb) < 2: continue
            med = np.median(by[nb])
            if abs(by[k] - med) > 30 and FR[k] is not None:
                xs_ = np.linspace(Mt[k, 0] - 1.3 * R, Mt[k, 0] + 1.3 * R, 25); refc = np.polyfit(xs_, np.median([np.polyval(Mt[j, 3:6], xs_) for j in nb], axis=0), 2)
                Mt[k, 3:6] = relocate(FR[k], Mt[k, 0], refc); Mt[k, COLS.index("relocated")] = 1.0; nrel += 1
        FR = None
        for k in range(len(Mt)):
            if np.isfinite(Mt[k, 3]):
                cx, cy, rr = Mt[k, 0:3]; byk = np.polyval(Mt[k, 3:6], cx); Mt[k, 13:16] = [byk, cy - byk, (cy - byk) / rr]
                ex, ey = cx + rr * np.cos(TH), cy + rr * np.sin(TH); Mt[k, 16] = float(np.mean(ey < np.polyval(Mt[k, 3:6], ex) + 6))
        res[b['name']] = dict(x=x, M=Mt, cols=COLS, x_match_s90lid=bool(match), n_relocated=nrel)
        meas = np.nanmean(Mt[:, COLS.index("border_meas")] == 1)
        print(sub, EYE, b['name'], len(x), "x identical to s90lid" if match else "X MISMATCH", "| border measured %.3f | closed %d | relocated %d" % (meas, int(np.nansum(Mt[:, 12])), nrel), flush=True)
os.makedirs(os.path.join(HERE, "s90border"), exist_ok=True)
np.save(os.path.join(HERE, "s90border", "%s_%s.npy" % (sub, EYE)), res, allow_pickle=True)
