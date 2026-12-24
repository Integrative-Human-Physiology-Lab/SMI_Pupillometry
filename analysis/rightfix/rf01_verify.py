"""RIGHT_EYE_FIX step 1: which calib-cache index does each frame s90_final.py decodes really have?
For every block window of one subject/eye, decode EXACTLY as s90_final.py does (ffmpeg -ss a -t .. select every
STEP-th, gray), compute the calibration pass's own fingerprint (quarter-scale eye-ROI mean brightness, dark fraction)
of each decoded frame and find the cache index that matches it best, per window (offset d over -40..+40 around
s90's index fr = round(t fps)). Compare with s90's fr and with the PTS mapping (searchsorted on the PTS list).
Also counts how the blink flag differs and saves a few disagreeing frames (quarter scale) for the montage.
usage: python rf01_verify.py <subject> <LEFT|RIGHT> -> FINALFIX/RIGHT_EYE_FIX/verify_<sub>_<eye>.json + frames npz"""
import sys, os, json, glob, subprocess, numpy as np, cv2
A = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis"; sys.path.insert(0, A)
import calib_pass as cp, frametime as ft
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
OUT = "D:/Komisaruk_Lab/Iris Study/FINALFIX/RIGHT_EYE_FIX"
LABELS = ['R Pupil', 'L Pupil', 'R Scratch', 'L Scratch', 'Deep Breath', 'R Nipple', 'L Nipple', 'Harp', 'Horn']
sub, EYE = sys.argv[1], sys.argv[2]
san = lambda s: "".join(c if c.isalnum() else "_" for c in s)
M = json.load(open(os.path.join(MAN, sub + ".json"))); res = []; keep = []
for R in M['recordings']:
    if R['eye'] != EYE or not R['blocks']: continue
    fps = R['fps']; STEP = int(round(fps / 5))
    for b in R['blocks']:
        if b['name'] not in LABELS or not b['on_video']: continue
        on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
        off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
        x0, x1 = on - 16, off + 1
        v0, v1 = b['label_frame'] / fps + (x0 - b['label_s']), b['label_frame'] / fps + (x1 - b['label_s'])
        for p in R['parts']:
            a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
            if e <= a: continue
            f = os.path.join(RAW, sub, p['file']); cc = glob.glob(A + "/_cache/calib_" + san(p['file']) + "_*.npz")
            if not cc: continue
            z = np.load(cc[0]); br, dk, bl = z['bright'], z['dark'], z['blink']
            pts = ft.pts_list(f, p['frames'])
            st = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=start_time", "-of", "csv=p=0", f], capture_output=True, text=True).stdout.strip() or 0)
            W = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f],
                                   capture_output=True, text=True).stdout.split()[0])
            ss = a - p['first_frame'] / fps
            pr = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", "%.6f" % ss, "-t", "%.6f" % (e - a), "-i", f,
                                   "-vf", "select=not(mod(n\\,%d))" % STEP, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
            FB, FD, G = [], [], []; k = 0
            while True:
                buf = pr.stdout.read(W * 1080)
                if len(buf) < W * 1080: break
                g = np.frombuffer(buf, np.uint8).reshape(1080, W); g4 = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
                r = cp._roi(g4); FB.append(r.mean()); FD.append((r < cp.DARK_T).mean()); G.append(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)); k += 1
            pr.wait(); FB, FD = np.array(FB), np.array(FD); K = np.arange(len(FB))
            t = ss + K * STEP / fps; fr = np.round(t * fps).astype(int)                     # s90's lookup (file-relative)
            i_pts0 = int(np.searchsorted(pts, pts[0] + ss - 1e-4)); i_pts = i_pts0 + K * STEP      # PTS relative to first video frame
            i_st = int(np.searchsorted(pts, st + ss - 1e-4)) + K * STEP                         # PTS relative to format start_time
            best = None
            for d in range(-40, 41):
                j = fr + d; ok = (j >= 0) & (j < len(br))
                if ok.sum() < 0.8 * len(j): continue
                err = np.mean(np.abs(FB[ok] - br[j[ok]]) + 50 * np.abs(FD[ok] - dk[j[ok]]))
                if best is None or err < best[1]: best = (d, err)
            e0 = np.mean(np.abs(FB - br[np.clip(fr, 0, len(br) - 1)]) + 50 * np.abs(FD - dk[np.clip(fr, 0, len(br) - 1)]))
            itrue = fr + best[0]; ok = (itrue < len(bl)) & (fr < len(bl))
            bs, bt = bl[fr[ok]] >= 1, bl[itrue[ok]] >= 1
            row = dict(block=b['name'], file=p['file'], ss=round(ss, 4), n=len(FB), pts0=float(pts[0]), start_time=st,
                       gaps_before=int(round((pts[i_pts0] - pts[0]) * fps)) - i_pts0,
                       best_offset=int(best[0]), err_best=round(float(best[1]), 3), err_at_s90=round(float(e0), 3),
                       pts_offset=int(i_pts0 - fr[0]), start_time_offset=int(i_st[0] - fr[0]),
                       pts_offset_const=bool(np.all(i_pts - fr == i_pts0 - fr[0])),
                       s90_blink=int(bs.sum()), true_blink=int(bt.sum()), true_blinks_kept=int((bt & ~bs).sum()), open_dropped=int((bs & ~bt).sum()))
            res.append(row); print(sub, EYE, row, flush=True)
            for q in np.where(ok)[0]:
                if bs[q] != bt[q]: keep.append((b['name'], int(fr[q]), int(itrue[q]), int(bs[q]), int(bt[q]), G[q]))
json.dump(res, open(os.path.join(OUT, "verify_%s_%s.json" % (sub, EYE)), "w"), indent=1)
if keep:
    sel = keep[::max(1, len(keep) // 40)][:40]
    np.savez_compressed(os.path.join(OUT, "verify_%s_%s_frames.npz" % (sub, EYE)), block=np.array([s[0] for s in sel]), fr_s90=np.array([s[1] for s in sel]),
                        fr_true=np.array([s[2] for s in sel]), blink_s90=np.array([s[3] for s in sel]), blink_true=np.array([s[4] for s in sel]), img=np.array([s[5] for s in sel]))
print("TOTAL", sub, EYE, {k: sum(r[k] for r in res) for k in ('n', 's90_blink', 'true_blink', 'true_blinks_kept', 'open_dropped')})
