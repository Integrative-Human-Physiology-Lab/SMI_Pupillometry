"""Random spot-check sheet of s90border (for Valentin's eyes): N frames drawn across subject x eye (balanced, relocated frames
over-sampled 1 in 4), each re-decoded through the same pipeline as lid_s90frames / lid_s90border. Drawn on the real frame:
BORDER cyan (solid = measured, dashed = relocated by temporal consistency), LASH line yellow (dashed = estimated), the old
s90lid 'margin' lid thin red (comparison), pupil circle green. White-on-black labels. usage: spotcheck_border.py N out.png [seed]"""
import sys, os, json, glob, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests"; RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW"
N, out = int(sys.argv[1]), sys.argv[2]; rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 7)
files = sorted(glob.glob(os.path.join(HERE, "s90border", "*.npy"))); picks = []
for k in range(N):
    f = files[k % len(files)]; B = np.load(f, allow_pickle=True).item(); bl = rng.choice(sorted(B)); Mt = B[bl]["M"]; C = B[bl]["cols"]
    ok = np.isfinite(Mt[:, C.index("ba")]); rel = ok & (Mt[:, C.index("relocated")] == 1)
    pool = np.where(rel)[0] if (k % 4 == 3 and rel.any()) else np.where(ok)[0]
    if len(pool): picks.append((os.path.basename(f)[:-4], bl, int(rng.choice(pool))))
def grab(sub, EYE, bname, idx):
    M = json.load(open(os.path.join(MAN, sub + ".json")))
    for Rec in M['recordings']:
        if Rec['eye'] != EYE: continue
        fps = Rec['fps']; STEP = int(round(fps / 5))
        for b in Rec['blocks']:
            if b['name'] != bname or not b['on_video']: continue
            on = b['stim_on_s'] if b['stim_on_s'] is not None else b['label_s'] + 3
            off = b['stim_off_s'] if b['stim_off_s'] is not None else (b['end_s'] if b['end_s'] else on + 20)
            v0, v1 = b['label_frame'] / fps + (on - 16 - b['label_s']), b['label_frame'] / fps + (off + 1 - b['label_s']); n = 0
            for p in Rec['parts']:
                a, e = max(v0, p['first_frame'] / fps), min(v1, (p['first_frame'] + p['frames']) / fps)
                if e <= a: continue
                f = os.path.join(RAW, sub, p['file'])
                W = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", f], capture_output=True, text=True).stdout.split()[0])
                pr = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-ss", "%.6f" % (a - p['first_frame'] / fps), "-t", "%.6f" % (e - a), "-i", f,
                                       "-vf", "select=not(mod(n\\,%d))" % STEP, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
                while True:
                    buf = pr.stdout.read(W * 1080)
                    if len(buf) < W * 1080: break
                    if n == idx: pr.kill(); return np.frombuffer(buf, np.uint8).reshape(1080, W).copy()
                    n += 1
                pr.wait()
    return None
def dashed(img, pts, col, t):
    for k in range(0, len(pts) - 1, 2): cv2.line(img, tuple(pts[k]), tuple(pts[k + 1]), col, t, cv2.LINE_AA)
tiles = []
for name, bl, k in picks:
    sub, EYE = name.rsplit("_", 1); g = grab(sub, EYE, bl, k)
    if g is None: continue
    B = np.load(os.path.join(HERE, "s90border", name + ".npy"), allow_pickle=True).item()[bl]; Mt, C = B["M"], B["cols"]; r = Mt[k]
    L = np.load(os.path.join(HERE, "s90lid", name + ".npy"), allow_pickle=True).item()[bl]; lr = L["M"][k]; lc = L["cols"]
    im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); cx, cy, rr = r[0:3]; xs = np.arange(int(cx - 700), int(cx + 700), 6)
    if np.isfinite(lr[lc.index("a")]): cv2.polylines(im, [np.c_[xs, np.polyval(lr[[lc.index("a"), lc.index("b"), lc.index("c")]], xs)].astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA)
    pl = np.c_[xs, np.polyval(r[6:9], xs)].astype(np.int32); (cv2.polylines(im, [pl], False, (0, 230, 255), 2, cv2.LINE_AA) if r[C.index("lash_meas")] == 1 else dashed(im, pl, (0, 230, 255), 2))
    pb = np.c_[xs, np.polyval(r[3:6], xs)].astype(np.int32); (dashed(im, pb, (255, 255, 0), 3) if r[C.index("relocated")] == 1 else cv2.polylines(im, [pb], False, (255, 255, 0), 3, cv2.LINE_AA))
    rejf = "pupil_rejected" in C and r[C.index("pupil_rejected")] == 1
    cv2.circle(im, (int(cx), int(cy)), int(rr), (0, 0, 255) if rejf else (0, 200, 0), 3 if rejf else 1, cv2.LINE_AA)   # rejected pupil: red
    y0 = int(max(cy - 650, 0)); crop = im[y0:y0 + 900, max(int(cx) - 700, 0):int(cx) + 700]
    t = cv2.copyMakeBorder(cv2.resize(crop, (420, 270)), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(0, 0, 255) if rejf else (90, 90, 90)); band = np.zeros((40, t.shape[1], 3), np.uint8)
    cv2.putText(band, f"{sub} {EYE} {bl} x={B['x'][k]:+.1f}s", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    fl = ("RELOCATED " if r[C.index("relocated")] == 1 else "") + ("PUPIL REJECTED " if "pupil_rejected" in C and r[C.index("pupil_rejected")] == 1 else "") + ("FROZEN " if "pupil_frozen" in C and r[C.index("pupil_frozen")] == 1 else "")
    cv2.putText(band, fl + f"open {r[C.index('open_px')]:.0f}px occl {r[C.index('occl')]:.2f}" + (" blink" if r[C.index('blink')] == 1 else ""), (5, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(np.vstack([band, t])); print(name, bl, k, flush=True)
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
img = np.vstack([np.hstack(tiles[q:q + 5]) for q in range(0, len(tiles), 5)])
leg = np.zeros((32, img.shape[1], 3), np.uint8); x = 8
for col, txt in (((255, 255, 0), "BORDER (two-line detector; dashed = relocated)"), ((0, 230, 255), "LASH line (dashed = estimated)"), ((0, 0, 255), "old s90lid margin lid"), ((0, 200, 0), "pupil (s90)"), ((0, 0, 255), "pupil rejected by the analysis (red circle + frame; open/occl = NaN)")):
    cv2.rectangle(leg, (x, 8), (x + 16, 24), col, -1); cv2.putText(leg, txt, (x + 22, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA); x += 40 + 9 * len(txt)
cv2.imwrite(out, np.vstack([leg, img]))
