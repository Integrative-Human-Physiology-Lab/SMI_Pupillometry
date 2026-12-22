"""Lash 3D reconstruction, step A (CPU): frame set + per-frame geometry + real LASH and LASH-SHADOW ridge maps.
Clip read SEQUENTIALLY (never seek). Frames: every frame in [b-12, b+18] around each blink + steady open frames every 40
frames elsewhere (the 20 with the widest gaze spread kept). Per frame: picture area (x 235..1686), pupil ellipse (dark
blob; carried through blinks), upper lid contour = GUI reference (GUI_RECORDS/<record>/lidref_f*.npz, READ ONLY) when
present, else automatic (open eye: analysis/lid_margin.detect; blink: lowest strong dark ridge per column, RANSAC
parabola), and two ridge maps (skimage Sato, black ridges) in an eye-centred crop: LASH = thin ridges (sigma 1-2 px)
above the lid contour and over the eye, SHADOW = soft ridges (sigma 3-6 px) below the lid on the eye (sclera/iris).
usage: lash_frames.py clip.mp4 out_dir gui_record_dir blink1,blink2,...  [limbus_r_px]"""
import sys, os, glob, json, numpy as np, cv2
from skimage.filters import sato
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry")
from analysis import lid_margin
clip, od, gui = sys.argv[1:4]; blinks = [int(v) for v in sys.argv[4].split(",")]; RL = float(sys.argv[5]) if len(sys.argv) > 5 else 393.7
os.makedirs(od, exist_ok=True); X0, X1 = 235, 1686
# stuck (hot / dead) sensor pixels: the recording's calibration map, (row, col) in the 1920 x 1080 frame (as analyze()
# in iris_inspect_qt.py uses it); padded by 6 px (the GUI's defect_pad) and filled by normalised convolution BEFORE any
# ridge / log-gradient / event computation, so they cannot make fake strands or rings
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
DEF = np.zeros((1080, X1 - X0), np.uint8)
if os.path.exists(CAL):
    zc = np.load(CAL, allow_pickle=False); dd = np.r_[zc["hot"], zc["dead"]].astype(int); dd = dd[(dd[:, 1] >= X0) & (dd[:, 1] < X1)]
    DEF[dd[:, 0], dd[:, 1] - X0] = 1; DEF = cv2.dilate(DEF, np.ones((13, 13), np.uint8))
def fill_defects(g):
    if not DEF.any(): return g
    w = (1 - DEF).astype(np.float32); gf = g.astype(np.float32)
    num = cv2.GaussianBlur(gf * w, (0, 0), 4); den = cv2.GaussianBlur(w, (0, 0), 4); out = gf.copy(); m = DEF > 0
    out[m] = num[m] / np.maximum(den[m], 1e-3); return np.clip(out, 0, 255).astype(np.uint8)
want = set(); phase = {}
for b in blinks:
    for k in range(b - 12, b + 19): want.add(k); phase[k] = f"blink{b}{k - b:+d}"
def pupil(g):
    sm = cv2.GaussianBlur(g, (0, 0), 3); m = (sm < 0.35 * np.median(sm)).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    c = [k for k in range(1, n) if 8000 < st[k, 4] < 0.2 * g.size]
    if not c: return None
    k = min(c, key=lambda k: np.hypot(cen[k][0] - g.shape[1] / 2, cen[k][1] - g.shape[0] / 2)); B = cv2.morphologyEx((lab == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cc = max(cs, key=len)
    if len(cc) < 40: return None
    (x, y), (a, b), _ = cv2.fitEllipse(cc); fill = st[k, 4] / (np.pi * a * b / 4 + 1)
    return (x, y, (a + b) / 4) if (min(a, b) / max(a, b) > 0.8 and fill > 0.8) else None
# pass 1: sequential read; keep the wanted blink frames + every 40th as steady candidates (with pupil)
cap = cv2.VideoCapture(clip); keep = {}; steady = []; i = 0; lastP = None
while True:
    ok = cap.grab()
    if not ok: break
    if i in want or i % 40 == 0:
        ok, f = cap.retrieve(); g = fill_defects(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[:, X0:X1].copy()); p = pupil(g)
        if p is not None: lastP = p
        if i in want: keep[i] = (g, p, lastP)
        elif p is not None and all(abs(i - b) > 25 for b in blinks): steady.append((i, g, p))
    i += 1
nread = i
# 20 steady frames with the widest gaze spread (greedy farthest-point on pupil centre)
sel = []
if steady:
    P = np.array([s[2][:2] for s in steady]); sel = [int(np.argmin(np.hypot(*(P - np.median(P, 0)).T)))]
    while len(sel) < min(20, len(steady)): d = np.min([np.hypot(*(P - P[j]).T) for j in sel], axis=0); sel.append(int(np.argmax(d)))
for j in sel: i, g, p = steady[j]; keep[i] = (g, p, p); phase[i] = "steady"
# GUI lid references (read only)
refs = {}
for f in glob.glob(os.path.join(gui, "lidref_f*.npz")):
    z = np.load(f, allow_pickle=False); refs[int(z["frame"])] = np.array(z["pts"], float)
def ransac_parabola(xs, ys, cx, thr=6.0, n=400):
    best = None; rng = np.random.default_rng(0)
    if len(xs) < 8: return None
    for _ in range(n):
        s = rng.choice(len(xs), 3, replace=False)
        try: c = np.polyfit(xs[s] - cx, ys[s], 2)
        except Exception: continue
        inl = np.abs(np.polyval(c, xs - cx) - ys) < thr
        if best is None or inl.sum() > best[1].sum(): best = (c, inl)
    c = np.polyfit(xs[best[1]] - cx, ys[best[1]], 2); return np.array([c[0], c[1] - 2 * c[0] * cx, c[2] - c[1] * cx + c[0] * cx * cx])   # in absolute x
index = []
for i in sorted(keep):
    g, p, pc = keep[i]
    if pc is None: continue
    cx, cy, rp = pc
    # crop: eye-centred
    x0, x1 = int(max(0, cx - 1.8 * RL)), int(min(g.shape[1], cx + 1.8 * RL)); y0, y1 = int(max(0, cy - 2.0 * RL)), int(min(g.shape[0], cy + 1.25 * RL))
    G = g[y0:y1, x0:x1].astype(np.float32) / 255.0
    thin = sato(G, sigmas=[1, 1.5, 2], black_ridges=True); soft = sato(G, sigmas=[3, 4.5, 6], black_ridges=True)
    # PRIMARY lash/shadow observable (Valentin): log-gradient magnitude (illumination-independent; as loggrad_view)
    Lg = np.log(cv2.GaussianBlur(g[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.2) + 12.0); lgm = np.hypot(cv2.Sobel(Lg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lg, cv2.CV_32F, 0, 1, ksize=3))
    src = "auto"; lid = None
    if i in refs:
        pts = refs[i]; lid = np.polyfit(pts[:, 0] - X0, pts[:, 1], 2); src = "gui"   # GUI clicks are FULL-frame x (vertex at x~834 for pupil ~801 full) -> picture x
    elif p is not None:
        c, n, _ = lid_margin.detect(g, cx, cy, rp); lid = c if (c is not None and n >= 12) else None; src = "auto_open" if lid is not None else src
    if lid is None:   # blink / failed: lowest strong dark ridge per column within the eye span
        xs, ys = [], []
        Rr = cv2.GaussianBlur(soft, (0, 0), 2)
        for X in range(int(cx - 1.4 * RL), int(cx + 1.4 * RL), 4):
            j = X - x0
            if j < 0 or j >= Rr.shape[1]: continue
            col = Rr[:, j]; thr = np.percentile(col, 97)
            cand = np.where(col > thr)[0]
            if cand.size: xs.append(X); ys.append(y0 + cand.max())
        lid = ransac_parabola(np.array(xs, float), np.array(ys, float), cx); src = "auto_blink" if lid is not None else "none"
    yy, xx = np.mgrid[y0:y1, x0:x1]
    if lid is not None:
        ylid = np.polyval(lid, xx); above = yy < ylid - 3; below = yy > ylid + 3
    else: above = np.zeros_like(G, bool); below = np.zeros_like(G, bool)
    eyeR = np.hypot(xx - cx, yy - cy) < 1.45 * RL
    lash = thin * (above | (below & eyeR)); shadow = soft * (below & eyeR)
    q = lambda a: np.clip(a / (np.percentile(a[a > 0], 99.5) if (a > 0).any() else 1) * 255, 0, 255).astype(np.uint8)
    np.savez_compressed(os.path.join(od, f"f{i:05d}.npz"), frame=i, phase=phase.get(i, ""), crop=np.array([x0, y0, x1, y1]), gray=g[y0:y1, x0:x1], lash=q(lash), shadow=q(shadow), loggrad=np.clip(lgm / 0.6 * 255, 0, 255).astype(np.uint8), defects=DEF[y0:y1, x0:x1],
                        pupil=np.array(p if p is not None else [np.nan] * 3), pupil_carried=np.array(pc), lid=np.array(lid if lid is not None else [np.nan] * 3), lid_src=src)
    index.append(dict(frame=i, phase=phase.get(i, ""), lid_src=src, pupil_seen=p is not None))
json.dump(dict(clip=clip, frames_read=nread, n=len(index), frames=index, gui_refs=sorted(refs)), open(os.path.join(od, "index.json"), "w"), indent=1)
print(f"{len(index)} frames ({sum(1 for f in index if f['phase'] == 'steady')} steady), lid sources: " + str({s: sum(1 for f in index if f['lid_src'] == s) for s in set(f['lid_src'] for f in index)}) + f"; GUI refs {sorted(refs)}")
