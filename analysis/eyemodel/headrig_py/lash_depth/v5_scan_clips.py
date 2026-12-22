"""v5 step 1: scan ALL BN_070622 LEFT task clips for lid-borne scleral streak epochs (same motion test as v4_scan_streaks.py),
streaming (sequential read, rolling 31-frame buffer; no clip cache). Reference frames every STRIDE frames (10; 20 for clips
> 5000 frames). Per reference also: pupil-blob centre (gaze proxy) and the two corneal glints (goggle-fixed LEDs: their
midpoint shifts with eye TRANSLATION in the goggle much more than with gaze), so head-in-goggle shifts can be flagged.
Writes v4/scan_<clip>.json. usage: v5_scan_clips.py [workers=4]"""
import sys, os, json, glob, collections, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import v4_scan_streaks as S
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4"; CLIPDIR = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622"; X0 = 235; HW = 15
def clip_name(p): return os.path.splitext(os.path.basename(p))[0]
def glints(g, c0, rp):
    m = ((g > 235) & (np.hypot(*(np.mgrid[0:g.shape[0], 0:g.shape[1]][::-1] - np.array(c0)[:, None, None])) < 400)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m); c = sorted([(st[k, 4], cen[k]) for k in range(1, n) if st[k, 4] >= 12], key=lambda t: -t[0])[:2]
    return [list(map(float, x[1])) for x in sorted(c, key=lambda t: t[1][0])] if len(c) == 2 else None
def core(F0, buf, DEF, return_mask=False):
    import lid_two_lines as LT
    R = buf[F0]; b0 = S.blob(R)
    if b0 is None: return dict(frame=F0, ok=False, why="no pupil")
    (c0, rp) = b0; cx, cy = c0
    import border_fix as BF
    try: bf, binfo = BF.border(np.clip(R, 0, 255).astype(np.uint8), (cx, cy, rp))   # two_lines + the lash-band guard (2026-12-22)
    except Exception as e: return dict(frame=F0, ok=False, why=f"two_lines {e}")
    if bf is None: return dict(frame=F0, ok=False, why="no border")
    lidX = np.linspace(cx - 570, cx + 570, 40); lidY = bf(lidX)
    yy, xx = np.mgrid[0:1080, 0:1451]; bord = np.interp(xx, lidX, lidY); rr = np.hypot(xx - cx, yy - cy)
    win = (xx > cx + 250) & (xx < lidX.max() - 10) & (yy > bord + 3) & (yy < bord + 120) & (rr > 446)
    lidp = (xx > cx + 250) & (xx < min(cx + 650, 1440)) & (yy > bord - 130) & (yy < bord - 10)
    if win.sum() < 500 or lidp.sum() < 2000 or (yy[lidp].min() < 0): return dict(frame=F0, ok=False, why="window")
    ys, xs = np.where(lidp); ly0, ly1, lx0, lx1 = ys.min(), ys.max(), xs.min(), xs.max(); wy, wx = np.where(win); y0, y1, x0, x1 = max(wy.min() - 30, 0), min(wy.max() + 30, 1080), max(wx.min() - 30, 0), min(wx.max() + 30, 1451)
    H0 = S.hp(R); hann = cv2.createHanningWindow((lx1 - lx0, ly1 - ly0), cv2.CV_32F); Eg = np.zeros((y1 - y0, x1 - x0), np.float32); El = Eg.copy(); used = 0
    for t, G_ in buf.items():
        if t == F0: continue
        bt = S.blob(G_)
        if bt is None: continue
        dg = bt[0] - c0; (sx, sy), resp = cv2.phaseCorrelate(H0[ly0:ly1, lx0:lx1].astype(np.float32), S.hp(G_)[ly0:ly1, lx0:lx1].astype(np.float32), hann); dl = np.array([sx, sy])
        if np.linalg.norm(dl - dg) <= 1.5 or resp < 0.05 or np.linalg.norm(dg) > 8 or np.linalg.norm(dl) > 12: continue
        Hs = S.hp(G_); used += 1
        El += cv2.blur((S.shift(Hs, dl)[y0:y1, x0:x1] - H0[y0:y1, x0:x1]) ** 2, (15, 15)); Eg += cv2.blur((S.shift(Hs, dg)[y0:y1, x0:x1] - H0[y0:y1, x0:x1]) ** 2, (15, 15))
    if used < 3: return dict(frame=F0, ok=False, why=f"only {used} usable frames")
    sc = np.zeros((1080, 1451), np.float32); sc[y0:y1, x0:x1] = np.log((Eg + 1e-3) / (El + 1e-3)); streak = win & (H0 < -1.5)
    shadow = streak & (sc > 0.3) & (yy - bord > 20); sy_, sx_ = np.where(shadow)
    r = dict(frame=F0, ok=True, border_guard=binfo, used=used, pupil=[float(cx), float(cy), float(rp)], glints=glints(R, c0, rp), border_at_pupil=float(bf(cx)), lidX=lidX.tolist(), lidY=[float(v) for v in lidY],
                streak_px=int(streak.sum()), lid_borne_px_gt20=int(shadow.sum()), lid_borne_centroid=[float(sx_.mean()), float(sy_.mean())] if len(sx_) else None)
    return (r, shadow) if return_mask else r
def scan_clip(path):
    name = clip_name(path); out = f"{OUT}/scan_{name}.json"
    if os.path.exists(out): return name
    DEF = S.defects(); cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); stride = 20 if n > 5000 else 10
    buf = collections.OrderedDict(); res = []; i = 0
    while True:
        ok, im = cap.read()
        if not ok: break
        buf[i] = S.fill(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, X0:X0 + 1451], DEF)
        while len(buf) > 2 * HW + 1: buf.popitem(last=False)
        F0 = i - HW
        if F0 >= 20 and F0 % stride == 0 and len(buf) == 2 * HW + 1: res.append(core(F0, buf, DEF))
        i += 1
    json.dump(dict(clip=name, n_frames=i, stride=stride, refs=res), open(out, "w")); return name
if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    clips = sorted(glob.glob(f"{CLIPDIR}/BN_070622_LEFT_*.mp4"), key=lambda p: -os.path.getsize(p))
    with Pool(nw) as pool:
        for nm in pool.imap_unordered(scan_clip, clips): print("done", nm, flush=True)
