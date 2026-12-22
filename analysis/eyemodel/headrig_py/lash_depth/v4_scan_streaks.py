"""v4 step 1: scan the whole BN L Scratch clip for epochs with LID-BORNE scleral streaks (the Unity agent's shadow_qualify.py
motion test, vectorised): per reference frame (every 10 frames), window +-15 frames; globe shift dg = pupil-blob centroid shift,
lid shift dl = phase correlation of the high-passed lid patch image-right above the border; per pixel of the scleral window
under the border (x > cx+250, border+3..+120, r > 446 px), squared HP difference after shifting back by dl vs by dg (15 px box),
summed over frames with |dl - dg| > 1.5 px; score = log(E_globe/E_lid); streak = HP < -1.5; lid-borne = streak & score > 0.3.
Border = lid_two_lines on the reference frame. Sensor defects filled as in shadow_qualify. Writes v4/scan.json.
usage: v4_scan_streaks.py [workers=4]"""
import sys, os, json, numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4"; CLIPNPY = f"{OUT}/_clip_LScratch_u8.npy"
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
CLIPJ = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.json"
X0 = 235; HW = 15
def defects():
    zc = np.load(CAL, allow_pickle=False); dd = np.r_[zc["hot"], zc["dead"]].astype(int); dd = dd[(dd[:, 1] >= X0) & (dd[:, 1] < X0 + 1451)]
    D = np.zeros((1080, 1451), np.uint8); D[dd[:, 0], dd[:, 1] - X0] = 1; return cv2.dilate(D, np.ones((13, 13), np.uint8))
def fill(g, DEF):
    w = (1 - DEF).astype(np.float32); gf = g.astype(np.float32); num = cv2.GaussianBlur(gf * w, (0, 0), 4); den = cv2.GaussianBlur(w, (0, 0), 4); out = gf.copy(); m = DEF > 0; out[m] = num[m] / np.maximum(den[m], 1e-3); return out
def gaze_info():
    z = np.load(CAL, allow_pickle=False); clip = json.load(open(CLIPJ)); s0 = int(round(clip["video_start_s"] * float(z["fps"])))
    return z, s0
def blob(g):
    m = (cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + np.argmax(st[1:, 4]); return (np.array(cen[k]), np.sqrt(st[k, 4] / np.pi)) if st[k, 4] > 20000 else None
hp = lambda g: g - cv2.GaussianBlur(g, (0, 0), 4)
def shift(a, d): return cv2.warpAffine(a, np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def one(F0, return_mask=False):
    import lid_two_lines as LT
    M = np.load(CLIPNPY, mmap_mode="r"); DEF = defects(); n = M.shape[0]
    R = fill(M[F0], DEF); b0 = blob(R)
    if b0 is None: return dict(frame=F0, ok=False, why="no pupil")
    (c0, rp) = b0; cx, cy = c0
    try: Dt = LT.two_lines(np.clip(R, 0, 255).astype(np.uint8), (cx, cy, rp))
    except Exception as e: return dict(frame=F0, ok=False, why=f"two_lines {e}")
    if Dt["border"] is None: return dict(frame=F0, ok=False, why="no border")
    bf = Dt["border"]; lidX = np.linspace(cx - 570, cx + 570, 40); lidY = bf(lidX)
    yy, xx = np.mgrid[0:1080, 0:1451]; bord = np.interp(xx, lidX, lidY); rr = np.hypot(xx - cx, yy - cy)
    win = (xx > cx + 250) & (xx < lidX.max() - 10) & (yy > bord + 3) & (yy < bord + 120) & (rr > 446)
    lidp = (xx > cx + 250) & (xx < min(cx + 650, 1440)) & (yy > bord - 130) & (yy < bord - 10)
    if win.sum() < 500 or lidp.sum() < 2000: return dict(frame=F0, ok=False, why="window")
    ys, xs = np.where(lidp); ly0, ly1, lx0, lx1 = ys.min(), ys.max(), xs.min(), xs.max(); wy, wx = np.where(win); y0, y1, x0, x1 = max(wy.min() - 30, 0), min(wy.max() + 30, 1080), max(wx.min() - 30, 0), min(wx.max() + 30, 1451)
    H0 = hp(R); hann = cv2.createHanningWindow((lx1 - lx0, ly1 - ly0), cv2.CV_32F); Eg = np.zeros((y1 - y0, x1 - x0), np.float32); El = Eg.copy(); used = 0; mot = []
    for t in range(max(F0 - HW, 0), min(F0 + HW + 1, n)):
        if t == F0: continue
        G = fill(M[t], DEF); bt = blob(G)
        if bt is None: continue
        dg = bt[0] - c0; (sx, sy), resp = cv2.phaseCorrelate(H0[ly0:ly1, lx0:lx1].astype(np.float32), hp(G)[ly0:ly1, lx0:lx1].astype(np.float32), hann); dl = np.array([sx, sy])
        mot.append((t, dg.round(2).tolist(), dl.round(2).tolist(), round(float(resp), 3)))
        if np.linalg.norm(dl - dg) <= 1.5 or resp < 0.05 or np.linalg.norm(dg) > 8 or np.linalg.norm(dl) > 12: continue
        Ht = hp(G)[y0:y1, x0:x1]; used += 1
        El += cv2.blur((shift(hp(G), dl)[y0:y1, x0:x1] - H0[y0:y1, x0:x1]) ** 2, (15, 15)); Eg += cv2.blur((shift(hp(G), dg)[y0:y1, x0:x1] - H0[y0:y1, x0:x1]) ** 2, (15, 15))
    if used < 3: return dict(frame=F0, ok=False, why=f"only {used} usable frames", motions=mot)
    sc = np.zeros((1080, 1451), np.float32); sc[y0:y1, x0:x1] = np.log((Eg + 1e-3) / (El + 1e-3)); streak = win & (H0 < -1.5)
    shadow = streak & (sc > 0.3); vessel = streak & (sc < -0.3); sy_, sx_ = np.where(shadow)
    r = dict(frame=F0, ok=True, used=used, pupil=[float(cx), float(cy), float(rp)], border_at_pupil=float(bf(cx)), lidX=lidX.tolist(), lidY=[float(v) for v in lidY],
             streak_px=int(streak.sum()), lid_borne_px=int(shadow.sum()), globe_borne_px=int(vessel.sum()),
             lid_borne_centroid=[float(sx_.mean()), float(sy_.mean())] if len(sx_) else None, motions=mot)
    if return_mask: return r, shadow, R
    return r
if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4; M = np.load(CLIPNPY, mmap_mode="r"); refs = list(range(20, M.shape[0] - 20, 10))
    with Pool(nw) as pool: res = pool.map(one, refs, chunksize=4)
    z, s0 = gaze_info()
    for r in res:
        k = s0 + r["frame"]
        if k < len(z["limbus_x"]): r["limbus_calib"] = [float(z["limbus_x"][k] - X0), float(z["limbus_y"][k]), float(z["limbus_R"][k])]
    json.dump(res, open(f"{OUT}/scan.json", "w"))
    ok = [r for r in res if r["ok"]]; print(len(res), "refs,", len(ok), "ok")
    for r in sorted(ok, key=lambda r: -r["lid_borne_px"])[:30]: print(r["frame"], "lid-borne", r["lid_borne_px"], "globe", r["globe_borne_px"], "streak", r["streak_px"], "used", r["used"], "border@pupil %.0f" % r["border_at_pupil"], "pupil (%.0f,%.0f)" % tuple(r["pupil"][:2]), "centroid", None if r["lid_borne_centroid"] is None else [round(v) for v in r["lid_borne_centroid"]])
