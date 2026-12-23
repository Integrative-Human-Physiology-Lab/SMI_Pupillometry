"""Collect corneal glints + limbus centres over the WHOLE BN_070622 LEFT recording (repo .venv, CPU, one process).
RAW video read-only, decoded sequentially (cv2 seeking is unreliable on the Cloner H.264). Global frame g = part-0 frame, then
49380 + part-1 frame (fullrec convention). Frames used: limbus calibration v6 present (limbus_x finite), not a v6 blink, every
STEP-th such frame. For each: every saturated component (> 235 grey, >= 5 px) within 1.1 x limbus radius of the limbus centre
(FULL-FRAME px), with area and centroid; the two largest (>= 12 px) are the rig-LED glints (the v5_scan_clips.glints rule).
A 3rd, smaller component between them would be a camera-side LED (SMI_GOGGLE_PHOTOS README) - kept for the corneal check.
Writes ../glints.npz and a few full-res crops for pictures (../_scratch/crops.npz)."""
import numpy as np, cv2, time
RAW = "C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/"
PARTS = [RAW + "LEFT_BN_070622V0215_20780207_165810.mp4", RAW + "LEFT_BN_070622_V0215_20780207_165810_1.mp4"]
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/"
Z = [np.load(CAL + "calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"), np.load(CAL + "calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz")]
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"; STEP = 12; CROP_EVERY = 40
LX = np.r_[Z[0]["limbus_x"], Z[1]["limbus_x"]]; LY = np.r_[Z[0]["limbus_y"], Z[1]["limbus_y"]]; LR = np.r_[Z[0]["limbus_R"], Z[1]["limbus_R"]]
BL = np.r_[Z[0]["blink"], Z[1]["blink"]]
elig = np.where(np.isfinite(LX) & (BL == 0))[0]; want = set(elig[::STEP].tolist()); print("eligible", len(elig), "sampled", len(want), flush=True)
rows = []; comps = []; crops = {}; t0 = time.time(); g0 = 0
for p, path in enumerate(PARTS):
    cap = cv2.VideoCapture(path); k = 0
    while True:
        ok = cap.grab()
        if not ok: break
        g = g0 + k; k += 1
        if g not in want: continue
        ok, fr = cap.retrieve()
        if not ok: continue
        gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); cx, cy, R = LX[g], LY[g], LR[g]
        x0, x1, y0, y1 = int(max(cx - 1.1 * R, 0)), int(min(cx + 1.1 * R, gr.shape[1])), int(max(cy - 1.1 * R, 0)), int(min(cy + 1.1 * R, gr.shape[0]))
        sub = gr[y0:y1, x0:x1]; yy, xx = np.mgrid[y0:y1, x0:x1]; m = ((sub > 235) & (np.hypot(xx - cx, yy - cy) < 1.1 * R)).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m); cs = [(int(st[i, 4]), float(cen[i, 0] + x0), float(cen[i, 1] + y0)) for i in range(1, n) if st[i, 4] >= 5]
        big = sorted([c for c in cs if c[0] >= 12], key=lambda c: -c[0])[:2]; gl = sorted(big, key=lambda c: c[1]) if len(big) == 2 else None
        rows.append([g, cx, cy, R] + ([gl[0][1], gl[0][2], gl[1][1], gl[1][2], gl[0][0], gl[1][0]] if gl else [np.nan] * 6) + [len(cs)])
        for c in cs: comps.append([g, *c])
        if len(rows) % CROP_EVERY == 0: crops[g] = gr[:, 235:1686].copy()
        if len(rows) % 500 == 0: print(len(rows), "rows, g", g, "%.0f s" % (time.time() - t0), flush=True)
    g0 += int(Z[p]["n"]); cap.release()
rows = np.array(rows, float); np.savez_compressed(OUT + "glints.npz", rows=rows, cols=np.array("g limbus_x limbus_y limbus_R gl_t_x gl_t_y gl_n_x gl_n_y area_t area_n n_comp".split()), comps=np.array(comps, float))
np.savez_compressed(OUT + "_scratch/crops.npz", **{str(k): v for k, v in crops.items()})
print("done", len(rows), "frames, with 2 glints", int(np.isfinite(rows[:, 4]).sum()), "%.0f s" % (time.time() - t0), flush=True)
