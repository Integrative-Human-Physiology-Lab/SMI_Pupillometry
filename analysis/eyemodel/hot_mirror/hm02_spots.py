"""Item 1: track the faint corneal/ocular reflections across the whole BN_070622 LEFT recording (stored frames from hm01).
Per frame (picture px = full - 235): the two big rig-LED glints (P1_T, P1_N; saturated components, the RIG_REFIT rule), the
calibrated limbus and pupil centres (calib_pass v6), and the brightest top-hat spot in windows around the positions where the
candidates predict a faint image at the reference pose:
   'med'  : the 'medium glint' (f531: 678, 534)  -- P4 of the temporal LED, or the temporal LED's mirror image, or a ghost
   'p2T'  : near P1_T + (42, -3)                 -- P2 (cornea back) of the temporal LED
   'p2N'  : near P1_N + (-37, 2)                 -- P2 of the nasal LED
   'p4N'  : near (395, 526)                      -- P4 of the nasal LED
   'post' : near the coaxial point (cornea-centre image) -- a camera-side (post) LED seen via the mirror
Windows move with P1_T (med, p2T), P1_N (p2N) or the limbus (p4N, post) so they follow the eye.
Writes _scratch/bn/spots.npz."""
import numpy as np, cv2
from scipy.ndimage import maximum_filter
S = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/bn/"
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/"
Z = [np.load(CAL + "calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"), np.load(CAL + "calib_LEFT_BN_070622_V0215_20780207_165810_1_mp4_24119.npz")]
LX = np.r_[Z[0]["limbus_x"], Z[1]["limbus_x"]]; LY = np.r_[Z[0]["limbus_y"], Z[1]["limbus_y"]]; LR = np.r_[Z[0]["limbus_R"], Z[1]["limbus_R"]]
BL = np.r_[Z[0]["blink"], Z[1]["blink"]]; PU = np.r_[Z[0]["pupil"], Z[1]["pupil"]]
pf = np.load(S + "perframe.npz"); idx = pf["idx"]; X0 = int(pf["X0"]); OFF = 235
fr = np.load(S + "frames.npy", mmap_mode="r")


def spot(img, cx, cy, hw=40, hh=30):
    """brightest top-hat spot in a window (picture px) -> x, y (centroid of the >50 % core), peak top-hat, raw peak, area"""
    x0, x1, y0, y1 = int(cx - hw), int(cx + hw), int(cy - hh), int(cy + hh)
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]: return [np.nan] * 5
    w = img[y0:y1, x0:x1].astype(np.float32); th = w - cv2.morphologyEx(w, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    th = cv2.GaussianBlur(th, (3, 3), 0); j = np.unravel_index(np.argmax(th), th.shape); pk = th[j]
    m = th > 0.5 * pk; n, lab = cv2.connectedComponents(m.astype(np.uint8)); mm = lab == lab[j]
    ys, xs = np.nonzero(mm); wts = th[ys, xs]
    return [x0 + (xs * wts).sum() / wts.sum(), y0 + (ys * wts).sum() / wts.sum(), float(pk), float(w[j]), int(mm.sum())]

rows = []
for k, g in enumerate(idx):
    if g >= len(LX) or not np.isfinite(LX[g]) or BL[g] != 0: continue
    a = np.asarray(fr[k]); pic = a[:, OFF - X0: OFF - X0 + 1451]
    cx, cy, Rl = LX[g] - OFF, LY[g] - OFF * 0, LR[g]
    yy0, yy1 = int(max(cy - 1.1 * Rl, 0)), int(min(cy + 1.1 * Rl, 1080)); xx0, xx1 = int(max(cx - 1.1 * Rl, 0)), int(min(cx + 1.1 * Rl, 1451))
    sub = pic[yy0:yy1, xx0:xx1]; m = (sub > 235).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    big = sorted([(st[i, 4], cen[i, 0] + xx0, cen[i, 1] + yy0) for i in range(1, n) if st[i, 4] >= 12], key=lambda c: -c[0])[:2]
    if len(big) < 2: continue
    (aT, xT, yT), (aN, xN, yN) = sorted(big, key=lambda c: c[1])
    if not (300 < xN - xT < 650): continue
    px, py = PU[g, 0] - OFF, PU[g, 1]
    r = [g, cx, cy, Rl, px, py, PU[g, 2], xT, yT, aT, xN, yN, aN]
    r += spot(pic, xT + 385, yT + 2, 50, 35)          # med
    r += spot(pic, xT + 42, yT + 15, 22, 20)          # p2T
    r += spot(pic, xN - 37, yN + 2, 22, 20)           # p2N
    r += spot(pic, cx - 158, cy - 4, 45, 35)          # p4N (f531: 395 vs limbus 553)
    r += spot(pic, cx, cy, 70, 50)                    # post / coaxial
    rows.append(r)
    if len(rows) % 500 == 0: print(len(rows), g, flush=True)
cols = "g lim_x lim_y lim_R pup_x pup_y pup_r T_x T_y T_a N_x N_y N_a".split()
for s in ("med", "p2T", "p2N", "p4N", "post"): cols += [s + "_x", s + "_y", s + "_th", s + "_raw", s + "_a"]
np.savez_compressed(S + "spots.npz", rows=np.array(rows, float), cols=np.array(cols))
print("done", len(rows))
