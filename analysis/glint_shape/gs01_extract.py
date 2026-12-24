"""GLINT_SHAPE step 1: one SEQUENTIAL decode of a whole recording (ffmpeg -> gray pipe, no seeking; RAW read-only).
Per frame: the corneal glint pair (temporal T = image-left, nasal N = image-right, left-eye convention; RIGHT eyes flipped
x -> 1919 - x as in RIG_REFIT) chosen with RIG_REFIT's pass-2 pair rule (template = that recording's median pair vector and
midpoint offset from the limbus centre, from RIG_REFIT/glints/<rid>_pairs.npz), and the medium glint M (unsaturated P1 of
the temporal LED's mirror image, ~ -0.2 x separation from N; searched as the brightest top-hat peak near the template).
Stored per frame (memmap, uint8): T crop 96x96, N crop 80x80 centred on the saturated centroid (integer), M crop 40x40
centred on its peak; meta float32 rows (see COLS). Frames with no limbus (calib v6) are still searched near the last pair.
Usage: python gs01_extract.py <rid> [max_frames or all] [stride: process every stride-th frame, e.g. 2 for the 60-fps RIGHT unit]"""
import sys, os, time, subprocess, json, numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eyemodel", "rig_refit"))
from sessions import REC
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/glints/"
OUT = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
ST, SN, SM = 96, 80, 40
COLS = ("g limbus_x limbus_y limbus_R blink t_x t_y t_sat n_x n_y n_sat m_x m_y m_peak m_bg m_tophat n_comp frame_mean "
        "t_x0 t_y0 n_x0 n_y0 m_x0 m_y0").split()
W, H = 1920, 1080

def template(rid):
    z = np.load(RR + rid + "_pairs.npz"); R = z["rows"]; ok = np.isfinite(R[:, 5])
    v = np.c_[R[ok, 7] - R[ok, 5], R[ok, 8] - R[ok, 6], (R[ok, 5] + R[ok, 7]) / 2 - R[ok, 2], (R[ok, 6] + R[ok, 8]) / 2 - R[ok, 3]]
    tv = np.median(v, 0)
    m = np.load(RR + rid + "_med.npz"); M = m["rows"]; mo = []
    gi = {int(g): i for i, g in enumerate(R[:, 0])}
    for r in M:
        i = gi.get(int(r[0]))
        if i is not None and ok[i]: mo.append([r[1] - R[i, 7], r[2] - R[i, 8]])
    mv = np.median(np.array(mo), 0) if len(mo) > 20 else np.array([-0.2 * tv[0], 14.0])
    if not np.all(np.isfinite(mv)): mv = np.array([-0.2 * tv[0], 14.0])   # no medium glint found by RIG_REFIT (DB_R, NS_R)
    return tv, mv

def crop(gr, cx, cy, s):
    x0, y0 = int(round(cx)) - s // 2, int(round(cy)) - s // 2
    out = np.zeros((s, s), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if xb > xa and yb > ya: out[ya - y0:yb - y0, xa - x0:xb - x0] = gr[ya:yb, xa:xb]
    return out, x0, y0

def run(rid, maxf=None, stride=1):
    side, subj, parts = REC[rid]; fps = 30.0 if side == "L" else 60.0
    tv, mv = template(rid)
    N = sum(n // stride + 1 for _, cal, n in parts if cal is not None)
    if maxf is not None: N = min(N, int(maxf))
    os.makedirs(OUT, exist_ok=True); base = OUT + rid
    CT = np.lib.format.open_memmap(base + "_T.npy", "w+", np.uint8, (N, ST, ST))
    CN = np.lib.format.open_memmap(base + "_N.npy", "w+", np.uint8, (N, SN, SN))
    CM = np.lib.format.open_memmap(base + "_M.npy", "w+", np.uint8, (N, SM, SM))
    META = np.full((N, len(COLS)), np.nan, np.float32)
    k = 0; off = 0; t0 = time.time(); last = None; k5 = np.ones((5, 5), np.uint8)
    for vid, cal, n in parts:
        if cal is None: off += n; continue
        z = np.load(cal); LX, LY, LR, BL = z["limbus_x"], z["limbus_y"], z["limbus_R"], z["blink"]
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "3", "-i", vid] + (["-vf", "select=not(mod(n\\,%d))" % stride, "-fps_mode", "passthrough"] if stride > 1 else []) + ["-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             stdout=subprocess.PIPE, bufsize=W * H * 2)
        for j in range(0, n, stride):
            if k >= N: break
            b = p.stdout.read(W * H)
            if len(b) < W * H: break
            gr = np.frombuffer(b, np.uint8).reshape(H, W)
            if side == "R": gr = gr[:, ::-1]
            cx, cy, R = float(LX[j]), float(LY[j]), float(LR[j])
            if side == "R" and np.isfinite(cx): cx = 1919.0 - cx
            row = META[k]; row[0] = off + j; row[1:5] = cx, cy, R, BL[j]; row[17] = gr[::8, ::8].mean()
            if np.isfinite(cx) and np.isfinite(R): bx, by, bR = cx, cy, R
            elif last is not None: bx, by, bR = last
            else: k += 1; continue
            x0, x1 = int(max(bx - 1.8 * bR, 0)), int(min(bx + 1.8 * bR, W)); y0, y1 = int(max(by - 0.9 * bR, 0)), int(min(by + 0.9 * bR, H))
            sub = gr[y0:y1, x0:x1]
            # half-resolution component search, refined at full resolution (same >235 / >=12 px rule)
            nn, lab, st, cen = cv2.connectedComponentsWithStats((sub[::2, ::2] > 235).astype(np.uint8), connectivity=8)
            cs = []
            for i in np.where(st[1:, 4] >= 2)[0] + 1:
                bx0, by0 = max(2 * st[i, 0] - 3, 0), max(2 * st[i, 1] - 3, 0); bx1, by1 = 2 * (st[i, 0] + st[i, 2]) + 3, 2 * (st[i, 1] + st[i, 3]) + 3
                w_ = sub[by0:by1, bx0:bx1] > 235; a_ = int(w_.sum())
                if a_ < 12: continue
                yy_, xx_ = np.nonzero(w_); cs.append((xx_.mean() + bx0 + x0, yy_.mean() + by0 + y0, a_))
            cs = np.array(cs, float).reshape(-1, 3)
            row[16] = len(cs); best = None
            if len(cs) >= 2:
                dx = cs[None, :, 0] - cs[:, None, 0]; dy = cs[None, :, 1] - cs[:, None, 1]
                dv = np.hypot(dx - tv[0], dy - tv[1]); mid = np.hypot((cs[:, None, 0] + cs[None, :, 0]) / 2 - bx - tv[2], (cs[:, None, 1] + cs[None, :, 1]) / 2 - by - tv[3])
                sc = dv / 20 + mid / 60 - 0.5 * np.log(cs[:, None, 2] + cs[None, :, 2])
                okp = (dx > 0.8 * bR) & (dx < 2.3 * bR) & (np.abs(dy) < 0.25 * bR) & (dv <= 0.13 * bR)
                if okp.any():
                    sc[~okp] = np.inf; i, j2 = np.unravel_index(np.argmin(sc), sc.shape); best = (sc[i, j2], cs[i], cs[j2])
            if best is not None:
                _, a, c = best; row[5:11] = a[0], a[1], a[2], c[0], c[1], c[2]
                CT[k], row[18], row[19] = crop(gr, a[0], a[1], ST); CN[k], row[20], row[21] = crop(gr, c[0], c[1], SN)
                last = ((a[0] + c[0]) / 2 - tv[2], (a[1] + c[1]) / 2 - tv[3], bR)
                # medium glint: brightest white-top-hat peak within +-18 px of N + template offset
                mx, my = c[0] + mv[0], c[1] + mv[1]; w, w0, w1 = crop(gr, mx, my, 72)
                th = cv2.morphologyEx(w, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
                ii = th[18:54, 18:54].astype(float); ii = cv2.GaussianBlur(ii, (5, 5), 1.0)
                py, px = np.unravel_index(np.argmax(ii), ii.shape); px += 18; py += 18
                row[11], row[12] = w0 + px, w1 + py; row[13] = w[py, px]; row[14] = np.percentile(w, 20); row[15] = th[py, px]
                CM[k], row[22], row[23] = crop(gr, w0 + px, w1 + py, SM)
            k += 1
            if k % 5000 == 0: print(rid, k, "/", N, "%.0f s" % (time.time() - t0), "pairs %.2f" % np.isfinite(META[:k, 5]).mean(), flush=True)
        p.stdout.close(); p.kill(); p.wait(); off += n
        if k >= N: break
    META = META[:k]; CT.flush(); CN.flush(); CM.flush()
    np.savez(base + "_meta.npz", meta=META, cols=np.array(COLS), fps=fps, side=side, subject=subj, n=k, tv=tv, mv=mv)
    print(rid, "done", k, "frames, pairs %.3f" % np.isfinite(META[:, 5]).mean(), "%.0f s" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    a = sys.argv
    run(a[1], None if len(a) < 3 or a[2] == "all" else a[2], int(a[3]) if len(a) > 3 else 1)
