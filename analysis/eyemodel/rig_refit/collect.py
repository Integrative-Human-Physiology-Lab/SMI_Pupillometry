"""Collect corneal glints + limbus centres for one recording (repo .venv, CPU, one process). Same rule as
LASH_MATCH/light_model/code/glint_collect.py (BN refit): frames with a v6 limbus and no blink, every STEP-th (STEP chosen for ~2500
frames per recording). Bright components (> 220 grey, >= 5 px) are stored in a WIDE box about the limbus centre (|dx| < 1.8 R,
|dy| < 0.9 R; the BN rule's 1.1 R circle misses glints that fall on the sclera, e.g. DB) with area, centroid, max grey, bbox w/h;
the glint PAIR is chosen offline (pairs.py). The rows also keep the BN rule's pair (two largest >= 12 px, > 235, within 1.1 R). RAW read-only, decoded sequentially (grab every frame; no seeking). RIGHT eye: coordinates are
flipped (x -> 1919 - x) to the left-eye convention. Also stores 8 full picture crops (flipped for right) spread over the recording.
Usage: python collect.py <rec_id> [<rec_id> ...]"""
import sys, time, numpy as np, cv2
from sessions import REC, OUT
TARGET = 2500; NCROP = 8
def run(rid):
    side, subj, parts = REC[rid]; fps = 30.0 if side == "L" else 60.0
    LX, LY, LR, BL, OFFS = [], [], [], [], []; off = 0
    for vid, cal, n in parts:
        OFFS.append(off)
        if cal is None: LX.append(np.full(n, np.nan)); LY.append(np.full(n, np.nan)); LR.append(np.full(n, np.nan)); BL.append(np.ones(n, bool))
        else:
            z = np.load(cal); assert int(z["n"]) == n and int(z["version"]) == 6, (cal, int(z["n"]), int(z["version"]))
            LX.append(z["limbus_x"]); LY.append(z["limbus_y"]); LR.append(z["limbus_R"]); BL.append(z["blink"] != 0)
        off += n
    LX, LY, LR, BL = map(np.concatenate, (LX, LY, LR, BL)); elig = np.where(np.isfinite(LX) & np.isfinite(LR) & ~BL)[0]
    step = max(1, len(elig) // TARGET); want = set(elig[::step].tolist()); ws = sorted(want); cropg = set(ws[i] for i in np.linspace(0, len(ws) - 1, NCROP + 2).astype(int)[1:-1])
    print(rid, "eligible", len(elig), "step", step, "sampled", len(want), flush=True)
    rows, comps, crops = [], [], {}; t0 = time.time()
    for (vid, cal, n), g0 in zip(parts, OFFS):
        if cal is None: continue
        cap = cv2.VideoCapture(vid); k = 0
        while True:
            if not cap.grab(): break
            g = g0 + k; k += 1
            if g not in want: continue
            ok, fr = cap.retrieve()
            if not ok: continue
            gr = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if side == "R": gr = gr[:, ::-1]
            cx, cy, R = LX[g], LY[g], LR[g]
            if side == "R": cx = 1919.0 - cx
            x0, x1, y0, y1 = int(max(cx - 1.8 * R, 0)), int(min(cx + 1.8 * R, gr.shape[1])), int(max(cy - 0.9 * R, 0)), int(min(cy + 0.9 * R, gr.shape[0]))
            sub = gr[y0:y1, x0:x1]; m = (sub > 220).astype(np.uint8)
            nn, lab, st, cen = cv2.connectedComponentsWithStats(m); cs = []
            for i in range(1, nn):
                if st[i, 4] < 5: continue
                bx, by, bw, bh = st[i, 0], st[i, 1], st[i, 2], st[i, 3]; sl = sub[by:by + bh, bx:bx + bw]; li = lab[by:by + bh, bx:bx + bw] == i
                sat = li & (sl > 235); nsat = int(sat.sum()); mx = int(sl[li].max())
                if nsat: yy, xx = np.nonzero(sat); sx_, sy_ = float(xx.mean() + bx + x0), float(yy.mean() + by + y0)
                else: sx_, sy_ = np.nan, np.nan
                cs.append((int(st[i, 4]), float(cen[i, 0] + x0), float(cen[i, 1] + y0), mx, nsat, int(bw), int(bh), sx_, sy_))
            bn = [c for c in cs if c[4] >= 12 and np.hypot(c[7] - cx, c[8] - cy) < 1.1 * R]
            big = sorted(bn, key=lambda c: -c[4])[:2]; gl = sorted(big, key=lambda c: c[7]) if len(big) == 2 else None
            rows.append([g, g / fps, cx, cy, R] + ([gl[0][7], gl[0][8], gl[1][7], gl[1][8], gl[0][4], gl[1][4]] if gl else [np.nan] * 6) + [len(cs)])
            for c in cs: comps.append([g, *c])
            if g in cropg: crops[g] = np.ascontiguousarray(gr[:, 235:1686])
            if len(rows) % 500 == 0: print(rid, len(rows), "rows, g", g, "%.0f s" % (time.time() - t0), flush=True)
        cap.release()
    rows = np.array(rows, float)
    np.savez_compressed(OUT + "glints/%s.npz" % rid, rows=rows, cols=np.array("g t_s limbus_x limbus_y limbus_R gl_t_x gl_t_y gl_n_x gl_n_y area_t area_n n_comp".split()),
                        comps=np.array(comps, float), comp_cols=np.array("g area x y max nsat w h satx saty".split()), side=side, subject=subj, fps=fps, step=step, n_elig=len(elig))
    np.savez_compressed(OUT + "crops/%s.npz" % rid, **{str(k): v for k, v in crops.items()})
    print(rid, "done", len(rows), "frames, with 2 glints", int(np.isfinite(rows[:, 5]).sum()), "%.0f s" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    for r in sys.argv[1:]: run(r)
