"""Puzzle 1 (N2 glint): per recording, from the RIG_REFIT stored bright components (> 220 grey, >= 5 px, wide box; read-only):
presence (a component 20..160 px image-right of the nasal glint in the anatomical frame, |dy| < 30), per 5-min block; offset as a
fraction of the glint-pair separation; rigidity (frame-to-frame scatter of the offset and its slope on gaze ~ limbus - nasal glint);
saturated area relative to the nasal glint. -> PUZZLES/p1/n2.json, printed table"""
import glob, os, json, numpy as np
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/glints/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/p1/"; os.makedirs(OUT, exist_ok=True); res = {}
for f in sorted(glob.glob(RR + "*_pairs.npz")):
    rid = os.path.basename(f)[:-10]; P = np.load(f)["rows"]; P = P[np.isfinite(P[:, 5])]
    if len(P) < 100: continue
    C = np.load(RR + rid + ".npz")["comps"]; byg = {}
    for c in C: byg.setdefault(int(c[0]), []).append(c)
    rows = []
    for r in P:
        best = None
        for c in byg.get(int(r[0]), []):
            dx, dy = c[2] - r[7], c[3] - r[8]
            if 20 < dx < 160 and abs(dy) < 30 and (best is None or c[1] > best[1]): best = c
        sep = r[7] - r[5]
        rows.append([r[1], 1.0 if best is not None else 0.0, (best[2] - r[7]) / sep if best is not None else np.nan, best[2] - r[7] if best is not None else np.nan,
                     best[3] - r[8] if best is not None else np.nan, best[5] if best is not None else np.nan, r[10], r[2] - r[7], r[3] - r[8]])
    A = np.array(rows); blk = (A[:, 0] // 300).astype(int); pres = [float(A[blk == b, 1].mean()) for b in np.unique(blk)]
    h = A[:, 1] > 0; o = dict(n=len(A), present=float(A[:, 1].mean()), per_block=[round(p, 2) for p in pres])
    if h.sum() > 50:
        X = np.c_[np.ones(h.sum()), A[h, 7], A[h, 8]]; bx = np.linalg.lstsq(X, A[h, 3], rcond=None)[0]; by = np.linalg.lstsq(X, A[h, 4], rcond=None)[0]
        o.update(frac_of_sep=[round(float(v), 4) for v in np.percentile(A[h, 2], [10, 50, 90])], dx_px=round(float(np.median(A[h, 3])), 1), dy_px=round(float(np.median(A[h, 4])), 1),
                 dx_sd=round(float(np.std(A[h, 3])), 2), dy_sd=round(float(np.std(A[h, 4])), 2), slope_dx_on_gaze_xy=np.round(bx[1:], 4).tolist(), slope_dy_on_gaze_xy=np.round(by[1:], 4).tolist(),
                 sat_area_ratio_to_nasal=round(float(np.median(A[h, 5] / A[h, 6])), 3))
    res[rid] = o; print(rid, json.dumps(o), flush=True)
json.dump(res, open(OUT + "n2.json", "w"), indent=1)
