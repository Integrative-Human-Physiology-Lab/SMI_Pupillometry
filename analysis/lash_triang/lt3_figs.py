"""STEP 3 figures: per lash, raw crops x4 (nearest neighbour) of 8 frames spanning the lid angles, train (T) and HELD-OUT (H) marked:
top = raw only, bottom = raw + tracked 2D lash (cyan) + the triangulated 3D lash reprojected with that frame's lid pose (red; root dot
on the root curve, yellow). Plus REVIEW/S3_summary.png: per-lash error vs lid angle, interleave / block / shuffled-pose null.
usage: lt3_figs.py [mode]"""
import sys, os, json, numpy as np, cv2
import lt_common as C, lt_pose as P, lt3_triang as TR
mode = sys.argv[1] if len(sys.argv) > 1 else "interleave"
PREFIX = os.environ.get("LT_FIG_PREFIX", "triang_"); R = json.load(open(C.OUT + f"step3/{PREFIX}{mode}.json"))
if PREFIX == "triang3_":
    import lt3b_triang as T3
    P.load = lambda g: T3.load_pose(g); P.view = T3.view; T = json.load(open(C.OUT + "step2/tracks.json"))
for nm, r in R.items():
    m = np.array(list(r["marks"].values())); X = TR.lash(m)
    errs = {**{int(g): ("T", e) for g, e in r["train_err_px"].items()}, **{int(g): ("H", e) for g, e in r["heldout_err_px"].items()}}
    gs = sorted(errs); hs = [g for g in gs if errs[g][0] == "H"]; ts = [g for g in gs if errs[g][0] == "T"]
    pick = sorted(set([hs[int(k)] for k in np.linspace(0, len(hs) - 1, 4)] + [ts[int(k)] for k in np.linspace(0, len(ts) - 1, 4)]))
    cells = []
    for g in pick:
        im = C.frame(g); v = P.view(P.load(g)); q, _ = C.project(X, v); Q = np.array(T[r.get("spec", nm).split("+")[0].split(":")[0]]["frames"][str(g)]["poly"])
        allp = np.vstack([q, Q]); c = allp.mean(0); w = int(np.clip(max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])) + 30, 80, 160))
        x0 = int(np.clip(c[0] - w / 2, 0, C.W - w)); y0 = int(np.clip(c[1] - w / 2, 0, C.H - w)); z = 4
        a = cv2.resize(cv2.cvtColor(C.to_u8(im[y0:y0 + w, x0:x0 + w]), cv2.COLOR_GRAY2BGR), (w * z, w * z), interpolation=cv2.INTER_NEAREST); b = a.copy()
        pp = lambda P_: np.round((P_ - [x0, y0]) * z + z / 2).astype(np.int32)
        cv2.polylines(b, [pp(Q)], False, (255, 255, 0), 1, cv2.LINE_AA); cv2.polylines(b, [pp(q)], False, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(b, tuple(pp(q[:1])[0]), 4, (0, 255, 255), -1)
        kind, e = errs[g]; C.put(b, [f"g{g} {'HELD-OUT' if kind == 'H' else 'train'}  a_r {P.load(g)['a_r']:+.1f}  err {e:.1f} px"], scale=0.5, col=(0, 255, 255))
        cell = np.vstack([a, b]); cells.append(cv2.resize(cell, (320, 640), interpolation=cv2.INTER_NEAREST))
    rows = [np.hstack(cells[i:i + 4]) for i in range(0, len(cells), 4)]; wd = max(x.shape[1] for x in rows)
    rows = [np.hstack([x, np.zeros((x.shape[0], wd - x.shape[1], 3), np.uint8)]) for x in rows]
    mk = r["marks"]
    hd = C.header(wd, [f"STEP 3 {nm} ({mode}): ONE rigid 3D lash in the lid frame, seen through {r.get('n_gated', r.get('n_frames'))} lid poses (a_r {r['a_r_range_deg'][0]:+.1f}..{r['a_r_range_deg'][1]:+.1f} deg)",
                       f"train median {r['train_median_px']} px | HELD-OUT median {r['heldout_median_px']} px, p90 {r['heldout_p90_px']} px (target median <= 2)",
                       f"L {mk['L_mm']:.1f} mm, take-off {mk['th_deg']:.0f} deg, curl {mk['k0_deg_mm']:.0f}->{mk['k1_deg_mm']:.0f} deg/mm, yaw {mk['psi_deg']:.0f} deg, root s {mk['s_mm']:.1f} mm (dr {mk['dr_mm']:.2f}, dv {mk['dv_mm']:.2f})",
                       "top: raw x4 only; bottom: cyan = tracked 2D lash, red = 3D lash reprojected (yellow dot = root on the root curve)."], scale=0.45)
    cv2.imwrite(C.REV + f"S3{'b' if PREFIX == 'triang3_' else ''}_{mode}_{nm}.png", np.vstack([hd] + rows)); print("wrote", nm)
