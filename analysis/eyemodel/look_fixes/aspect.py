"""Glint aspect (saturated core >= 250 and the 140-grey contour) for T and N: f531 and BN's whole hour; vs gaze; f531 motion."""
import numpy as np, cv2, json
D = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/bn/"; S = np.load(D + "spots.npz"); c = {k: i for i, k in enumerate(S["cols"])}; R = S["rows"]
F = np.load(D + "frames.npy", mmap_mode="r")
def shape(g, x, y, thr, win=40):
    xi, yi = int(round(x)), int(round(y)); w = g[yi - win:yi + win + 1, xi - win:xi + win + 1]
    n, lab, st, cen = cv2.connectedComponentsWithStats((w >= thr).astype(np.uint8), 8)
    if n < 2: return None
    k = lab[win, win] if lab[win, win] > 0 else 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    yy, xx = np.nonzero(lab == k); C = np.cov(np.c_[xx, yy].T); ev, V = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180
    return dict(area=len(xx), w=4 * np.sqrt(C[0, 0]), h=4 * np.sqrt(C[1, 1]), ax_ratio=float(np.sqrt(ev[1] / ev[0])), major_deg=float(ang))
out = {}
f = np.load(D + "f531_full.npz"); g = f["48686"][:, 235:].astype(np.float32)
for k, (x, y) in {"T": (293.4, 549.0), "N": (772.5, 520.0)}.items():
    out["f531_" + k] = {str(t): shape(g, x, y, t) for t in (250, 140)}
# motion around f531: glint centroid in 48684..48688
mv = []
for fr in ("48684", "48685", "48686", "48687", "48688"):
    gg = f[fr][:, 235:].astype(np.float32); s = shape(gg, 293.4, 549.0, 250)
    w = gg[509:590, 253:334]; yy, xx = np.nonzero(w >= 250); mv.append([xx.mean() + 253, yy.mean() + 509])
mv = np.array(mv); out["f531_T_motion_px_per_frame"] = np.round(np.linalg.norm(np.diff(mv, axis=0), axis=1), 2).tolist()
rows = []
for r in R:
    k = int(r[c["g"]]) // 15
    if k >= F.shape[0]: continue
    gg = np.asarray(F[k]).astype(np.float32)[:, 145:]
    rec = [r[c["g"]], r[c["lim_x"]] - r[c["T_x"]], r[c["lim_y"]] - r[c["T_y"]]]
    for gl in "TN":
        x, y = r[c[gl + "_x"]], r[c[gl + "_y"]]
        s = shape(gg, x, y, 250) if np.isfinite(x) else None
        rec += [s["w"], s["h"], s["ax_ratio"], s["major_deg"], s["area"], x, y] if s else [np.nan] * 7
    rows.append(rec)
A = np.array(rows); np.save("aspect_hour.npy", A)
for j, gl in ((3, "T"), (10, "N")):
    m = np.isfinite(A[:, j]) & (A[:, 0] > 435 * 30)      # after the contact lens came out
    h_w = A[m, j + 1] / A[m, j]
    G = np.c_[A[m, 1], A[m, 2], np.ones(m.sum())]; b = np.linalg.lstsq(G, h_w, rcond=None)[0]
    b2 = np.linalg.lstsq(np.c_[A[m, j + 4], np.ones(m.sum())], h_w, rcond=None)[0]
    out["hour_" + gl] = dict(n=int(m.sum()), h_over_w_median=round(float(np.median(h_w)), 3), p10_p90=np.percentile(h_w, [10, 90]).round(3).tolist(),
                             major_axis_deg_median=round(float(np.median(A[m, j + 3])), 1), frac_taller=round(float((h_w > 1).mean()), 3),
                             slope_vs_gaze_x_per_100px=round(float(b[0] * 100), 3), slope_vs_gaze_y_per_100px=round(float(b[1] * 100), 3), gaze_sd=np.nanstd(A[m, 1:3], 0).round(1).tolist(),
                             slope_vs_area_per_100px=round(float(b2[0] * 100), 4), area_median=float(np.median(A[m, j + 4])))
json.dump(out, open("aspect.json", "w"), indent=1); print(json.dumps(out, indent=1))
