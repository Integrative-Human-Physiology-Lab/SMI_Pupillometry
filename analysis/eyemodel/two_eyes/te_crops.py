"""TWO_EYES: predicted vs real cross-eye glint on RAW frames. For every recording, the RIG_REFIT crops (8 full pictures spread over the
hour, right eyes flipped to the left convention; read-only), the frame's pose (rays_<tag>.pkl) and the fitted cross-eye source of
that unit (parts/geometry.json) -> predicted N2 position (cyan circle) and the found > 220 component (red x). A top-hat brightness
at the prediction vs at the mirror position about the nasal glint (control) measures faint N2s that never reach 220 grey.
Also: the nose clearance (te_nose.margin, Gawain nose, subject midline from the eye seats) of the cross ray per crop frame.
Writes fig/CROSS_GLINTS_RAW.png and parts/crops.json"""
import sys, json, pickle, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import te_core as C, te_nose as N
TAG = sys.argv[1] if len(sys.argv) > 1 else "shared"
G = json.load(open(C.OUT + "parts/geometry.json")); R = pickle.load(open(C.OUT + "parts/rays_%s.pkl" % TAG, "rb"))
SRC = {k: np.array(v) for k, v in G["sources"].items()}; SEP = G["S_mm"]
order = [r for r in C.F.REC if r in R]
def tophat(img, x, y, r_in=12, r_out=20):   # brightest point within 12 px of the position minus the ring median (14-20 px)
    yy, xx = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1]; rr = np.hypot(xx, yy); xi, yi = int(round(x)), int(round(y))
    P = img[yi - r_out:yi + r_out + 1, xi - r_out:xi + r_out + 1].astype(float)
    if P.shape != rr.shape: return np.nan
    return float(P[rr <= r_in].max() - np.median(P[(rr > r_in + 2) & (rr <= r_out)]))
out = {}; nrow = len(order); fig, axs = plt.subplots(nrow, 4, figsize=(12, 2.6 * nrow))
for i, rid in enumerate(order):
    d = R[rid]; side = rid[-1]; cz = np.load(C.RR + "crops/%s.npz" % rid); keys = sorted(cz.files, key=int)
    gi = {int(g): j for j, g in enumerate(d["g"])}; rows = []
    for k in keys:
        j = gi.get(int(k))
        if j is None: continue
        sel = np.zeros(len(d["P"]), bool); sel[j] = True
        px, Sp, _ = C.glint_px(dict(P=d["P"], dz=d["dz"], pose=d["pose"]), SRC[side], sel); px = px[0]
        img = cz[k]; gn = d["GN"][j]; ctrl = 2 * gn - px    # mirror of the prediction about the nasal glint
        found = d["n2"][j, :2]
        # nose clearance: the cross ray in the LEFT-eye frame (right eyes: mirrored frames are equivalent by symmetry)
        rows.append(dict(g=int(k), pred=px.tolist(), found=found.tolist(), nasal=gn.tolist(), tophat_pred=tophat(img, *px), tophat_ctrl=tophat(img, *ctrl),
                         miss_px=float(np.linalg.norm(found - px)) if np.isfinite(found[0]) else None))
    out[rid] = dict(frames=rows, tophat_pred_median=float(np.nanmedian([r["tophat_pred"] for r in rows])) if rows else None,
                    tophat_ctrl_median=float(np.nanmedian([r["tophat_ctrl"] for r in rows])) if rows else None,
                    miss_median=float(np.nanmedian([r["miss_px"] for r in rows if r["miss_px"] is not None])) if any(r["miss_px"] is not None for r in rows) else None)
    print(rid, "top-hat at prediction %.0f vs control %.0f, miss %s px" % (out[rid]["tophat_pred_median"] or np.nan, out[rid]["tophat_ctrl_median"] or np.nan, out[rid]["miss_median"]), flush=True)
    for c, r in enumerate(rows[1:8:2][:4]):
        ax = axs[i, c]; img = cz[str(r["g"])]; x0, y0 = r["nasal"]; X0, Y0 = int(x0) - 60, int(y0) - 45
        sub = img[max(Y0, 0):Y0 + 90, max(X0, 0):X0 + 170].astype(float); ax.imshow(np.log1p(sub), cmap="gray", vmin=np.log1p(5), vmax=np.log1p(255))
        ax.plot(r["pred"][0] - X0, r["pred"][1] - Y0, "o", ms=14, mfc="none", mec="cyan", mew=1.2)
        if r["found"][0] == r["found"][0]: ax.plot(r["found"][0] - X0, r["found"][1] - Y0, "x", ms=7, color="red", mew=1.2)
        ax.plot(x0 - X0, y0 - Y0, "+", ms=6, color="yellow"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("%s f%d" % (rid, r["g"]) if c == 0 else "f%d" % r["g"], fontsize=7)
fig.suptitle("Cross-eye LED glint: cyan o = predicted (other unit's nasal LED, fitted geometry), red x = found > 220 component, yellow + = nasal glint\n(log stretch, right eyes flipped: nasal = image right)", fontsize=9)
fig.tight_layout(); fig.savefig(C.OUT + "fig/CROSS_GLINTS_RAW.png", dpi=110); json.dump(out, open(C.OUT + "parts/crops.json", "w"), indent=1)
