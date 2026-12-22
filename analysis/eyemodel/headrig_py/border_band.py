"""Dark band UNDER the upper-lid border (item 2, 2026-12-22): grey profile vs distance d below the measured border, on columns
where the border lies over the IRIS (not the pupil, not the sclera): the border point is inside 0.9 x the limbus radius and
the profile window d = 0..150 px stays outside the pupil + 20 px. Each column is normalised by its own iris plateau (median grey
at d = 60..100 px); pupil = the REAL frame's dark blob for every image (the model pupil is matched to it); the band = mean normalised profile. depth = 1 - min over d 0..60; width = the d-range where the profile is
below 1 - depth/2 (FWHM-like, px); centre = d of the minimum. Real frames and model shots (render -> 1451x1080, picture
orientation; PT shots from the 8-bit PNG, the same encoding as the raster). Pupil from the dark blob of each image, limbus
R 400 px about the pupil centre.
usage: border_band.py input.json out.png label=job_dir:shot [label=job_dir:shot ...]"""
import sys, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
J = json.load(open(sys.argv[1])); outp = sys.argv[2]; models = [a.split("=", 1) for a in sys.argv[3:]]
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"; RL = 400.0; D = np.arange(-40, 101)
def real(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.uint8); x0, y0 = z["crop"][:2]
    full = np.full((1080, 1451), 128, np.uint8); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def model(f, spec):
    jd, shot = spec.rsplit(":", 1); im = cv2.imread(f"{jd}/seed00/f{f:05d}_{shot}.png", 0)
    return None if im is None else cv2.flip(cv2.resize(im, (1451, 1080), interpolation=cv2.INTER_CUBIC), 1)
def blob(g):
    m = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); return cen[k], np.sqrt(st[k, 4] / np.pi)
def band(g, fr, pup):
    """columns above the pupil (|x - cx| < 0.8 r): ratio(d) = grey at d px below the border / grey at the MIRROR point through the
    pupil centre (same radius, lower iris: no lid); valid while the point is outside the pupil + 8 px and the mirror point lies
    inside the limbus, outside the pupil and above the lower lid. mean over columns per d (>= 5 columns)."""
    (cx, cy), r = pup; xs, ys = np.array(fr["lidX"]), np.array(fr["lidY"]); G = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    low = J.get("lowerLidY", 1079) - 10; acc = {int(d): [] for d in D}; ncol = 0
    for x in range(int(cx - 0.8 * r), int(cx + 0.8 * r), 3):
        yb = float(np.interp(x, xs, ys)); used = False
        for d in D:
            y = yb + d; ym = 2 * cy - y; rr = np.hypot(x - cx, y - cy)
            if y < 0 or ym > min(low, 1078) or rr < r + 8 or rr > 0.95 * RL: continue
            gm = G[int(ym), x]
            if gm < 5: continue
            acc[int(d)].append(G[int(y), x] / gm); used = True
        ncol += used
    prof = np.array([np.mean(acc[int(d)]) if len(acc[int(d)]) >= 5 else np.nan for d in D])
    if np.isfinite(prof[D >= 0]).sum() < 5: return None
    w = (D >= 0) & (D <= 60) & np.isfinite(prof); k = np.nanargmin(np.where(w, prof, np.nan)); far = np.nanmedian(prof[(D >= 0)][-15:][np.isfinite(prof[(D >= 0)][-15:])]) if np.isfinite(prof[D >= 0]).sum() else np.nan
    gap = int(np.isfinite(prof[D >= 0]).sum())
    return dict(n_cols=ncol, profile=prof, min_ratio=float(prof[k]), at=int(D[k]), far_ratio=float(far), visible_px=gap, depth=float(1 - prof[k] / far) if far > 0 else float("nan"), width=int(((prof < (prof[k] + far) / 2) & (D >= -5)).sum()))
res = {}; fig, axs = plt.subplots(1, len(J["frames"]), figsize=(4 * len(J["frames"]), 3.6), sharey=True)
for ax, fr in zip(np.atleast_1d(axs), J["frames"]):
    f = fr["frame"]; res[f] = {}
    R0 = real(f); pup = blob(R0)
    for lab, img in [("real", R0)] + [(l, model(f, s)) for l, s in models]:
        if img is None: continue
        b = band(img, fr, pup)
        if b is None: res[f][lab] = None; continue
        res[f][lab] = {k: v for k, v in b.items() if k != "profile"}; ax.plot(D, b["profile"], lw=2 if lab == "real" else 1.2, color="k" if lab == "real" else None, label=f"{lab}: min {b['min_ratio']:.2f}@{b['at']} far {b['far_ratio']:.2f} w {b['width']}px")
    ax.axvline(0, color="g", lw=0.8); ax.set_title(f"BN f{f}: grey under the border (iris columns)"); ax.set_xlabel("px below the measured border"); ax.legend(fontsize=6.5); ax.grid(alpha=0.3)
np.atleast_1d(axs)[0].set_ylabel("grey / grey at the mirror point (lower iris)"); plt.tight_layout(); plt.savefig(outp, dpi=105)
json.dump(res, open(outp.replace(".png", ".json"), "w"), indent=1)
for f, v in res.items(): print(f, {k: (None if x is None else dict(cols=x["n_cols"], vis=x["visible_px"], min=round(x["min_ratio"], 3), at=x["at"], far=round(x["far_ratio"], 3), width=x["width"])) for k, x in v.items()})
