"""Radial grey profile at the pupil edge, model render vs real frame (BN f200): median over angles 150-390 deg (lid side 30-150
deg excluded), r from 0.6 to 1.9 pupil radii; centre/radius from the largest dark blob (< 45, s92); the max-gradient edge
radius and the dark-blob radius are reported for both. usage: radial_profile.py real_npz render_png out.png"""
import sys, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rn, rp, out = sys.argv[1:4]
def prof(g):
    m = (cv2.GaussianBlur(g.astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4])
    cx, cy = cen[k]; r0 = np.sqrt(st[k, 4] / np.pi); rr = np.arange(0.6 * r0, 1.9 * r0, 0.5); P = []
    for a in np.radians(np.r_[np.arange(150, 360, 3), np.arange(0, 30, 3)]):
        X = cx + rr * np.cos(a); Y = cy - rr * np.sin(a); ok = (X > 0) & (Y > 0) & (X < g.shape[1] - 1) & (Y < g.shape[0] - 1)
        v = np.full(len(rr), np.nan); v[ok] = cv2.remap(g.astype(np.float32), X[ok].astype(np.float32).reshape(1, -1), Y[ok].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]; P.append(v)
    p = np.nanmedian(P, 0); d = np.gradient(cv2.GaussianBlur(p.reshape(1, -1), (0, 0), 2)[0]); k2 = np.nanargmax(d[: int(len(rr) * 0.5)])
    # LIMBUS edge: the largest outward brightening (iris -> sclera) in 1.3-1.85 pupil radii, same measure on both images
    sel = (rr > 1.3 * r0) & (rr < 1.85 * r0); kl = np.where(sel)[0][np.nanargmax(d[sel])]; LIMB.append(rr[kl])
    return rr, p, r0, rr[k2], (cx, cy)
LIMB = []
z = np.load(rn, allow_pickle=False); gr = z["gray"]
im = cv2.imread(rp, 0); gm = cv2.resize(cv2.flip(im, 1), (1451, 1080), interpolation=cv2.INTER_CUBIC) if im.shape[1] != 1451 else cv2.flip(im, 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for g, nm, c in ((gr, "real f200", "k"), (gm, "model render", "tab:red")):
    rr, p, r0, re, cc = prof(g); print(nm, "dark-blob r %.1f px, max-gradient edge r %.1f px, limbus edge r %.1f px, pupil/limbus %.3f, centre (%.0f,%.0f)" % (r0, re, LIMB[-1], re / LIMB[-1], *cc))
    ax[0].plot(rr, p, c, label=f"{nm}: blob r {r0:.0f}, edge r {re:.0f}"); ax[1].plot(rr - re, (p - np.nanmin(p)) / (np.nanpercentile(p, 95) - np.nanmin(p)), c, label=nm)
ax[0].set_xlabel("radius (px, picture)"); ax[0].set_ylabel("grey"); ax[0].legend(); ax[0].set_title("radial profile (lid side excluded)")
ax[1].set_xlabel("radius - edge radius (px)"); ax[1].set_ylabel("normalised grey"); ax[1].set_xlim(-60, 160); ax[1].legend(); ax[1].set_title("aligned at the max-gradient edge")
plt.tight_layout(); plt.savefig(out, dpi=110)
