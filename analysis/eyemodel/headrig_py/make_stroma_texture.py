"""Stroma-only iris texture for the anatomical eye: geometry (IrisMorph pupil hole, sclera shell) sets the pupil and the limbus;
the texture carries only stroma detail and BN's radial brightness SHAPE. From iris_BN.png (texture radius 1 = limbus at
half-size / 1.2; pupil edge of the texture at r_tp = 0.57 = the renderer's pupil/iris ratio): (1) the pupil zone r < r_tp + 0.05
(incl. the texture's own pupil-edge ring) is refilled by mirroring the stroma band r_tp+0.05..+0.35 (wrapping) (no radial smear, no pupillary ruff); (2) the stroma is multiplied
by G(u), u = (r - r_tp) / (1 - r_tp), BN's real f200 radial profile between the pupil edge and the limbus (radial_profile.py,
lid side excluded), normalised to mean 1 over u 0.1-0.9; (3) beyond the limbus unchanged.
usage: make_stroma_texture.py in.png out.png real_npz"""
import sys, numpy as np, cv2
src, out, rn = sys.argv[1:4]; r_tp = 0.57
t = cv2.imread(src).astype(np.float32); H, W = t.shape[:2]; yy, xx = np.mgrid[:H, :W]; r = np.hypot(xx - W / 2, yy - H / 2) / (W / 2) * 1.2
a = np.arctan2(yy - H / 2, xx - W / 2)
# (1) pupil zone: mirror r -> 2 (r_tp + 0.02) - r (clipped into the stroma)
r0f = r_tp + 0.05   # replace the texture's own pupil-edge ring (ruff) too
inner = r < r0f; rm = r0f + np.mod(r0f - r, 0.3)   # mirrored into a 0.3-wide stroma band, wrapping (clipping made radial streaks)
mx = (W / 2 + rm / 1.2 * (W / 2) * np.cos(a)).astype(np.float32); my = (H / 2 + rm / 1.2 * (W / 2) * np.sin(a)).astype(np.float32)
mir = cv2.remap(t, mx, my, cv2.INTER_LINEAR); t[inner] = mir[inner]
# (2) BN's radial shape from the real frame
z = np.load(rn, allow_pickle=False); g = z["gray"].astype(np.float32)
m = (cv2.GaussianBlur(g.astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4])
cx, cy = cen[k]; r0 = np.sqrt(st[k, 4] / np.pi); rr = np.arange(0.6 * r0, 1.9 * r0, 0.5); P = []
for ang in np.radians(np.r_[np.arange(150, 360, 3), np.arange(0, 30, 3)]):
    X = cx + rr * np.cos(ang); Y = cy - rr * np.sin(ang); ok = (X > 0) & (Y > 0) & (X < g.shape[1] - 1) & (Y < g.shape[0] - 1)
    v = np.full(len(rr), np.nan); v[ok] = cv2.remap(g, X[ok].astype(np.float32).reshape(1, -1), Y[ok].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]; P.append(v)
p = np.nanmedian(P, 0); d = np.gradient(cv2.GaussianBlur(p.reshape(1, -1), (0, 0), 2)[0])
rp = rr[np.nanargmax(d[: len(rr) // 2])]; sel = (rr > 1.3 * r0) & (rr < 1.85 * r0); rl = rr[np.where(sel)[0][np.nanargmax(d[sel])]]
u_ = (rr - rp) / (rl - rp); okp = (u_ >= 0.08) & (u_ <= 0.95); Gu = np.interp(np.linspace(0, 1, 101), u_[okp], p[okp]); Gu /= Gu[10:91].mean()
u = np.clip((r - r_tp) / (1 - r_tp), 0, 1); G = np.interp(u, np.linspace(0, 1, 101), Gu)
strom = r < 1.0; t[strom] = t[strom] * G[strom][:, None]
cv2.imwrite(out, np.clip(t, 0, 255).astype(np.uint8)); print("BN f200: pupil edge %.0f px, limbus %.0f px; G(u) at u=0.1/0.3/0.5/0.7/0.9: %s" % (rp, rl, np.round(Gu[[10, 30, 50, 70, 90]], 2).tolist()))
