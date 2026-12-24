"""Occupancy envelope for the MonoHair re-run (item 1, generous per Valentin: it must not decide the lengths). repo .venv, CPU only.
Roots: the O lid border (closure O_ref) lifted to the lid-skin sphere r 13.36 mm, every 6 px. Take-off axis per root: from the root
to the fullrec lash3d_r3 points (mapped into O) within +-80 px of that root's x (Gaussian weights), i.e. where the measured lashes are.
Envelope = every point reachable from a root along a curve of length 0..15 mm whose start direction lies within 55 deg of the axis
and that curls about the lateral axis by -0.05..+0.15 rad/mm (mostly UP, some down), deduplicated on MonoHair's voxel grid
(0.147 mm), kept outside the skin, inside MonoHair's grid box. Writes mh/envelope.npz + mh/ENVELOPE.png (checked by eye before use)."""
import os, sys, json, numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OC = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/"; T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"
S = 17.0 / 1000.0; CENTRE = np.array([0.0, 6.0, -16.0]); VOX = 0.0025 / S * 1000 / 1000 * 1.0; VOX = 2.5 / 17.0   # mm
LMAX = 15.0; R_SKIN = 13.36
ORF = np.load(OC + "O_ref.npz"); bo = ORF["border"]; O = ORF["O"]
def proj(P):
    v = P - G.C_REF; z = v @ G.Fw; sx = G.W / 2 + G.F * (v @ G.Rt) / z; sy = G.H / 2 + G.F * (v @ G.Up) / z; return np.stack([G.W - 1 - sx, G.H - sy], -1)
def ray(px, py):
    sx, sy = G.W - 1 - px, G.H - py; d = G.Fw[None] + G.Rt[None] * ((sx - G.W / 2) / G.F)[:, None] + G.Up[None] * ((sy - G.H / 2) / G.F)[:, None]
    return d / np.linalg.norm(d, axis=1, keepdims=True)
xs = np.arange(30, 1300, 6.0); yb = np.interp(xs, np.arange(G.W), np.nan_to_num(bo, nan=np.nanmedian(bo)))
d = ray(xs, yb); C = G.C_REF; b = d @ C; t = -b - np.sqrt(np.maximum(b * b - (C @ C - R_SKIN ** 2), 0)); roots = C + d * t[:, None]
L3 = [np.asarray(s, float) for s in np.load(T9 + "gh/lash3d_r3_in_O.npz", allow_pickle=True)["strands"]]
P3 = np.concatenate(L3); x3 = proj(P3)[:, 0]
axes = []
for r, x in zip(roots, xs):
    w = np.exp(-0.5 * ((x3 - x) / 80.0) ** 2)
    if w.sum() < 1e-3: w = np.ones(len(P3))
    a = ((P3 - r) * w[:, None]).sum(0) / w.sum(); axes.append(a / np.linalg.norm(a))
axes = np.array(axes)
pts = []
rng = np.random.default_rng(0)
for r, a in zip(roots, axes):
    lat = np.cross(a, [0, 1.0, 0]); lat /= np.linalg.norm(lat); up = np.cross(lat, a)
    for k in range(400):                                         # random curves per root (start dir in a 55 deg cone, curl, length)
        th = np.radians(55) * np.sqrt(rng.uniform()); ph = rng.uniform(0, 2 * np.pi)
        v0 = np.cos(th) * a + np.sin(th) * (np.cos(ph) * lat + np.sin(ph) * up); kap = rng.uniform(-0.05, 0.15)
        s = np.arange(0, LMAX + 1e-9, 0.1); n0 = np.cross(lat, v0); n0 /= max(np.linalg.norm(n0), 1e-9)
        # planar arc in the (v0, n0) plane: curvature kap toward n0 (n0 ~ 'up' for a forward-pointing lash)
        if abs(kap) < 1e-6: c = r + s[:, None] * v0
        else: c = r + (np.sin(kap * s) / kap)[:, None] * v0 + ((1 - np.cos(kap * s)) / kap)[:, None] * n0
        pts.append(c)
P = np.concatenate(pts)
P = P[np.linalg.norm(P, axis=1) > R_SKIN + 0.05]
w = (P - CENTRE) * S; inb = (np.abs(w[:, 0]) < 0.315) & (np.abs(w[:, 1]) < 0.315) & (np.abs(w[:, 2]) < 0.235); P = P[inb]
key = np.round(P / VOX).astype(np.int64); _, iu = np.unique(key, axis=0, return_index=True); P = P[iu]
frac_box = float(inb.mean())
# coverage of the measured lashes by the envelope
from scipy.spatial import cKDTree
tr = cKDTree(P); dd, _ = tr.query(P3); cov = float((dd < 2 * VOX).mean())
np.savez_compressed(T9 + "mh/envelope.npz", P=P.astype(np.float32), roots=roots, axes=axes, centre=CENTRE, S=S, vox_mm=VOX, lmax=LMAX, note=__doc__)
print("envelope points", len(P), "in-box fraction of samples %.3f" % frac_box, "lash3d_r3 points inside (2 vox) %.3f" % cov, flush=True)
# picture: density on O (identity pose) and side / top views with lash3d_r3
q = proj(P); H = np.zeros((G.H, G.W)); ok = (q[:, 0] >= 0) & (q[:, 0] < G.W) & (q[:, 1] >= 0) & (q[:, 1] < G.H)
np.add.at(H, (q[ok, 1].astype(int), q[ok, 0].astype(int)), 1)
fig = plt.figure(figsize=(22, 14)); ax = fig.add_subplot(2, 1, 1)
ax.imshow(O[:700], cmap="gray", vmin=0, vmax=255); ax.imshow(np.ma.masked_less(np.log1p(H[:700]), 0.5), cmap="autumn", alpha=0.45)
q3 = proj(P3); ax.plot(q3[:, 0], q3[:, 1], "c.", ms=1); ax.plot(proj(roots)[:, 0], proj(roots)[:, 1], "b-", lw=1)
ax.set_title(f"envelope on O (orange density), roots (blue), fullrec lash3d_r3 points (cyan); {len(P)} voxels, lash3d inside {cov:.1%}")
for j, (i, k, lab) in enumerate(((2, 1, "z (mm) vs y (mm, up)"), (0, 2, "x (mm) vs z (mm)"))):
    a2 = fig.add_subplot(2, 2, 3 + j); sub = P[rng.choice(len(P), min(60000, len(P)), replace=False)]
    a2.plot(sub[:, i], sub[:, k], ",", color="orange", alpha=0.3); a2.plot(P3[:, i], P3[:, k], "c.", ms=1); a2.plot(roots[:, i], roots[:, k], "b-")
    if (i, k) == (2, 1): tt = np.linspace(0, 2 * np.pi, 300); a2.plot(13.36 * np.cos(tt), 13.36 * np.sin(tt), "k--", lw=0.6)
    a2.set_aspect("equal"); a2.set_title(lab); a2.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(T9 + "mh/ENVELOPE.png", dpi=55); print("wrote mh/ENVELOPE.png")
