"""Picture for Valentin (CPU): the recovered latent lash layer vs the detector's strands ON f531 (L Scratch clip frame 531 = raw 48686).
The latent of an L Scratch reopening (steady-frame lid coordinates) is resampled into f531 picture px through fullrec's lashid affine
(f531 -> that steady frame); temporal third, x2. Panels: raw f531 | raw + detector strands (green; lashes + defocused lashes) |
latent opacity composite + detector | latent layers by depth (red 0, green 2, blue 4, magenta 6 mm in front of the skin).
usage: bm_f531fig.py latent_npz rid out_png"""
import sys, json, numpy as np, cv2
f, rid, out = sys.argv[1:4]
FR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"; DET = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector"
z = np.load(f, allow_pickle=False); A = z["alpha"].astype(np.float32); x0, x1, y0, y1 = z["lat_box"]
L = np.load(f"{FR}/lashid/{rid}.npz", allow_pickle=False); Aff = L["affine"].astype(np.float64)
g = np.array(np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4/_clip_LScratch_u8.npy", mmap_mode="r")[531])
b531 = np.load(f"{FR}/f531_border.npy").astype(np.float64)
X0, X1 = 0, 360; yb = b531[X0:X1]; Y0, Y1 = int(max(0, yb.min() - 230)), int(min(1080, yb.max() + 60))
qy, qx = np.mgrid[0:2 * (Y1 - Y0), 0:2 * (X1 - X0)].astype(np.float64); px = X0 - 0.25 + qx / 2; py = Y0 - 0.25 + qy / 2
sx = Aff[0, 0] * px + Aff[0, 1] * py + Aff[0, 2]; sy = Aff[1, 0] * px + Aff[1, 1] * py + Aff[1, 2]          # f531 -> steady pic px
u = ((sx - x0 + 0.25) * 2).astype(np.float32); v = ((sy - y0 + 0.25) * 2).astype(np.float32)
Aw = np.stack([cv2.remap(A[k], u, v, cv2.INTER_LINEAR, borderValue=0) for k in range(len(A))]); comp = 1 - np.prod(1 - Aw, 0)
raw = cv2.resize(g[Y0:Y1, X0:X1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
d = json.load(open(f"{DET}/BN_f531_lashes.json")); S = []
for l in d["lashes"] + d.get("lashes_defocused", []):
    q = np.array(json.loads(l["points_picture_px"]) if isinstance(l["points_picture_px"], str) else l["points_picture_px"], float); S.append(((q - [X0, Y0] + 0.25) * 2).astype(np.int32))
P1 = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR); P2 = P1.copy(); P3 = cv2.cvtColor((255 - np.clip(comp, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
cols = np.array([(80, 80, 255), (80, 255, 80), (255, 200, 60), (255, 60, 255)], np.float32)[:len(Aw)]
col = sum(Aw[k][..., None] * cols[k] for k in range(len(Aw))); P4 = np.clip(col / np.maximum(Aw.sum(0), 1e-3)[..., None] * np.clip(comp, 0, 1)[..., None] * 1.6, 0, 255).astype(np.uint8)
for q in S: cv2.polylines(P2, [q], False, (0, 255, 0), 2); cv2.polylines(P3, [q], False, (0, 180, 0), 1); cv2.polylines(P4, [q], False, (255, 255, 255), 1)
bl = ((np.c_[np.arange(X0, X1), yb] - [X0, Y0] + 0.25) * 2).astype(np.int32)
for P in (P1, P2, P3, P4): cv2.polylines(P, [bl], False, (0, 165, 255), 1)
for P, s in ((P1, "raw f531 (x2), orange = f531 border"), (P2, f"detector strands ({len(S)} in file)"), (P3, f"latent ({rid}) opacity + detector"), (P4, "latent depth layers: R0 G2 B4 M6 mm")):
    cv2.putText(P, s, (6, 24), 0, 0.7, (0, 0, 0), 4); cv2.putText(P, s, (6, 24), 0, 0.7, (0, 255, 255), 2)
cv2.imwrite(out, np.vstack([np.hstack([P1, P2]), np.hstack([P3, P4])])); print("ok", out, "lashid NCC", float(L["ncc"]))
