"""Valentin's sanity hair (LASH_MATCH/SANITY/valentin_hair_01_nasal.png): a U-shaped, downward-sagging arc in the NASAL crop that the
v1-fitted anchors do not contain (a dark arc in raw - render). Fit it from the residual and render it:
  1. guide: his purple stroke, read off his screenshot and mapped through crops.json: picture (1079, 247) -> (1141, 281) -> (1173, 266);
  2. ridge trace on the residual raw - render (Gaussian sigma 1.5): per column, the darkest point within +-10 px of the guide parabola;
     robust cubic y(x);
  3. 3D: back-project the 2D polyline at camera depth z (a planar curve at constant depth), scan z (defocus), width w and darkness
     rho with the shader renderer (camera channel; same optics and background as the rest), minimising the residual in a +-14 px
     band around the arc; 4. picture + json; the final band render (all anchors + this hair) for the side-by-side.
GPU (lock)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cv2
OUT = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/"
B = dict(x0=0, y0=32, w=1451, h=352)
raw = cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)[B["y0"]:B["y0"] + B["h"], :1451]
ren0 = np.load(OUT + "_scratch/render_no_shadows.npy")
res = cv2.GaussianBlur(raw - ren0, (0, 0), 1.5)
G = np.array([(1079, 247), (1141, 281), (1173, 266)], float); cg = np.polyfit(G[:, 0], G[:, 1], 2)
xs = np.arange(1070, 1182); pts = []
for x in xs:
    yg = np.polyval(cg, x); ys = np.arange(int(yg) - 10, int(yg) + 11); yb = ys - B["y0"]
    v = res[yb, x]; k = int(np.argmin(v))
    if v[k] < -4: pts.append((x, ys[k], v[k]))
pts = np.array(pts, float)
c = np.polyfit(pts[:, 0], pts[:, 1], 3)
for _ in range(3):
    r = pts[:, 1] - np.polyval(c, pts[:, 0]); ok = np.abs(r) < 2.5 * max(1.0, np.median(np.abs(r)) * 1.48); c = np.polyfit(pts[ok, 0], pts[ok, 1], 3)
x2 = np.linspace(pts[ok, 0].min(), pts[ok, 0].max(), 21); poly2 = np.stack([x2, np.polyval(c, x2)], 1)
print("ridge points %d (kept %d), x %.0f..%.0f, residual at ridge median %.1f grey" % (len(pts), ok.sum(), x2[0], x2[-1], np.median(pts[ok, 2])), flush=True)

import sr_gpu; sr_gpu.acquire("hair fit")
import torch, sr_lash as SL, sr_validate as V
dev = torch.device("cuda"); Z = np.load(OUT + "views/f531_lashes_v1fit.npz")
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
z = np.load(OUT + "views/f531_data.npz"); d = {k: z[k] for k in z.files}
for k in ("x0", "y0", "w", "h", "Cd"): d[k] = int(d[k])
d["sig_rcv"] = float(d["sig_rcv"]); d["cam_F"] = float(d["cam_F"]); d["name"] = str(d["name"]); Vd = SL.StaticView(d, "cuda")
sys.path.insert(0, V.MC); import mc_geom as MG
Vd.cam = SL.Cam(MG.G.C_REF - MG.REF_T, MG.G.Fw, MG.G.Up, MG.F_PX, dev); cam = Vd.cam
R = SL.LashRenderer(Vd, l_lash_grey=float(Z["l_grey"]), shadows=False, glint_bites=False)
def backproject(q, zc):
    """picture px (n, 2) -> rig points at camera depth zc"""
    q = T(q); sx = cam.W - 1 - q[:, 0]; sy = cam.H - q[:, 1]
    dvec = cam.fw[None] + ((sx - cam.W / 2) / cam.F)[:, None] * cam.rt[None] + ((sy - cam.H / 2) / cam.F)[:, None] * cam.up[None]
    return cam.C[None] + zc * dvec
base = dict(P=T(Z["P"]), wv=T(Z["wv"]), rho=T(Z["rho"]))
# evaluation band around the arc
yy, xx = np.mgrid[0:B["h"], 0:1451]; yarc = np.interp(xx, x2, poly2[:, 1]) - B["y0"]
band = (np.abs(yy - yarc) < 14) & (xx >= x2[0] - 6) & (xx <= x2[-1] + 6)
rawt = T(raw); bandt = T(band.astype(np.float32))
def score(zc, w, rho):
    P = backproject(poly2, zc)[None]; L = dict(P=torch.cat([base["P"], P]), wv=torch.cat([base["wv"], torch.full((1, 21), w, device=dev)]), rho=torch.cat([base["rho"], T([rho])]))
    with torch.no_grad(): img = R.render(L)
    return float(torch.sqrt(((img - rawt) ** 2 * bandt).sum() / bandt.sum())), img
with torch.no_grad(): img0 = R.render(base)
rms0 = float(torch.sqrt(((img0 - rawt) ** 2 * bandt).sum() / bandt.sum()))
best = None
for zc in np.arange(58.0, 80.1, 1.0):
    for w in (0.05, 0.07, 0.09, 0.12):
        for rho in (0.2, 0.3, 0.4, 0.55, 0.7, 0.85):
            s, _ = score(zc, w, rho)
            if best is None or s < best[0]: best = (s, zc, w, rho)
s, zc, w, rho = best; _, img1 = score(zc, w, rho); img1 = img1.cpu().numpy()
print("arc band rms: without the hair %.2f, with %.2f grey (z %.0f mm, w %.2f mm, rho %.2f)" % (rms0, s, zc, w, rho), flush=True)
np.save(OUT + "_scratch/render_sanity_hair_capability_check.npy", img1)   # NOT a lash set: held-out sanity hair
P3 = backproject(poly2, zc).cpu().numpy()
json.dump(dict(guide_picture_px=G.tolist(), ridge_points=pts.tolist(), polyline_picture_px=poly2.tolist(), camera_depth_mm=float(zc), width_mm=w, darkness=rho,
               polyline_rig_mm=P3.tolist(), arc_band_rms_without=rms0, arc_band_rms_with=s,
               held_out="Valentin's held-out sanity test: a CAPABILITY check of the renderer only. Do NOT add to any lash set the Monte Carlo or any fit reads; no defaults were tuned on it.", note="planar curve at constant camera depth: the 2D shape is fitted, the depth only through the defocus (z scan); a 3D lash model fit (root on the lid, curl) is the Monte Carlo's job"),
          open(OUT + "SANITY_hair_01.json", "w"), indent=1)
# picture: nasal crop x3, raw | before | after | residual before | residual after, the fitted polyline drawn on a separate copy
x0, y0 = 942, 120 - B["y0"]; sl = (slice(y0, y0 + 200), slice(x0, x0 + 300))
u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8); zz = lambda a: cv2.resize(u8(a[sl]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
def lab(im, t):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR); cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1); cv2.putText(im, t, (6, 19), 0, 0.6, (0, 255, 0), 1, cv2.LINE_AA); return im
over = lab(zz(raw), "raw + fitted polyline (red)"); pl = ((poly2 - [942, 120]) * 3).astype(np.int32); cv2.polylines(over, [pl], False, (0, 0, 255), 1, cv2.LINE_AA)
row1 = np.hstack([lab(zz(raw), "NASAL raw (nothing drawn)"), lab(zz(img0.cpu().numpy()), "render: v1 anchors"), lab(zz(img1), f"render + the hair (z {zc:.0f} mm, w {w}, rho {rho})")])
row2 = np.hstack([over, lab(zz(128 + 2 * (raw - img0.cpu().numpy())), f"raw - render, before (arc rms {rms0:.1f})"), lab(zz(128 + 2 * (raw - img1)), f"raw - render, with the hair (arc rms {s:.1f})")])
cv2.imwrite(OUT + "SANITY_hair_01_nasal.png", np.vstack([row1, row2]))
