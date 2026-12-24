"""Does a subsurface (receiver) blur of the LED lash shadows explain the f531 band better than no shadows? Scan sigma_rcv (px) with
the v1-fitted anchors on the data background; per-third rms vs raw (half-res, as v1). GPU (lock)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sr_gpu; sr_gpu.acquire("shadow blur scan")
import torch, cv2, sr_lash as SL, sr_validate as V
OUT = V.OUT; dev = torch.device("cuda"); Z = np.load(OUT + "views/f531_lashes_v1fit.npz")
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
lashes = dict(P=T(Z["P"]), wv=T(Z["wv"]), rho=T(Z["rho"]))
z = np.load(OUT + "views/f531_data.npz"); d = {k: z[k] for k in z.files}
for k in ("x0", "y0", "w", "h", "Cd"): d[k] = int(d[k])
d["sig_rcv"] = float(d["sig_rcv"]); d["cam_F"] = float(d["cam_F"]); d["name"] = str(d["name"]); Vd = SL.StaticView(d, "cuda")
sys.path.insert(0, V.MC); import mc_geom as MG
Vd.cam = SL.Cam(MG.G.C_REF - MG.REF_T, MG.G.Fw, MG.G.Up, MG.F_PX, dev)
raw = cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32); oh = np.concatenate([raw, raw[:, -1:]], 1).reshape(540, 2, 726, 2).mean((1, 3))
b = V.BAND
def half(img):
    full = np.full((1080, 1452), np.nan, np.float32); full[b["y0"]:b["y0"] + b["h"], :1451] = img; full[:, 1451] = full[:, 1450]; return full.reshape(540, 2, 726, 2).mean((1, 3))
res = {}
for sh, sig in [(False, 0)] + [(True, s) for s in (1.6, 6, 15, 30, 60)]:
    Vd.sig_rcv = max(sig, 0.06); R = SL.LashRenderer(Vd, l_lash_grey=float(Z["l_grey"]), shadows=sh, glint_bites=False)
    with torch.no_grad(): img = R.render(lashes).cpu().numpy()
    r = V.crop_rms(half(img), oh) if hasattr(V, "crop_rms") else None
    if r is None: r = {k: float(np.sqrt(np.nanmean((oh[y:y + 100, x:x + 150] - half(img)[y:y + 100, x:x + 150]) ** 2))) for k, (x, y) in V.CROPS_HALF.items()}
    res["none" if not sh else f"sigma_{sig}px"] = r; print(sh, sig, {k: round(v, 2) for k, v in r.items()}, flush=True)
    if sh and sig == 30: np.save(OUT + "_scratch/render_shadows_sss30.npy", img)
json.dump(res, open(OUT + "_scratch/shadow_blur_scan.json", "w"), indent=1)
