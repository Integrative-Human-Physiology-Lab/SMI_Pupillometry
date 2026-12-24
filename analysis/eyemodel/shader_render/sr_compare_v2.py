"""(a) the shader renderer vs montecarlo_v2's nvdiffrast renderer (mc2_render.Renderer.lash_layers: 3D tube meshes, 3x3 supersampling,
analytic AA, 7 depth layers of Gaussian defocus, z-buffer occlusion by head / margin / globe) on the SAME lashes (the v1-fitted
anchors), camera (the Unity export) and optics (73 / 3.2 mm, PSF 1.1 px), in v1's three A crops at full resolution: lash opacity
1 - T, rms and correlation, and timing of each. GPU (lock)."""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sr_gpu; sr_gpu.acquire("compare v2")
import torch, cv2
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import mc2_scene as SC2, mc2_render as MR2, sr_lash as SL, sr_validate as V
OUT = V.OUT; dev = torch.device("cuda"); Z = np.load(OUT + "views/f531_lashes_v1fit.npz")
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
P, wv, rho = T(Z["P"]), T(Z["wv"]), T(Z["rho"])
sc = SC2.Scene(); R2 = MR2.Renderer(sc); cam = sc.cam
zd = np.load(OUT + "views/f531_data.npz")["zocc"]; BY0 = 32       # the data view's occluder depth (band rows start at picture y 32)
res = {}; pics = []
for nm, (xh, yh) in V.CROPS_HALF.items():
    x0, y0, w, h = 2 * xh, 2 * yh, 304, 208          # tile-aligned (16) crop
    vw = MR2.View(cam, x0, y0, w, h, ss=3)
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad(): Tt, _, _ = R2.lash_layers(vw, P, 0.5 * wv, rho)
    torch.cuda.synchronize(); t2 = time.time() - t
    # shader renderer, camera transmission only, same crop
    d = dict(x0=x0, y0=y0, w=w, h=h, Cd=0, sig_rcv=1.1, cam_pos=cam.pos, cam_fwd=cam.fwd, cam_up=cam.up, cam_F=cam.F, name=nm,
             B=np.ones((h, w), np.float32), zocc=zd[y0 - BY0:y0 - BY0 + h, x0:x0 + w], orig=np.zeros((1, h, w, 4), np.float32), lite=np.zeros((1, 4), np.float32), mask=np.ones((h, w), np.float32))
    Vs = SL.StaticView(d, "cuda"); R = SL.LashRenderer(Vs, shadows=False, glint_bites=False)
    with torch.no_grad():
        g = R.segments(P, wv, rho); torch.cuda.synchronize(); t = time.time(); S, _ = R.maps(*g); torch.cuda.synchronize(); ts = time.time() - t
    a2 = 1 - Tt.cpu().numpy(); a1 = 1 - torch.exp(S).cpu().numpy()
    m = (a1 > 0.01) | (a2 > 0.01)
    res[nm] = dict(rms_opacity=float(np.sqrt(np.mean((a1 - a2) ** 2))), rms_opacity_on_lash_px=float(np.sqrt(np.mean((a1 - a2)[m] ** 2))), corr=float(np.corrcoef(a1[m], a2[m])[0, 1]),
                   mean_opacity_shader=float(a1[m].mean()), mean_opacity_v2=float(a2[m].mean()), ms_shader=1000 * ts, ms_v2=1000 * t2)
    print(nm, json.dumps(res[nm]), flush=True)
    z = lambda a: cv2.resize((255 * (1 - a)).clip(0, 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    pics.append(np.hstack([z(a1), z(a2), cv2.resize(np.clip(128 + 255 * (a1 - a2), 0, 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)]))
img = cv2.cvtColor(np.vstack(pics), cv2.COLOR_GRAY2BGR)
for i, t in enumerate(["shader renderer: 1 - T (white = clear)", "montecarlo_v2 nvdiffrast: 1 - T", "shader - v2 (128 + 255 x diff)"]): cv2.putText(img, t, (8 + i * 608, 22), 0, 0.6, (0, 255, 0), 1)
cv2.imwrite(OUT + "COMPARE_v2_f531.png", img)
json.dump(res, open(OUT + "_scratch/compare_v2.json", "w"), indent=1)
