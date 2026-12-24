"""lash_synth/ls_preview.py -- render a few synthetic sequences and save a panel figure per sample (all ground-truth layers).
    python ls_preview.py --n 4 --size 256 --out DIR [--seed 0] [--mode edge|pupil|any] [--gpu]"""
import os, sys, argparse, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=4); ap.add_argument("--size", type=int, default=256); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mode", default=None); ap.add_argument("--gpu", action="store_true"); ap.add_argument("--nfr", type=int, default=3)
a = ap.parse_args()
if a.gpu:
    import ls_gpu; ls_gpu.acquire("preview")
import torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import ls_scene as LS
_tex = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/external/popeye_floor_tex.npz"
if os.path.exists(_tex): LS.FLOOR_TEX = torch.tensor(np.load(_tex)["tex"].astype(np.float32))
dev = "cuda" if a.gpu else "cpu"; os.makedirs(a.out, exist_ok=True)
if a.gpu:          # cross-check: the CUDA kernels vs the pure-torch maths on one window (same segments, origins, lights)
    rng = np.random.default_rng(7); p = LS.sample_params(rng); x0, y0 = LS.lash_window(p, rng, 96, 96, "edge"); cam = LS.Cam(dev)
    Fr = LS.Frame(p, cam, x0, y0, 96, 96, dev=dev); P, wv, rho, _ = LS.strand_curves(p, dev); s2, s3 = LS.segments(cam, P, wv, p["focus"], p["aper"], p["psf"])
    nseg = LS.K_LASH - 1; sl = torch.arange(P.shape[0], device=dev, dtype=torch.int32)[:, None].expand(-1, nseg).reshape(-1).contiguous()
    orig = torch.stack(Fr.orig_d + Fr.orig_g); lite = torch.cat([Fr.lite, Fr.lite])
    k2 = LS.lash_maps(s2, s3, rho, LS.K_LASH, x0, y0, 96, 96, Fr.zsurf)["S"]; t2 = LS.raster2d_torch(s2, sl, rho, x0, y0, 96, 96, Fr.zsurf)
    k3 = LS.map3d(s3[:40 * nseg].contiguous(), sl[:40 * nseg].contiguous(), rho[:40].contiguous(), orig, lite); t3 = LS.raster3d_torch(s3[:40 * nseg], sl[:40 * nseg], rho[:40], orig, lite)
    print("kernel vs torch: camera max|dS| %.2e (max |S| %.2f); shadow/glint max|dS| %.2e (max |S| %.2f)" % (float((k2 - t2).abs().max()), float(t2.abs().max()), float((k3 - t3).abs().max()), float(t3.abs().max())), flush=True)
for i in range(a.n):
    rng = np.random.default_rng(a.seed + i); p = LS.sample_params(rng); x0, y0 = LS.lash_window(p, rng, a.size, a.size, a.mode)
    t = time.time(); o = LS.render_seq(p, x0, y0, a.size, a.size, dev=dev, nfr=a.nfr, noise_seed=a.seed + i)
    if dev == "cuda": torch.cuda.synchronize()
    dt = time.time() - t
    c = lambda k: o[k].detach().cpu().numpy()
    th = 0.5 * np.arctan2(c("osin"), c("ocos")); hsv = np.stack([(th % np.pi) / np.pi, np.ones_like(th), np.clip(c("alpha") * 1.5, 0, 1)], -1)
    from matplotlib.colors import hsv_to_rgb
    panels = [("obs t-1", c("obs")[0], "gray", 0, 255), ("obs t0", c("obs")[a.nfr // 2], "gray", 0, 255), ("obs t+1", c("obs")[-1], "gray", 0, 255),
              ("lash-free (GT)", c("lashfree"), "gray", 0, 255), ("alpha", c("alpha"), "magma", 0, 1), ("orientation (hue) x alpha", hsv_to_rgb(hsv), None, 0, 1),
              ("LED-shadow darkening grey", c("shadow"), "magma", 0, None), ("corneal lash-reflection grey", c("refl"), "magma", 0, None),
              ("pupil sdf mm (contour = truth)", c("sdf"), "coolwarm", -1, 1)]
    fig, ax = plt.subplots(3, 3, figsize=(13, 13))
    for k, (ttl, im, cm, lo, hi) in enumerate(panels):
        A = ax.flat[k]; A.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest"); A.set_title(ttl, fontsize=9); A.axis("off")
        if k in (1, 3): A.contour(c("sdf"), [0], colors="cyan", linewidths=0.6)
    fig.suptitle(f"sample {a.seed + i}: window ({x0},{y0}) {a.size}px  rp {p['rp']:.2f} mm  U0 {p['U0']:.1f}  lashes {len(p['lash']['strands'])}  "
                 f"focus {p['focus']:.0f} aper {p['aper']:.2f}  fps {p['fps']} lid_v {p['lid_v']:.0f}  render {dt:.2f}s ({dev})", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"preview_{a.seed + i:04d}.png"), dpi=80); plt.close(fig)
    print(i, f"{dt:.2f}s", "obs range", c("obs").min(), c("obs").max(), "alpha max %.2f mean %.3f" % (c("alpha").max(), c("alpha").mean()),
          "shadow max %.1f refl max %.1f bite max %.1f" % (c("shadow").max(), c("refl").max(), c("bite").max()), "fiss %.2f" % c("fiss").mean(), flush=True)
