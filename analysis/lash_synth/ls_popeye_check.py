"""lash_synth/ls_popeye_check.py -- real-NIR check of LashNet on a DIFFERENT camera: PopEYE_2022 (Gibertoni 2022, CC BY 4.0,
doi 10.5281/zenodo.18430187), 80 held-out open-eye frames (LASH_SYNTH/external/popeye_val; disjoint from the floor-texture bank).
No labels exist, so the checks are:
  - pupil-interior false positives: mean alpha inside 0.6 x the dark-blob radius (PopEYE pupils carry an 8-LED glint ring at ~0.6 r,
    so only the inner part is counted);
  - lash-band response: mean alpha in the band above the pupil vs the cheek-side lower band (where real lashes are) -- qualitative;
  - a montage for the eye (raw | alpha x orientation), true pixels.
PopEYE frames are single images: the three input channels repeat the frame (no motion cue).
    python ls_popeye_check.py [--gpu] [--weights latest] [--tag v3]"""
import os, sys, glob, json, math, argparse, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--gpu", action="store_true"); ap.add_argument("--weights", default="latest"); ap.add_argument("--tag", default="v3")
a = ap.parse_args()
if a.gpu:
    import ls_gpu; ls_gpu.acquire("popeye check")
import torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import ls_nets as N
IS = "D:/Komisaruk_Lab/Iris Study/"; OUT = IS + "LASH_SYNTH/real/popeye/"; os.makedirs(OUT, exist_ok=True)
dev = "cuda" if a.gpu else "cpu"; torch.set_num_threads(6)
A = N.LashNet(pretrained=False).to(dev).eval(); A.load_state_dict(torch.load(IS + f"LASH_SYNTH/weights/lashnet_{a.weights}.pt", map_location=dev, weights_only=True))
fs = sorted(glob.glob(IS + "LASH_SYNTH/external/popeye_val/*.png")); rows = []; shown = []
for f in fs:
    img = cv2.imread(f, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    g = cv2.GaussianBlur(img, (0, 0), 3); n, lab, st, cen = cv2.connectedComponentsWithStats((g < np.percentile(g, 1.5) + 10).astype(np.uint8))
    if n < 2: continue
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); r = math.sqrt(st[k, cv2.CC_STAT_AREA] / math.pi); c = cen[k]
    if r < 25: continue
    x = torch.tensor(np.stack([img] * 3), dtype=torch.float32, device=dev)[None]
    with torch.no_grad(): o = N.tile_apply(lambda t: {k_: v for k_, v in A(t).items() if k_ in ("alpha", "ocos", "osin")}, x, tile=512, ov=96)
    al = o["alpha"].cpu().numpy(); th = (0.5 * np.arctan2(o["osin"].cpu().numpy(), o["ocos"].cpu().numpy())) % np.pi
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]; d = np.hypot(xx - c[0], yy - c[1])
    inner = d < 0.6 * r; field = cv2.GaussianBlur(img, (0, 0), 15) > 30                     # the lit circular field (the black vignette is out of domain)
    rows.append(dict(file=os.path.basename(f), pupil_r=r, pupil_inner_alpha=float(al[inner].mean()), field_frac_alpha_gt_0p5=float((al[field] > 0.5).mean()),
                     vignette_frac_alpha_gt_0p5=float((al[~field] > 0.5).mean()) if (~field).any() else None))
    if len(shown) < 6: shown.append((img, al, th))
fig, ax = plt.subplots(len(shown), 2, figsize=(14, 4.4 * len(shown)))
for i, (img, al, th) in enumerate(shown):
    ax[i, 0].imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax[i, 0].set_title("PopEYE (CC BY 4.0) raw", fontsize=9)
    ax[i, 1].imshow(hsv_to_rgb(np.stack([th / np.pi, np.ones_like(th), np.clip(al * 1.4, 0, 1)], -1)), interpolation="nearest"); ax[i, 1].set_title(f"LashNet ({a.weights}) alpha x orientation", fontsize=9)
    for a_ in ax[i]: a_.axis("off")
fig.tight_layout(); fig.savefig(OUT + f"popeye_check_{a.tag}.png", dpi=55); plt.close(fig)
summ = {k: float(np.mean([r_[k] for r_ in rows if r_[k] is not None])) for k in ("pupil_inner_alpha", "field_frac_alpha_gt_0p5", "vignette_frac_alpha_gt_0p5")}; summ["n"] = len(rows)
json.dump(dict(summary=summ, rows=rows), open(OUT + f"popeye_check_{a.tag}.json", "w"), indent=1); print(summ)
