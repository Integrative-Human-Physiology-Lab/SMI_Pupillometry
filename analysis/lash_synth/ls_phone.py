"""lash_synth/ls_phone.py -- compact figures for Valentin's phone (LASH_SYNTH/real/phone/), from the local inference outputs.
  1 BN f531 lash band + upper pupil edge: RAW | alpha in red over RAW | lash-removed (x2 nearest, true pixels)
  2 WT window frame 120 at the 277-301 deg lash: same three panels
  3 PopEYE (other NIR camera, CC BY 4.0) montage, resized copy
  4 synthetic injection: local-bump and cos 2theta gains under lashes, with 95 % bootstrap CIs (validation.json)"""
import os, sys, json, numpy as np, cv2
TAG = sys.argv[1] if len(sys.argv) > 1 else "v3"
IS = "D:/Komisaruk_Lab/Iris Study/"; R = IS + "LASH_SYNTH/real/"; OUT = R + "phone/"; os.makedirs(OUT, exist_ok=True)
def trio(raw, z, box, title, path, k=2):
    x0, y0, x1, y1 = box; r = raw[y0:y1, x0:x1].astype(np.float32); a = z["alpha"][y0:y1, x0:x1]; lf = z["lashfree"][y0:y1, x0:x1]
    g = cv2.cvtColor(np.clip(r, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    ov = g.copy().astype(np.float32); ov[..., 2] = ov[..., 2] * (1 - a) + 255 * a; ov[..., 1] *= (1 - 0.6 * a); ov[..., 0] *= (1 - 0.6 * a)
    lfi = cv2.cvtColor(np.clip(lf, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    big = lambda im: cv2.resize(im.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    sep = np.full((big(g).shape[0], 6, 3), 255, np.uint8); im = np.concatenate([big(g), sep, big(ov), sep, big(lfi)], 1)
    bar = np.full((40, im.shape[1], 3), 255, np.uint8); cv2.putText(bar, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    im = np.concatenate([bar, im], 0)
    if im.shape[1] > 1600: im = cv2.resize(im, (1600, int(im.shape[0] * 1600 / im.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, im)
z = np.load(R + "BN_070622_L/g48686_lash.npz"); raw = cv2.imread(IS + "LASH_MATCH/montecarlo_v2/frames/g48686.png", cv2.IMREAD_GRAYSCALE)
c = z["pupil_c"]; r = float(np.nanmedian(z["r_raw"])); box = (int(c[0] - 1.3 * r), max(0, int(c[1] - 1.9 * r)), int(c[0] + 1.3 * r), int(c[1] - 0.4 * r))
trio(raw, z, box, f"BN f531 ({TAG}): RAW | lash alpha (red) | lash-removed", OUT + f"1_BN_f531_{TAG}.png", k=1)
V = np.load(IS + "PUPIL_POSTERIOR/cache/WT_L_orig.npy", mmap_mode="r"); z = np.load(R + "WT_051822_L/w120_lash.npz"); c = z["pupil_c"]; r = float(np.nanmedian(z["r_raw"]))
box = (int(c[0] - 0.2 * r), max(0, int(c[1] - 1.5 * r)), min(544, int(c[0] + 1.4 * r)), int(c[1] - 0.4 * r))
trio(np.asarray(V[120]), z, box, f"WT frame 120, 295 deg lash ({TAG}): RAW | lash alpha (red) | lash-removed", OUT + f"2_WT_lash_{TAG}.png", k=2)
pe = R + f"popeye/popeye_check_{TAG}.png"
if os.path.exists(pe):
    im = cv2.imread(pe); s = min(1.0, 1200 / im.shape[1]); cv2.imwrite(OUT + f"3_PopEYE_{TAG}.png", cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
v = IS + f"LASH_SYNTH/validation/validation_{TAG}.json"
if os.path.exists(v):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    inj = json.load(open(v))["injection"]; keys = [k for k in inj if inj[k] and "under_lashes" in k]
    fig, ax = plt.subplots(figsize=(8, 4)); y = np.arange(len(keys))
    for i, k in enumerate(keys):
        d = inj[k]; lo, hi = d["gain_ci95"] or (d["gain_median"], d["gain_median"])
        ax.errorbar(d["gain_median"], i, xerr=[[d["gain_median"] - lo], [hi - d["gain_median"]]], fmt="o", capsize=4)
    ax.axvline(1, color="k", lw=0.8); ax.set_yticks(y); ax.set_yticklabels([f"{k} (n={inj[k]['n_pairs']})" for k in keys], fontsize=8)
    ax.set_xlabel("recovered / true change (gain), median and 95 % CI"); ax.set_title(f"synthetic injection under lashes ({TAG})", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT + f"4_injection_{TAG}.png", dpi=110)
print(sorted(os.listdir(OUT)))
