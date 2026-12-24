"""Held-out prediction pictures from gh_eval outputs (CPU): observed vs predicted grey for the kept frames (first closed held-out,
first and middle creep frame, f531). usage: pred_view.py MODEL_eval_pred.npz label [closure eval_V19_pred.npz]"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
z = np.load(sys.argv[1]); lab = sys.argv[2]; zc = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
keys = sorted({k.rsplit("_", 1)[0] for k in z.files if k.endswith("_obs")}, key=lambda s: (s == "f531", s))
cols = 3 if zc is not None else 2; fig, ax = plt.subplots(len(keys), cols, figsize=(8 * cols, 4.2 * len(keys)))
for i, k in enumerate(keys):
    obs = z[f"{k}_obs"]; pk = [f for f in z.files if f.startswith(k + "_") and not f.endswith("_obs")][0]
    ax[i, 0].imshow(obs, cmap="gray", vmin=0, vmax=255); ax[i, 0].set_title(f"{k}: observed (held out)")
    ax[i, 1].imshow(z[pk], cmap="gray", vmin=0, vmax=255); ax[i, 1].set_title(f"{k}: {lab} prediction")
    if zc is not None:
        ck = f"{k}_V"; ax[i, 2].imshow(zc[ck] if ck in zc.files else np.zeros_like(obs), cmap="gray", vmin=0, vmax=255); ax[i, 2].set_title(f"{k}: closure volume V19 prediction")
    for a in ax[i]: a.axis("off")
plt.tight_layout(); out = sys.argv[1].replace("_eval_pred.npz", "_PRED.png"); plt.savefig(out, dpi=45); print(out)
