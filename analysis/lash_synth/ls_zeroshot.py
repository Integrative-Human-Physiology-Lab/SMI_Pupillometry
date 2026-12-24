"""lash_synth/ls_zeroshot.py -- baseline: the PRETRAINED EyelashNet (no synthetic fine-tuning) on the same real frames, CPU, local.
Same input mapping as LashNet (3 frames as RGB, constant 'unknown' trimap); only its alpha channel is meaningful.
Writes LASH_SYNTH/real/zeroshot_<tag>.npy (alpha) and zeroshot_<tag>.png."""
import os, sys, numpy as np, cv2, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ls_nets as N
IS = "D:/Komisaruk_Lab/Iris Study/"; OUT = IS + "LASH_SYNTH/real/"; os.makedirs(OUT, exist_ok=True); torch.set_num_threads(6)
A0 = N.LashNet(pretrained=True).eval()
def run(tri):
    x = torch.tensor(np.stack(tri), dtype=torch.float32)[None]
    with torch.no_grad(): return N.tile_apply(lambda t: {"alpha": A0(t)["alpha"]}, x, tile=512, ov=96)["alpha"].numpy()
FR = IS + "LASH_MATCH/montecarlo_v2/frames/g%d.png"; rd = lambda g: cv2.imread(FR % g, cv2.IMREAD_GRAYSCALE).astype(np.float32)
V = np.load(IS + "PUPIL_POSTERIOR/cache/WT_L_orig.npy", mmap_mode="r")
for tag, tri in (("BN_g48686", [rd(48685), rd(48686), rd(48687)]), ("WT_w060", [V[59].astype(np.float32), V[60].astype(np.float32), V[61].astype(np.float32)])):
    al = run(tri); np.save(OUT + f"zeroshot_{tag}.npy", al.astype(np.float16))
    fig, ax = plt.subplots(1, 2, figsize=(18, 7)); ax[0].imshow(tri[1], cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax[0].set_title(f"RAW {tag}")
    ax[1].imshow(al, cmap="magma", vmin=0, vmax=1, interpolation="nearest"); ax[1].set_title("pretrained EyelashNet alpha (zero-shot, no synthetic training)")
    for a_ in ax: a_.axis("off")
    fig.tight_layout(); fig.savefig(OUT + f"zeroshot_{tag}.png", dpi=60); plt.close(fig); print(tag, "alpha mean %.3f, frac > 0.5 %.3f" % (al.mean(), (al > 0.5).mean()), flush=True)
