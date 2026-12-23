"""Diagnostic (CPU): high-pass observed vs predicted on held-out frames; best integer shift (+-40 px) of the prediction by high-pass
correlation inside the mask -> is the fast-frame miss a misalignment (pose) or missing structure? usage: bm_hpcheck.py tag pred t [t ...]"""
import sys, numpy as np, cv2
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; tag, pred = sys.argv[1], sys.argv[2]; tiles = []
def hp(im, m): lo = cv2.GaussianBlur(im * m, (0, 0), 6) / np.maximum(cv2.GaussianBlur(m, (0, 0), 6), 1e-3); return (im - lo) * m
for t in sys.argv[3:]:
    z = np.load(f"{OUT}/runs/{tag}_{pred}_pred_t{t}.npz", allow_pickle=False); m = z["mask"].astype(np.float32); m = cv2.erode(m, np.ones((7, 7), np.uint8))
    P, O = hp(z["pred"].astype(np.float32), m), hp(z["obs"].astype(np.float32), m); best = (-2, 0, 0)
    for dy in range(-40, 41, 2):
        for dx in range(-40, 41, 2):
            Ps = np.roll(np.roll(P, dy, 0), dx, 1); mm = (m > 0) & (np.roll(np.roll(m, dy, 0), dx, 1) > 0)
            c = np.corrcoef(Ps[mm], O[mm])[0, 1]
            if c > best[0]: best = (c, dx, dy)
    c0 = np.corrcoef(P[m > 0], O[m > 0])[0, 1]; print(f"{tag} {pred} t{t}: hp corr at 0 shift {c0:.3f}; best {best[0]:.3f} at dx {best[1]} dy {best[2]}", flush=True)
    g = lambda a: cv2.cvtColor(np.clip(a * 4 + 128, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    tiles.append(np.hstack([g(O), g(P), g(np.roll(np.roll(P, best[2], 0), best[1], 1))]))
w = max(x.shape[1] for x in tiles); cv2.imwrite(f"{OUT}/_scratch/hpcheck_{tag}_{pred}.png", np.vstack([cv2.copyMakeBorder(x, 0, 4, 0, w - x.shape[1], cv2.BORDER_CONSTANT) for x in tiles]))
