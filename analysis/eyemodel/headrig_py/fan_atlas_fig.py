"""Figure + table for the all-subject empirical fan: every atlas_*.npz (subject x eye) on ONE colour scale (log brightness
rel. to the iris median; turbo -0.8..+0.8), the median across eyes (each eye weight 1), and each eye's deviation from that
median (-0.4..+0.4). Rings: pupil (median) and limbus (r = 1). Iris fan gradient = plane fit over r 0.65..0.9 (log per
0.1 limbus radius ~ per 39 px at BN scale; also given per 100 px at the eye's own scale). Saves mean map .npy.
usage: fan_atlas_fig.py out_prefix atlas1.npz ..."""
import sys, json, numpy as np, cv2
pre = sys.argv[1]; F = sys.argv[2:]; D = []
for f in F:
    z = np.load(f, allow_pickle=False); info = json.loads(str(z["info"])); D.append((f.split("atlas_")[-1][:-4], z["map"], z["u"], z["v"], info))
u, v = D[0][2], D[0][3]; rr = np.hypot(u, v)
stack = np.array([d[1] for d in D]); mean = np.nanmedian(stack, axis=0); np.save(pre + "_mean.npy", mean)
def grad(M):
    A = np.isfinite(M) & (rr > 0.65) & (rr < 0.9)
    k, *_ = np.linalg.lstsq(np.c_[np.ones(A.sum()), u[A] / 0.1, v[A] / 0.1], M[A], rcond=None); return k[1:]
def tile(M, lo, hi, title, pr=None):
    a = np.clip((np.nan_to_num(M, nan=lo) - lo) / (hi - lo), 0, 1); im = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_TURBO); im[~np.isfinite(M)] = 40
    im = cv2.resize(im, (322, 242), interpolation=cv2.INTER_NEAREST); c = (161, 121); s = 322 / 3.2
    cv2.circle(im, c, int(s), (255, 255, 255), 1)
    if pr: cv2.circle(im, c, int(s * pr), (255, 255, 255), 1)
    cv2.putText(im, title, (4, 14), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA); cv2.putText(im, "T", (4, 125), 0, .45, (255, 255, 255), 1); cv2.putText(im, "N", (308, 125), 0, .45, (255, 255, 255), 1); return im
rows = ["| eye | steady frames | pupil/limbus | limbus r (px) | iris fan x (N+), y (down+) per 0.1 limbus r | per 100 px | deviation RMS vs mean (iris r 0.6-1.0) |", "|---|---|---|---|---|---|---|"]
T1, T2 = [], []
for name, M, _, _, info in D:
    g = grad(M); RLf = 2 * info["limbus_r_px_half"]; dev = M - mean; A = np.isfinite(dev) & (rr > 0.6) & (rr < 1.0)
    rows.append(f"| {name} | {info['steady']} | {info['pupil_over_limbus']:.2f} | {RLf:.0f} | {g[0]:+.3f}, {g[1]:+.3f} | {g[0] * 1000 / RLf:+.3f}, {g[1] * 1000 / RLf:+.3f} | {np.sqrt(np.nanmean(dev[A] ** 2)):.3f} |")
    T1.append(tile(M, -0.8, 0.8, f"{name}  fan {g[0]:+.2f},{g[1]:+.2f}", info["pupil_over_limbus"])); T2.append(tile(dev, -0.4, 0.4, f"{name} - mean", info["pupil_over_limbus"]))
gm = grad(mean); rows.append(f"| **median of eyes** | | | | {gm[0]:+.3f}, {gm[1]:+.3f} | {gm[0] * 1000 / 390:+.3f}, {gm[1] * 1000 / 390:+.3f} (at 390 px) | |")
T1.insert(0, tile(mean, -0.8, 0.8, f"MEDIAN of {len(D)} eyes  fan {gm[0]:+.2f},{gm[1]:+.2f}", float(np.median([d[4]['pupil_over_limbus'] for d in D]))))
T2.insert(0, np.full_like(T1[0], 20)); cv2.putText(T2[0], "deviation from the median", (6, 120), 0, .5, (255, 255, 255), 1)
cols = 5
def grid(T):
    while len(T) % cols: T.append(np.full_like(T[0], 20))
    return np.vstack([np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0))) for t in T[i:i + cols]]) for i in range(0, len(T), cols)])
hdr = np.full((30, grid(list(T1)).shape[1], 3), 0, np.uint8); cv2.putText(hdr, "log brightness rel. iris median, -0.8..+0.8 (turbo); pupil-centred, limbus r = 1; right eyes mirrored: N = nasal at right", (6, 20), 0, .5, (255, 255, 255), 1)
hdr2 = hdr.copy(); hdr2[:] = 0; cv2.putText(hdr2, "each eye minus the median, -0.4..+0.4", (6, 20), 0, .5, (255, 255, 255), 1)
cv2.imwrite(pre + ".png", np.vstack([hdr, grid(T1), hdr2, grid(T2)])); open(pre + ".md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
