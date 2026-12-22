"""Image-right scleral band under the border (task b, 2026-12-22): columns x = cx+300 .. cx+480 (picture px; image-right =
nasal for the LEFT eye: limbus / sclera under the upper border, where Valentin sees real lash-shadow streaks). Per column the grey
at d = -20..100 px below the border / the grey at d 80..100 (sclera plateau); mean over columns. For model runs also the lash
shadow alone: full / no-lash (path-traced f32 when present). Prints the minimum ratio and its depth, and the mean full/no-lash
ratio over d 0..40. usage: scleral_band.py input.json out.png label=job_dir [label=job_dir ...]"""
import sys, os, json, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
J = json.load(open(sys.argv[1])); outp = sys.argv[2]; runs = [a.split("=", 1) for a in sys.argv[3:]]; W, H = J["width"], J["height"]
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"; D = np.arange(-20, 101)
def real(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.uint8); x0, y0 = z["crop"][:2]
    full = np.full((1080, 1451), np.nan, np.float32); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def lin(jd, f, s):
    p = f"{jd}/seed00/f{f:05d}_{s}.f32"
    if os.path.exists(p): return cv2.flip(cv2.resize(np.fromfile(p, np.float32).reshape(H, W)[::-1].copy(), (1451, 1080), interpolation=cv2.INTER_CUBIC), 1)
    return cv2.flip(cv2.resize(cv2.imread(f"{jd}/seed00/f{f:05d}_{s}.png", 0), (1451, 1080), interpolation=cv2.INTER_CUBIC), 1).astype(np.float32)
def prof(g, fr):
    xs, ys = np.array(fr["lidX"]), np.array(fr["lidY"]); cx = fr["blobX"]; G = cv2.GaussianBlur(np.nan_to_num(g, nan=-1), (0, 0), 1.5); P = []
    for x in range(int(cx + 300), int(cx + 481), 3):
        if x > 1449: break
        yb = float(np.interp(x, xs, ys)); y = (yb + D).astype(int)
        if y.min() < 0 or y.max() > 1078: continue
        p = G[y, x]
        if np.any(p < -0.5): continue
        pl = np.median(p[D >= 80]); P.append(p / pl if pl > 1e-6 else p * np.nan)
    return np.nanmean(P, 0) if P else None
fig, axs = plt.subplots(1, len(J["frames"]), figsize=(3.8 * len(J["frames"]), 3.6), sharey=True); res = {}
for ax, fr in zip(np.atleast_1d(axs), J["frames"]):
    f = fr["frame"]; res[f] = {}; r = prof(real(f), fr)
    if r is not None: ax.plot(D, r, "k", lw=2, label=f"real: min {np.nanmin(r[D >= 0]):.2f}@{D[D >= 0][np.nanargmin(r[D >= 0])]}"); res[f]["real_min"] = float(np.nanmin(r[D >= 0]))
    for lab, jd in runs:
        fu, no = lin(jd, f, "full"), lin(jd, f, "nolash"); a, b = prof(fu, fr), prof(no, fr)
        if a is None: continue
        sh = prof(fu / np.maximum(no, 1e-6) * 100.0, fr)   # shape of the lash shadow alone (normalised the same way)
        ax.plot(D, a, lw=1.2, label=f"{lab} full: min {np.nanmin(a[D >= 0]):.2f}"); ax.plot(D, b, lw=0.8, ls="--", label=f"{lab} no-lash")
        ratio = float(np.nanmean((fu / np.maximum(no, 1e-6))[[int(np.interp(x, fr['lidX'], fr['lidY']) + d) for x in range(int(fr['blobX'] + 300), min(int(fr['blobX'] + 481), 1449), 3) for d in range(0, 41)], [x for x in range(int(fr['blobX'] + 300), min(int(fr['blobX'] + 481), 1449), 3) for d in range(0, 41)]]))
        res[f][lab] = dict(full_min=float(np.nanmin(a[D >= 0])), nolash_min=float(np.nanmin(b[D >= 0])), lash_shadow_full_over_nolash_d0_40=ratio)
    ax.axvline(0, color="g", lw=0.8); ax.set_title(f"BN f{f}: image-right sclera under the border"); ax.set_xlabel("px below the border"); ax.legend(fontsize=6); ax.grid(alpha=0.3)
np.atleast_1d(axs)[0].set_ylabel("grey / sclera plateau (d 80-100)"); plt.tight_layout(); plt.savefig(outp, dpi=105); json.dump(res, open(outp.replace(".png", ".json"), "w"), indent=1)
for f, v in res.items(): print(f, json.dumps(v))
