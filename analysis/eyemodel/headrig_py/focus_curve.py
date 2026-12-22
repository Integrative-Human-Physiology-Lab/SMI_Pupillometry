"""Focus calibration: pupil-edge 10-90 % width of full-res (1451x1080) renders of BN f200 at several focus distances vs the
real frame and BN's focus_scores.csv value. edge_widths() is the s92_focus_score.py measurement, copied verbatim so both
sides are measured identically. usage: focus_curve.py renders_root real_frames_dir out.png"""
import sys, glob, os, re, numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def edge_widths(g):
    cols = np.where(g.max(0) > 40)[0]
    if len(cols) < 100: return []
    x0, x1 = cols[0], cols[-1]
    m = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); m[:, :x0+20] = 0; m[:, x1-20:] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return []
    k = 1+np.argmax(st[1:, 4]);
    if st[k, 4] < 2000: return []
    cx, cy = cen[k]; R = np.sqrt(st[k, 4]/np.pi); gf = cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0); W = []
    for a in np.radians(np.r_[np.arange(-60, 61, 10), np.arange(120, 181, 10), np.arange(-180, -119, 10)]):
        r = np.arange(R-25, R+35, 0.25); xs = cx+r*np.cos(a); ys = cy+r*np.sin(a)
        if xs.min() < 1 or ys.min() < 1 or xs.max() > g.shape[1]-2 or ys.max() > g.shape[0]-2: continue
        v = cv2.remap(gf, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
        if v.max() > 200: continue
        lo, hi = np.percentile(v[:30], 50), np.percentile(v[-30:], 50)
        if hi-lo < 25: continue
        f = (v-lo)/(hi-lo); i10 = np.argmax(f > 0.1); i90 = np.argmax(f > 0.9)
        if i90 > i10 > 0: W.append((i90-i10)*0.25)
    return W
def eq_widths(g):
    """blur-dominated measure: contrast / max slope (px) on the same rays - insensitive to a slow iris ramp beyond the edge"""
    cols = np.where(g.max(0) > 40)[0]; x0, x1 = cols[0], cols[-1]
    m = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); m[:, :x0+20] = 0; m[:, x1-20:] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1+np.argmax(st[1:, 4]); cx, cy = cen[k]; R = np.sqrt(st[k, 4]/np.pi)
    gf = cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0); W = []
    for a in np.radians(np.r_[np.arange(-60, 61, 10), np.arange(120, 181, 10), np.arange(-180, -119, 10)]):
        r = np.arange(R-25, R+35, 0.25); xs = cx+r*np.cos(a); ys = cy+r*np.sin(a)
        if xs.min() < 1 or ys.min() < 1 or xs.max() > g.shape[1]-2 or ys.max() > g.shape[0]-2: continue
        v = cv2.remap(gf, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
        if v.max() > 200: continue
        lo, hi = np.percentile(v[:30], 50), np.percentile(v[-30:], 50)
        if hi-lo < 25: continue
        sl = np.gradient(cv2.GaussianBlur(v.reshape(1, -1), (0, 0), 4)[0]) / 0.25    # per px; 1 px smoothing of the sampled ray
        W.append((hi-lo) / sl.max())
    return W
root, fdir, out = sys.argv[1:4]; res = []
for d in sorted(glob.glob(root + "/focus_full_*")):
    t = re.findall(r"focus_full_(\w+)", d)[0]; fm = int(t) if t.isdigit() else 999; p = glob.glob(d + "/seed00/f00200_full.png")
    if not p: continue
    g = cv2.cvtColor(cv2.imread(p[0]), cv2.COLOR_BGR2GRAY); W = edge_widths(g); E = eq_widths(g)
    res.append((fm, float(np.median(W)) if W else np.nan, len(W), float(np.median(E)))); print("focus", fm, "mm: 10-90 width %.2f px (%d rays), slope width %.2f px" % res[-1][1:])
z = np.load(fdir + "/f00200.npz", allow_pickle=False); Wr = edge_widths(z["gray"]); real = float(np.median(Wr)); realE = float(np.median(eq_widths(z["gray"])))
print("real f200: 10-90 %.2f px (%d rays), slope width %.2f px; focus_scores.csv BN L_Scratch 20.0, BN median ~19.5" % (real, len(Wr), realE))
nod = [r for r in res if r[0] == 999]; res = sorted(r for r in res if r[0] != 999); F = np.array([r[0] for r in res])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (j, nm, rv) in enumerate(((1, "10-90 % width (s92 method)", real), (3, "slope width = contrast / max slope", realE))):
    ax[k].plot(F, [r[j] for r in res], "o-", label="render f200, f/2 DOF")
    if nod: ax[k].axhline(nod[0][j], color="tab:orange", ls=":", label=f"render, DOF off {nod[0][j]:.1f} px")
    ax[k].axhline(rv, color="k", ls="--", label=f"real f200 {rv:.1f} px")
    if j == 1: ax[k].axhspan(19.5, 20.0, color="0.85", label="focus_scores.csv BN 19.5-20.0")
    ax[k].set_xlabel("render focus distance (mm)"); ax[k].set_ylabel("px (1451x1080 picture)"); ax[k].set_title(nm); ax[k].legend(fontsize=8)
plt.xlabel("render focus distance (mm)"); plt.ylabel("pupil-edge width 10-90 % (px)"); plt.legend(); plt.title("BN f200 focus calibration (s92 method)")
plt.tight_layout(); plt.savefig(out, dpi=120)
