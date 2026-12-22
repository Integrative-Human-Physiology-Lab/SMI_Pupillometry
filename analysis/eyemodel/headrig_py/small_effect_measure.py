"""Item 4 measure (2026-12-22): detectability of a small one-sector margin change with the REAL edge measure.
Per frame (full render, picture orientation) + Gaussian sensor noise scaled to the real frames (real: SD 2.0 grey on a
pupil-to-iris step of 70 grey, f305/f80; model noise = 2.0 x model step / 70, the step measured on the pre frames):
  edges: feyn / asym_recover per-angle edge (max outward gradient of the 20-px-smoothed radial profile, every 3 deg) about a
  centre that is refitted per frame (least-squares circle on the visible angles OUTSIDE the sector +- 40 deg; 2 passes from
  the dark-blob centre); angles whose edge lies above the frame's lid border + 5 px are occluded;
  sector metric = mean R over visible angles within +- 20 deg of the sector centre minus the median R of the visible
  angles outside +- 40 deg (cancels pupil size / centre jitter).
Expected change = size_px x the mean of the raised-cosine window over +- 20 deg. Per condition and size: recovered = mean(post)
- mean(pre) (px), frame SD (pooled), SE, Welch t / p, d' = change / pooled SD, n visible sector angles.
usage: small_effect_measure.py job_dir meta.json input.json out_prefix"""
import sys, json, numpy as np, cv2
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
jd, mj, ij, outp = sys.argv[1:5]; M = json.load(open(mj)); J = json.load(open(ij)); FR = {f["frame"]: f for f in J["frames"]}
NMIN = 8   # visibility QC (fixed before looking at the result): >= 8 of the 14 sector angles (+-20 deg, 3 deg steps) visible, else the frame is dropped (lid over the sector: the edge locks onto the lid)
TH0 = M["theta_deg"]; HW = M["width_deg"] / 2; TH = np.arange(0, 360, 3); rng = np.random.default_rng(11)
def load(f): im = cv2.imread(f"{jd}/seed00/f{f:05d}_full.png", 0); return None if im is None else cv2.flip(im, 1).astype(np.float32)
def blob(g):
    m = (cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); return cen[k], np.sqrt(st[k, 4] / np.pi)
def edges(g, c, r):
    cx, cy = c; R = []
    for t in np.deg2rad(TH):
        dx, dy = np.cos(t), -np.sin(t); rr = np.arange(r - 35, r + 35, 0.25); X = cx + rr * dx; Y = cy + rr * dy
        pp = cv2.remap(g, X.astype(np.float32).reshape(1, -1), Y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
        pp = np.convolve(pp, np.ones(20) / 20, "same"); dd = np.gradient(pp); k = np.argmax(dd[20:-20]) + 20; R.append(rr[k])
    return np.array(R)
def dang(a, b): return np.abs((a - b + 180) % 360 - 180)
def metric(g, fr):
    (cx, cy), r = blob(g); ys = lambda x: np.interp(x, fr["lidX"], fr["lidY"])
    for _ in range(2):
        R = edges(g, (cx, cy), r); X = cx + R * np.cos(np.radians(TH)); Y = cy - R * np.sin(np.radians(TH)); occ = Y < ys(X) + 5
        use = ~occ & (dang(TH, TH0) > 40)
        A = np.column_stack([X[use], Y[use], np.ones(use.sum())]); bb = X[use] ** 2 + Y[use] ** 2; s = np.linalg.lstsq(A, bb, rcond=None)[0]
        cx, cy = s[0] / 2, s[1] / 2; r = np.sqrt(s[2] + cx ** 2 + cy ** 2)
    R = edges(g, (cx, cy), r); X = cx + R * np.cos(np.radians(TH)); Y = cy - R * np.sin(np.radians(TH)); occ = Y < ys(X) + 5
    sec = ~occ & (dang(TH, TH0) <= 20); out = ~occ & (dang(TH, TH0) > 40)
    return (float(R[sec].mean() - np.median(R[out])) if sec.sum() >= NMIN else np.nan), int(sec.sum()), float(r)
meta = M["frames"]; res = {}; rows = []
for cond in ("near", "far"):
    pre = [m for m in meta if m["cond"] == cond and m["group"] == "pre"]
    g0 = [load(m["frame"]) for m in pre]; g0 = [g for g in g0 if g is not None]
    if not g0: continue
    (cx, cy), r = blob(g0[0]); step = float(np.median(g0[0][int(cy + r + 40):int(cy + r + 90), int(cx) - 60:int(cx) + 60]) - np.median(g0[0][int(cy) - 40:int(cy) + 40, int(cx) - 40:int(cx) + 40]))
    sig = 2.0 * step / 70.0; res[cond] = dict(model_step=step, noise_sd=sig)
    val = {}
    for m in [m for m in meta if m["cond"] == cond]:
        g = load(m["frame"])
        if g is None: continue
        v, n, rr = metric(g + rng.normal(0, sig, g.shape).astype(np.float32), FR[m["frame"]]); key = "pre" if m["group"] == "pre" else m["size_px"]
        val.setdefault(key, []).append(v); rows.append(dict(m, metric=v, n_sector=n, r=rr))
    p = np.array([x for x in val.get("pre", []) if np.isfinite(x)])
    wbar = float(np.mean(0.5 * (1 + np.cos(np.pi * np.arange(-20, 21, 3) / HW))))
    for size in sorted(k for k in val if k != "pre"):
        q = np.array([x for x in val[size] if np.isfinite(x)]); d = q.mean() - p.mean(); sd = np.sqrt((p.var(ddof=1) + q.var(ddof=1)) / 2); se = np.sqrt(p.var(ddof=1) / len(p) + q.var(ddof=1) / len(q))
        t, pv = stats.ttest_ind(q, p, equal_var=False)
        res[cond][str(size)] = dict(injected_peak_px=size, expected_px=size * wbar, recovered_px=float(d), frame_sd_px=float(sd), se_px=float(se), t=float(t), p=float(pv), d_prime=float(d / sd), n_pre=len(p), n_post=len(q))
json.dump(dict(results=res, rows=rows), open(outp + ".json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, cond in zip(ax, ("near", "far")):
    if cond not in res: continue
    s = [k for k in res[cond] if k not in ("model_step", "noise_sd")]; e = [res[cond][k]["expected_px"] for k in s]; rcv = [res[cond][k]["recovered_px"] for k in s]; se = [res[cond][k]["se_px"] for k in s]; sd = [res[cond][k]["frame_sd_px"] for k in s]
    a.errorbar(e, rcv, yerr=np.array(se) * 1.96, fmt="o", color="tab:red", capsize=4, label="recovered (mean post - pre, 95% CI)"); a.plot([0, max(e) * 1.1], [0, max(e) * 1.1], "k--", lw=1, label="identity")
    for x, y, k in zip(e, rcv, s): a.annotate(f"{float(k):.1f}px: d'={res[cond][k]['d_prime']:.2f}, p={res[cond][k]['p']:.3f}\nframe SD {res[cond][k]['frame_sd_px']:.2f}", (x, y), fontsize=7, xytext=(5, -18), textcoords="offset points")
    a.set_xlabel("expected sector change (px, true scale)"); a.set_ylabel("recovered (px)"); a.set_title(f"lid {cond} ({'f305' if cond == 'near' else 'f80'}), 20 pre vs 20 post, noise SD {res[cond]['noise_sd']:.2f}"); a.grid(alpha=0.3); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(outp + ".png", dpi=110)
for c, v in res.items(): print(c, json.dumps(v, indent=0)[:1500])
