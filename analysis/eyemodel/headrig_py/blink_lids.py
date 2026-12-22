"""HALF-OPEN upper-lid detector over each blink (BN L Scratch, step-A frames), v5 (v4 + pupil-cap threshold p90+6).
Anchors: step-A 'auto_open'/'gui' frames at least 2 frames from any 'auto_blink' frame, that pass an arch sanity check
(curvature 0.5-2x the window median, vertex within 0.6 R of the pupil column), keep their own lid (HIGH); other
non-core frames are LOW.
Core (frames between the last pre-blink anchor and the first post-blink anchor): margin = y_open(x, t) + D(t) * s(x), where
  y_open is interpolated in time between the two anchors' lids (the lid re-opens ~100 px higher than it closed on blink 315),
  s(x) = max(0.25, 1 - ((x - cx) / (1.7 R))^2) (the margin descends most at the centre);
  per-frame score of each D = mean over 31 columns of  dark-line (vertical black-hat of log image, 45 px)  +  bright-skin-above
  (log brightness 4-16 px above minus 4-16 px below, > 0), each normalised by its 95th percentile in the frame;
  D(t) jointly over the blink by DP with a UNIMODAL constraint (closing: D non-decreasing; then opening: non-increasing;
  8 px tolerance), small |dD| penalty, anchors D = 0;
  then per frame a +-15 px per-column refinement on the score, smoothed, quadratic fit.
Pupil-cap cue: top of the visible dark pupil inside the anchor's pupil circle = margin at the pupil column (prior, +4 z, sd 15 px);
  dark fraction < 3 % = CLOSED.
Confidence: HIGH = anchor; CLOSED = no visible pupil or the lid reaches the lower-lid limit at the pupil column (no fissure; excluded);
  MEDIUM = half-open with a clear score peak (chosen D >= 2 sd above that frame's mean over D); LOW otherwise.
usage: blink_lids.py frames_dir"""
import sys, json, numpy as np, cv2
d = sys.argv[1]; I = json.load(open(d + "/index.json")); R = 391.0
fr = {f["frame"]: f for f in I["frames"]}
blinks = sorted({int(f["phase"].split("blink")[1].split("+")[0].split("-")[0]) for f in I["frames"] if f["phase"].startswith("blink")})
def maps(z):
    g = z["gray"].astype(np.float32); L = np.log(cv2.GaussianBlur(g, (0, 0), 2.0) + 12.0)
    bh = cv2.GaussianBlur(cv2.morphologyEx(L, cv2.MORPH_CLOSE, np.ones((45, 1), np.uint8)) - L, (0, 0), 1.5)
    k = np.zeros((33, 1), np.float32); k[:13] = 1 / 13; k[-13:] = -1 / 13          # rows y-16..y-4 minus y+4..y+16
    sk = np.clip(cv2.filter2D(L, -1, k, anchor=(0, 16)), 0, None)
    return bh / (np.percentile(bh, 95) + 1e-6) + sk / (np.percentile(sk, 95) + 1e-6)
out = {}
for b in blinks:
    seq = sorted(i for i in fr if fr[i]["phase"].startswith(f"blink{b}"))
    Z = {i: np.load(f"{d}/f{i:05d}.npz", allow_pickle=False) for i in seq}
    src = {i: str(Z[i]["lid_src"]) for i in seq}; blk = [i for i in seq if src[i] == "auto_blink"]
    if not blk: continue
    anc = [i for i in seq if src[i] in ("gui", "auto_open") and min(abs(i - j) for j in blk) >= 2]
    # anchor sanity: an open lid is an arch - curvature within 0.5-2x the window's median open curvature, vertex within 0.6 R
    # of the pupil column (blink 1551's step-A f1558 lid is a tilted straight line and must not anchor)
    cmed = np.median([Z[i]["lid"][0] for i in anc]); pxs = {i: Z[i]["pupil_carried"][0] for i in anc}
    anc = [i for i in anc if 0.5 * cmed < Z[i]["lid"][0] < 2 * cmed and abs(-Z[i]["lid"][1] / (2 * Z[i]["lid"][0]) - pxs[i]) < 0.6 * R]
    pre = [i for i in anc if i < min(blk)]; post = [i for i in anc if i > max(blk)]
    if not pre or not post: print("blink", b, "no anchors on both sides"); continue
    a0, a1 = max(pre), min(post); core = list(range(a0, a1 + 1))
    cx, cy = Z[a0]["pupil_carried"][:2]; xs = np.linspace(cx - 1.3 * R, cx + 1.3 * R, 31)
    s = np.maximum(0.25, 1 - ((xs - cx) / (1.7 * R)) ** 2); ymax = cy + 1.15 * R
    yo = {i: (1 - (i - a0) / (a1 - a0)) * np.polyval(Z[a0]["lid"], xs) + (i - a0) / (a1 - a0) * np.polyval(Z[a1]["lid"], xs) for i in core}
    M = {i: maps(Z[i]) for i in core}
    def samp(i, X, Y):
        x0, y0 = Z[i]["crop"][:2]; g = M[i]; xi = np.clip((X - x0).astype(int), 0, g.shape[1] - 1); yi = (Y - y0).astype(int); ok = (yi >= 0) & (yi < g.shape[0])
        v = np.zeros(len(X)); v[ok] = g[yi[ok], xi[ok]]; return v
    Ds = np.arange(0, ymax - min(yo[i][15] for i in core) + 4, 4.0); T = len(core); nD = len(Ds); Sc = np.zeros((T, nD))
    for t, i in enumerate(core): Sc[t] = [samp(i, xs, np.minimum(yo[i] + D * s, ymax)).mean() for D in Ds]
    Zs = (Sc - Sc.mean(1, keepdims=True)) / (Sc.std(1, keepdims=True) + 1e-9)
    # PUPIL-CAP cue: inside the anchor's pupil circle, the posterior margin cuts the dark disc -> top of the visible dark pupil
    # (first row with >= 10 consecutive dark px, per column over the central 60 % of the pupil, median) = lid at the pupil column.
    # dark fraction of the disc < 3 % -> CLOSED (no fissure: score uninformative there)
    px, py, pr = Z[a0]["pupil"][:3]; x0a, y0a = Z[a0]["crop"][:2]; ga = Z[a0]["gray"].astype(np.float32)
    yy, xx = np.mgrid[0:ga.shape[0], 0:ga.shape[1]]; disc = (xx + x0a - px) ** 2 + (yy + y0a - py) ** 2 < (0.9 * pr) ** 2
    thr = np.percentile(ga[disc], 90) + 6; closed = set(); capTop = {}   # +15 let the lash band (grey ~31-42 vs pupil ~10) count as pupil (f321)
    for t, i in enumerate(core):
        gi = Z[i]["gray"].astype(np.float32); x0, y0 = Z[i]["crop"][:2]
        yi_, xi_ = np.mgrid[0:gi.shape[0], 0:gi.shape[1]]   # crops differ in size between frames
        dk = (gi < thr); dsc = (xi_ + x0 - px) ** 2 + (yi_ + y0 - py) ** 2 < (0.9 * pr) ** 2
        frac = dk[dsc].mean() if dsc.any() else 0
        if frac < 0.03: closed.add(i); Zs[t] = 4.0 * Ds / Ds.max(); continue   # closed = lid fully down (flat cost let the DP hold D low and cap the reopening, f321)
        # ROW-wise: the pupil sliver is horizontally contiguous, lashes are sparse vertical dark streaks (column runs fooled
        # the cue on f321) -> first row (from the circle top) where >= 60 % of the central pupil span is dark, 5 rows in a row
        xa, xb = int(px - 0.5 * pr - x0), int(px + 0.5 * pr - x0); r0, r1 = int(py - pr - 5 - y0), int(py + pr - y0)
        fr_ = dk[max(r0, 0):r1, max(xa, 0):xb].mean(1) >= 0.6; ok5 = np.convolve(fr_.astype(int), np.ones(5, int), "valid") >= 5
        tops = [y0 + max(r0, 0) + int(np.argmax(ok5))] * 5 if ok5.any() else []
        if len(tops) >= 5:
            capTop[i] = float(np.median(tops)); circTop = py - pr
            if capTop[i] > circTop + 12:   # the lid has entered the pupil: strong prior on the margin at the pupil column
                Yc = np.array([np.minimum(yo[i][15] + D, ymax) for D in Ds]); Zs[t] += 4.0 * np.exp(-0.5 * ((Yc - capTop[i]) / 15.0) ** 2)
    cost = -Zs; cost[0, 1:] = 1e6; cost[-1, 1:] = 1e6
    # DP over (D, phase); phase 0 = closing (D_t >= D_{t-1} - 8), phase 1 = opening (D_t <= D_{t-1} + 8)
    INF = 1e12; acc = np.full((2, nD), INF); acc[0] = cost[0]; bp = np.zeros((T, 2, nD, 2), int)
    up = Ds[:, None] >= Ds[None, :] - 8; dn = Ds[:, None] <= Ds[None, :] + 8; pen = np.abs(Ds[:, None] - Ds[None, :]) / 150
    for t in range(1, T):
        new = np.full((2, nD), INF)
        m0 = np.where(up, acc[0][None, :] + pen, INF); j0 = m0.argmin(1); new[0] = cost[t] + m0.min(1); bp[t, 0, :, 0] = 0; bp[t, 0, :, 1] = j0
        m1a = np.where(dn, acc[1][None, :] + pen, INF); m1b = np.where(dn, acc[0][None, :] + pen, INF)
        use_b = m1b.min(1) < m1a.min(1); new[1] = cost[t] + np.minimum(m1a.min(1), m1b.min(1))
        bp[t, 1, :, 0] = np.where(use_b, 0, 1); bp[t, 1, :, 1] = np.where(use_b, m1b.argmin(1), m1a.argmin(1)); acc = new
    ph, k = (0, int(acc[0].argmin())) if acc[0].min() < acc[1].min() else (1, int(acc[1].argmin())); path = [k]
    for t in range(T - 1, 0, -1): ph, k = bp[t, ph, k]; path.append(k)
    Dt = Ds[path[::-1]]
    for i in seq:
        if i not in core:
            out[i] = dict(blink=b, D=0.0, conf="HIGH" if i in anc else "LOW", peak=None); np.save(f"{d}/f{i:05d}_lidHO.npy", Z[i]["lid"]); continue
        t = core.index(i); D = Dt[t]; Yp = np.minimum(yo[i] + D * s, ymax); x0, y0 = Z[i]["crop"][:2]; g = M[i]; Yr = Yp.copy()
        if i in anc: c = Z[i]["lid"]
        else:
            for kk, (X, Y) in enumerate(zip(xs, Yp)):
                xi = int(np.clip(X - x0, 0, g.shape[1] - 1)); lo, hi = int(max(0, Y - 15 - y0)), int(min(g.shape[0], Y + 16 - y0))
                if hi > lo and Y < ymax - 1: Yr[kk] = y0 + lo + int(np.argmax(g[lo:hi, xi]))
            Yr = np.convolve(np.r_[Yr[0], Yr, Yr[-1]], [0.25, 0.5, 0.25], "valid"); c = np.polyfit(xs, Yr, 2)
        peak = float(Zs[t, path[::-1][t]])
        conf = "HIGH" if i in anc else ("CLOSED" if (i in closed or Yp[15] >= ymax - 20) else ("MEDIUM" if peak >= 2.0 else "LOW"))
        np.save(f"{d}/f{i:05d}_lidHO.npy", c); out[i] = dict(blink=b, D=float(D), conf=conf, peak=peak)
    print(f"blink {b}: core f{a0}-f{a1}; D(t) " + " ".join(f"{x:.0f}" for x in Dt) + "; conf " + " ".join(f"{i - b:+d}:{out[i]['conf'][0]}" for i in core), flush=True)
json.dump(out, open(d + "/blink_lids.json", "w"), indent=1)
