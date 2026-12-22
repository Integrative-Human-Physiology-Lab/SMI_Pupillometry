"""Step A v2: separate MOVING lashes (and their shadows / reflections) from static clutter (skin pores, iris texture,
glints, sensor noise) with the Afshar event views of analysis/iris_inspect_qt.py (log_events: ON/OFF dlog-brightness
events with the absolute + dark noise floors; time surface; log-gradient). Within each blink window the saved frames are
consecutive: events between f-1 -> f and f -> f+1 (union) gate the ridge maps of step A: lash_ev = thin ridges that
moved, shadow_ev = soft ridges that moved. Also: time surface over each blink (tau 3 frames, signed) = lash trajectories
as the lid rotates; and an improved blink lid contour (strongest bright->dark log-gradient going down = skin -> lash
fringe, per column, RANSAC parabola with a curvature bound). Pupil interiors (carried pupil) are masked.
usage: lash_events.py frames_dir [ev_thr = 0.08]"""
import sys, os, glob, json, numpy as np, cv2
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry")
from analysis.iris_inspect_qt import log_events, loggrad_view, LOG_OFS
d = sys.argv[1]; thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08
I = json.load(open(d + "/index.json")); fr = {f["frame"]: f for f in I["frames"]}
def load(i): return np.load(f"{d}/f{i:05d}.npz", allow_pickle=False)
def ransac(xs, ys, cx, amax=0.0016, thr=6.0, n=600):
    if len(xs) < 10: return None
    rng = np.random.default_rng(0); best = None
    for _ in range(n):
        s = rng.choice(len(xs), 3, replace=False)
        try: c = np.polyfit(xs[s] - cx, ys[s], 2)
        except Exception: continue
        if not (-amax * 0.2 <= c[0] <= amax): continue        # upper lid: an arch (or flat), never a U of large curvature
        inl = np.abs(np.polyval(c, xs - cx) - ys) < thr
        if best is None or inl.sum() > best[1].sum(): best = (c, inl)
    if best is None or best[1].sum() < 10: return None
    c = np.polyfit(xs[best[1]] - cx, ys[best[1]], 2); return np.array([c[0], c[1] - 2 * c[0] * cx, c[2] - c[1] * cx + c[0] * cx * cx])
stats = []
for i in sorted(fr):
    z = load(i); g = z["gray"]; x0, y0, x1, y1 = z["crop"]; H, W = g.shape
    evm = np.zeros((H, W), bool); nb = 0
    for j in (i - 1, i + 1):
        if j not in fr: continue
        zj = load(j); gj = zj["gray"]; ox, oy = zj["crop"][0] - x0, zj["crop"][1] - y0
        # overlap region in this frame's crop coordinates
        a0, b0 = max(0, ox), max(0, oy); a1, b1 = min(W, ox + gj.shape[1]), min(H, oy + gj.shape[0])
        if a1 - a0 < 50 or b1 - b0 < 50: continue
        G1 = g[b0:b1, a0:a1]; G2 = gj[b0 - oy:b1 - oy, a0 - ox:a1 - ox]
        # MOTION-COMPENSATE the lid/skin sweep: dense flow (Farneback on a 2x-smoothed copy, scale-space so lashes do not
        # drive it), warp the neighbour onto this frame; residual events = lashes moving relative to the skin/lid
        sm1 = cv2.GaussianBlur(G1, (0, 0), 4); sm2 = cv2.GaussianBlur(G2, (0, 0), 4)
        flow = cv2.calcOpticalFlowFarneback(sm1, sm2, None, 0.5, 4, 41, 3, 7, 1.5, 0)
        gy_, gx_ = np.mgrid[0:G1.shape[0], 0:G1.shape[1]].astype(np.float32)
        G2w = cv2.remap(G2, gx_ + flow[..., 0], gy_ + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        on, off = log_events(G1, G2w, thr)
        # adaptive per-region threshold: in 64-px tiles keep events only where |dlog| exceeds 3 x the tile's robust noise
        dl = np.abs(cv2.GaussianBlur(np.log(G1.astype(np.float32) + LOG_OFS) - np.log(G2w.astype(np.float32) + LOG_OFS), (0, 0), 1.0)); keep = np.zeros_like(on)
        for ty in range(0, G1.shape[0], 64):
            for tx in range(0, G1.shape[1], 64):
                blk = dl[ty:ty + 64, tx:tx + 64]; t_ = max(thr, 3 * 1.4826 * np.median(np.abs(blk - np.median(blk)))) if blk.size else thr
                keep[ty:ty + 64, tx:tx + 64] = blk > t_
        evm[b0:b1, a0:a1] |= ((on | off) & keep); nb += 1
    pc = z["pupil_carried"]; yy, xx = np.mgrid[y0:y1, x0:x1]; pupilm = np.hypot(xx - pc[0], yy - pc[1]) < pc[2] + 4 if np.all(np.isfinite(pc)) else np.zeros((H, W), bool)
    if "defects" in z.files: evm &= z["defects"] == 0   # stuck pixels never count as events
    evd = cv2.dilate(evm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lash_ev = np.where(evd & ~pupilm, z["lash"], 0).astype(np.uint8) if nb else np.zeros_like(z["lash"])
    shadow_ev = np.where(evd & ~pupilm, z["shadow"], 0).astype(np.uint8) if nb else np.zeros_like(z["shadow"])
    lid2 = z["lid"]; src2 = str(z["lid_src"])
    if src2 == "auto_blink":   # improved: per column the strongest bright -> dark step going down (skin -> lash fringe)
        Lg = np.log(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 3) + LOG_OFS); gy = cv2.Sobel(Lg, cv2.CV_32F, 0, 1, ksize=5)
        xs, ys = [], []; cx, cy = pc[0], pc[1]
        for X in range(int(cx - 330), int(cx + 330), 6):
            jx = X - x0
            if jx < 0 or jx >= W: continue
            lo, hi = int(max(0, cy - 300 - y0)), int(min(H, cy + 300 - y0)); col = -gy[lo:hi, jx]
            if col.size < 10: continue
            k = int(np.argmax(col))
            if col[k] > 0.08: xs.append(X); ys.append(y0 + lo + k)
        c = ransac(np.array(xs, float), np.array(ys, float), cx)
        if c is not None: lid2 = c; src2 = "auto_blink2"
    np.savez_compressed(f"{d}/f{i:05d}_ev.npz", events=np.packbits(evm), shape=np.array(evm.shape), lash_ev=lash_ev, shadow_ev=shadow_ev, loggrad_ev=(np.where(evd & ~pupilm, z["loggrad"], 0).astype(np.uint8) if (nb and "loggrad" in z.files) else np.zeros_like(z["lash"])), lid2=lid2, lid2_src=src2,
                        loggrad=cv2.resize(cv2.cvtColor(loggrad_view(g, 6), cv2.COLOR_BGR2GRAY), (W // 2, H // 2)))
    stats.append((i, int(evm.sum()), int((z["lash"] > 60).sum()), int((lash_ev > 60).sum()), src2))
# time surface per blink (signed, tau = 3 frames) from the event masks, in the crop of the blink's first frame
blinks = sorted({int(f["phase"].split("blink")[1].split("+")[0].split("-")[0]) for f in I["frames"] if f["phase"].startswith("blink")})
for b in blinks:
    seq = [i for i in sorted(fr) if fr[i]["phase"].startswith(f"blink{b}")]
    if not seq: continue
    z0 = load(seq[0]); H, W = z0["gray"].shape; ts = np.full((H, W), -1e9); x00, y00 = z0["crop"][:2]
    for i in seq:
        e = np.load(f"{d}/f{i:05d}_ev.npz", allow_pickle=False); sh = tuple(e["shape"]); evm = np.unpackbits(e["events"])[:sh[0] * sh[1]].reshape(sh).astype(bool)
        z = load(i); ox, oy = z["crop"][0] - x00, z["crop"][1] - y00
        a0, b0 = max(0, ox), max(0, oy); a1, b1 = min(W, ox + sh[1]), min(H, oy + sh[0])
        ts[b0:b1, a0:a1][evm[b0 - oy:b1 - oy, a0 - ox:a1 - ox]] = i
    np.save(f"{d}/blink{b}_timesurface_lastevent.npy", ts.astype(np.float32))
json.dump(stats, open(d + "/events_stats.json", "w"))
print("frames", len(stats), "mean lash px static vs moving:", np.mean([s[2] for s in stats]).round(0), np.mean([s[3] for s in stats]).round(0), "blink lid redone:", sum(1 for s in stats if s[4] == "auto_blink2"))
