"""Empirical fan map of one eye recording, in pupil-centred, limbus-normalised coordinates, mirrored to the common LEFT-eye
frame (u > 0 = image right = NASAL, v > 0 = down). Sequential read (Cloner H.264 seeking is unreliable), one frame every
`step`; per frame: picture area, 0.5x, right eye flipped left-right; pupil ellipse (round, plausible) else skipped.
Steady frames = pupil centre within 2.5 MAD of the median (gaze extremes out). Limbus radius from the pupil-aligned median
image (lateral arcs). Per frame: log(I - black 3), low-pass sigma 4 (half-res px), sampled on u in [-1.6,1.6], v in
[-1.2,1.2] (step 0.02, units of the limbus radius) around the pupil centre; glints (>220, dilated) and pupil masked;
exposure-normalised by subtracting the median over the iris annulus (pupil+0.1 .. 0.9 limbus). Output: median map, count,
and the glint-position histogram (for faint extra LED glints). usage: fan_atlas.py video.mp4 out.npz L|R [step] [maxread]"""
import sys, json, numpy as np, cv2
vid, out, eye = sys.argv[1:4]; step = int(sys.argv[4]) if len(sys.argv) > 4 else 30; maxread = int(sys.argv[5]) if len(sys.argv) > 5 else 60000
S = 0.5; BLACK = 3.0
cap = cv2.VideoCapture(vid); G, P = [], []; i = 0
def pupil(g):
    H, W = g.shape; sm = cv2.GaussianBlur(g, (0, 0), 2); m = (sm < 0.35 * np.median(sm)).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    c = [k for k in range(1, n) if 1500 < st[k, 4] < 0.25 * H * W]
    if not c: return None
    k = min(c, key=lambda k: np.hypot(cen[k][0] - W / 2, cen[k][1] - H / 2) - 0.002 * st[k, 4])
    B = cv2.morphologyEx((lab == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cc = max(cs, key=len)
    if len(cc) < 30: return None
    (x, y), (a, b), _ = cv2.fitEllipse(cc); fill = st[k, 4] / (np.pi * a * b / 4 + 1)
    if min(a, b) / max(a, b) < 0.85 or fill < 0.85: return None
    return x, y, (a + b) / 4
while i < maxread:
    ok = cap.grab()
    if not ok: break
    if i % step == 0:
        ok, f = cap.retrieve()
        if ok:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[:, 235:1686], None, fx=S, fy=S, interpolation=cv2.INTER_AREA).astype(np.float32)
            if eye == "R": g = g[:, ::-1].copy()
            p = pupil(g)
            if p is not None: G.append(g.astype(np.uint8)); P.append(p)
    i += 1
P = np.array(P); n0 = len(P)
med = np.median(P[:, :2], axis=0); mad = np.median(np.abs(P[:, :2] - med), axis=0) * 1.4826 + 1
keep = (np.abs(P[:, :2] - med) < 2.5 * mad).all(1); G = [g for g, k in zip(G, keep) if k]; P = P[keep]
H, W = G[0].shape; pr = np.median(P[:, 2])
# pupil-aligned median image -> limbus radius from the lateral arcs
ctr = np.array([W / 2, H / 2]); acc = []
for g, p in zip(G[::max(1, len(G) // 150)], P[::max(1, len(G) // 150)]):
    acc.append(cv2.warpAffine(g.astype(np.float32), np.float32([[1, 0, ctr[0] - p[0]], [0, 1, ctr[1] - p[1]]]), (W, H), borderValue=np.nan))
Mimg = np.nanmedian(np.array(acc), axis=0); Sm = cv2.GaussianBlur(np.nan_to_num(Mimg, nan=float(np.nanmedian(Mimg))), (0, 0), 4)
edges = []
for y in range(int(ctr[1] - 0.45 * pr), int(ctr[1] + 0.45 * pr) + 1, 2):
    for sgn in (-1, 1):
        xs = np.arange(int(ctr[0] + sgn * max(1.3 * pr, 165)), int(ctr[0] + sgn * 225), sgn)   # limbus r 330-450 px full-res (all subjects ~380-415); xs = xs[(xs > 3) & (xs < W - 3)]
        if len(xs) < 10: continue
        d = np.gradient(Sm[y, xs]); j = np.argmax(d); edges.append(np.hypot(xs[j] - ctr[0], (y - ctr[1])) if d[j] > 0.15 else np.nan)
RL = float(np.nanmedian(edges)) * 1.0
# maps
uu, vv = np.meshgrid(np.arange(-1.6, 1.601, 0.02), np.arange(-1.2, 1.201, 0.02)); maps = []; glints = []
for g, p in zip(G, P):
    L = cv2.GaussianBlur(np.log(np.clip(g.astype(np.float32) - BLACK, 1, None)), (0, 0), 4)
    gl = cv2.dilate((g > 220).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    mx = (p[0] + uu * RL).astype(np.float32); my = (p[1] + vv * RL).astype(np.float32)
    v = cv2.remap(L, mx, my, cv2.INTER_LINEAR, borderValue=np.nan); bad = cv2.remap(gl.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=1) > 0
    rr = np.hypot(uu, vv); v[bad | (rr < p[2] / RL * 1.08)] = np.nan
    ann = (rr > p[2] / RL + 0.1) & (rr < 0.9) & np.isfinite(v)
    if ann.sum() < 200: continue
    maps.append(v - np.median(v[ann]))
    n, lab, st, cen = cv2.connectedComponentsWithStats((g > 235).astype(np.uint8))
    for k in range(1, n):
        q = (cen[k] - p[:2]) / RL
        if np.hypot(*q) < 1.4 and st[k, 4] >= 2: glints.append((q[0], q[1], st[k, 4], g[lab == k].max()))
maps = np.array(maps, np.float32); M = np.nanmedian(maps, axis=0); cnt = np.isfinite(maps).sum(0)
np.savez_compressed(out, map=M, count=cnt, u=uu, v=vv, glints=np.array(glints, np.float32), info=json.dumps(dict(video=vid, eye=eye, frames_read=i, pupil_frames=n0, steady=len(maps), pupil_r_px_half=float(pr), limbus_r_px_half=RL, pupil_over_limbus=float(pr / RL))))
print(out, dict(frames_read=i, pupil_frames=n0, steady=len(maps), pupil_over_limbus=round(float(pr / RL), 3), RL_full=round(2 * RL, 1)))
