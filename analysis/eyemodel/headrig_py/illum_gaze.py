"""Gauge-free estimate of the goggle-fixed LINEAR lighting gradient over the iris from gaze movements.
Per frame t: e_t(u) = lowpass log I(u + d_t) on the iris annulus in EYE coords (valid pixels only); a(u) = median_t e_t(u);
m_t = mean_u [e_t(u) - a(u)] (the same tissue compared with itself). If the LED field has gradient g in image px,
m_t = c + g.d_t (+ pupil-size and global-exposure terms). Covariates: pupil radius, and a SKIN patch (image-fixed, lit by the
same LEDs, far from the eye) to absorb exposure/AGC changes. Bootstrap over 10 contiguous blocks for the SE.
Also reports the static plane fit of the mean image (lighting x albedo, what the frame-level 'fan' metric sees).
usage: illum_gaze.py clip.mp4 out.json [stride=3] [maxframes=300]"""
import sys, json, numpy as np, cv2
clip, out = sys.argv[1:3]; stride = int(sys.argv[3]) if len(sys.argv) > 3 else 3; nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 300
S = 0.5; cap = cv2.VideoCapture(clip); G = []; i = 0
while len(G) < nmax:
    ok, f = cap.read()
    if not ok: break
    if i % stride == 0: G.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[:, 235:1686], None, fx=S, fy=S, interpolation=cv2.INTER_AREA).astype(np.float32))
    i += 1
G = np.array(G); T, H, W = G.shape
def pupil(g):
    sm = cv2.GaussianBlur(g, (0, 0), 2); m = (sm < 0.35 * np.median(sm)).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + np.argmax(st[1:, 4])
    if st[k, 4] < 500: return None
    B = cv2.morphologyEx((lab == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=len)
    if len(c) < 20: return None
    (x, y), (a, b), _ = cv2.fitEllipse(c); return x, y, (a + b) / 4, min(a, b) / max(a, b)
P = [pupil(g) for g in G]; ok = np.array([p is not None and p[3] > 0.8 for p in P]); R = np.array([p[2] if p is not None else np.nan for p in P])
rmed = np.nanmedian(R[ok]); ok &= np.abs(R - rmed) < 0.12 * rmed; idx = np.where(ok)[0]
C = np.array([P[k][:2] for k in idx]); Rt = R[idx]; G = G[idx]; T = len(idx); c0 = np.median(C, axis=0); D = C - c0
rin, rout = rmed + 12, 1.5 * rmed; hw = int(rout + 4); yy, xx = np.mgrid[-hw:hw + 1, -hw:hw + 1]; ann = (np.hypot(xx, yy) > rin) & (np.hypot(xx, yy) < rout)
E = np.full((T,) + ann.shape, np.nan, np.float32); skin = np.zeros(T)
for t in range(T):
    g = G[t]; L = cv2.GaussianBlur(np.log(np.clip(g, 4, None)), (0, 0), 7.5); bad = (cv2.dilate((g > 225).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) | (g < 25)
    M = np.float32([[1, 0, C[t, 0] - hw], [0, 1, C[t, 1] - hw]])   # eye patch: u -> image x = u + C_t
    e = cv2.warpAffine(L, M, ann.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=np.nan)
    bm = cv2.warpAffine(bad.astype(np.uint8), M, ann.shape[::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=1) > 0
    E[t] = np.where(ann & ~bm, e, np.nan)
    skin[t] = np.median(L[int(0.05 * H):int(0.18 * H), int(0.05 * W):int(0.25 * W)])   # brow/upper-lid skin, image-fixed corner
a = np.nanmedian(E, axis=0); m = np.array([np.nanmean(E[t] - a) for t in range(T)]); cover = np.array([np.isfinite(E[t]).mean() for t in range(T)])
good = np.isfinite(m) & (cover > 0.3 * ann.mean())
def fit(cols, w=good):
    X = np.c_[[np.ones(T)] + cols].T[w] if False else np.column_stack([np.ones(T)] + cols)[w]; k, *_ = np.linalg.lstsq(X, m[w], rcond=None); return k, X
cols = [D[:, 0] / (100 * S), D[:, 1] / (100 * S), (Rt - rmed) / (100 * S), skin - skin.mean()]
k, X = fit(cols); blocks = np.array_split(np.where(good)[0], 10); bs = []
rng = np.random.default_rng(0)
for _ in range(200):
    sel = np.concatenate([blocks[j] for j in rng.integers(0, 10, 10)]); w = np.zeros(T, bool); w[sel] = True
    try: kk, _ = fit(cols, w); bs.append(kk[1:3])
    except Exception: pass
bs = np.array(bs); k0, _ = fit(cols[:3])
# halves
h1 = good & (np.arange(T) < T // 2); h2 = good & (np.arange(T) >= T // 2); kh1, _ = fit(cols, h1); kh2, _ = fit(cols, h2)
# static fan of the mean image over the annulus around the median pupil (image coords), as the frame metric does
Lm = np.nanmean(np.array([np.where(np.isfinite(E[t]), E[t], np.nan) for t in range(T)]), axis=0); A = np.isfinite(Lm)
kst, *_ = np.linalg.lstsq(np.c_[np.ones(A.sum()), xx[A] / (100 * S), yy[A] / (100 * S)], Lm[A], rcond=None)
res = dict(frames=int(good.sum()), gaze_range_px=[float(np.ptp(D[good, 0]) / S), float(np.ptp(D[good, 1]) / S)], pupil_r_px=float(rmed / S),
           g_lighting=[float(k[1]), float(k[2])], g_boot_se=[float(bs[:, 0].std()), float(bs[:, 1].std())], g_no_skin_cov=[float(k0[1]), float(k0[2])],
           g_half1=[float(kh1[1]), float(kh1[2])], g_half2=[float(kh2[1]), float(kh2[2])], skin_coef=float(k[4]), pupil_coef=float(k[3]),
           static_fan_eye_mean=[float(kst[1]), float(kst[2])], resid=float(np.std(m[good] - X @ k)))
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
