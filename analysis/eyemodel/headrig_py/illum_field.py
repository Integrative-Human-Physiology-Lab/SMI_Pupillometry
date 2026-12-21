"""Empirical goggle-fixed illumination field L(x) over the iris from a clip in which the eye moves.
Model (low-pass log brightness): log I(x,t) = l(x) + a(x - d(t)) [+ c(t)], with d(t) the pupil-centre track: the LED field l
stays in image pixels, the iris albedo a moves with the eye. Alternating least squares on masked pixels (glints, pupil,
outside the iris annulus, lid). NOTE gauge: with a per-frame offset c(t) a LINEAR ramp in l cannot be told from one in a
(l = g.x, a = -g.u gives a frame constant g.d) -> report both: 'full' (no c(t): gradient identifiable from how the mean
iris brightness changes with gaze) and 'curv' (with c(t): only curvature/higher order identifiable).
usage: illum_field.py clip.mp4 out_prefix [stride=2] [maxframes=400] [x0=235 x1=1686]"""
import sys, json, numpy as np, cv2
clip, pre = sys.argv[1:3]; stride = int(sys.argv[3]) if len(sys.argv) > 3 else 2; nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 400
X0, X1 = 235, 1686; S = 0.5
cap = cv2.VideoCapture(clip); G = []; i = 0
while len(G) < nmax:
    ok, f = cap.read()
    if not ok: break
    if i % stride == 0: G.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[:, X0:X1], None, fx=S, fy=S, interpolation=cv2.INTER_AREA).astype(np.float32))
    i += 1
G = np.array(G); T, H, W = G.shape
def pupil(g):
    sm = cv2.GaussianBlur(g, (0, 0), 2); m = (sm < 0.35 * np.median(sm)).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + np.argmax(st[1:, 4]);
    if st[k, 4] < 2000 * S * S: return None
    B = cv2.morphologyEx((lab == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)
    if len(c) < 20: return None
    (x, y), (a, b), _ = cv2.fitEllipse(c); return x, y, (a + b) / 4, min(a, b) / max(a, b)
P = [pupil(g) for g in G]; ok = np.array([p is not None and p[3] > 0.8 for p in P])
R = np.array([p[2] if p is not None else np.nan for p in P]); rmed = np.nanmedian(R[ok]); ok &= np.abs(R - rmed) < 0.12 * rmed   # blinks / bad fits / big pupil changes out
idx = np.where(ok)[0]; C = np.array([P[k][:2] for k in idx]); G = G[idx]; T = len(idx)
c0 = np.median(C, axis=0); D = C - c0
# iris annulus in eye coords: pupil r+12 .. ~ 1.5 r (limbus ~1.6 r in these subjects), half-res px
rin, rout = rmed + 12, 1.5 * rmed
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
LG = np.empty_like(G); M = np.zeros(G.shape, bool)
for t in range(T):
    g = G[t]; gl = cv2.dilate((g > 225).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    LG[t] = cv2.GaussianBlur(np.log(np.clip(g, 4, None)), (0, 0), 7.5)
    r = np.hypot(xx - C[t, 0], yy - C[t, 1]); M[t] = (r > rin) & (r < rout) & ~gl & (g > 25)   # g>25: lid/lash shadow out
def to_eye(img, d): return cv2.warpAffine(img, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)   # eye coords u = x - d
def to_img(img, d): return cv2.warpAffine(img, np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
# --- direct, gauge-free estimate of the LINEAR lighting gradient: mean log brightness over a FIXED eye-fixed iris region
# (the same iris tissue in every frame) changes with gaze as g.d(t) if the lighting has gradient g in image coords.
Rt = np.array([P[k][2] for k in idx])
Ue = np.ones((H, W), bool)
for t in range(T): Ue &= np.nan_to_num(to_eye_mask := cv2.warpAffine(M[t].astype(np.float32), np.float32([[1, 0, D[t, 0]], [0, 1, D[t, 1]]]), (W, H), flags=cv2.INTER_NEAREST)) > 0.5
mt = np.array([np.mean(cv2.warpAffine(LG[t], np.float32([[1, 0, D[t, 0]], [0, 1, D[t, 1]]]), (W, H))[Ue]) for t in range(T)]) if Ue.sum() > 500 else None
reg = None
if mt is not None:
    Xr = np.c_[np.ones(T), D[:, 0] / (100 * S), D[:, 1] / (100 * S), (Rt - rmed) / (100 * S)]; kr_, *_ = np.linalg.lstsq(Xr, mt, rcond=None)
    e = mt - Xr @ kr_; cov_ = np.linalg.inv(Xr.T @ Xr) * np.var(e, ddof=4); se = np.sqrt(np.diag(cov_))
    reg = dict(g=[float(kr_[1]), float(kr_[2])], se=[float(se[1]), float(se[2])], pupil_r_coef=float(kr_[3]), n_px=int(Ue.sum() / S / S), resid=float(np.std(e)))
res = {"gaze_regression": reg}
for mode in ("full", "curv"):
    l = np.zeros((H, W), np.float32); a = np.zeros((H, W), np.float32); c = np.zeros(T, np.float32)
    for it in range(12):
        # a(u) = mean_t [LG - l - c] warped to eye coords
        num = np.zeros((H, W)); den = np.zeros((H, W))
        for t in range(T):
            v = np.where(M[t], LG[t] - l - c[t], np.nan); e = to_eye(v, D[t]); m = np.isfinite(e); num[m] += e[m]; den[m] += 1
        a = np.where(den > 5, num / np.maximum(den, 1), np.nan).astype(np.float32)
        num = np.zeros((H, W)); den = np.zeros((H, W)); ct = np.zeros(T)
        for t in range(T):
            ai = to_img(a, D[t]); v = LG[t] - ai - c[t]; m = M[t] & np.isfinite(v); num[m] += v[m]; den[m] += 1
        l = np.where(den > 5, num / np.maximum(den, 1), np.nan).astype(np.float32); l -= np.nanmean(l)
        if mode == "curv":
            for t in range(T):
                v = LG[t] - to_img(a, D[t]) - l; m = M[t] & np.isfinite(v); ct[t] = np.mean(v[m]) if m.any() else 0
            c = (ct - ct.mean()).astype(np.float32)
        l = np.nan_to_num(l); a = np.nan_to_num(a)
    # residual RMS
    rs = []
    for t in range(T):
        v = LG[t] - to_img(a, D[t]) - l - c[t]; m = M[t] & np.isfinite(v) & (to_img(a, D[t]) != 0); rs.append(np.mean(v[m] ** 2))
    cov = np.zeros((H, W), int)
    for t in range(T): cov += M[t]
    A_ = (cov > 0.5 * T) & (np.hypot(xx - c0[0], yy - c0[1]) > rin) & (np.hypot(xx - c0[0], yy - c0[1]) < rout)
    Xd = np.c_[np.ones(A_.sum()), (xx[A_] - c0[0]) / (100 * S), (yy[A_] - c0[1]) / (100 * S)]
    k, *_ = np.linalg.lstsq(Xd, l[A_], rcond=None); fitp = Xd @ k
    Xq = np.c_[Xd, Xd[:, 1] ** 2, Xd[:, 2] ** 2, Xd[:, 1] * Xd[:, 2]]; kq, *_ = np.linalg.lstsq(Xq, l[A_], rcond=None)
    # raw (no separation) gradient of the mean log image, for reference
    mean_img = np.nanmean(np.where(M, LG, np.nan), axis=0); kr, *_ = np.linalg.lstsq(Xd, mean_img[A_], rcond=None)
    res[mode] = dict(grad_per100px_full_res=[float(k[1]), float(k[2])], quad=[float(v) for v in kq[3:]], raw_mean_grad=[float(kr[1]), float(kr[2])],
                     l_range_p5_p95=[float(np.percentile(l[A_], 5)), float(np.percentile(l[A_], 95))], resid_rms=float(np.sqrt(np.mean(rs))),
                     gaze_range_px_full=[float(np.ptp(D[:, 0]) / S), float(np.ptp(D[:, 1]) / S)])
    np.save(f"{pre}_{mode}_l.npy", np.where(A_, l, np.nan)); 
    v = np.where(A_, l, np.nan); vis = np.clip((v + 0.4) / 0.8, 0, 1); im = cv2.applyColorMap((np.nan_to_num(vis) * 255).astype(np.uint8), cv2.COLORMAP_TURBO); im[~A_] = (cv2.cvtColor(G[0].astype(np.uint8), cv2.COLOR_GRAY2BGR)[~A_] * 0.6).astype(np.uint8)
    cv2.circle(im, tuple(int(v) for v in c0), 3, (255, 255, 255), -1); cv2.imwrite(f"{pre}_{mode}_l.png", im)
res["frames_used"] = int(T); res["pupil_r_full"] = float(rmed / S); res["centre_full"] = [float(c0[0] / S), float(c0[1] / S)]
json.dump(res, open(pre + ".json", "w"), indent=1); print(json.dumps(res))
