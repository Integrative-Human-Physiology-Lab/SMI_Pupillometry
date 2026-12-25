"""Blur-aware proposals for montecarlo_v2 births (coordinator 2026-12-25, Valentin: "do the added lashes consider blur?").
The renderer applies per-lash thin-lens defocus, but the proposers (log-ridges at sigma 1, LashNet strokes) favour SHARP thin lines and the
lift ignored blur, so near-camera, strongly defocused lashes (wide soft streaks: the hanging nasal / lower fringe) were under-proposed.

1. streaks(img, mask, occ): MULTI-SCALE ridge detector. Hessian of -log(grey + 12) at sigma in SIGMAS (1-8 px, the measured defocus range:
   total blur sqrt(defocus^2 + 1.06^2) = 1.4 px at 72 mm .. 7.7 px at 40 mm, optics 81.7 mm / 0.5 mm / PSF 1.06), scale-normalised
   (sigma^2 lambda_min, Lindeberg 1998 ridge measure); per pixel the best scale; ridge pixels = top 8 % of the normalised response inside the
   mask, not occupied by existing strands, not sparkle; connected components per scale band -> 14-point centre lines ordered along the
   principal axis, each tagged with its best scale. Only components whose best scale is >= MIN_WIDE_SIGMA are returned as 'wide streak'
   proposals (the sharp ones are already covered by the sigma-1 log-ridges).
2. blur_depth(img, P2): DEPTH FROM BLUR for one proposal. Cross-profiles (perpendicular to the centre line, +-14 px, every ~6 px along it)
   averaged; model = flat background + darkness x (box of the lash's projected width W(z) = W_MM F / z, convolved with the Gaussian of
   sigma(z) = sqrt(defocus(z)^2 + PSF^2)), z on a 1 mm grid 35..80 mm (lashes lie in front of the 81.7 mm focus); returns z_hat, a
   +-sd from the profile chi^2 (floor 4 mm below 55 mm, 8 mm above: the lash-width spread 0.06-0.12 mm moves z by 1-3 mm at
   50 mm but up to 7-10 mm at 62-70 mm, where defocus is weak; self-test with width 0.06 / 0.12 vs assumed 0.09), and the fitted sigma.
   The lift uses it as a prior on the camera depth of the lifted 3D lash (mean over its points, Gaussian sd above).
Pure numpy / OpenCV (CPU)."""
import math, numpy as np, cv2
F_PX, FOCUS, APER, PSF, W_MM = 4764.1, 81.7, 0.5, 1.06, 0.09
SIGMAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0); MIN_WIDE_SIGMA = 3.0

def sigma_of_z(z): z = np.asarray(z, float); return np.sqrt((APER * F_PX * np.abs(z - FOCUS) / (z * FOCUS) / 4.0) ** 2 + PSF ** 2)

def streaks(img, mask, occ=None, pct=92.0, min_px=25):
    L = -np.log(np.clip(img.astype(np.float32), 0, None) + 12.0); best = np.full(img.shape, -np.inf, np.float32); bs = np.zeros(img.shape, np.float32)
    for s in SIGMAS:
        g = cv2.GaussianBlur(L, (0, 0), s); dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
        lmin = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2); R = -(s * s) * lmin        # -log turns a dark lash into a bright ridge: lambda_min << 0
        up = R > best; best[up] = R[up]; bs[up] = s
    m = mask > 0
    if occ is not None: m &= occ == 0
    thr = np.percentile(best[m], pct); rid = (best > thr) & m & (bs >= MIN_WIDE_SIGMA)
    out = []
    for lo, hi in ((3.0, 4.0), (6.0, 8.0)):                                                                 # one connectivity pass per scale band
        sel = rid & (bs >= lo) & (bs <= hi); n, lab, st, _ = cv2.connectedComponentsWithStats(sel.astype(np.uint8), 8)
        for k in range(1, n):
            if st[k, 4] < min_px * lo / 3.0: continue
            ys, xs = np.nonzero(lab == k); P2 = np.stack([xs, ys], 1).astype(float); c = P2.mean(0)
            _, sv, vt = np.linalg.svd(P2 - c, full_matrices=False)
            if sv[0] < 2.5 * max(sv[1], 1e-6): continue                                                     # elongated only
            t = (P2 - c) @ vt[0]; o = np.argsort(t); P2 = P2[o]; t = t[o]
            q = np.linspace(t[0], t[-1], 14); line = np.stack([np.interp(q, t, P2[:, 0]), np.interp(q, t, P2[:, 1])], 1)
            if np.linalg.norm(line[-1] - line[0]) < 30: continue
            out.append((line, float(np.median(bs[ys, xs]))))
    return out

def _profiles(img, P2, half=14, step=6.0):
    d = np.diff(P2, axis=0); seg = np.linalg.norm(d, axis=1); s = np.r_[0, np.cumsum(seg)]; prof = []
    for u in np.arange(step / 2, s[-1], step):
        i = min(int(np.searchsorted(s, u)) - 1, len(d) - 1); i = max(i, 0); p = P2[i] + d[i] * (u - s[i]) / max(seg[i], 1e-6)
        t = d[i] / max(seg[i], 1e-6); n = np.array([-t[1], t[0]]); off = np.arange(-half, half + 1, dtype=np.float32)
        xy = (p[None] + off[:, None] * n[None]).astype(np.float32)
        prof.append(cv2.remap(img.astype(np.float32), xy[:, 0][None], xy[:, 1][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0])
    return np.array(prof), np.arange(-half, half + 1, dtype=float)

def _model(x, z, x0=0.0):
    W = W_MM * F_PX / z; sg = sigma_of_z(z); a = (x - x0 + W / 2) / (math.sqrt(2) * sg); b = (x - x0 - W / 2) / (math.sqrt(2) * sg)
    from math import erf
    return np.array([0.5 * (erf(ai) - erf(bi)) for ai, bi in zip(a, b)])

def blur_depth(img, P2, zgrid=np.arange(35.0, 80.01, 1.0)):
    """-> dict(z, sd, sigma, ok) for a 2D proposal on img (grey). Profiles re-centred on their darkest point (+-3 px) before averaging."""
    pr, x = _profiles(img, P2)
    if len(pr) < 2: return dict(ok=False)
    c = len(x) // 2; al = []
    for p in pr:
        j = c - 3 + int(np.argmin(p[c - 3:c + 4])); sh = j - c; al.append(np.interp(x, x - sh, p))
    y = np.median(np.array(al), 0); noise = max(np.std(np.array(al) - y[None], 0).mean() / math.sqrt(len(al)), 0.3)
    chi = []
    for z in zgrid:
        m = _model(x, z); A = np.stack([np.ones_like(m), m], 1); coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if coef[1] > 0: chi.append(1e9); continue                                                           # must be a DARK line
        chi.append(float(((A @ coef - y) ** 2).sum() / noise ** 2))
    chi = np.array(chi); k = int(np.argmin(chi))
    if chi[k] >= 1e9: return dict(ok=False)
    w = np.exp(-0.5 * (chi - chi[k])); w /= w.sum(); zm = float((w * zgrid).sum()); sd = float(math.sqrt((w * (zgrid - zm) ** 2).sum()))
    return dict(ok=True, z=float(zgrid[k]), z_mean=zm, sd=max(sd, 4.0 if zgrid[k] < 55 else 8.0), sigma=float(sigma_of_z(zgrid[k])), chi2=float(chi[k]))

if __name__ == "__main__":
    # self-test: synthetic lash profiles at known depths through the SAME forward model (box x Gaussian), sensor noise 0.75 grey,
    # darkness 20 grey -> recovered depth
    rng = np.random.default_rng(0); res = []
    for zt in (45.0, 55.0, 62.0, 68.0, 72.0):
        H, Wd = 80, 200; img = np.full((H, Wd), 120.0); yy = np.arange(H)[:, None] - 40.0
        prof = _model(np.arange(H) - 40.0, zt); img = img - 20.0 * prof[:, None] + rng.normal(0, 0.75, (H, Wd))
        P2 = np.stack([np.linspace(20, 180, 14), np.full(14, 40.0)], 1); r = blur_depth(img, P2); res.append((zt, r["z"], round(r["sd"], 1)))
    print("synthetic depth-from-blur (true, recovered, sd):", res)
