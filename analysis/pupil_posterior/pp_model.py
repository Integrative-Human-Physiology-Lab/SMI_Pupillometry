"""PUPIL_POSTERIOR model: the pupil boundary r(theta) as a posterior, by analysis-by-synthesis.

Outline.  r(theta) about a FIXED window centre C* (the median locator centre of the window): r = B s, with B = [1, cos k th,
sin k th (k = 1..8), 24 von-Mises bumps (centres every 15 deg, FWHM 15 deg)] -> 41 coefficients s. The bumps are the
sector-local deformation term. Rays: 360, at (j + 0.5) deg (the record's angle bins), image coords (y down: 90 = down).

Appearance along each ray (synthesis).  I(rho) = BLACK + S(rho) [alpha + beta Phi((rho - r)/s) + gamma (rho - r)_+ / 10]:
a dark pupil, a blurred dark->bright step at r (erf; s = defocus + motion + compression blur, profiled over 2..9 px), an iris
ramp; S is the rendered lid-lip shadow; alpha, beta, gamma are per ray and per frame (profiled by weighted least squares;
beta <= 0, i.e. no edge, falls back to the edge-free model). Pixels are weighted by 1 - pi (pi = occluder probability:
lid, glints, rig-predicted secondary glints, lashes; pp_occluders), and one outlier pass removes pixels > 4 robust SD off the
best fit (unmodelled specks).  The profile log-likelihood of every ray is tabulated on a 0.25-px grid of r over +-24 px
around the frame's reference radius: L_j(r) = -(RSS_j(r) - min RSS_j) / (2 sigma_j^2 tau), sigma_j^2 = min RSS_j / n_j, and
tau = tau_rho * tau_theta the integrated autocorrelation of the residuals along the ray (in samples) and across neighbouring
rays: a composite likelihood corrected for correlated pixels (derived from the residuals, not tuned).

Inference.
  1. per frame, Gauss-Newton MAP of s on the exact tables (weak prior) -> a Gaussian site (Laplace) in s;
  2. a Kalman / RTS smoother over the window with an AR(1) prior per coefficient group (size k0, position k1, shape
     k2..8 with variance A / k^2, bumps), hyperparameters (stationary SDs, correlation times) by maximum marginal
     likelihood of the sites (empirical Bayes): the motion of the pupil is data, occluders differ per frame, and angles a glint
     or lash hides in one frame are filled through the temporal prior from the frames where they are visible;
  3. per frame, MCMC on the EXACT tables (not the Gaussian site) with the cavity prior (smoothed marginal / own site): 8
     chains of Metropolis (independence proposals from the smoothed Gaussian, t4, plus random-walk moves).
Output per frame: posterior mean and SD of r(theta) at the 360 angles (about C* and about any other centre), the effective
number of independent angles (participation ratio of the posterior correlation of r) and the data dof (tr(Lambda Sigma))."""
import numpy as np, cv2, torch
from scipy.special import erf
import pp_occluders as OC

NANG = 360; TH = np.radians(np.arange(NANG) + 0.5)
U = np.arange(-32, 32.001, 0.5).astype(np.float32)          # samples along each ray, relative to the reference radius
G = np.arange(-24, 24.001, 0.25).astype(np.float32)         # candidate edge positions
SB = np.array([2.0, 3.0, 4.5, 6.5, 9.0], np.float32)        # edge blur (erf sigma, px)
KH = 8; NB = 24; KAPPA = np.log(2) / (1 - np.cos(np.radians(7.5)))

def basis(th=TH):
    cols = [np.ones_like(th)]
    for k in range(1, KH + 1): cols += [np.cos(k * th), np.sin(k * th)]
    mu = np.radians(np.arange(NB) * 360.0 / NB)
    for m in mu: cols.append(np.exp(KAPPA * (np.cos(th - m) - 1)))
    return np.column_stack(cols)
B = basis(); NP = B.shape[1]
GROUP = np.array([0] + [1, 1] + [2] * (2 * (KH - 1)) + [3] * NB)       # k0, k1, shape k2-8, bumps
KIDX = np.array([0] + [k for k in range(1, KH + 1) for _ in (0, 1)] + [0] * NB)

# ---------- design tensors (independent of the frame) ----------
_D = U[None, :] - G[:, None]                                  # (G, N)
PHI = (0.5 * (1 + erf(_D[:, None, :] / (np.sqrt(2) * SB[None, :, None])))).astype(np.float32)   # (G, S, N)
HNG = (np.maximum(_D, 0) / 10.0).astype(np.float32)[:, None, :].repeat(len(SB), 1)               # (G, S, N)
# columns for the normal equations: x = [1, phi, h];  need sum w*{phi, h, phi^2, phi h, h^2} and sum z*{phi, h}
_MW = np.stack([PHI, HNG, PHI * PHI, PHI * HNG, HNG * HNG], -1)    # (G, S, N, 5)
_MZ = np.stack([PHI, HNG], -1)                                     # (G, S, N, 2)
MW = torch.from_numpy(np.ascontiguousarray(_MW.transpose(2, 0, 1, 3).reshape(len(U), -1)))   # (N, G*S*5)
MZ = torch.from_numpy(np.ascontiguousarray(_MZ.transpose(2, 0, 1, 3).reshape(len(U), -1)))   # (N, G*S*2)

def ray_samples(img, cstar, rho0):
    """bilinear samples of img along the 360 rays from cstar at radii rho0[j] + U -> (360, N)"""
    R = rho0[:, None] + U[None, :]
    X = (cstar[0] + R * np.cos(TH)[:, None]).astype(np.float32); Y = (cstar[1] + R * np.sin(TH)[:, None]).astype(np.float32)
    return cv2.remap(img.astype(np.float32), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)

def _rss_all(Yr, V, S):
    """weighted LS of the edge model for every (ray, g, s): RSS (360, G, S) and beta sign; Yr = I - BLACK"""
    w = V * S * S; z = V * S * Yr
    sw = w.sum(1); sz = z.sum(1); syy = (V * Yr * Yr).sum(1)
    tw = torch.from_numpy(w.astype(np.float32)); tz = torch.from_numpy(z.astype(np.float32))
    AW = (tw @ MW).reshape(NANG, len(G), len(SB), 5).numpy().astype(np.float64)
    AZ = (tz @ MZ).reshape(NANG, len(G), len(SB), 2).numpy().astype(np.float64)
    a00 = sw[:, None, None] * np.ones_like(AW[..., 0]); a01, a02, a11, a12, a22 = [AW[..., i] for i in range(5)]
    b0 = sz[:, None, None] * np.ones_like(AZ[..., 0]); b1, b2 = AZ[..., 0], AZ[..., 1]
    e_ = 1e-6 * (a00 + 1); a00 = a00 + e_; a11 = a11 + e_; a22 = a22 + e_
    # 3x3 symmetric solve by the adjugate (vectorised Cramer)
    C00 = a11 * a22 - a12 * a12; C01 = a02 * a12 - a01 * a22; C02 = a01 * a12 - a02 * a11
    C11 = a00 * a22 - a02 * a02; C12 = a01 * a02 - a00 * a12; C22 = a00 * a11 - a01 * a01
    det = a00 * C00 + a01 * C01 + a02 * C02; det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    c0 = (C00 * b0 + C01 * b1 + C02 * b2) / det; c1 = (C01 * b0 + C11 * b1 + C12 * b2) / det; c2 = (C02 * b0 + C12 * b1 + C22 * b2) / det
    c = np.stack([c0, c1, c2], -1)
    rss = syy[:, None, None] - (c0 * b0 + c1 * b1 + c2 * b2)
    # no-edge fallback: [1, h] model (the ramp alone) when beta <= 0
    d2 = a00 * a22 - a02 * a02; d2 = np.where(np.abs(d2) < 1e-12, 1e-12, d2)
    q0 = (a22 * b0 - a02 * b2) / d2; q2 = (a00 * b2 - a02 * b0) / d2
    rss2 = syy[:, None, None] - (q0 * b0 + q2 * b2)
    rss = np.where(c[..., 1] > 0, rss, np.maximum(rss2, rss))
    return rss, c, sw

def frame_tables(img, pi, S, cstar, rho0, tau=None):
    """tables L (360, G) for one frame; returns dict(L, rho0, n, sig2, sbest, resid_stats)"""
    Y = ray_samples(img, cstar, rho0); P = ray_samples(pi, cstar, rho0); Sh = ray_samples(S, cstar, rho0)
    bad = ~np.isfinite(Y) | ~np.isfinite(P) | ~np.isfinite(Sh)
    Yr = np.where(bad, 0, Y - OC.BLACK); V = np.where(bad, 0, 1 - np.clip(P, 0, 1)); Sh = np.where(bad, 1, Sh)
    for it in range(2):
        rss, c, sw = _rss_all(Yr, V, Sh)
        flat = rss.reshape(NANG, -1); kb = flat.argmin(1); gb, sb = np.unravel_index(kb, (len(G), len(SB)))
        cb = c.reshape(NANG, -1, 3)[np.arange(NANG), kb]
        mu = Sh * (cb[:, 0:1] + cb[:, 1:2] * PHI[gb, sb] + cb[:, 2:3] * HNG[gb, sb])
        e = Yr - mu
        if it == 0:   # outlier pass: pixels > 4 robust SD off the best fit are not edge-model pixels
            ev = np.where(V > 0.5, e, np.nan); mad = np.nanmedian(np.abs(ev - np.nanmedian(ev, 1, keepdims=True)), 1) * 1.4826
            mad = np.maximum(np.nan_to_num(mad, nan=1e3), 1.0)
            V = np.where(np.abs(e) > 4 * mad[:, None], 0, V)
    n = V.sum(1); rmin = flat.min(1); sig2 = np.maximum(rmin / np.maximum(n, 1), 1.0)
    Lsb = -(rss - rmin[:, None, None]) / (2 * sig2[:, None, None])
    L = Lsb.max(2)                                                         # profile over the blur
    # residual autocorrelation along the ray (lag in samples) and between neighbouring rays, at the best fit
    ew = np.where(V > 0.5, e, np.nan)
    st = dict(ac=[np.nanmean(ew[:, l:] * ew[:, :len(U) - l]) / np.nanmean(ew * ew) for l in range(1, 16)],
              acth=[np.nanmean(ew * np.roll(ew, -l, 0)) / np.nanmean(ew * ew) for l in range(1, 6)])
    L[n < 20] = 0.0
    if tau is not None: L = L / tau
    return dict(L=L.astype(np.float32), rho0=rho0.astype(np.float32), n=n.astype(np.float32), sig2=sig2.astype(np.float32),
                sbest=SB[sb], gbest=G[gb], beta=cb[:, 1].astype(np.float32), stats=st)

def tau_from_stats(stats):
    ac = np.nanmean([s['ac'] for s in stats], 0); act = np.nanmean([s['acth'] for s in stats], 0)
    def iat(a):
        s = 0.0
        for v in a:
            if v < 0.05: break
            s += v
        return 1 + 2 * s
    return iat(ac), iat(act), ac, act

# ---------- reference (locator) ----------
def dark_blob(gray, border_crop=None, prev=None):
    """locator: the pupil as the largest dark component; ellipse from its contour minus lid / glint points.
    Returns (cx, cy, a, b, ang) in crop coords (a, b semi-axes) or None"""
    g = cv2.GaussianBlur(gray, (0, 0), 3)
    lo = np.percentile(g, 2); hi = np.percentile(g, 60); T = lo + 0.45 * (hi - lo)
    m = (g < T).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    if n < 2: return None
    if prev is not None:
        cand = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 2000]
        if not cand: return None
        i = min(cand, key=lambda i: np.hypot(*(cen[i] - prev[:2])) - 1e-4 * st[i, cv2.CC_STAT_AREA])
    else:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = (lab == i).astype(np.uint8)
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(np.float32)
    if border_crop is not None:
        c = c[c[:, 1] > np.polyval(border_crop, c[:, 0]) + 8]
    if len(c) < 30: return None
    (cx, cy), (A, Bx), ang = cv2.fitEllipse(c)
    return np.array([cx, cy, A / 2, Bx / 2, ang], float)

def ellipse_radius_from(cstar, el, th=TH):
    """radius along rays from cstar to the ellipse el (cx, cy, a, b, ang deg)"""
    cx, cy, a, b, ang = el; t = np.radians(ang)
    dx, dy = cstar[0] - cx, cstar[1] - cy
    ux, uy = np.cos(th), np.sin(th)
    # rotate into the ellipse frame
    px = dx * np.cos(t) + dy * np.sin(t); py = -dx * np.sin(t) + dy * np.cos(t)
    vx = ux * np.cos(t) + uy * np.sin(t); vy = -ux * np.sin(t) + uy * np.cos(t)
    A_ = (vx / a) ** 2 + (vy / b) ** 2; B_ = 2 * (px * vx / a ** 2 + py * vy / b ** 2); C_ = (px / a) ** 2 + (py / b) ** 2 - 1
    return (-B_ + np.sqrt(np.maximum(B_ ** 2 - 4 * A_ * C_, 0))) / (2 * A_)

# ---------- table interpolation ----------
def table_eval(T, r):
    """exact (piecewise-linear) loglik of radii r (..., 360) on tables T dict -> (...,)"""
    q = (r - T['rho0'] - G[0]) / 0.25; q = np.clip(q, 0, len(G) - 1.0001)
    i = np.floor(q).astype(int); f = q - i; L = T['L']; j = np.arange(NANG)
    val = L[j, i] * (1 - f) + L[j, i + 1] * f
    # outside the grid: continue with a steep penalty (the edge is not there)
    out = (r - T['rho0'] - G[0]) / 0.25; pen = np.where(out < 0, out, np.where(out > len(G) - 1, len(G) - 1 - out, 0)) * 2.0
    return (val + pen).sum(-1)

def local_quad(T, r, half=6):
    """per-ray gradient and curvature of the table at r (quadratic LS over +-half grid points)"""
    q = (r - T['rho0'] - G[0]) / 0.25; i0 = np.clip(np.rint(q).astype(int), half, len(G) - 1 - half)
    off = np.arange(-half, half + 1); idx = i0[:, None] + off[None]; L = T['L'][np.arange(NANG)[:, None], idx]
    x = (G[idx] + T['rho0'][:, None]) - r[:, None]
    X = np.stack([np.ones_like(x), x, x * x], -1)
    XtX = np.einsum('jni,jnk->jik', X, X) + np.eye(3) * 1e-6; XtL = np.einsum('jni,jn->ji', X, L)
    cf = np.linalg.solve(XtX, XtL[..., None])[..., 0]
    return cf[:, 1], 2 * cf[:, 2]

def frame_map(T, s0, P0inv, mu0, iters=25):
    """Gauss-Newton MAP of s on the exact table under the weak Gaussian prior (mu0, P0^-1); returns s, site precision"""
    s = s0.copy(); obj = lambda s_: table_eval(T, B @ s_) - 0.5 * (s_ - mu0) @ P0inv @ (s_ - mu0)
    f = obj(s)
    for it in range(iters):
        r = B @ s; g, h = local_quad(T, r); hneg = np.minimum(h, -1e-3) * (T['n'] >= 20)
        Hs = B.T @ (B * (-hneg)[:, None]) + P0inv; gs = B.T @ g - P0inv @ (s - mu0)
        step = np.linalg.solve(Hs, gs); lam = 1.0
        while lam > 1e-3:
            s1 = s + lam * step; f1 = obj(s1)
            if f1 >= f - 1e-9: break
            lam *= 0.5
        if lam <= 1e-3: break
        s, f = s1, f1
        if np.max(np.abs(lam * step)) < 1e-3: break
    r = B @ s; g, h = local_quad(T, r); hneg = np.minimum(h, 0) * (T['n'] >= 20)
    Lam = B.T @ (B * (-hneg)[:, None]); hinfo = Lam @ s + (B.T @ g)
    return s, Lam, hinfo

def robust_init(T, rho0, P0inv, mu0):
    """start: per-ray argmax of the table, robust (Huber IRLS) basis fit"""
    j = np.arange(NANG); i = T['L'].argmax(1); r = rho0 + G[i]; w = (T['n'] >= 20).astype(float)
    pk = -T['L'][j, np.clip(i + 8, 0, len(G) - 1)] - T['L'][j, np.clip(i - 8, 0, len(G) - 1)]   # peak sharpness (2 px away)
    w = w * np.clip(pk, 0, 50) / 50
    s = mu0.copy()
    for it in range(8):
        Hs = B.T @ (B * w[:, None]) + P0inv * 1e-3; s = np.linalg.solve(Hs, B.T @ (w * r) + P0inv @ mu0 * 1e-3)
        e = r - B @ s; c = 1.5 * max(np.median(np.abs(e[w > 0])) * 1.4826, 0.5) if (w > 0).any() else 1.0
        w = w * np.where(np.abs(e) < c, 1, c / np.maximum(np.abs(e), 1e-9)) ** 1
    return s

# ---------- temporal smoother (information-form sites, AR(1) prior) ----------
def prior_params(hp):
    """hp: dict of log-hyperparameters -> per-coefficient stationary variance P (NP,) and AR coefficient a (NP,)"""
    P = np.empty(NP); tc = np.empty(NP)
    P[GROUP == 0] = np.exp(2 * hp['sd0']); tc[GROUP == 0] = np.exp(hp['tc0'])
    P[GROUP == 1] = np.exp(2 * hp['sd1']); tc[GROUP == 1] = np.exp(hp['tc1'])
    k = KIDX[GROUP == 2]; P[GROUP == 2] = np.exp(2 * hp['sds']) * (2.0 / k) ** 2; tc[GROUP == 2] = np.exp(hp['tcs'])
    P[GROUP == 3] = np.exp(2 * hp['sdb']); tc[GROUP == 3] = np.exp(hp['tcb'])
    return P, np.exp(-1.0 / tc)

def smoother(sites, mu, hp, return_all=True):
    """sites: list of (Lam, hinfo) or None per frame. Linear-Gaussian AR(1) state space, information-form updates.
    Returns smoothed means, covariances, the log marginal likelihood of the sites, and filtered quantities."""
    P, a = prior_params(hp); Qd = P * (1 - a * a); n = len(sites)
    mf = np.zeros((n, NP)); Pf = np.zeros((n, NP, NP)); mp = np.zeros((n, NP)); Pp = np.zeros((n, NP, NP)); ll = 0.0
    m, C = mu.copy(), np.diag(P)
    for t in range(n):
        if t > 0: m = mu + a * (mf[t - 1] - mu); C = (a[:, None] * Pf[t - 1] * a[None, :]) + np.diag(Qd)
        mp[t], Pp[t] = m, C
        if sites[t] is not None:
            Lam, hv = sites[t]
            Ci = np.linalg.inv(C); J = Ci + Lam; Jinv = np.linalg.inv(J); Jinv = 0.5 * (Jinv + Jinv.T)
            mn = Jinv @ (Ci @ m + hv)
            # log marginal of the site's quadratic form: N-site evidence  (up to constants of the site)
            sgn1, ld1 = np.linalg.slogdet(np.eye(NP) + C @ Lam)
            ll += -0.5 * ld1 + 0.5 * (mn @ J @ mn - m @ Ci @ m)
            m, C = mn, Jinv
        mf[t], Pf[t] = m, C
    ms = mf.copy(); Ps = Pf.copy()
    for t in range(n - 2, -1, -1):
        Ak = Pf[t] * a[None, :] @ np.linalg.inv(Pp[t + 1])
        ms[t] = mf[t] + Ak @ (ms[t + 1] - mp[t + 1]); Ps[t] = Pf[t] + Ak @ (Ps[t + 1] - Pp[t + 1]) @ Ak.T
        Ps[t] = 0.5 * (Ps[t] + Ps[t].T)
    return ms, Ps, ll

def fit_hyper(sites, mu, hp0, keys=("sd0", "tc0", "sd1", "tc1", "sds", "tcs", "sdb", "tcb"), maxiter=300):
    from scipy.optimize import minimize
    x0 = np.array([hp0[k] for k in keys])
    def f(x):
        hp = dict(hp0); hp.update(dict(zip(keys, x)))
        hp['tc0'] = np.clip(hp['tc0'], 0, 8); hp['tc1'] = np.clip(hp['tc1'], 0, 8); hp['tcs'] = np.clip(hp['tcs'], 0, 9); hp['tcb'] = np.clip(hp['tcb'], 0, 9)
        try: return -smoother(sites, mu, hp)[2]
        except np.linalg.LinAlgError: return 1e12
    r = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-3))
    hp = dict(hp0); hp.update(dict(zip(keys, r.x)))
    for k in ("tc0", "tc1"): hp[k] = float(np.clip(hp[k], 0, 8))
    for k in ("tcs", "tcb"): hp[k] = float(np.clip(hp[k], 0, 9))
    return hp, -r.fun

# ---------- per-frame MCMC on the exact tables ----------
def mcmc_frame(T, m_cav, J_cav, m_s, C_s, rng, nchain=8, nstep=700, burn=200):
    """target: N(s; m_cav, J_cav^-1) x exp(table loglik). Proposals: independence N(m_s, 1.5^2 C_s) (t4), random walk
    0.5 * 2.38/sqrt(d) C_s^1/2. Returns samples (nchain*(nstep-burn), NP), acceptance."""
    Lc = np.linalg.cholesky(C_s + 1e-9 * np.eye(NP))
    def logp(S_):
        d = S_ - m_cav; return table_eval(T, S_ @ B.T) - 0.5 * np.einsum('ci,ij,cj->c', d, J_cav, d)
    Ci_s = np.linalg.inv(C_s)
    def logq(S_):   # independence proposal density (t4 with scale 1.5 C_s), up to a constant
        d = (S_ - m_s); q = np.einsum('ci,ij,cj->c', d, Ci_s, d) / 1.5 ** 2
        return -0.5 * (4 + NP) * np.log1p(q / 4)
    def draw_ind(c):
        z = rng.standard_normal((c, NP)); g = rng.chisquare(4, c) / 4
        return m_s + 1.5 * (z @ Lc.T) / np.sqrt(g)[:, None]
    X = draw_ind(nchain); lp = logp(X); lq = logq(X); acc = np.zeros(2); tries = np.zeros(2); out = []
    rw = 0.5 * 2.38 / np.sqrt(NP)
    for it in range(nstep):
        if it % 2 == 0:
            Y = draw_ind(nchain); lpy = logp(Y); lqy = logq(Y); la = (lpy - lp) - (lqy - lq); kind = 0
        else:
            Y = X + rw * (rng.standard_normal((nchain, NP)) @ Lc.T); lpy = logp(Y); lqy = logq(Y); la = lpy - lp; kind = 1
        ok = np.log(rng.random(nchain)) < la
        X[ok] = Y[ok]; lp[ok] = lpy[ok]; lq[ok] = lqy[ok]; acc[kind] += ok.sum(); tries[kind] += nchain
        if it >= burn: out.append(X.copy())
    return np.concatenate(out), acc / np.maximum(tries, 1)

# ---------- outputs ----------
_BD = None
def radii_about(S_, cstar, cnew, th=TH):
    """outline samples S_ (m, NP) about cstar -> radii (m, len(th)) about centre cnew at the angles th (vectorised:
    the rows' sorted angle arrays are stacked into one monotonic array, offset by 4 pi per row)"""
    global _BD
    if _BD is None: _BD = (np.radians(np.arange(0, 360, 0.1)), basis(np.radians(np.arange(0, 360, 0.1))))
    thd, Bd = _BD; R = np.atleast_2d(S_) @ Bd.T; m = len(R)
    X = cstar[0] + R * np.cos(thd) - cnew[0]; Y = cstar[1] + R * np.sin(thd) - cnew[1]
    ang = np.arctan2(Y, X) % (2 * np.pi); rad = np.hypot(X, Y)
    o = np.argsort(ang, 1); a_ = np.take_along_axis(ang, o, 1); r_ = np.take_along_axis(rad, o, 1)
    a_ = np.concatenate([a_[:, -1:] - 2 * np.pi, a_, a_[:, :1] + 2 * np.pi], 1); r_ = np.concatenate([r_[:, -1:], r_, r_[:, :1]], 1)
    off = (4 * np.pi * np.arange(m))[:, None]; A = (a_ + off).ravel(); Rr = r_.ravel(); q = (np.asarray(th)[None] + off).ravel()
    return np.interp(q, A, Rr).reshape(m, -1)

def n_eff(Rs):
    """participation ratio of the posterior correlation of r over angles (effective number of independent angles)"""
    C = np.cov(Rs.T); d = np.sqrt(np.maximum(np.diag(C), 1e-12)); Cr = C / d[:, None] / d[None, :]
    ev = np.clip(np.linalg.eigvalsh(Cr), 0, None); return float(ev.sum() ** 2 / (ev ** 2).sum())

# ---------- calibration of the composite likelihood from the video itself ----------
EPS_RAY = 0.02   # prior probability that a ray's pixels come from an unmodelled occluder (lid in a blink, an undetected lash)

def robust_floor(L, eps=EPS_RAY):
    """per-ray mixture: the ray shows the pupil edge (L) or an unknown occluder whose pixels are fit as well as by the best
    edge (relative loglik 0): log((1 - eps) e^L + eps)"""
    return np.logaddexp(np.log1p(-eps) + L, np.log(eps)).astype(np.float32)

def peak_stats(T):
    """per ray: table peak position (abs radius), its variance -1/curvature (from a quadratic over +-1 px), valid flag"""
    L = T['L']; i = L.argmax(1); j = np.arange(NANG); half = 4
    ok = (i >= half) & (i < len(G) - half) & (T['n'] >= 20)
    ic = np.clip(i, half, len(G) - 1 - half); off = np.arange(-half, half + 1); x = G[ic[:, None] + off[None]]
    y = L[j[:, None], ic[:, None] + off[None]]; xm = x - x[:, half:half + 1]
    X = np.stack([np.ones_like(xm), xm, xm * xm], -1); cf = np.linalg.solve(np.einsum('jni,jnk->jik', X, X) + 1e-9 * np.eye(3), np.einsum('jni,jn->ji', X, y)[..., None])[..., 0]
    a2 = cf[:, 2]; ok &= a2 < 0; xp = np.where(ok, -cf[:, 1] / (2 * np.where(ok, a2, -1)), 0)
    ok &= np.abs(xp) < 0.5
    return np.where(ok, T['rho0'] + x[:, half] + xp, np.nan), np.where(ok, -1 / (2 * np.where(ok, a2, -1)), np.nan)

def temporal_calibration(peaks, vars_, use, lags=(1, 2, 3, 5)):
    """tau_ray: ratio of the actual scatter of per-ray edge peaks (temporal second difference at lag l, which removes any
    linear motion) to the scatter the untempered tables imply; tau_theta: integrated correlation of those errors across
    neighbouring rays (composite-likelihood correction for correlated rays). Robust (median-based)."""
    # remove each frame's k <= 2 (robust fit): size, translation and its second-order geometry are real motion over
    # 2 frames (microsaccades, drift), which the temporal prior models with its own fast dynamics; the noise is measured
    # on the k >= 3 content, where the pupil outline is rigid over 66 ms
    Bk = np.column_stack([np.ones(NANG)] + [f(k * TH) for k in range(1, 3) for f in (np.cos, np.sin)]); Pr = np.full_like(peaks, np.nan)
    for t in range(len(peaks)):
        m = np.isfinite(peaks[t])
        if m.sum() < 100 or not use[t]: continue
        w_ = np.ones(m.sum())
        for it in range(5):
            co = np.linalg.lstsq(Bk[m] * w_[:, None], peaks[t, m] * w_, rcond=None)[0]; e = peaks[t, m] - Bk[m] @ co
            c = 3 * np.median(np.abs(e)) * 1.4826 + 1e-6; w_ = np.where(np.abs(e) < c, 1.0, 0.0)
        Pr[t] = peaks[t] - Bk @ co
    out = {}
    for l in lags:
        P = Pr; V = vars_; n = len(P); e = P[2 * l:] - 2 * P[l:n - l] + P[:n - 2 * l]; ve = V[2 * l:] + 4 * V[l:n - l] + V[:n - 2 * l]
        u = use[2 * l:] & use[l:n - l] & use[:n - 2 * l]; e = e[u]; ve = ve[u]; m = np.isfinite(e) & np.isfinite(ve)
        # robust tau: median of e^2 / ve over the median of chi2_1 (0.455); outliers (lid, lash) do not move it
        tau_ray = float(np.median(e[m] ** 2 / ve[m]) / 0.4549)
        # angular correlation of the standardized errors (robust: winsorised at 3)
        zz = np.clip(e / np.sqrt(ve * tau_ray), -3, 3); rho = []
        for d in range(1, 31):
            a = zz; b = np.roll(zz, -d, 1); mm = np.isfinite(a) & np.isfinite(b)
            rho.append(float(np.sum(a[mm] * b[mm]) / np.sqrt(np.sum(a[mm] ** 2) * np.sum(b[mm] ** 2))))
        s = 0.0
        for v in rho:
            if v < 0.05: break
            s += v
        out[l] = dict(tau_ray=tau_ray, tau_theta=1 + 2 * s, rho=rho, n=int(m.sum()))
    return out
