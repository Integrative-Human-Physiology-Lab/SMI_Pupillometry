"""PUPIL_LASHAWARE likelihood: the edge profile x the lash transmission, per ray (lashes RENDERED, not masked).

Along each of the 360 rays (pupil_posterior's geometry, U samples, G candidate radii, SB blurs):
    I(rho) - BLACK = M(rho) S(rho) [alpha + beta Phi((rho - r)/s) + gamma (rho - r)_+ / 10] + kappa u(rho) + noise
  M = T^0.45: the lash transmission T (linear light, product over strands) seen through the camera tone curve
      (grey = 14 + 241 L^0.45, so a multiplicative T on the light is a multiplicative T^0.45 on grey above black);
  u = the strands' normalised coverage: an additive term for light the lash itself sends (a bright highlight over the dark
      pupil, WT LEFT), with a Gaussian prior kappa ~ N(kappa0, kappa_sd^2) from the strand's own appearance off the edge;
  S = the rendered lid-lip shadow (unchanged), alpha / beta / gamma profiled by weighted least squares (now 4 columns).
A lash crossing the edge therefore darkens the iris side of the step and brightens / leaves the pupil side, exactly where
the rendered strand is; the edge position is not pulled by it and the angle is not discarded.

Uncertain strands (presence p, position +-dpos along the normal): on each ray a strand touches, the table is a mixture over
hypotheses h = {absent, present at -dpos / 0 / +dpos (measured darkness Tc), present at 0 with Tc^0.5 / Tc^2}:
    L_ray(r) = log sum_h pi_h exp(D_h(r) / tau),   D_h = -(RSS_h(r) - RSS_min) / (2 sigma^2)
on the SAME pixels (outliers removed once, under the 'present at 0' fit, so lash pixels are explained, not discarded),
pi_absent = prod (1 - p_s) over the strands on the ray, the rest split over the positions. Strands on one ray shift
together (joint position hypothesis). Rays no strand touches keep pupil_posterior's 3-column table.
Everything after the tables (calibration, MAP sites, smoother, MCMC) is pupil_posterior's code, unchanged."""
import sys, os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pupil_posterior"))
import pp_model as PM, pp_occluders as OC
import la_render as LR

NANG, U, G, SB = PM.NANG, PM.U, PM.G, PM.SB
NG, NS = len(G), len(SB)
SIG2_RIDGE = 12.0    # grey^2: typical per-pixel residual variance (the kappa prior in RSS units = SIG2_RIDGE / kappa_sd^2)

def ray_xy(cstar, rho0):
    R = rho0[:, None] + U[None, :]
    return cstar[0] + R * np.cos(PM.TH)[:, None], cstar[1] + R * np.sin(PM.TH)[:, None]

def _gram4(Yr, V, Sp, u, lam, k0):
    """normal equations of the 4-column model for rays (nr, N) -> A (nr, G, S, 4, 4), b (nr, G, S, 4), syy (nr)"""
    nr = Yr.shape[0]
    w = V * Sp * Sp; z = V * Sp * Yr; q = V * Sp * u
    AW = (torch.from_numpy(w.astype(np.float32)) @ PM.MW).reshape(nr, NG, NS, 5).numpy().astype(np.float64)
    AZ = (torch.from_numpy(z.astype(np.float32)) @ PM.MZ).reshape(nr, NG, NS, 2).numpy().astype(np.float64)
    AQ = (torch.from_numpy(q.astype(np.float32)) @ PM.MZ).reshape(nr, NG, NS, 2).numpy().astype(np.float64)
    sw = w.sum(1); sz = z.sum(1); sq = q.sum(1); suu = (V * u * u).sum(1) + lam; suy = (V * u * Yr).sum(1) + lam * k0
    syy = (V * Yr * Yr).sum(1) + lam * k0 * k0
    A = np.zeros((nr, NG, NS, 4, 4)); b = np.zeros((nr, NG, NS, 4))
    one = np.ones((NG, NS))
    A[..., 0, 0] = sw[:, None, None] * one; A[..., 0, 1] = A[..., 1, 0] = AW[..., 0]; A[..., 0, 2] = A[..., 2, 0] = AW[..., 1]
    A[..., 1, 1] = AW[..., 2]; A[..., 1, 2] = A[..., 2, 1] = AW[..., 3]; A[..., 2, 2] = AW[..., 4]
    A[..., 0, 3] = A[..., 3, 0] = sq[:, None, None] * one; A[..., 1, 3] = A[..., 3, 1] = AQ[..., 0]; A[..., 2, 3] = A[..., 3, 2] = AQ[..., 1]
    A[..., 3, 3] = suu[:, None, None] * one
    b[..., 0] = sz[:, None, None] * one; b[..., 1] = AZ[..., 0]; b[..., 2] = AZ[..., 1]; b[..., 3] = suy[:, None, None] * one
    return A, b, syy

def _solve_rss(A, b, syy, cols):
    Ai = A[..., cols, :][..., :, cols]; bi = b[..., cols]
    Ai = Ai + np.eye(len(cols)) * 1e-6 * (A[..., 0:1, 0:1] + 1)
    c = np.linalg.solve(Ai, bi[..., None])[..., 0]
    return syy[:, None, None] - (c * bi).sum(-1), c

def rss4(Yr, V, Sp, u, lam, k0):
    A, b, syy = _gram4(Yr, V, Sp, u, lam, k0)
    rss, c = _solve_rss(A, b, syy, [0, 1, 2, 3])
    neg = c[..., 1] <= 0                                            # no-edge fallback (beta <= 0), as pupil_posterior: only where needed
    if neg.any():
        idx = np.nonzero(neg); Ai = A[idx][:, [0, 2, 3]][:, :, [0, 2, 3]] + np.eye(3) * 1e-6 * (A[idx][:, 0:1, 0:1] + 1); bi = b[idx][:, [0, 2, 3]]
        cn = np.linalg.solve(Ai, bi[..., None])[..., 0]; rne = syy[idx[0]] - (cn * bi).sum(-1)
        rss[idx] = np.maximum(rne, rss[idx])
    return rss, c

def frame_tables_la(img, pi, S, cstar, rho0, strands):
    """lash-aware tables of one frame. Returns dict like pp_model.frame_tables plus 'mix' (affected rays, D_h, log pi_h),
    untempered: call finalize(T, tau) to get the tempered table L."""
    T0 = PM.frame_tables(img, pi, S, cstar, rho0)              # 3-column base (identical code path to the plain posterior)
    T0['L_base'] = T0['L'].copy(); T0['mix'] = None
    if not strands: return T0
    X, Y = ray_xy(cstar, rho0)
    # strand coverage on the ray samples at the central position: which rays are touched
    cmax = np.zeros((NANG,))
    for st in strands:
        cmax = np.maximum(cmax, LR.coverage(st, X, Y).max(1))
    aff = np.where(cmax > 0.05)[0]
    if len(aff) == 0: return T0
    Xa, Ya = X[aff], Y[aff]
    Yv = PM.ray_samples(img, cstar, rho0)[aff]; Pv = PM.ray_samples(pi, cstar, rho0)[aff]; Sv = PM.ray_samples(S, cstar, rho0)[aff]
    bad = ~np.isfinite(Yv) | ~np.isfinite(Pv) | ~np.isfinite(Sv)
    Yr = np.where(bad, 0, Yv - OC.BLACK); V = np.where(bad, 0, 1 - np.clip(Pv, 0, 1)); Sh = np.where(bad, 1, Sv)
    # per-ray kappa prior and presence: from the strands touching the ray
    on = np.zeros((len(strands), len(aff)), bool); k0 = np.zeros(len(aff)); kv = np.full(len(aff), 1e9); la_ = np.zeros(len(aff))
    lp_abs = np.zeros(len(aff))
    for i, st in enumerate(strands):
        ci = LR.coverage(st, Xa, Ya).max(1); on[i] = ci > 0.05
        k0 = np.where(on[i], k0 + st['kappa0'], k0); kv = np.where(on[i], np.minimum(kv, st['kappa_sd'] ** 2), kv)
        lp_abs = np.where(on[i], lp_abs + np.log1p(-st['p']), lp_abs)
    lam = SIG2_RIDGE / np.where(kv < 1e8, kv, 16.0)
    # hypotheses: absent, or present at 3 positions (-dpos, 0, +dpos) at the measured darkness, and at the centre position
    # lighter / darker (Tc^0.5, Tc^2): position and darkness are uncertain
    hyps = [None, (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.5), (0.0, 2.0)]; lay = []
    for h in hyps:
        if h is None: lay.append((np.ones_like(Yr), np.zeros_like(Yr)))
        else: lay.append(LR.layer(strands, Xa, Ya, h[0], h[1]))
    # outlier pass once, under 'present at 0, measured darkness' (lash pixels are then explained, not dropped)
    M0, u0 = lay[hyps.index((0.0, 1.0))]
    for it in range(2):
        rss, c = rss4(Yr, V, Sh * M0, u0, lam, k0)
        flat = rss.reshape(len(aff), -1); kb = flat.argmin(1); gb, sb = np.unravel_index(kb, (NG, NS))
        cb = c.reshape(len(aff), -1, 4)[np.arange(len(aff)), kb]
        mu = Sh * M0 * (cb[:, 0:1] + cb[:, 1:2] * PM.PHI[gb, sb] + cb[:, 2:3] * PM.HNG[gb, sb]) + cb[:, 3:4] * u0
        e = Yr - mu
        if it == 0:
            ev = np.where(V > 0.5, e, np.nan); mad = np.nanmedian(np.abs(ev - np.nanmedian(ev, 1, keepdims=True)), 1) * 1.4826
            mad = np.maximum(np.nan_to_num(mad, nan=1e3), 1.0); V = np.where(np.abs(e) > 4 * mad[:, None], 0, V)
    n = V.sum(1)
    RSS = []
    for (M, u) in lay:
        r_, _ = rss4(Yr, V, Sh * M, u, lam, k0); RSS.append(r_)
    RSS = np.stack(RSS)                                             # (H, nr, G, S)
    rmin = RSS.reshape(len(hyps), len(aff), -1).min(2).min(0); sig2 = np.maximum(rmin / np.maximum(n, 1), 1.0)
    D = (-(RSS - rmin[None, :, None, None]) / (2 * sig2[None, :, None, None])).max(3)    # profile over the blur -> (H, nr, G)
    lp_pres = np.log(np.clip(-np.expm1(lp_abs), 1e-12, 1)) - np.log(len(hyps) - 1.0)
    logpi = np.stack([lp_abs] + [lp_pres] * (len(hyps) - 1))         # (H, nr)
    D[:, n < 20] = 0.0
    T0['mix'] = dict(rays=aff, D=D.astype(np.float32), logpi=logpi.astype(np.float32), n=n.astype(np.float32), sig2=sig2.astype(np.float32),
                     nstr=on.sum(0).astype(np.int16))
    # untempered table for the calibration pass (tau = 1)
    T0['L'] = finalize(T0, 1.0, floor=False)
    return T0

def finalize(T, tau, floor=True):
    """tempered table: the base table / tau, and on the strand rays the mixture of the tempered hypotheses; then the
    per-ray unknown-occluder floor (pupil_posterior's robust_floor) if floor"""
    L = T['L_base'] / tau
    mx = T.get('mix')
    if mx is not None:
        a = mx['logpi'][:, :, None] + mx['D'] / tau
        m = a.max(0); Lm = m + np.log(np.exp(a - m[None]).sum(0)); Lm = Lm - Lm.max(1, keepdims=True)
        L = L.copy(); L[mx['rays']] = Lm
    return PM.robust_floor(L) if floor else L.astype(np.float32)

def posterior_presence(T, r, tau):
    """posterior probability of 'present' on each strand ray at the outline r (360): the data's own verdict on the strand"""
    mx = T.get('mix')
    if mx is None: return None
    q = (r[mx['rays']] - T['rho0'][mx['rays']] - G[0]) / 0.25; i = np.clip(np.rint(q).astype(int), 0, NG - 1)
    a = mx['logpi'] + mx['D'][:, np.arange(len(mx['rays'])), i] / tau; a = a - a.max(0)
    w = np.exp(a); w = w / w.sum(0); return mx['rays'], 1 - w[0]
