"""outline of a PARTLY COVERED pupil: only edge points that look like pupil -> iris count (inside dark, rise to iris brightness like the lower edge, not lid / lash / shadow), then the person's own pupil shape (from an open frame) is fitted with 3 free numbers: place and size.  cover_outline(u, shape) ; test on px_cover_grab data"""
import sys, warnings; warnings.filterwarnings("ignore"); from px_local_start import *
TH2 = np.radians(np.arange(0, 360, 2.)); C2, S2 = np.cos(TH2), np.sin(TH2); RAD = np.arange(-.45, .3001, .005)
def shape_of(o):
    """own shape of an open pupil: r(theta) / R without the shift terms"""
    h, g = harm_(o["v"]); q = h.copy(); q[1:3] = 0; return (PA @ q)[::2] / h[0]
def profile(q, c, R, sh): r = R * (1 + RAD[None]) * sh[:, None]; return cv2.remap(q, (c[0] + r * C2[:, None]).astype(np.float32), (c[1] + r * S2[:, None]).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan), r
def edges(q, c, R, sh, lv=None):
    P, r = profile(q, c, R, sh); a, b = (RAD > -.3) & (RAD < -.08), (RAD > .06) & (RAD < .16); i_, o_ = np.nanmedian(P[:, a], 1), np.nanmedian(P[:, b], 1); low = (S2 > -.2)
    if lv is None: lv = np.nanmedian(i_[low]), np.nanmedian(o_[low])
    rise = lv[1] - lv[0]; h = .5 * (i_ + o_); ok = (np.abs(i_ - lv[0]) < .3 * rise) & (o_ - i_ > .6 * rise) & (o_ - i_ < 1.7 * rise); e = np.full(len(TH2), np.nan); w = np.zeros(len(TH2))
    for k in np.flatnonzero(ok):
        p = P[k]; g = np.flatnonzero((p[:-1] < h[k]) & (p[1:] >= h[k]) & (np.abs(RAD[:-1]) < .22))
        if len(g) == 0: continue
        j = g[np.argmin(np.abs(RAD[g]))] if len(g) > 1 else g[0]; f = (h[k] - p[j]) / max(p[j + 1] - p[j], 1e-6); e[k] = r[k, j] + f * (r[k, j + 1] - r[k, j]); w[k] = 1.
    return e, w, lv
def cover_outline(u, sh, s=None, free=True):
    s = s or start(u)
    if s is None: return dict(ok=False, why="no dark circle")
    v = clean(u); q = cv2.GaussianBlur(v.astype(np.float32), (0, 0), 2.); c, R = np.array(s[0], float), float(s[1][0])
    for it in range(14):
        e, w, lv = edges(q, c, R, sh); ok = np.isfinite(e)
        if ok.sum() < 30: return dict(ok=False, why="few points")
        J = np.c_[C2, S2, sh][ok]; d = (e - R * sh)[ok]; W_ = np.ones(ok.sum()); x = np.zeros(3)
        for _ in range(12): x = np.linalg.lstsq(J * W_[:, None] ** .5, d * W_ ** .5, rcond=None)[0]; m = d - J @ x; sg = max(1.4826 * np.median(np.abs(m)), .8); W_ = np.where(np.abs(m) < 4.7 * sg, (1 - (m / 4.7 / sg) ** 2) ** 2, 0)
        c = c + np.clip(x[:2], -25, 25); R = float(np.clip(R + np.clip(x[2], -25, 25), 40, 340))
        if np.abs(x).max() < .03: break
    use = np.zeros(len(TH2), bool); use[np.flatnonzero(ok)[W_ > .2]] = True; cv = np.linalg.inv((J * W_[:, None]).T @ J + 1e-9 * np.eye(3)); res = float(np.sqrt((W_ * m ** 2).sum() / max(W_.sum(), 1))); span = float(use.mean()); se = float(res * np.sqrt(cv[2, 2] * 5)); return dict(ok=bool(span > .22 and res < 3.5 and se < 4), c=c, R=R, use=use, e=e, span=span, res=res, se=se, why="")
