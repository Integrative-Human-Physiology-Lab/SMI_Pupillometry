"""Statistics of the blinded rater test (PREREG.md section 6). Pure numpy; used by the power simulation and by the analysis.

Y: raters x items matrix of category codes, nan = not shown / can't tell. m: the model's code per item. A rater's repeat views never enter Y.
delta = mean over item classes of mean over items of [share of raters who agree with the model - share of rater PAIRS who agree with each other].
(the difference form of the Williams index, Williams 1976 Biometrics 32:619; 0 = the model agrees with a rater as well as another rater does)."""
import numpy as np

def alpha_nominal(Y):
    """Krippendorff's alpha, nominal, missing allowed."""
    Y = np.asarray(Y, float); cats = np.unique(Y[np.isfinite(Y)])
    C = np.array([(Y == c).sum(0) for c in cats], float); n = C.sum(0); C = C[:, n >= 2]; n = n[n >= 2]; N = n.sum()
    if len(n) == 0: return np.nan
    Do = ((n**2 - (C**2).sum(0)) / (n - 1)).sum() / N; nc = C.sum(1); De = (N**2 - (nc**2).sum()) / (N * (N - 1))
    return 1 - Do / De if De > 0 else np.nan

def item_terms(Y, m, Wr=None):
    """per bootstrap draw and item: agreement with the model, agreement of rater pairs (r != s; copies of one rater never form a pair)"""
    Y = np.asarray(Y, float); R = Y.shape[0]; Wr = np.ones((1, R)) if Wr is None else Wr; V = np.isfinite(Y).astype(float)
    S = Wr @ V; Q = (Wr**2) @ V; num = 0
    for c in np.unique(Y[np.isfinite(Y)]): K = (Y == c).astype(float); num = num + (Wr @ K)**2 - (Wr**2) @ K
    with np.errstate(all="ignore"):
        den = S**2 - Q; pair = np.where(den > 0, num / den, np.nan); mod = np.where(S > 0, Wr @ (Y == np.asarray(m)[None]).astype(float) / S, np.nan)
    return mod, pair

def class_mean(X, cls, Wi=None):
    """X draws x items -> per draw the equal-weight mean over the classes present in cls of the item mean"""
    Wi = np.ones((1, X.shape[1])) if Wi is None else Wi; out = []
    for c in np.unique(cls):
        k = cls == c; v = np.isfinite(X[:, k]); w = Wi[:, k] * v
        with np.errstate(all="ignore"): out.append((np.where(v, X[:, k], 0) * w).sum(1) / w.sum(1))
    return np.nanmean(out, 0)

def delta(Y, m, cls):
    a, p = item_terms(Y, m); return float(class_mean(a - p, cls)[0]), float(class_mean(np.where(np.isfinite(p), a, np.nan), cls)[0]), float(class_mean(p, cls)[0])

def weights(rng, B, strata, clusters):
    """bootstrap weights: raters resampled within form (strata), item clusters (frames) resampled"""
    R = len(strata); Wr = np.zeros((B, R))
    for s in np.unique(strata): k = np.where(strata == s)[0]; Wr[:, k] = rng.multinomial(len(k), np.ones(len(k)) / len(k), B)
    u, inv = np.unique(clusters, return_inverse=True); Wc = rng.multinomial(len(u), np.ones(len(u)) / len(u), B).astype(float); return Wr, Wc[:, inv]

def boot_delta(Y, m, cls, forms, clusters, B=4000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for b0 in range(0, B, 500):
        Wr, Wi = weights(rng, min(500, B - b0), forms, clusters); a, p = item_terms(Y, m, Wr); out.append(class_mean(a - p, cls, Wi))
    return np.concatenate(out)

def boot_rate_diff(Y1, sel_a, sel_b, forms, clusters, B=4000, seed=1):
    """share of 'lash' answers on items sel_a minus on items sel_b, two-way bootstrap"""
    rng = np.random.default_rng(seed); Wr, Wi = weights(rng, B, forms, clusters); V = np.isfinite(Y1).astype(float); S = Wr @ V
    with np.errstate(all="ignore"): P = np.where(S > 0, Wr @ np.nan_to_num(Y1) / S, np.nan)
    f = lambda k: class_mean(P[:, k], np.zeros(k.sum()), Wi[:, k])
    p0 = np.nanmean(Y1, 0); return float(np.nanmean(p0[sel_a]) - np.nanmean(p0[sel_b])), f(sel_a) - f(sel_b)
