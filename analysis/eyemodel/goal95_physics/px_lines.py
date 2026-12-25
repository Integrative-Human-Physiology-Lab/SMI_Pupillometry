"""LINE EVIDENCE over time (Valentin: "you should be able to determine definitively what is shadow and what is not"). For a dark line given as a
polyline in a reference frame, physical measurements over many frames, each a feature with a sign:
 MOTION   the line's cross-section (+-6 px, high-passed) is followed under every law; template from TRAIN frames, unexplained share on HELD-OUT:
            lash    rigid with the lid; free height profile above the skin (0 at the root .. h at the tip)
            shadow  a caster g mm toward light k, rigid with the lid; its shadow falls on the still skin (one g, per light k)
            still   fixed to the lower lid (crease, vessel, pore, lower lash, shadow of a lower lash)
          m_ls = log(E_shadow / E_lash), m_0s = log(E_shadow / E_still), m_0l; m_w = log(E_shadow of wrong lights / E_shadow of real lights)
 ROOT     distance (px) from the line's upper end to the lid margin
 FOCUS    width (Gaussian sigma, px) of the mean cross-section; DEPTH its darkness (fraction of the light)
 TEXTURE  slope of the skin's own log texture inside the line against outside (1 = multiplied unchanged; < 1 = replaced / filled)
 SPARKLE  sparkle amplitude when the line lies on it / when it does not (1 = shines through, < 1 = covered)
 PAIRING  darkness where the caster of this shadow must be seen, minus the same for wrong lights
CPU numpy. Frames: list of dicts(im grey, R 3x3, t 3) + shell radius; all px = full picture px minus (x0, y0) of the crop."""
from px_common import *
RS = 13.36; LT_ = dict(T=LED["T"], N=LED["Nnear"], Nf=LED["Nfar"]); WR = dict(up=np.array([0.0, 26.0, -25.0]), dn=np.array([0.0, -26.0, -25.0]), upn=np.array([-22.0, 22.0, -20.0]), dnt=np.array([22.0, -22.0, -20.0]))
def shell(px, r, C=np.zeros(3)):
    d = rays(px[..., 0], px[..., 1]); oc = CAM.pos - C; b = d @ oc; q = b * b - (oc @ oc - np.asarray(r) ** 2); return CAM.pos + d * (-b - np.sqrt(np.maximum(q, 1e-4)))[..., None]
def onto_shell(o, X, r=RS):
    """from the light o through X onto the skin shell -> point (nan if it misses or X is behind)"""
    d = unit(X - o); b = (d * o).sum(-1); q = b * b - (o @ o - r * r); t = -b - np.sqrt(np.where(q > 0, q, np.nan)); return o + t[..., None] * d
S01 = lambda n: np.linspace(0, 1, n)
def path_lash(q, h, F): X = shell(q, RS + 0.05 + h * S01(len(q)) ** 1.0); return np.stack([proj(X @ f["R"].T + f["t"]) for f in F])
def path_shadow(q, g, L, F, inv=None):
    Y = shell(q, RS); X = Y + unit(L - Y) * (0.05 + g * S01(len(q)))[:, None]; R0, t0 = (np.eye(3), np.zeros(3)); return np.stack([proj(onto_shell(L, X @ f["R"].T + f["t"])) for f in F]), X
def path_still(q, F): return np.repeat(q[None], len(F), 0)
U = np.arange(-6, 6.1, 1.0)
def sections(imgs, Q, x0, y0):
    """images (n, h, w), line positions per frame Q (n, K, 2) -> cross-sections (n, K, len(U))"""
    T = np.gradient(Q, axis=1); T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9; Nn = np.stack([-T[..., 1], T[..., 0]], -1); out = np.zeros(Q.shape[:2] + (len(U),), np.float32)
    for i in range(len(Q)):
        P = Q[i][:, None] + U[None, :, None] * Nn[i][:, None]; out[i] = cv2.remap(imgs[i], (P[..., 0] - x0).astype(np.float32), (P[..., 1] - y0).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan)
    return out
def unexplained(imgs, Q, x0, y0, tr):
    """held-out share of the cross-section energy a constant template (from tr frames) does not explain; segments kept (template per line point)"""
    V = sections(imgs, Q, x0, y0); V = V - np.nanmean(V, 2, keepdims=True); T = np.nanmean(V[tr], 0); H_ = V[~tr]; k = np.isfinite(H_) & np.isfinite(T)[None]
    if k.mean() < 0.6: return np.nan, None, None
    e = np.where(k, H_ - T, 0); return float((e ** 2).sum() / max((np.where(k, H_, 0) ** 2).sum(), 1e-9)), T, V
HG = (0, 1, 2, 3.5, 5, 7); GG = (0.4, 0.8, 1.4, 2.2, 3.2, 4.5, 6)
def evidence(q, F, hp, raw, x0, y0, tr, margin, tex=None, spark=None):
    """q (K, 2) reference px (upper end first) -> dict of features"""
    E = {}; best = lambda L: min((e for e in L if np.isfinite(e[0])), key=lambda e: e[0], default=(np.nan, None, None))
    l = best([(unexplained(hp, path_lash(q, h, F), x0, y0, tr)[0], h, None) for h in HG]); s = best([(unexplained(hp, path_shadow(q, g, L, F)[0], x0, y0, tr)[0], g, k) for k, L in LT_.items() for g in GG]); w = best([(unexplained(hp, path_shadow(q, g, L, F)[0], x0, y0, tr)[0], g, k) for k, L in WR.items() for g in GG]); o = unexplained(hp, path_still(q, F), x0, y0, tr)[0]
    lg = lambda a, b: float(np.log(max(a, 1e-3) / max(b, 1e-3))) if np.isfinite(a) and np.isfinite(b) else 0.0
    E.update(m_ls=lg(s[0], l[0]), m_0s=lg(s[0], o), m_0l=lg(l[0], o), m_w=lg(w[0], s[0]), e_best=float(np.nanmin([l[0], s[0], o]))); laws = dict(lash=path_lash(q, l[1] or 0, F), still=path_still(q, F)); bl = "lash"
    if s[1] is not None: laws["shadow"], X = path_shadow(q, s[1], LT_[s[2]], F); vals = dict(lash=l[0], still=o, shadow=s[0]); bl = min((k for k in vals if np.isfinite(vals[k])), key=lambda k: vals[k])
    Q = laws[bl]; V = sections(raw, Q, x0, y0); P = np.nanmedian(V, (0, 1)); bg = 0.5 * (P[:3].mean() + P[-3:].mean()); d = np.clip(bg - P, 0, None); c = (d * U).sum() / max(d.sum(), 1e-6); E["width"] = float(np.sqrt(max((d * (U - c) ** 2).sum() / max(d.sum(), 1e-6), 0.1))); li = lambda v: np.clip((v - 14) / 241, 1e-4, None) ** (1 / 0.45); E["depth"] = float(1 - li(P[5:8].mean()) / li(bg)); yb = np.interp(q[0, 0], margin[:, 0], margin[:, 1]); E["root"] = float(np.clip(q[0, 1] - yb, -5, 80))
    # texture + sparkle: the still skin map (log), in-line pixels of every frame
    if tex is not None:
        a, b, r1 = [], [], []
        for i in range(0, len(Q), 2):
            p = Q[i]; xi, yi = (p[:, 0] - x0), (p[:, 1] - y0); f = lambda A: cv2.remap(A, xi.astype(np.float32)[None], yi.astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=np.nan)[0]; a.append(f(tex["hp"])); b.append(f(tex["hpf"][i])); m = f(spark["map"]); m2 = f(spark["obs"][i]); k = np.isfinite(m) & (m > 12); r1 += list(m2[k] / m[k])
        a, b = np.concatenate(a), np.concatenate(b); k = np.isfinite(a) & np.isfinite(b); E["texture"] = float((a[k] * b[k]).sum() / max((a[k] ** 2).sum(), 1e-6)) if k.sum() > 30 else np.nan; E["sparkle"] = float(np.median(r1)) if len(r1) >= 6 else np.nan; E["n_spark"] = len(r1)
    if s[1] is not None:                                      # pairing: is there a dark line where the caster must be seen?
        def pair(L, g): X = path_shadow(q, g, L, F[:1])[1]; Qc = np.stack([proj(X @ f["R"].T + f["t"]) for f in F]); v = sections(raw, Qc, x0, y0); p = np.nanmean(v, (0, 1)); return float((0.5 * (p[:2].mean() + p[-2:].mean()) - p[5:8].mean()) / 10) if np.isfinite(p).all() else np.nan
        E["pair"] = pair(LT_[s[2]], s[1]); wv = [pair(L, s[1]) for L in WR.values()]; E["pair_x"] = E["pair"] - np.nanmean(wv) if np.isfinite(wv).any() and np.isfinite(E["pair"]) else np.nan
    E["best"] = bl; E["light"] = s[2]; E["g"] = s[1]; E["h"] = l[1]; return E
