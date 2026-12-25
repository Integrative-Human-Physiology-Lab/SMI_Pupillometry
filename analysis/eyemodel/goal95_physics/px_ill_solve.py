"""ILLUMINATION FROM SHADOWS: which light, made only of non-negative sources, explains the darkening under lid and lashes, on held-out time blocks?
Dictionary: directions over the front hemisphere (spiral, ~7 deg apart, <= 85 deg from the camera direction) at infinity and at 36 mm from the
globe centre, + the refit LEDs, their mirror image, the other unit. Element d at receiver x in frame k: c_d(x) = max(0, n.l) / r^2 (norm. at the
globe centre), V_d = lid (contact line + anterior edge of the margin) x lash transmission. Iris receivers: light enters through the refracting
cornea. Lash transmission by a light-view optical-depth map (each strand's width x 0.61 absorbed, spread by a Gaussian = source size).
Model: r(x, k) = sum w c V / sum w c -> sum_d w_d c_d (V_d - r) = 0, sum w = 1, w >= 0, smooth over neighbours. Fit TRAIN blocks, score HELD-OUT."""
import os, sys, json, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo_v2")); import mc2_gpu; CPU = os.environ.get("PX_CPU") == "1"; None if CPU else mc2_gpu.acquire("goal95 physics: illumination from shadows")
import torch; from px_common import *
import px_lidtrack as LT; from scipy.optimize import nnls
dev = torch.device("cpu" if CPU else "cuda"); torch.set_grad_enabled(False); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); THICK = 1.36
def u_(v): return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-9)
def dictionary():
    f = -CAM.fwd; n = 700; k = np.arange(n) + .5; z = 1 - k / n * 1.0; ph = np.pi * (1 + 5 ** .5) * k; r = np.sqrt(1 - z ** 2); D = r[:, None] * np.cos(ph)[:, None] * CAM.rt + r[:, None] * np.sin(ph)[:, None] * CAM.up + z[:, None] * f; D = D[z > np.cos(np.radians(85))][::2]
    P = [(d * 1e4, "far") for d in D] + [(d * 36.0, "near") for d in D]; P += [(LED["T"], "LED T"), (LED["Nnear"], "LED N near"), (LED["Nfar"], "LED N far"), (np.array([-40.29, -2.38, -87.03]), "T mirror"), (np.array([-40.63, .62, -26.81]), "other unit N"), (np.array([-88.38, -2.48, -24.12]), "other unit T")]
    return np.array([p[0] for p in P]), [p[1] for p in P], D
def sph2(o, d, c, r): oc = o - c; b = (oc * d).sum(-1); q = b * b - ((oc * oc).sum(-1) - r * r); return -b + torch.sqrt(q.clamp(min=0))
def refr(d, n, eta): c = -(d * n).sum(-1, keepdim=True); k = 1 - eta * eta * (1 - c * c); return u_(eta * d + (eta * c - torch.sqrt(k.clamp(min=0))) * n), k[..., 0] > 0
def interp(x, xp, fp): i = torch.searchsorted(xp.contiguous(), x.contiguous()).clamp(1, len(xp) - 1); w = ((x - xp[i - 1]) / (xp[i] - xp[i - 1]).clamp(min=1e-6)).clamp(0, 1); return fp[i - 1] * (1 - w) + fp[i] * w
def ss(x): x = x.clamp(0, 1); return x * x * (3 - 2 * x)
def lid_line(p, ps):
    y = LT.curve(p, ps); k = np.isfinite(y); xs = LT.XS[k]; P, n, _ = eye_hit(rays(xs, y[k]), ps); g = np.isfinite(P).all(1); P, n = P[g], n[g]; A = P + THICK * n; o, o2 = np.argsort(P[:, 0]), np.argsort(A[:, 0]); return T(P[o]), T(A[o2])
SLIDE = os.environ.get("PX_SLIDE", "1") == "1"
def move(X, p, ps):
    if not SLIDE: return move_rot(X, p, ps)
    r0 = np.array([[P531.T[0] - 8.0, P531.T[1] + 5.0, P531.T[2] - 9.6]]); return X + move_rot(r0, p, ps) - r0      # the fringe slides with its root and keeps its direction (goal95/centreline motionfit_real.json)
def move_rot(X, p, ps):                                        # lash points of the f531 pose -> this frame (lid pose a, b about the globe centre)
    P = rot_lid(X, p[0], P531.T) - P531.T; b = np.radians(p[1]); return P @ np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]]) + ps.T
def visib(X, n, iris, ps, B, A, src, lash=None, sig=0.06, chunk=48):
    """receivers X (m, 3) -> c (m, D), V_lid, V_lash; src (D, 3)"""
    m = len(X); Tc, cc, ax = T(ps.T), T(ps.cc), T(ps.axis); C, V, VL = [], [], []
    for s in range(0, len(src), chunk):
        S = src[s:s + chunk][None]; d = S - X[:, None]; r = d.norm(dim=-1); w = d / r[..., None]; c = (n[:, None] * w).sum(-1).clamp(min=0) * (S.norm(dim=-1) / r) ** 2; E = X[:, None].expand(-1, S.shape[1], -1).clone(); ok = torch.ones(c.shape, dtype=torch.bool, device=dev)
        if iris.any():
            Xi, wi = X[iris][:, None], w[iris]; uu = wi.clone(); Ei = Xi
            for _ in range(5): t = sph2(Xi, uu, cc, COR_R); Ei = Xi + t[..., None] * uu; nn = u_(Ei - cc); wo, g = refr(uu, -nn, N_EYE); uu = u_(uu + (wi - wo) / N_EYE)
            rho = torch.linalg.cross(Ei - cc, ax.expand_as(Ei)).norm(dim=-1); E[iris] = Ei; ok[iris] = g & (rho < 6.05)
        ctr = torch.where(iris[:, None, None], cc, Tc); R1 = torch.where(iris, COR_R, SCL_R)[:, None] + THICK; v1 = ss((interp(E[..., 0], B[:, 0], B[:, 1]) - E[..., 1] + .06) / .12); oc = E - ctr; b = (oc * w).sum(-1); Qp = E + (-b + torch.sqrt((b * b - (oc * oc).sum(-1) + R1 ** 2).clamp(min=0)))[..., None] * w; v2 = ss((interp(Qp[..., 0], A[:, 0], A[:, 1]) - Qp[..., 1] + .15) / .3)
        C.append(c * 1.0); V.append(v1 * v2 * ok); vl = torch.ones_like(c)
        if lash is not None:
            P_, tau = lash; N_ = 320
            La = S[0]; ax_ = u_(Tc - La); e1 = u_(torch.linalg.cross(ax_, T([0., 1., 0.]).expand_as(ax_))); e2 = torch.linalg.cross(ax_, e1); D0 = (Tc - La).norm(dim=-1); J = len(La); ce = 24.0 / N_      # light views, all at once
            def pj(Z): v = Z - La[:, None]; return torch.stack([(v * e1[:, None]).sum(-1), (v * e2[:, None]).sum(-1)], -1) * (D0[:, None] / (v * ax_[:, None]).sum(-1))[..., None]
            gi = (pj(P_[None]) + 12) / ce; i0 = gi.floor().long(); f = gi - i0; Mx = torch.zeros(J * N_ * N_, device=dev); of = torch.arange(J, device=dev)[:, None] * N_ * N_
            for dx in (0, 1):
                for dy in (0, 1): Mx.index_add_(0, (of + (i0[..., 1] + dy).clamp(0, N_ - 1) * N_ + (i0[..., 0] + dx).clamp(0, N_ - 1)).reshape(-1), (tau[None] * (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1])).reshape(-1) / ce ** 2)
            sg = sig / ce; rr = int(3 * sg) + 1; xk = torch.arange(-rr, rr + 1, device=dev, dtype=torch.float32); kr = torch.exp(-.5 * (xk / sg) ** 2); kr = kr / kr.sum(); M2 = torch.nn.functional.conv2d(torch.nn.functional.conv2d(Mx.view(J, 1, N_, N_), kr.view(1, 1, 1, -1), padding=(0, rr)), kr.view(1, 1, -1, 1), padding=(rr, 0)); vl = torch.exp(-torch.nn.functional.grid_sample(M2, (pj(E.transpose(0, 1)) / 12)[:, None], align_corners=True, mode="bilinear")[:, 0, 0]).T
        VL.append(vl)
    return torch.cat(C, 1), torch.cat(V, 1), torch.cat(VL, 1)
def lash_points(P3, w, rho=.61, n=60):
    """strands (N, K, 3), width (N, K) mm -> points and their optical depth x area: tau * dA = rho w ds"""
    t = np.linspace(0, P3.shape[1] - 1, n); i = np.minimum(t.astype(int), P3.shape[1] - 2); f = (t - i)[None, :, None]; P = P3[:, i] * (1 - f) + P3[:, i + 1] * f; W_ = w[:, i] * (1 - f[..., 0]) + w[:, i + 1] * f[..., 0]; ds = np.linalg.norm(np.gradient(P, axis=1), axis=-1); return P.reshape(-1, 3), (rho * W_ * ds).ravel()
def build(z, src, P3=None, w=None, dset=None, sub=1, rng=None):
    """normal matrices per frame: rows c V, c; -> list per frame of (cV_lid, cV_both, c) on receivers"""
    out = []; meta = z["meta"]
    lp = lash_points(P3, w) if P3 is not None else None
    for f in range(len(meta)):
        k = np.where(z["fr"] == f)[0]
        if len(k) == 0: continue
        ps = Pose(*meta[f, 4:8]); B, A = lid_line(meta[f, 1:4], ps); la = (T(move(lp[0], meta[f, 1:4], ps)), T(lp[1])) if lp is not None else None; iris = torch.as_tensor(z["reg"][k] == 2, device=dev); c, v, vl = visib(T(z["X"][k]), T(z["n"][k]), iris, ps, B, A, src, la); out.append((k, c.cpu(), v.cpu(), vl.cpu())); mc2_gpu.between() if f % 20 == 0 else None
    return out
def solve(BL, z, use, tr, mode, lam=3e-3, cols=None, nb=None):
    """NNLS of sum w c (V - r) = 0 + smoothness, sum w = 1"""
    D = BL[0][1].shape[1]; cols = np.arange(D) if cols is None else cols; AtA = np.zeros((len(cols),) * 2); n = 0
    for k, c, v, vl in BL:
        g = use[k] & (tr[k] == 1)
        if not g.any(): continue
        V = v if mode == "lid" else (vl if mode == "lash" else v * vl); w = z["wt"][k][g]; A = (c[g][:, cols] * (V[g][:, cols] - T(z["r"][k][g]).cpu()[:, None])).numpy() * w[:, None]; AtA += A.T @ A; n += (w ** 2).sum()
    AtA /= n; s = np.trace(AtA) / len(cols); M = AtA + lam * s * (np.eye(len(cols)) * .1 + (nb[np.ix_(cols, cols)] if nb is not None else 0)); M += 1e3 * s * np.ones_like(M); L_ = np.linalg.cholesky(M + 1e-9 * s * np.eye(len(M))); b = np.linalg.solve(L_, 1e3 * s * np.ones(len(M))); x, _ = nnls(L_.T, b, maxiter=20 * len(M)); w = np.zeros(D); w[cols] = x / x.sum(); return w
def predict(BL, w, mode, n):
    p = np.full(n, np.nan); W_ = torch.as_tensor(w, dtype=torch.float32)
    for k, c, v, vl in BL: c, v, vl = c.float(), v.float(), vl.float(); V = v if mode == "lid" else (vl if mode == "lash" else v * vl); p[k] = ((c * V) @ W_ / (c @ W_).clamp(min=1e-9)).numpy()
    return p

def fit_light(BL, z, use, tr, mode, cols, nb=None, lam=1e-2, its=700, uniform=None, w0=None):
    """direct fit of the RATIO: r_hat = sum w c V / sum w c, w = softmax; loss = region-balanced squared error + lam x roughness of w (share units)"""
    g_ = use & (tr == 1); C, V, r, wt = [], [], [], []
    for k, c, v, vl in BL:
        g = np.nonzero(g_[k])[0]
        if len(g): V_ = v if mode == "lid" else (vl if mode == "lash" else v * vl); C.append(c[g][:, cols]); V.append(V_[g][:, cols]); r.append(z["r"][k][g]); wt.append(z["wt"][k][g])
    C, V = torch.cat(C).to(dev).float(), torch.cat(V).to(dev).float(); V = C * V; r = T(np.concatenate(r)); wt = T(np.concatenate(wt)) ** 2; wt = wt / wt.sum(); N_ = None if nb is None else T(nb[np.ix_(cols, cols)])
    with torch.enable_grad():
        th = torch.zeros(len(cols), device=dev, requires_grad=True); op = torch.optim.Adam([th], lr=.05); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, its, 1e-3)
        for _ in range(its): op.zero_grad(); w = torch.softmax(th, 0); p = (V @ w) / (C @ w).clamp(min=1e-6); l = (wt * (p - r) ** 2).sum() + (0 if N_ is None else lam * len(cols) * (w @ (N_ @ w))); l.backward(); op.step(); sc.step()
    out = np.zeros(BL[0][1].shape[1]); out[cols] = w.detach().cpu().numpy(); return out
