"""LASH SHADOWS on the eye surface (torch, differentiable, any device). A strand (centre line P (N, K, 3) goggle mm, full width w (N,) or
(N, K) mm, opacity rho (N,) or (N, K) = 1 - transmission) and a point light L (3,) with emitter radius rl (mm):
  shadow curve  every centre-line point projected from L onto the eye (sclera sphere r 12 about T; cornea sphere r 7.89 inside the limbus)
                -> picture px through the camera (the receiver is seen directly on the sclera)
  width         the caster's width magnified by |L S| / |L P| ; penumbra sigma = rl / 2 x |P S| / |L P| (mm on the receiver); both in px by
                the local scale F / z and the foreshortening of the receiver ACROSS the shadow
  darkness      rho x (box of the width convolved with a Gaussian: penumbra + camera blur sig_cam px); lashes multiply
Notation: S = receiver point; t = distance along the light ray; all picture px as mc2_scene."""
import math, torch
T0 = (0.4464, -0.5347, 0.0)
def _u(v): return v / (v.norm(dim=-1, keepdim=True) + 1e-9)
class Eye:
    def __init__(s, cam, T=T0, axis=(0, 0, -1.0), device="cpu"):
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device); s.C, s.fw, s.rt, s.up, s.F = t(cam.pos), t(cam.fwd), t(cam.rt), t(cam.up), float(cam.F); s.T = t(T); s.ax = t(axis); s.cc = s.T + 5.96 * s.ax; s.W, s.H = 1451, 1080
    def proj(s, P):
        v = P - s.C; z = v @ s.fw; return torch.stack([s.W - 1 - s.W / 2 - s.F * (v @ s.rt) / z, s.H / 2 - s.F * (v @ s.up) / z], -1), z
    def hit(s, o, d):
        def sp(c, r):
            oc = o - c; b = (oc * d).sum(-1); q = b * b - ((oc * oc).sum(-1) - r * r); return torch.where(q > 0, -b - torch.sqrt(q.clamp(min=1e-9)), torch.full_like(b, float("nan")))
        ts, tc = sp(s.T, 12.0), sp(s.cc, 7.89); Pc = o + tc[..., None] * d; v = Pc - s.cc; h = v @ s.ax; rho = torch.sqrt(((v * v).sum(-1) - h * h).clamp(min=0)); cor = torch.isfinite(tc) & (h > 0) & (rho < 6.0) & ~(ts < tc); t = torch.where(cor, tc, ts); return t, cor
def shadow_curve(P, L, eye):
    """-> px (N, K, 2) of the shadow of every centre-line point, valid flag, magnification |LS| / |LP|, gap |PS| mm, mm -> px scale"""
    d = _u(P - L); lp = (P - L).norm(dim=-1); t, cor = eye.hit(L, d); S = L + torch.nan_to_num(t)[..., None] * d; n = _u(S - torch.where(cor[..., None], eye.cc, eye.T)); ok = torch.isfinite(t) & (t > lp) & ((n * -d).sum(-1) > 0.05); q, z = eye.proj(S)
    ok &= (n * _u(eye.C - S)).sum(-1) > 0.05; return q, ok, t / lp, t - lp, eye.F / z, cor
def curve_T(q, ok, half, sig, rho, grid):
    """transmission (n_px) at picture points grid (n, 2) of strands whose shadow polylines are q (N, K, 2); half, sig, rho (N, K)"""
    logT = torch.zeros(len(grid), device=q.device, dtype=q.dtype); rt2 = math.sqrt(2)
    for k in range(q.shape[0]):
        a, b = q[k, :-1], q[k, 1:]; use = ok[k, :-1] & ok[k, 1:] & ((b - a).norm(dim=-1) < 80)
        if not bool(use.any()): continue
        a, b = a[use], b[use]; m = 4 * torch.nan_to_num(sig[k]).max().detach() + torch.nan_to_num(half[k]).max().detach() + 2; lo, hi = torch.minimum(a, b).min(0).values - m, torch.maximum(a, b).max(0).values + m; i = torch.nonzero((grid > lo).all(1) & (grid < hi).all(1))[:, 0]
        if len(i) == 0: continue
        g = grid[i][:, None]; ab = b - a; u = (((g - a) * ab).sum(-1) / ((ab * ab).sum(-1) + 1e-9)).clamp(0, 1); dist = (g - a - u[..., None] * ab).norm(dim=-1)
        f = lambda v: v[k, :-1][use] * (1 - u) + v[k, 1:][use] * u; h, s, r = f(half), f(sig), f(rho); o = r * 0.5 * (torch.erf((dist + h) / (rt2 * s)) - torch.erf((dist - h) / (rt2 * s))); logT = logT.index_add(0, i, torch.log1p(-o.max(1).values.clamp(max=0.98)))
    return torch.exp(logT)
def shadow_T(P, w, rho, L, eye, grid, rl=0.75, sig_cam=2.0, sclera_only=True):
    N, K = P.shape[:2]; w = w if w.dim() == 2 else w[:, None].expand(N, K); rho = rho if rho.dim() == 2 else rho[:, None].expand(N, K)
    q, ok, mag, gap, sc, cor = shadow_curve(P, L, eye); ok = ok & ~cor if sclera_only else ok; lp = (P - L).norm(dim=-1)
    return curve_T(q, ok, 0.5 * w * mag * sc, torch.sqrt((rl / 2 * gap / lp * sc) ** 2 + sig_cam ** 2), rho, grid), q, ok
