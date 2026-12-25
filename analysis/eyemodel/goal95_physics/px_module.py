"""PHYSICS LAYER MODULE (step 5) - what other jobs import. Two parts.

1  PhysLayer: the lash-free picture as geometry x light, for any open-eye pose:
     lay = PhysLayer.f531()                 cached; or PhysLayer(pose, xs, ys, pupil) with a lid contact line (rows ys at columns xs)
     lay.role      0 lid, 1 sclera, 2 iris, 3 pupil (refracted), full picture, uint8
     lay.logE      log of the light that passes the lid (solved broad light, data/ill_light.npz), 0 = unshadowed; float32, full picture
     Background(lay, x0, y0, w, h)          torch module: exp(smooth log-gain per role, knots 96 px) x E, role edges blurred by the camera PSF.
                                            The gain cannot form a lash (96 px) and cannot form an edge except at a role boundary, whose place is fixed.
   Model: L(q) = Background(q) x T_lash(q) x T_shadow(q) + l_lash (1 - T_lash); grey = 14 + 241 L^0.45
2  PatchShadowLoss: OPTIONAL constraint from the nice shadow (off by default, see HANDOFF.md for its status): 1 - correlation between the shadow the
   strands cast from light L and the observed darkening in the patch, over FIT lid openings; .heldout(P, w, rho) scores the reserved ones.
Notation: strands P (N, K, 3) goggle mm at the f531 lid pose, w (N, K) full width mm, rho (N, K) opacity."""
import os; os.environ.setdefault("PX_CPU", "1")
from px_common import *
import torch, torch.nn.functional as Fn
KNOT = 96
class PhysLayer:
    def __init__(s, ps, xs, ys, pupil=None, step=4, y1=760, lid_only=True):
        import px_ill_solve as IS, px_layer as PL
        il = np.load(DAT + "ill_light.npz", allow_pickle=True); w = il["w_lid"]; k = np.argsort(-w)[:220]; src, w = il["src"][k], w[k] / w[k].sum(); x, y = np.meshgrid(np.arange(0, W, step, float), np.arange(0, y1, step, float)); d = rays(x, y); Xi, _ = iris_hit(d, ps); P, n, cor = eye_hit(d, ps); iris = np.isfinite(Xi[..., 0]) & (np.linalg.norm(Xi - ps.ic, axis=-1) < LIM_R); yb = np.interp(x[0], xs, ys)[None]; eye = np.isfinite(P[..., 0]) & (y >= yb - 2)
        Pp, nn, _ = eye_hit(rays(xs, ys), ps); g = np.isfinite(Pp).all(1); B = Pp[g]; A = (Pp + 1.36 * nn)[g]; T = IS.T; X = np.where(iris[..., None], Xi, P)[eye]; N_ = np.where(iris[..., None], ps.axis, n)[eye]; E = np.zeros(x.shape, np.float32); out = []
        for q in np.array_split(np.arange(len(X)), max(1, len(X) // 6000)): c, v, _ = IS.visib(T(X[q]), T(N_[q]), torch.as_tensor(iris[eye][q]), ps, T(B[np.argsort(B[:, 0])]), T(A[np.argsort(A[:, 0])]), T(src)); wt = T(w); out.append((((c * v) @ wt) / (c @ wt).clamp(min=1e-9)).numpy())
        E[eye] = np.log(np.clip(np.concatenate(out), .03, 1)); s.logE = cv2.resize(E, (x.shape[1] * step, x.shape[0] * step), interpolation=cv2.INTER_LINEAR)[:y1, :W]
        xf, yf = np.meshgrid(np.arange(W, dtype=float), np.arange(y1, dtype=float)); Xf, _ = iris_hit(rays(xf, yf), ps); q = Xf - ps.ic; rho = np.linalg.norm(q, axis=-1); role = np.where(np.isfinite(rho) & (rho < LIM_R), 2, 1)
        if pupil is not None: cc, r = pupil; role[np.hypot(q @ ps.eu - cc[0], q @ ps.ev - cc[1]) < r] = 3
        role[yf < np.interp(np.arange(W), xs, ys)[None]] = 0; s.role = role.astype(np.uint8); s.logE[role == 0] = 0; s.xs, s.ys = xs, ys
    @staticmethod
    def f531():
        fn = DAT + "phys_f531.npz"
        if os.path.exists(fn): z = np.load(fn); s = PhysLayer.__new__(PhysLayer); s.role, s.logE, s.xs, s.ys = z["role"], z["logE"], z["xs"], z["ys"]; return s
        import px_lidtrack as LT; z = np.load(DAT + "pupil531.npz"); xs = np.arange(0, W, 6); ys = np.interp(xs, LT.XS, LT.Y0); b = (LT.Y0[3] - LT.Y0[0]) / 24, (LT.Y0[-1] - LT.Y0[-4]) / 24; ys = np.where(xs < LT.XS[0], LT.Y0[0] + (xs - LT.XS[0]) * b[0], np.where(xs > LT.XS[-1], LT.Y0[-1] + (xs - LT.XS[-1]) * b[1], ys)); s = PhysLayer(P531, xs, ys, (z["cc"], float(z["r"]))); np.savez_compressed(fn, role=s.role, logE=s.logE, xs=xs, ys=ys); return s
class Background(torch.nn.Module):
    def __init__(s, lay, x0, y0, w, h, obs_lin=None, mask=None, psf=1.6, device="cpu", lid_shadow=False):
        super().__init__(); sl = np.s_[y0:y0 + h, x0:x0 + w]; r = lay.role[sl]; k = cv2.getGaussianKernel(11, psf); m = np.stack([cv2.sepFilter2D((r == i).astype(np.float32), -1, k, k) for i in range(4)]); t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device); s.m = t(m / np.maximum(m.sum(0), 1e-6)); s.E = t(np.exp(lay.logE[sl])); s.h, s.w = h, w; g0 = torch.zeros(4, 1, int(h / KNOT) + 4, int(w / KNOT) + 4, device=device)
        if obs_lin is not None:
            for i in range(4): q = (r == i) & (np.ones_like(r, bool) if mask is None else mask > 0); g0[i] = float(np.log(np.median((obs_lin / (np.exp(lay.logE[sl]) if lid_shadow else 1))[q]))) if q.sum() > 50 else -6.0
        s.g = torch.nn.Parameter(g0); s.lid = lid_shadow; s.beta = torch.nn.Parameter(torch.full((1,), 1.0 if lid_shadow else 0.0, device=device), requires_grad=lid_shadow)       # beta: strength of the lid shadow (1 = as solved)
    def forward(s): f = Fn.interpolate(s.g, size=(int((s.g.shape[2] - 1) * KNOT), int((s.g.shape[3] - 1) * KNOT)), mode="bicubic", align_corners=True)[:, 0, KNOT:KNOT + s.h, KNOT:KNOT + s.w]; return (s.m * torch.exp(f) * torch.where(torch.arange(4, device=f.device)[:, None, None] > 0, s.E ** s.beta, torch.ones_like(s.E))).sum(0)
    def penalty(s): g = s.g[:, 0]; return 5 * (((g[:, :, 2:] - 2 * g[:, :, 1:-1] + g[:, :, :-2]) ** 2).sum() + ((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum()) + (20 * ((s.beta - 1) ** 2).sum() if s.lid else 0)
