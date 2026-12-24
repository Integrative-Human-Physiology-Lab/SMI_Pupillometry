"""Forward model + likelihood for the Monte Carlo lash reconstruction (repo .venv, PyTorch, GPU).

Image formation per view v (one video frame), at HALF resolution (2x2 mean of the picture: 726 x 540; half px j covers full px 2j, 2j+1):
  every lash = a tapered dark tube along its 3D polyline (mc_geom.lash_curves), moved by the view's lid pose
      P -> rot_x(P, a_r) + (dx, dy, dz)                      rigid lid pose relative to f531 (fullrec: rotation + slide)
        -> rot_x(., c0 + c1 u + c2 u^2)                       per-frame angle profile along the lid, u = (column - cx) / 400 px
     and projected with the view's camera (geom_bn, eye translation);
  exposure: the profile is integrated over the exposure (sub-steps tau in t +- e/2, e ~ 0.35 frame; blur_model), alpha averaged;
  blur per vertex: thin-lens defocus of its depth (s 70 mm, D 4.49 mm, sigma = c/4) + camera sigma0 1.7 px (blur_model);
  coverage alpha(d) = rho * 1/2 [erf((w/2 - d)/(sqrt2 sig)) + erf((w/2 + d)/(sqrt2 sig))] : a box profile of the projected width w
     convolved with the Gaussian, d = distance to the centre line, max over the lash's segments;
  composite: T = prod_i (1 - alpha_i) (order-free: all hairs share one radiance), L = B T + l_lash (1 - T), grey = 14 + 241 L^0.45.
  B = the MEASURED lash-free background of the view (linear light; mc_views: grey closing of the frame, smoothed).
The per-view log-transmission maps S_v = sum_i log(1 - alpha_i) are kept on the GPU and updated incrementally by every move.
Likelihood: robust pseudo-Huber on the grey residual (sigma_n grey), times a composite-likelihood scale (1 / correlation area)."""
import math, numpy as np, torch, torch.nn.functional as Fn
import mc_geom as MG
dev = MG.dev; T64 = MG.T64
H2, W2 = MG.HPIC // 2, (MG.WPIC + 1) // 2
PAD = 160                                     # S maps are padded so that every patch fits; padding is masked out
PMAX = 320                                    # max patch side (half px)

class ViewSet:
    def __init__(s, views, sigma_n=3.0, ll_scale=1.0, l_lash_grey=22.0):
        """views: list of dicts (mc_views.load_view): obs (H2, W2) grey, bg (H2, W2) linear, mask (H2, W2) 0/1, eyeT (3), rig (4),
        prof (S, 3), sw (S), cx (full px)"""
        s.names = [v["name"] for v in views]; V = s.V = len(views); s.meta = views
        Hp, Wp = H2 + 2 * PAD, W2 + 2 * PAD; s.Hp, s.Wp = Hp, Wp
        s.obs = torch.zeros(V, Hp, Wp, device=dev); s.B = torch.ones(V, Hp, Wp, device=dev) * 0.5; s.mask = torch.zeros(V, Hp, Wp, device=dev)
        for i, v in enumerate(views):
            s.obs[i, PAD:PAD + H2, PAD:PAD + W2] = T64(v["obs"]); s.B[i, PAD:PAD + H2, PAD:PAD + W2] = T64(v["bg"]); s.mask[i, PAD:PAD + H2, PAD:PAD + W2] = T64(v["mask"]) * float(v.get("weight", 1.0))
        s.C = torch.stack([T64(MG.G.C_REF - np.asarray(v["eyeT"], float)) for v in views])
        s.Fw, s.Up, s.Rt = T64(MG.G.Fw), T64(MG.G.Up), T64(MG.G.Rt)
        Smax = max(len(v["sw"]) for v in views); s.Smax = Smax
        s.rig = torch.stack([T64(np.r_[np.asarray(v["rig"], float), np.zeros(6 - len(v["rig"]))]) for v in views])   # (V, 6) a_r, dx, dy, dz, yaw, roll
        s.prof = torch.zeros(V, Smax, 3, device=dev); s.sw = torch.zeros(V, Smax, device=dev)
        for i, v in enumerate(views):
            S = len(v["sw"]); s.prof[i, :S] = T64(v["prof"]); s.sw[i, :S] = T64(v["sw"]); s.prof[i, S:] = s.prof[i, S - 1]
        s.cx = T64([v["cx"] for v in views])
        s.S = torch.zeros(V, Hp, Wp, device=dev)                                                 # log transmission
        s._cpu = None
        s.sigma_n, s.ll_scale = sigma_n, ll_scale; s.l_lash = float(MG.dec(l_lash_grey))
    # ------------------------------------------------------------------------------------------------ geometry per view
    def proj(s, P):
        """P (..., V, 3) -> full picture px (..., V, 2), axial depth"""
        v = P - s.C; z = (v * s.Fw).sum(-1); sx = MG.WPIC / 2 + MG.F_PX * (v * s.Rt).sum(-1) / z; sy = MG.HPIC / 2 + MG.F_PX * (v * s.Up).sum(-1) / z
        return torch.stack([MG.WPIC - 1 - sx, MG.HPIC - sy], -1), z
    def cpu_geo(s):
        """CPU copies of the pose tensors (single-lash geometry is faster on the CPU than with GPU launches); call after pose edits"""
        s._cpu = dict(C=s.C.cpu(), rig=s.rig.cpu(), prof=s.prof.cpu(), cx=s.cx.cpu(), Fw=s.Fw.cpu(), Up=s.Up.cpu(), Rt=s.Rt.cpu(), sw=s.sw.cpu())
    def transform(s, P, rig=None, prof=None, vidx=None):
        """P (N, K, 3) lid-frame points -> half-res px q (N, V, S, K, 2), width scale (px per mm, half res) and blur sigma (half px).
        Runs on P's device (CPU copies of the poses for CPU P)."""
        if P.device.type == "cpu" and dev.type != "cpu":
            if s._cpu is None: s.cpu_geo()
            g = s._cpu; Cg, Fw, Up, Rt, rig0, prof0, cx0 = g["C"], g["Fw"], g["Up"], g["Rt"], g["rig"], g["prof"], g["cx"]
        else: Cg, Fw, Up, Rt, rig0, prof0, cx0 = s.C, s.Fw, s.Up, s.Rt, s.rig, s.prof, s.cx
        rig = rig0 if rig is None else rig; prof = prof0 if prof is None else prof
        C = Cg if vidx is None else Cg[vidx]; cx = cx0 if vidx is None else cx0[vidx]
        if vidx is not None: rig, prof = rig[vidx], prof[vidx]
        P1 = MG.rot_z(MG.rot_y(MG.rot_x(P[:, None], rig[None, :, None, 0]), rig[None, :, None, 4]), rig[None, :, None, 5]) + rig[None, :, None, 1:4]   # (N, V, K, 3)
        v = P1 - C[None, :, None]; z = (v * Fw).sum(-1); sx = MG.WPIC / 2 + MG.F_PX * (v * Rt).sum(-1) / z
        col = MG.WPIC - 1 - sx + MG.OFF; u = (col - cx[None, :, None]) / 400.0                     # (N, V, K)
        ang = prof[None, :, :, 0, None] + prof[None, :, :, 1, None] * u[:, :, None] + prof[None, :, :, 2, None] * u[:, :, None] ** 2   # (N, V, S, K)
        P2 = MG.rot_x(P1[:, :, None], ang)                                                       # (N, V, S, K, 3)
        v = P2 - C[None, :, None, None]; z = (v * Fw).sum(-1)
        sx = MG.WPIC / 2 + MG.F_PX * (v * Rt).sum(-1) / z; sy = MG.HPIC / 2 + MG.F_PX * (v * Up).sum(-1) / z
        q = torch.stack([(MG.WPIC - 1 - sx - 0.5) / 2, (MG.HPIC - sy - 0.5) / 2], -1)
        pxmm = MG.F_PX / z / 2; sig = torch.sqrt(MG.defocus_sigma(z) ** 2 + MG.SIG0 ** 2) / 2
        return q, pxmm, sig
    # ------------------------------------------------------------------------------------------------ rasterisation
    def geom(s, RL, M, vidx=None):
        P, wv = MG.lash_curves(RL, M); q, pxmm, sig = s.transform(P, vidx=vidx)
        w = wv[:, None, None] * pxmm                                                              # projected width (half px)
        return q, w, sig, M[:, 7]
    def geom_poly(s, P, wv, rho, vidx=None):
        """arbitrary 3D polylines P (N, K, 3) (e.g. the detector strands), widths wv (N, K) mm, darkness rho (N)"""
        q, pxmm, sig = s.transform(P, vidx=vidx); return q, wv[:, None, None] * pxmm, sig, rho
    def rebuild_geom(s, g, chunk=1):
        s.S.zero_(); N = g[0].shape[0]
        for i in range(0, N, chunk):
            gn = tuple(x[i:i + chunk] for x in g); org, Ph, Pw = s.union_patch([gn]); idx = s.patch_index(org, Ph, Pw)
            s.S.view(-1).index_add_(0, idx.reshape(-1), torch.log1p(-s.alpha_patch(gn, org, Ph, Pw)).sum(0).reshape(-1))
    def boxes(s, g):
        """per (lash, view) integer box (x0, y0, x1, y1) in padded half px covering the lash over the exposure"""
        q, w, sig, _ = g; r = (w / 2 + 3 * sig).amax((2, 3))[..., None]
        lo = (q.amin((2, 3)) - r).floor() + PAD; hi = (q.amax((2, 3)) + r).ceil() + PAD
        lo = lo.clamp(0, None); hi = torch.minimum(hi, torch.tensor([s.Wp - 1.0, s.Hp - 1.0], device=q.device))
        return lo, hi
    def alpha_patch(s, g, org, Ph, Pw, vidx=None, max_elems=40_000_000):
        """alpha (N, V, Ph, Pw) of each lash on the patch grid with origin org (V, 2) (padded half px x0, y0); views processed in chunks
        so that the per-segment distance tensors stay below max_elems elements (GPU memory)"""
        N, V, S_, K = g[0].shape[:4]
        per_view = N * Ph * Pw * (K - 1)
        if vidx is None and per_view * V > max_elems and V > 1:
            step = max(1, max_elems // per_view); out = []
            for v0 in range(0, V, step):
                sl = slice(v0, min(V, v0 + step)); gv = tuple(x[:, sl] if x.dim() > 1 else x for x in g)
                out.append(s.alpha_patch(gv, org[sl], Ph, Pw, vidx=torch.arange(sl.start, sl.stop, device=dev), max_elems=max_elems))
            return torch.cat(out, 1)
        return s._alpha_patch(g, org, Ph, Pw, vidx)
    def _alpha_patch(s, g, org, Ph, Pw, vidx=None):
        q, w, sig, rho = (x.to(dev, non_blocking=True) for x in g); org = org.to(dev); N, V, S, K, _ = q.shape
        sw = s.sw if vidx is None else s.sw[vidx]
        gx = org[:, 0, None] + torch.arange(Pw, device=dev)[None] - PAD; gy = org[:, 1, None] + torch.arange(Ph, device=dev)[None] - PAD   # unpadded half px
        A = torch.zeros(N, V, Ph, Pw, device=dev)
        for j in range(S):
            sel = torch.nonzero(sw[:, j] > 0)[:, 0]
            if len(sel) == 0: continue
            full = len(sel) == V
            qj = q[:, :, j] if full else q[:, sel, j]; wj = w[:, :, j] if full else w[:, sel, j]; sj = sig[:, :, j] if full else sig[:, sel, j]
            gxs = gx if full else gx[sel]; gys = gy if full else gy[sel]
            a = qj[:, :, :-1]; b = qj[:, :, 1:]; ab = b - a; L2 = (ab ** 2).sum(-1).clamp(min=1e-6)                    # (N, v, K-1)
            px = gxs[None, :, None, :, None]; py = gys[None, :, :, None, None]
            ax, ay = a[..., 0][:, :, None, None], a[..., 1][:, :, None, None]; bx, by = ab[..., 0][:, :, None, None], ab[..., 1][:, :, None, None]
            t = (((px - ax) * bx + (py - ay) * by) / L2[:, :, None, None]).clamp(0, 1)
            d = torch.sqrt((px - ax - t * bx) ** 2 + (py - ay - t * by) ** 2 + 1e-6)
            wm = wj[:, :, :-1][:, :, None, None]; wn = wj[:, :, 1:][:, :, None, None]; ww = wm + (wn - wm) * t
            sm = sj[:, :, :-1][:, :, None, None]; sn = sj[:, :, 1:][:, :, None, None]; ss = (sm + (sn - sm) * t) * math.sqrt(2)
            al = (0.5 * (torch.erf((ww / 2 - d) / ss) + torch.erf((ww / 2 + d) / ss))).amax(-1)
            swj = sw[sel, j] if not full else sw[:, j]
            if full: A = A + swj[None, :, None, None] * al
            else: A[:, sel] = A[:, sel] + swj[None, :, None, None] * al
        return (A * rho[:, None, None, None]).clamp(0, 0.995)
    def patch_index(s, org, Ph, Pw):
        """flat indices (V, Ph, Pw) into the padded (V, Hp, Wp) maps"""
        org = org.to(dev); V = org.shape[0]; oy = org[:, 1].long(); ox = org[:, 0].long()
        iy = (oy[:, None] + torch.arange(Ph, device=dev)[None]).clamp(0, s.Hp - 1); ix = (ox[:, None] + torch.arange(Pw, device=dev)[None]).clamp(0, s.Wp - 1)
        return (torch.arange(V, device=dev)[:, None, None] * (s.Hp * s.Wp) + iy[:, :, None] * s.Wp + ix[:, None, :])
    # ------------------------------------------------------------------------------------------------ likelihood
    def pix_ll(s, Sv, B, obs, m):
        T = torch.exp(Sv); pred = MG.enc(B * T + s.l_lash * (1 - T)); r = (pred - obs) / s.sigma_n
        return -(torch.sqrt(1 + r * r) - 1) * m
    def union_patch(s, gs):
        """common patch (origin (V, 2), Ph, Pw) covering every lash in the geoms gs, per view"""
        lo = None
        for g in gs:
            if g is None: continue
            l, h = s.boxes(g); l, h = l.amin(0), h.amax(0)
            lo, hi = (l, h) if lo is None else (torch.minimum(lo, l), torch.maximum(hi, h))
        size = (hi - lo + 1).clamp(1, PMAX); Pw, Ph = int(size[:, 0].max()), int(size[:, 1].max())
        return lo, Ph, Pw
    def delta(s, g_old, g_new):
        """log-likelihood change (scaled) of removing the lashes g_old and adding g_new; returns delta, and the state to commit"""
        org, Ph, Pw = s.union_patch([g_old, g_new]); idx = s.patch_index(org, Ph, Pw)
        S0 = s.S.view(-1)[idx]; dS = torch.zeros_like(S0)
        if g_old is not None: dS = dS - torch.log1p(-s.alpha_patch(g_old, org, Ph, Pw)).sum(0)
        if g_new is not None: dS = dS + torch.log1p(-s.alpha_patch(g_new, org, Ph, Pw)).sum(0)
        B = s.B.view(-1)[idx]; obs = s.obs.view(-1)[idx]; m = s.mask.view(-1)[idx]
        d = (s.pix_ll(S0 + dS, B, obs, m) - s.pix_ll(S0, B, obs, m)).sum() * s.ll_scale
        return float(d), (idx, dS)
    def commit(s, st):
        idx, dS = st; s.S.view(-1).index_add_(0, idx.reshape(-1), dS.reshape(-1))
    def rebuild(s, RL, M, chunk=1):
        """S maps from scratch for marks M (N, 8)"""
        if len(M) == 0: s.S.zero_(); return
        s.rebuild_geom(s.geom(RL, M), chunk)
    def total_ll(s, per_view=False):
        ll = s.pix_ll(s.S, s.B, s.obs, s.mask).sum((1, 2)) * s.ll_scale
        return ll if per_view else float(ll.sum())
    def predict(s, v):
        """predicted grey image of view v (H2, W2), numpy"""
        T = torch.exp(s.S[v, PAD:PAD + H2, PAD:PAD + W2]); return MG.enc(s.B[v, PAD:PAD + H2, PAD:PAD + W2] * T + s.l_lash * (1 - T)).cpu().numpy()
    def alpha_full(s, RL, M, v):
        """composite opacity 1 - T of marks M in view v alone (H2, W2) numpy (for figures)"""
        S0 = s.S.clone(); s.rebuild(RL, M); a = 1 - torch.exp(s.S[v, PAD:PAD + H2, PAD:PAD + W2]).cpu().numpy(); s.S = S0; return a
