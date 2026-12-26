"""Closed-state STRAND model fitted jointly to the closed train frames. Upper hanging lashes (3D, root on the lid shell, own closed shapes, carried by the lid pose)
+ lower lashes (own strands, camera-fixed) + a background that cannot hold a lash (camera-fixed 48-px nodes; a lid-fixed margin profile: 6 px across, 80 px along).
Rasteriser: Gaussian Haircut's compiled CUDA rasteriser (strand = chain of Gaussians along a spline; Zakharov 2024 / GaussianHair, Luo 2024). Births by analysis-by-
synthesis: ridges of the canonical residual of each layer (3DGS-style densification), traced along the ridge field; deaths by opacity and by held-in benefit.
usage: cs_strands.py TAG K ROUNDS ITS ; env INIT_T = template npz (motion init), NOLASH=1 (control), TEX=0/1 (final low-capacity residual texture), BRIGHT=1"""
from cs_core import *
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code")
NC, NS = 7, 20
PHYS = os.environ.get("PHYS") == "1"; UNSC = 0.0 if CROP else 0.1
HPR = [x * float(os.environ.get("HPRIOR", "1")) for x in (0.1, 1.5, 2.5)]        # height prior mean (mm above the skin, root / mid / tip); HPRIOR scales it (sensitivity test)
RAY2 = ray(*[torch.linspace(0, Ww - 1, 726, device=dev)[None].expand(188, -1), torch.linspace(Y0, HP - 1, 188, device=dev)[:, None].expand(-1, 726)])       # half-resolution rays: the lash-free background is smooth
def disp(P, z, u, v): return samp_g((z[:, None, None, None] * P).sum(0), u, v)
def samp_g(P, u, v):
    g = torch.stack([u / (Ww - 1) * 2 - 1, (v - Y0 + PAD) / (Hh + 2 * PAD - 1) * 2 - 1], -1)[None]; return Fn.grid_sample(P[None], g, mode="bicubic", padding_mode="border", align_corners=True)[0]
# clamped cubic B-spline basis: NC control points -> NS+1 samples
def bsp(nc, ns):
    from scipy.interpolate import BSpline
    kn = np.r_[[0] * 4, np.linspace(0, 1, nc - 2)[1:-1], [1] * 4]; u = np.linspace(0, 1, ns + 1); u[-1] -= 1e-9
    return np.stack([BSpline(kn, np.eye(nc)[i], 3)(u) for i in range(nc)], 1)
BM = T32(bsp(NC, NS)); BPI = np.linalg.pinv(bsp(NC, NS)); SM = 0.5 * (torch.linspace(0, 1, NS + 1, device=dev)[1:] + torch.linspace(0, 1, NS + 1, device=dev)[:-1])
Wv = torch.eye(4, device=dev); Pm = torch.zeros(4, 4, device=dev); Pm[0, 0] = Pm[1, 1] = Pm[2, 2] = Pm[3, 2] = 1.0
def raster(xy, cov, op, z, col):
    """2D Gaussians in frame px (x, y - Y0) -> (accumulated colour channels); alpha compositing front to back by z"""
    ndc = torch.stack([(xy[:, 0] * 2 + 1) / Ww - 1, (xy[:, 1] * 2 + 1) / Hh - 1, z], -1)
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2; con = torch.stack([cov[:, 1, 1], -cov[:, 0, 1], cov[:, 0, 0]], -1) / det[:, None]
    X = torch.stack([ndc[:, 0].detach() * z, ndc[:, 1].detach() * z, z], -1); C = torch.zeros(len(xy), 10, device=dev); C = torch.cat([col, C[:, col.shape[1]:]], 1)
    S3 = torch.zeros(len(xy), 6, device=dev); r = cov.diagonal(dim1=1, dim2=2).amax(-1).detach().sqrt() * 2 / Ww * z; S3[:, 0] = S3[:, 3] = S3[:, 5] = r ** 2
    st = GaussianRasterizationSettings(image_height=Hh, image_width=Ww, tanfovx=1.0, tanfovy=1.0, bg=torch.zeros(10, device=dev), scale_modifier=1.0,
                                       viewmatrix=Wv.T.contiguous(), projmatrix=Pm.T.contiguous(), sh_degree=0, campos=torch.zeros(3, device=dev), prefiltered=True, debug=False)
    out, _ = GaussianRasterizer(st)(means3D=X.detach().contiguous(), means2D=ndc.contiguous(), shs=None, colors_precomp=C.contiguous(), opacities=op[:, None].contiguous(), scales=None, rotations=None,
                                    cov3D_precomp=S3.contiguous(), conic_precomp=con.contiguous()); return out
def chain(q, w, amp, z, rad, mb=None):
    """polylines q (S, NS+1, 2) px, width sigma w (S, NS) px, peak absorbance amp (S, NS), depth z (S, NS), radiance rad (S, NS)"""
    d = q[:, 1:] - q[:, :-1]; L = d.norm(dim=-1).clamp(min=1e-3); e = d / L[..., None]; m = 0.5 * (q[:, 1:] + q[:, :-1])
    s2 = w ** 2; b2 = PSF ** 2 + (AP * FPX * (z - FOC).abs() / (z * FOC) / 4) ** 2; sw = torch.sqrt(s2 + b2); sl = torch.sqrt((0.55 * L) ** 2 + b2)
    if mb is not None: across = (mb[..., 0] * -e[..., 1] + mb[..., 1] * e[..., 0]) ** 2 / 12; sw = torch.sqrt(sw ** 2 + across); sl = torch.sqrt(sl ** 2 + (mb * e).sum(-1) ** 2 / 12)      # 12 ms exposure
    A = amp * w / sw; op = (1 - torch.exp(-A)).clamp(1e-4, 0.985)
    cov = (sl ** 2)[..., None, None] * e[..., :, None] * e[..., None, :]; pn = torch.stack([-e[..., 1], e[..., 0]], -1); cov = cov + (sw ** 2)[..., None, None] * pn[..., :, None] * pn[..., None, :]
    return m.reshape(-1, 2), cov.reshape(-1, 2, 2), op.reshape(-1), z.reshape(-1), torch.stack([torch.ones_like(rad), rad], -1).reshape(-1, 2)
HQ = os.environ.get("HQ") == "1"; _s = torch.linspace(0, 1, NS + 1, device=dev); LAG = torch.stack([(1 - _s) * (1 - 2 * _s), 4 * _s * (1 - _s), _s * (2 * _s - 1)])
def hprof(h):
    """height along the lash from root / mid / tip. Default: two straight pieces (kinks when seen from another lid angle!); HQ=1: one smooth quadratic"""
    return h @ LAG if HQ else Fn.interpolate(h[:, None], size=NS + 1, mode="linear", align_corners=True)[:, 0]
class Strands(torch.nn.Module):
    """canonical control points c (S, NC, 2) in closed-reference picture px; upper: + shell height h (S, 3) mm along s (0 = lid skin); widths / darkness / radiance along s"""
    def __init__(s, c, w, a, K, upper, g0=None):
        super().__init__(); S = len(c); P = torch.nn.Parameter; s.upper = upper; s.c = P(T32(c)); s.c0 = s.c.detach().clone()
        s.h = P(T32(np.tile(HPR, (S, 1)))); s.lw = P(T32(np.log(np.tile(np.asarray(w)[:, None] * [1.0, 0.95, 0.7], 1)))); s.la = P(T32(np.log(np.tile(np.asarray(a)[:, None], (1, 4)) * [1, 1, 1, .6])))
        s.lr = P(T32(np.log(dec(np.full(S, 30.0) if g0 is None else np.array(g0, float))))[:, None].repeat(1, 2)); s.lr0 = s.lr.detach().clone(); s.m = P(torch.zeros(S, max(K, 1), 1, 2, device=dev))
    def attrs(s):
        f = lambda v: Fn.interpolate(v[:, None], size=NS, mode="linear", align_corners=True)[:, 0]
        if PHYS:   # a real lash: ONE darkness along its whole length (no transparent root or middle), width only tapers, diameter <= ~0.12 mm (sigma <= 2 px), nearly uniform radiance
            w0 = 2.0 * torch.sigmoid(s.lw[:, :1]); tp = torch.cumsum(-Fn.softplus(s.lw[:, 1:]) * 0.5, 1); lw = torch.cat([torch.zeros_like(w0), tp], 1); r = s.lr.mean(1, keepdim=True) + 0.3 * torch.tanh(s.lr - s.lr.mean(1, keepdim=True))
            return w0 * torch.exp(f(lw)), torch.exp(s.la[:, :1]).expand(-1, NS), torch.exp(f(r))
        return torch.exp(f(s.lw)), torch.exp(f(s.la)), torch.exp(f(s.lr))
    def place(s, Rm, tv, zt, Fdef, K, strandmot=True, want3=False):
        q = BM @ s.c                                                                 # (S, NS+1, 2) canonical px
        if True:                                                                     # 3D for both fringes: eye frame, rig mm (lower: camera-fixed, no lid pose)
            if not s.upper: Rm, tv = getattr(s, 'off', None) or (torch.eye(3, device=dev), torch.zeros(3, device=dev))   # off: head-vs-goggle shift in another closure (cs_c4.py)
            h = hprof(s.h); dr = ray(q[..., 0], q[..., 1]); r = R_SK + h
            b = (dr * C0).sum(-1); cc = (C0 * C0).sum() - r ** 2; t = -b - torch.sqrt(torch.clamp(b * b - cc, min=1e-4)); X = (C0 + dr * t[..., None]) @ Rm.T + tv
            u, v, z = proj(X); x = torch.stack([u, v], -1); x0_ = x
        if K:
            D = disp(Fdef, zt, q[..., 0], q[..., 1]).permute(1, 2, 0); x = x + D
            if strandmot: sg = torch.relu(torch.linspace(0, 1, NS + 1, device=dev) - 1 / 3) * 1.5; mt = (zt[:, None, None] * s.m).sum(1)[:, 0]; x = x + (sg ** 2)[None, :, None] * mt[:, None]   # contact bend beyond the root third: one 2-vector per time-course
        r2 = (torch.stack([x[..., 0], x[..., 1] - Y0], -1), 0.5 * (z[:, 1:] + z[:, :-1]))
        return r2 + (X, x - x0_) if want3 else r2
R_SK = 13.36
mr = cpM["ref_margin"]; MY = np.interp(np.arange(Ww), mr[np.isfinite(mr[:, 1]), 0], mr[np.isfinite(mr[:, 1]), 1]).astype(np.float32); MYt = T32(MY)
LED0 = [[23.08, -2.36, -23.14], [-62.21, 1.68, -61.80]]                              # refit goggle LEDs (light_model/PROPOSED_RIG_LEDS.json: temporal, nasal), eye frame mm
class Light(torch.nn.Module):
    """Shadow of the strands on the skin behind them: surface light x (1 - sum_l w_l (1 - T_l)). T_l = transmission of the same strands seen from light l: every 3D sample is projected along
    the light ray onto the receiver sphere (lower-lid skin, radius r), then into the camera; penumbra = half-angle x distance to the receiver. Point lights (mm). Differentiable in strands, light,
    weight, penumbra and receiver. SHADOW = led: start at the refit LEDs, directions free; fixed: LEDs not moved; null: wrong-side lights (same freedom); nullfixed. LIGHTS = npz with pos (L, 3) mm replaces the LEDs."""
    def __init__(s, mode):
        super().__init__(); P = torch.nn.Parameter; p = np.array(LED0, np.float32)
        if os.environ.get("LIGHTS"): p = np.load(os.environ["LIGHTS"])["pos"].astype(np.float32)
        if mode.startswith("null"): p = p * np.array([1, 1, 1], np.float32); n = np.linalg.norm(p, axis=1); p = np.stack([[0.0, 0.7, -0.7], [0.0, -0.7, -0.7]]).astype(np.float32)[np.arange(len(p)) % 2] * n[:, None]      # above / below instead of temporal / nasal
        s.shuf = None; pen0 = 0.03
        if "dome" in mode:   # goal95/physics/illumination.json: ~99 % broad light. 7 directions (axis + 6 at 50 deg), each a soft patch; true: dome facing the lids (-z); wrong: the same dome from below (-y)
            a = np.radians(50.0); ph = np.arange(6) * np.pi / 3; D_ = np.r_[[[0, 0, -1.0]], np.c_[np.sin(a) * np.cos(ph), np.sin(a) * np.sin(ph), -np.cos(a) * np.ones(6)]]
            if mode == "domewrong": D_ = np.c_[D_[:, 0], D_[:, 2], -D_[:, 1]]
            p = (D_ * 1000.0).astype(np.float32); pen0 = 0.3; s.shuf = mode == "domeshuf"
        s.p0 = T32(p); d = s.p0.norm(dim=1); s.dir = P(s.p0 / d[:, None]); s.d = d; s.w = P(torch.zeros(len(p) + 1, device=dev)); s.w.data[-1] = 1.5; s.pen = P(torch.full((len(p),), math.log(pen0), device=dev)); s.lp0 = math.log(pen0); s.r = P(torch.tensor(R_SK, device=dev)); s.dir.requires_grad_(mode in ("led", "null"))
    def weights(s): return torch.softmax(s.w, 0)[:-1]
    def shadow(s, items):
        """items: (X (S,NS+1,3) mm, disp (S,NS+1,2) px, w px (S,NS), a (S,NS)) -> light factor (Hh, Ww)"""
        S = 1.0; W_ = s.weights()
        if s.shuf:   # shuffled casters: every strand's shadow is cast by the strand moved 3-8 deg along the lid (same number, shapes, optical depths)
            it2 = []
            for X, dx, w, a in items:
                g_ = torch.Generator(device="cpu").manual_seed(len(X)); r_ = torch.rand(len(X), 2, generator=g_).to(dev); an = (3 + 5 * r_[:, 0]) * torch.sign(r_[:, 1] - 0.5) * D2R; c_, s_ = torch.cos(an)[:, None], torch.sin(an)[:, None]
                it2.append((torch.stack([c_ * X[..., 0] + s_ * X[..., 2], X[..., 1], -s_ * X[..., 0] + c_ * X[..., 2]], -1), dx, w, a))
            items = it2
        for l in range(len(s.d)):
            Lp = s.dir[l] / s.dir[l].norm() * s.d[l]; ch = []
            for X, dx, w, a in items:
                d = X - Lp; d = d / d.norm(dim=-1, keepdim=True); b = (X * d).sum(-1); c = (X * X).sum(-1) - s.r ** 2; disc = b * b - c; hit = (disc > 0.05) & (b < 0); t = (-b - torch.sqrt(disc.clamp(min=0.05))).clamp(min=0.0)
                Q = X + d * t[..., None]; u, v, z = proj(Q); q = torch.stack([u + dx[..., 0], v + dx[..., 1] - Y0], -1); tm = 0.5 * (t[:, 1:] + t[:, :-1]); zm = 0.5 * (z[:, 1:] + z[:, :-1]); h = (hit[:, 1:] & hit[:, :-1] & (tm < 12)).float()
                blur = torch.exp(s.pen[l]) * tm * FPX / zm; sw = torch.sqrt(w ** 2 + blur ** 2 + 0.3); ch.append(chain(q, sw, a * w / sw * h + 1e-5, zm, torch.ones_like(w)))
            o = raster(*[torch.cat(k) for k in zip(*ch)]); S = S - W_[l] * o[0].clamp(0, 1)
        return S.clamp(min=0.02)
    def prior(s): return 0.2 * (1 - (s.dir / s.dir.norm(dim=1, keepdim=True) * (s.p0 / s.d[:, None])).sum(1)).sum() + 0.05 * (s.r - R_SK) ** 2 + 0.01 * ((s.pen - s.lp0) ** 2).sum()
class BG(torch.nn.Module):
    """cannot hold a lash: camera-fixed log field with 48-px nodes + lid-fixed margin profile (6 px across the margin, 80 px along it)"""
    def __init__(s, init):
        super().__init__(); P = torch.nn.Parameter; s.a = P(T32(cv2.resize(cv2.GaussianBlur(init, (0, 0), 24), (Ww // 48 + 1, Hh // 48 + 1), interpolation=cv2.INTER_AREA))[None, None])
        s.m = P(torch.zeros(1, 1, 36, Ww // 80 + 1, device=dev))
    def forward(s, u, v, fast=False):
        f = Fn.interpolate(s.a, (Hh, Ww), mode="bicubic", align_corners=True)[0, 0]
        my = Fn.interpolate(MYt[None, None], size=Ww, mode="linear", align_corners=True)[0, 0]; ui = u.clamp(0, Ww - 1); i0 = ui.detach().long().clamp(0, Ww - 2); w = ui - i0; yy = my[i0] * (1 - w) + my[i0 + 1] * w
        g = torch.stack([u / (Ww - 1) * 2 - 1, (v - yy + 60) / 6 / 35 * 2 - 1], -1)[None]
        pr = Fn.grid_sample(s.m, g, mode="bicubic", padding_mode="border", align_corners=True)
        return f + (Fn.interpolate(pr, (Hh, Ww), mode="bilinear", align_corners=True) if fast else pr)[0, 0]
    def prior(s): return 1e-3 * ((s.m[..., 1:, :] - s.m[..., :-1, :]) ** 2).sum() + 1e-3 * ((s.m[..., 1:] - s.m[..., :-1]) ** 2).sum()
def lat_t(g, A, trs):
    t = np.array(trs); j = np.searchsorted(t, g)
    if j == 0: return A[0]
    if j >= len(t): return A[-1]
    w = (g - t[j - 1]) / (t[j] - t[j - 1]); return (1 - w) * A[j - 1] + w * A[j]
def gp_np(g, Y, trs, tl=80.0, pl=(3.2, 2.0, 1.2, 1.2), nz=0.01, wt=0.3):
    t = np.array(trs, float); f = lambda ps: ps[:, [0, 2, 3, 4]] / np.array(pl); P = f(np.stack([pose0(h) for h in trs])); q = f(pose0(g)[None]); mu = Y.mean(0)
    k = lambda ta, A, tb, B: wt * np.exp(-0.5 * (ta[:, None] - tb[None]) ** 2 / tl ** 2) + (1 - wt) * np.exp(-0.5 * ((A[:, None] - B[None]) ** 2).sum(-1))
    return ((k(np.array([float(g)]), q, t, P) @ np.linalg.solve(k(t, P, t, P) + nz * np.eye(len(t)), Y - mu))[0] + mu).astype(np.float32)
class Model:
    def __init__(M, tz, K):
        n = len(TR); M.K = K; G = lambda a: T32(a).requires_grad_(); lz = [int(x) for x in tz["TR"]]; pi, zi, bi = tz["p"], tz["z"], tz["b"]
        if lz != TR:   # start values of further frames: own margin pose + GP latents from the frames already fitted
            q0 = np.stack([pose0(g) for g in lz]); pi = np.stack([lat_t(g, tz["p"] - q0, lz) + pose0(g) for g in TR]); zi = np.stack([gp_np(g, tz["z"], lz) for g in TR]); bi = np.stack([lat_t(g, tz["b"], lz) for g in TR])
        M.p = G(pi); M.z = G(zi); M.PU = G(tz["PU"]); M.PB = G(tz["PB"]); M.b = G(bi); M.p0 = M.p.detach().clone(); M.z0 = M.z.detach().clone()
        M.PU0, M.PB0 = M.PU.detach().clone(), M.PB.detach().clone()
        M.bg = BG(np.log(dec(np.median(IA[[ix[g] for g in TR49]], 0)))); M.up = M.lo = None; M.tex = None; M.phys = None; M.smot = True; M.light = None
    def fields(M): return (M.PU, M.PB) if M.K else (None, None)      # coarse nodes: combined per frame, then sampled bicubically at the points needed
    def render(M, Rm, tv, z, b, F, dpx=None):
        FU, FB = F; fast = M.tex is None and M.phys is None; u, v = back(Rm, tv, R_SK + 2.0, RAY2 if fast else RAY)
        if M.K: d = disp(FU, z, u, v); u, v = u + d[0], v + d[1]
        B = M.bg(u, v, fast); ls = []; it3 = []
        for S, Fx in ((M.up, FU), (M.lo, FB)):
            if S is not None and len(S.c):
                w, a, r = S.attrs(); q, zz, X3, dx = S.place(Rm, tv, z, Fx, M.K, M.smot, True); mb = None; it3.append((X3, dx, w, a))
                if dpx is not None and S.upper: q2, _ = S.place(*compose_t(Rm, tv, dpx), z, Fx, M.K, M.smot); mb = (0.5 * (q2[:, 1:] + q2[:, :-1]) - 0.5 * (q[:, 1:] + q[:, :-1])).detach()
                ls.append(chain(q, w, a, zz, r, mb))
        if M.tex is not None:
            B = B + samp(M.tex[0], u, v)[0]; ub, vb = qx, qy
            if M.K: d = disp(FB, z, qx, qy); ub, vb = qx + d[0], qy + d[1]
            B = B + samp(M.tex[1], ub, vb)[0]
        if M.phys is not None: B = B + M.phys(u, v, Rm, tv)     # SLOT: physics layer (lid margin, lid-lip shadow, lash shadows; goal95/physics) = log light factor at frame px, given canonical px + lid pose
        L = torch.exp(B)
        if M.light is not None and it3: L = L * M.light.shadow(it3)
        if ls: o = raster(*[torch.cat(k) for k in zip(*ls)]); L = o[1] + L * (1 - o[0].clamp(0, 1))
        return enc(L * gainf(b))
def compose_t(Rm, tv, d): d = T32(d); Rd = Rz(d[1] * D2R) @ Rx(d[0] * D2R); return Rd @ Rm, Rd @ tv + torch.stack([d[2], d[3], torch.zeros((), device=dev)])
def interp_all(M, g): return interp_lat(g, M.p.detach(), TR), interp_lat(g, M.z.detach(), TR)
INITF = (lambda M, g: (init_pose(g, M.p.detach()), gp_lat(g, M.z))) if os.environ.get("INITP", "own") == "own" else interp_all
def evaluate(M, tag, modes=("std",), save=True):
    F = M.fields(); F = tuple(None if f is None else f.detach() for f in F); out = {}
    for mode in modes:
        R, keep = [], {}
        for g in HE:
            p0, zz = INITF(M, g)
            if mode == "tile":
                fn = lambda dp, bb, zf: M.render(*compose(p0, dp), zz, bb, F); a = [std_fit(fn, g, None, split=k)[0] for k in (0, 1)]; R.append(dict(frame=g, hp_r=np.mean([q["hp_r"] for q in a]), rmse=np.mean([q["rmse"] for q in a]))); continue
            fn = lambda dp, bb, zf: M.render(*compose(p0, dp), zz if zf is None else zf, bb, F); r, im = std_fit(fn, g, None if mode == "std" else zz); R.append(r); keep[str(g)] = im
        out[mode] = summ(R); print("EVAL", tag, mode, out[mode], flush=True)
        if save and keep: np.savez_compressed(OUT95 + f"str_{tag}_{mode.replace('+','_')}_pred.npz", **keep)
    return out
@torch.no_grad()
def canon_resid(M):
    """mean log residual (obs - model) of the train frames in the lid-moving and in the camera-fixed canonical frame, with weights"""
    F = M.fields(); vv, uu = torch.meshgrid(torch.arange(Y0, HP, device=dev, dtype=torch.float32), torch.arange(Ww, device=dev, dtype=torch.float32), indexing="ij")
    dr = ray(uu, vv); b = (dr * C0).sum(-1); cc = (C0 * C0).sum() - (R_SK + 2.0) ** 2; X = C0 + dr * (-b - torch.sqrt(torch.clamp(b * b - cc, min=1e-4)))[..., None]; acc = torch.zeros(2, Hh, Ww, device=dev); wt = acc + 1e-3
    sel = np.argsort([-WT[g] for g in TR])[:80] if len(TR) > 80 else range(len(TR))
    for i in sel:
        g = TR[i]; q = M.render(Rt(M.p[i]), M.p[i, 3:6], M.z[i], M.b[i], F); r = (torch.log((obsT[g] - BLACK).clamp(min=4)) - torch.log((q - BLACK).clamp(min=4))) / GAM; m = mskT[g]
        for k in (0, 1):
            if k == 0: x, y, _ = proj(X @ Rt(M.p[i]).T + M.p[i, 3:6])
            else: x, y = uu, vv
            if M.K: d = disp(F[k], M.z[i], uu, vv); s_ = 1 if k == 0 else -1; x, y = x + s_ * d[0], y + s_ * d[1]
            G_ = torch.stack([x / (Ww - 1) * 2 - 1, (y - Y0) / (Hh - 1) * 2 - 1], -1)[None]; o = Fn.grid_sample(torch.stack([r * m, m])[None], G_, mode="bilinear", padding_mode="zeros", align_corners=True)[0]; acc[k] += o[0]; wt[k] += o[1]
    return (acc / wt.clamp(min=1.0) * (wt > 5)).cpu().numpy(), wt.cpu().numpy()
def ridges(R, sig=(1.6, 2.4, 3.6, 5.0), sign=1):
    best = None
    for s in sig:
        G2 = lambda dx, dy: cv2.sepFilter2D(R.astype(np.float32), -1, *[ (lambda d: (lambda x, g: (g if d == 0 else (-x / s**2 * g if d == 1 else (x**2 / s**4 - 1 / s**2) * g)))(np.arange(-int(4*s)-1, int(4*s)+2, dtype=np.float32), np.exp(-np.arange(-int(4*s)-1, int(4*s)+2)**2 / (2*s*s)).astype(np.float32) / (s*np.sqrt(2*np.pi))))(d) for d in (dx, dy)])
        a, b_, c = G2(2, 0) * sign, G2(1, 1) * sign, G2(0, 2) * sign; l = 0.5 * (a + c) + np.sqrt(0.25 * (a - c) ** 2 + b_ ** 2); th = 0.5 * np.arctan2(2 * b_, a - c) + np.pi / 2; e = l * s ** 1.5
        if best is None: best = [e, th, np.full(R.shape, s)]
        else: k = e > best[0]; best = [np.where(k, e, best[0]), np.where(k, th, best[1]), np.where(k, s, best[2])]
    return best
UNR = [0]
def rooted(q, maxext=280.0):
    """root end on the margin curve: orient, trim what lies above it, extend the root end along its own tangent until it meets the margin (or to the nearest margin point)"""
    m = lambda a: a[..., 1] + Y0 - np.interp(a[..., 0], np.arange(Ww), MY); d = m(q)
    if d[0] > d[-1]: q = q[::-1]; d = d[::-1]
    k = np.nonzero(d >= -2)[0]
    if len(k) < 8: return None
    q = q[k[0]:]; d0 = m(q[0])
    if d0 > 3:
        t = q[0] - q[min(10, len(q) - 1)]; t = t / np.linalg.norm(t); st = np.arange(1.5, maxext, 1.5)[:, None]; e = q[0] + st * t; hit = np.nonzero((m(e) <= 1) & (e[:, 0] > 0) & (e[:, 0] < Ww - 1))[0]
        if len(hit): ext = e[:hit[0] + 1]
        elif d0 < 60:
            x = np.arange(Ww); D = np.hypot(x - q[0, 0], MY - Y0 - q[0, 1]); j = int(np.argmin(D)); n = max(2, int(D[j] / 1.5)); ext = q[0] + (np.array([j, MY[j] - Y0]) - q[0]) * np.linspace(0, 1, n + 1)[1:, None]
        else: return None
        q = np.r_[ext[::-1], q]
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; u = np.arange(0, s_[-1], 1.5); return np.stack([np.interp(u, s_, q[:, k]) for k in (0, 1)], 1)
def tether(S):
    """hard constraint after every step: the root stays on the margin (upper +-4 px, lower lid's own margin +-12 px)"""
    with torch.no_grad():
        x = S.c[:, 0, 0].clamp(0, Ww - 1.001); i = x.long(); y = MYt[i] + (MYt[i + 1] - MYt[i]) * (x - i); w = 4.0 if S.upper else 12.0; S.c[:, 0, 0] = x; S.c[:, 0, 1] = torch.minimum(torch.maximum(S.c[:, 0, 1], y - w), y + w)
def export_mm(M, tag):
    """strands as 3D polylines in rig mm: eye frame at the closed reference (globe centre origin) and, for the upper ones, the open-lid frame O"""
    from cl_tomo import OUT as CLO; T = json.load(open(CLO + "pose/C1_TCO.json"))["rot_deg"]; Rco = Rz(T32(T["rz"]) * D2R) @ Ry(T32(T["ry"]) * D2R) @ Rx(T32(T["rx"]) * D2R); d = {}
    with torch.no_grad():
        for nm, S in (("upper", M.up), ("lower", M.lo)):
            q = BM @ S.c; h = hprof(S.h); dr = ray(q[..., 0], q[..., 1]); b = (dr * C0).sum(-1); cc = (C0 * C0).sum() - (R_SK + h) ** 2
            X = C0 + dr * (-b - torch.sqrt(torch.clamp(b * b - cc, min=1e-4)))[..., None]; z = ((X - C0) * FW).sum(-1); w, a, r = S.attrs(); d[nm + "_pts_eye_mm"] = X.cpu().numpy(); d[nm + "_width_sigma_mm"] = (w * z[:, 1:] / FPX).cpu().numpy(); d[nm + "_absorb"] = a.cpu().numpy(); d[nm + "_radiance"] = r.cpu().numpy()
            if nm == "upper": d["upper_pts_lidO_mm"] = (X @ Rco).cpu().numpy()
    np.savez_compressed(OUT95 + f"strands3d_{tag}.npz", note=export_mm.__doc__, **d); L = np.linalg.norm(np.diff(d["upper_pts_eye_mm"], axis=1), axis=2).sum(1); print("exported mm; upper", len(L), "length mm p10/50/90", np.percentile(L, [10, 50, 90]).round(2), flush=True)
def trace(R, other, thr, maxn, minlen=16, g0=30.0):
    E, TH, SG = ridges(R); dil = lambda a: cv2.dilate(a.astype(np.float32), np.ones((5, 5))); Eo = dil(ridges(other)[0]) if other is not None else None; Es = dil(E); H, W = R.shape; E = E.copy(); E[:3] = 0; E[-3:] = 0; E[:, :3] = 0; E[:, -3:] = 0
    nx, ny = -np.sin(TH), np.cos(TH); yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); f = lambda s: cv2.remap(E.astype(np.float32), (xx + s * nx).astype(np.float32), (yy + s * ny).astype(np.float32), cv2.INTER_LINEAR)
    nms = (E >= f(1.2)) & (E >= f(-1.2)) & (E > thr); used = np.zeros((H, W), bool); ys, xs = np.nonzero(nms); o = np.argsort(-E[ys, xs]); out = []
    for y, x in zip(ys[o], xs[o]):
        if len(out) >= maxn: break
        if used[y, x]: continue
        arms = []
        for sgn in (1, -1):
            px, py = float(x), float(y); t = TH[y, x]; d = np.array([np.cos(t), np.sin(t)]) * sgn; P_ = []
            for _ in range(200):
                px += 1.5 * d[0]; py += 1.5 * d[1]; i, j = int(round(py)), int(round(px))
                if not (3 <= i < H - 3 and 3 <= j < W - 3): break
                t = TH[i, j]; e = np.array([np.cos(t), np.sin(t)]); e = e if e @ d > 0 else -e
                if e @ d < 0.8 or E[i, j] < 0.4 * thr or used[i, j]: break
                d = 0.6 * d + 0.4 * e; d /= np.linalg.norm(d); n_ = np.array([-d[1], d[0]]); c3 = [E[min(H-1, max(0, int(round(py + k * n_[1])))), min(W-1, max(0, int(round(px + k * n_[0]))))] for k in (-1, 0, 1)]; k = int(np.argmax(c3)) - 1; px += 0.5 * k * n_[0]; py += 0.5 * k * n_[1]; P_.append((px, py))
            arms.append(P_)
        q = np.array(arms[1][::-1] + [(x, y)] + arms[0], float)
        for a, b_ in q[::1]: used[max(0, int(b_) - 2):int(b_) + 3, max(0, int(a) - 2):int(a) + 3] = True
        L = 1.5 * len(q)
        if L < minlen: continue
        ii = q.round().astype(int); ii[:, 0] = ii[:, 0].clip(0, W - 1); ii[:, 1] = ii[:, 1].clip(0, H - 1); e_ = E[ii[:, 1], ii[:, 0]].mean()
        if Eo is not None and Eo[ii[:, 1], ii[:, 0]].mean() > Es[ii[:, 1], ii[:, 0]].mean(): continue
        q = rooted(q)
        if q is None: UNR[0] += 1; continue
        ii = q.round().astype(int); ii[:, 0] = ii[:, 0].clip(0, W - 1); ii[:, 1] = ii[:, 1].clip(0, H - 1)
        s = np.median(SG[ii[:, 1], ii[:, 0]]); u = np.linspace(0, len(q) - 1, NS + 1); qq = np.stack([np.interp(u, np.arange(len(q)), q[:, k]) for k in (0, 1)], 1); c = BPI @ qq; c[:, 1] += Y0
        dep = max(0.05, -np.mean(cv2.GaussianBlur(R, (0, 0), 1)[ii[:, 1], ii[:, 0]]) + 0.05); out.append((c, max(1.0, 0.8 * s), min(1.0, 1.2 * dep), g0))
    return out
def grow(S, new, K, upper):
    if not new: return S
    N = Strands(np.array([x[0] for x in new]), [x[1] for x in new], [x[2] for x in new], K, upper, [x[3] for x in new])
    if S is None: return N
    for k in ("c", "h", "lw", "la", "lr", "m"): setattr(N, k, torch.nn.Parameter(torch.cat([getattr(S, k).detach(), getattr(N, k).detach()])))
    N.c0 = torch.cat([S.c0, N.c0]); N.lr0 = torch.cat([S.lr0, N.lr0]); return N
def keepS(S, m):
    for k in ("c", "h", "lw", "la", "lr", "m"): setattr(S, k, torch.nn.Parameter(getattr(S, k).detach()[m]))
    S.c0 = S.c0[m]; S.lr0 = S.lr0[m]; return S
def strength(S): w, a, _ = S.attrs(); return (a * w / torch.sqrt(w ** 2 + PSF ** 2 + 0.5)).amax(1).detach()
def importance(M, S):
    """first-order loss change if a strand's darkness goes to zero, summed over 12 train frames (Fisher-style): |sum_t dL/d ln a * ...| on squared residual reduction"""
    n = len(TR); acc = torch.zeros(len(S.c), device=dev); F = M.fields(); idx = np.linspace(0, n - 1, min(12, n)).astype(int); la0 = S.la.data.clone(); base = None
    for i in idx:
        g = TR[i]; S.la.grad = None; tot = 0
        for sc in (1.0, 0.6, 0.2):                                   # integrate the gradient along the fade-out path (integrated gradients)
            S.la.data = la0 + math.log(sc); q = M.render(Rt(M.p[i]), M.p[i, 3:6], M.z[i], M.b[i], F); l = ((q - obsT[g]) ** 2 * mskT[g]).sum(); gr = torch.autograd.grad(l, S.la)[0].sum(1) / sc; acc += -gr * (1 / 3)
    S.la.data = la0; return acc
def train(M, its, motion=True, lr=1.0, tag="", texonly=False):
    n = len(TR); P = []; PW = np.array([WT[g] for g in TR]); PW = PW / PW.sum()                        # weights as sampling probabilities
    if texonly: P = [dict(params=M.tex_p, lr=0.01), dict(params=[M.b], lr=0.005)]
    else:
        P = [dict(params=list(M.bg.parameters()), lr=0.01), dict(params=[M.b], lr=0.005)]
        if motion: P += [dict(params=[M.p], lr=0.003), dict(params=[M.z], lr=0.005), dict(params=[M.PU, M.PB], lr=0.01)]
        for S in (M.up, M.lo):
            if S is not None: P += [dict(params=[S.c], lr=0.12), dict(params=[S.h], lr=0.02), dict(params=[S.lw, S.la, S.lr], lr=0.02), dict(params=[S.m], lr=0.03)]
        if M.light is not None: P += [dict(params=[M.light.w, M.light.pen, M.light.r], lr=0.02), dict(params=[M.light.dir], lr=0.01)]
    for q in P: q["lr"] *= lr
    op = torch.optim.Adam(P); sc = torch.optim.lr_scheduler.LambdaLR(op, lambda i: 1.0 if i < 0.6 * its else max(0.05, 1 - (i - 0.6 * its) / (0.4 * its))); t0 = time.time(); acc = []
    for it in range(its):
        op.zero_grad(); F = M.fields(); L = 0
        if texonly: M.settex()
        for i in np.random.choice(n, 5, replace=False, p=PW):
            g = TR[i]; q = M.render(Rt(M.p[i]), M.p[i, 3:6], M.z[i], M.b[i], F, DP.get(g)); m_ = mskT[g]; e_ = charb(q - obsT[g]); L = L + (e_ * m_).sum() / m_.sum() / 5 + UNSC * (e_.clamp(max=12.0) * (1 - m_)).sum() / (1 - m_).sum() / 5     # low-weight term on the unscored skin (clamped: glints give no gradient), so the background is right there too
        reg = M.bg.prior() + 1e-3 * ((M.p - M.p0) ** 2).sum(1).mean() + 1e-3 * ((M.z - M.z0) ** 2).mean() + 1e-3 * (((M.PU - M.PU0) ** 2).mean() + ((M.PB - M.PB0) ** 2).mean())
        if texonly: reg = reg + 0.05 * sum(t.abs().mean() for t in M.tex_p)
        if M.light is not None: reg = reg + M.light.prior()
        for S in (M.up, M.lo):
            if S is None or texonly: continue
            c = S.c; reg = reg + 2e-5 * ((c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) ** 2).sum((1, 2)).mean() + 2e-3 * (torch.exp(S.la)).mean() + (1e-3 * (S.lw ** 2).mean() if PHYS else 0.05 * (torch.relu(S.lw - np.log(4.5)) ** 2 + torch.relu(np.log(0.6) - S.lw) ** 2).mean()) + 1e-3 * (S.m ** 2).mean() + 2e-3 * ((S.c - S.c0) ** 2).mean() / 25
            if PHYS and os.environ.get("TURN", "1") == "1": t_ = c[:, 1:] - c[:, :-1]; t_ = t_ / t_.norm(dim=-1, keepdim=True).clamp(min=1e-3); tn = torch.atan2(((t_[:, 1:, 0] * t_[:, :-1, 1] - t_[:, 1:, 1] * t_[:, :-1, 0]) ** 2 + 1e-6).sqrt(), (t_[:, 1:] * t_[:, :-1]).sum(-1)).sum(1); reg = reg + 3e-3 * (torch.relu(tn - 1.0) ** 2).sum()      # a lash curls one way, ~60 deg in the image, not a scribble
            if S.upper: reg = reg + 1e-3 * (((S.h - T32(HPR)) / T32([0.2, 1.5, 2.0])) ** 2).mean() + 0.1 * (torch.relu(-S.h) ** 2).mean()
            reg = reg + 1e-3 * ((S.lr - S.lr0) ** 2).mean()
        (L + reg).backward(); op.step(); sc.step(); [tether(S) for S in (M.up, M.lo) if S is not None and not texonly]; acc.append(float(L.detach()))
        if it % 200 == 0 or it == its - 1: print(f"   {tag} it {it} loss {np.mean(acc[-100:]):.3f} up {0 if M.up is None else len(M.up.c)} lo {0 if M.lo is None else len(M.lo.c)} {time.time()-t0:.0f}s", flush=True); gpu_lock.between()
def save(M, tag, res):
    d = dict(p=M.p, z=M.z, PU=M.PU, PB=M.PB, b=M.b, bga=M.bg.a, bgm=M.bg.m); d = {k: v.detach().cpu().numpy() for k, v in d.items()}
    for nm, S in (("up", M.up), ("lo", M.lo)):
        if S is not None:
            for k in ("c", "c0", "lr0", "h", "lw", "la", "lr", "m"): d[f"{nm}_{k}"] = getattr(S, k).detach().cpu().numpy()
    if M.light is not None: d.update({"light_" + k: v.detach().cpu().numpy() for k, v in M.light.state_dict().items()}); d.update(light_d=M.light.d.cpu().numpy(), light_p0=M.light.p0.cpu().numpy(), light_mode=os.environ.get("SHADOW", ""), light_weights=M.light.weights().detach().cpu().numpy()); print("   light: weights", d["light_weights"].round(3), "penumbra rad", np.exp(d["light_pen"]).round(3), "receiver r", d["light_r"].round(2), "dir", (d["light_dir"] / np.linalg.norm(d["light_dir"], axis=1, keepdims=True)).round(2).tolist(), flush=True)
    if M.tex is not None: d["tex"] = torch.stack([t.detach() for t in M.tex]).cpu().numpy()
    np.savez_compressed(OUT95 + f"str_{tag}.npz", TR=TR, HE=HE, K=M.K, **d); json.dump(dict(tag=tag, K=M.K, dev=DEV, res=res, args=sys.argv[1:], env={k: os.environ.get(k) for k in ("INIT_T", "NOLASH", "TEXN", "DEV", "ALL", "PHYS", "CROP", "THR", "BRIGHT", "HALF", "WARM", "SHADOW", "LIGHTS", "HPRIOR")}), open(OUT95 + f"str_{tag}.json", "w"), indent=1)
def main():
    TAG, K, RO, ITS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); SEED = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED); np.random.seed(SEED); tz = np.load(OUT95 + os.environ["INIT_T"]); assert ALL or HALF or os.environ.get("TRSET") or list(tz["TR"]) == TR
    M = Model(tz, K); res = {}; WARM = os.environ.get("WARM")
    if WARM:   # start from an already fitted strand set (its motion, background and strands)
        zw = np.load(OUT95 + f"str_{WARM}.npz"); M = Model({k: zw[k] for k in ("p", "z", "PU", "PB", "b", "TR")}, K); M.bg.a.data = T32(zw["bga"]); M.bg.m.data = T32(zw["bgm"])
        for nm in ("up", "lo"):
            c = zw[nm + "_c"]; S = Strands(c, np.ones(len(c)), np.ones(len(c)), K, nm == "up"); S.lr0 = T32(zw[nm + "_lr0"]); S.c0 = T32(c)
            for k in ("c", "h", "lw", "la", "lr", "m"): getattr(S, k).data = T32(zw[f"{nm}_{k}"])
            S.h.data *= float(os.environ.get("HPRIOR", "1"))
            setattr(M, nm, S)
        if os.environ.get("SHADOW", "off") != "off": M.light = Light(os.environ["SHADOW"])
    md = ("std",) if os.environ.get("QUICK") == "1" else ("std", "std+z", "tile") if K else ("std", "tile")
    
    if not WARM: train(M, ITS, motion=False, tag="bg"); res["no_lash"] = evaluate(M, TAG + "_nolash", md)
    else: train(M, ITS, tag="warm"); res["warm"] = evaluate(M, TAG, ("std",)); save(M, TAG, res)
    thr0 = float(os.environ.get("THR", "0.10"))
    if os.environ.get("NOLASH") == "1": save(M, TAG, res); return
    for r in range(RO):
        R, w = canon_resid(M); np.save(OUT95 + f"_resid_{TAG}.npy", R); thr = thr0 * (0.75 ** r)
        nu = trace(R[0], R[1], thr, 900); nl = trace(R[1], R[0], thr, 900); print(f"round {r}: births upper {len(nu)} lower {len(nl)} unrooted {UNR[0]} thr {thr:.3f} resid sd {R[0].std():.3f} {R[1].std():.3f}", flush=True)
        if os.environ.get("BRIGHT", "1") == "1":      # lashes lit by the LEDs against the dark band: same strands, start radiance grey 110
            bu = trace(-R[0], -R[1], thr, 700, g0=110.0); bl = trace(-R[1], -R[0], thr, 700, g0=110.0); print(f"   lit births upper {len(bu)} lower {len(bl)}", flush=True); nu += bu; nl += bl
        M.up = grow(M.up, nu, K, True); M.lo = grow(M.lo, nl, K, False); train(M, ITS, tag=f"r{r}")
        for nm in ("up", "lo"):
            S = getattr(M, nm); m = strength(S) > 0.04; m &= ((BM @ S.c)[:, 1:] - (BM @ S.c)[:, :-1]).norm(dim=-1).sum(1) > 10; print("  deaths", nm, int((~m).sum()), flush=True); setattr(M, nm, keepS(S, m))
        if os.environ.get("QUICK") != "1": res[f"round{r}"] = evaluate(M, TAG, ("std",))
        save(M, TAG, res)
    train(M, ITS, lr=0.4, tag="polish"); res["strands"] = evaluate(M, TAG, md); save(M, TAG, res); export_mm(M, TAG)
    if os.environ.get("QUICK") == "1" and not os.environ.get("PRUNE"): return
    n0 = len(M.up.c) + len(M.lo.c)
    for fr in [float(x) for x in os.environ.get("PRUNE", "").split(",") if x]:
        imp = [importance(M, S) for S in (M.up, M.lo)]; t_ = torch.quantile(torch.cat(imp), 1 - fr * n0 / sum(len(i) for i in imp)); M.up = keepS(M.up, imp[0] >= t_); M.lo = keepS(M.lo, imp[1] >= t_)
        train(M, ITS, lr=0.6, tag=f"prune{fr}"); n_ = [len(M.up.c), len(M.lo.c)]; res[f"prune_{fr}"] = {**evaluate(M, TAG + f"_p{fr}", ("std",)), "n": n_}; print("   kept", n_, flush=True); save(M, TAG + f"_p{fr}", res); export_mm(M, TAG + f"_p{fr}")
    if os.environ.get("PRUNE"): return      # the unpruned model stays under TAG
    up, M.up = M.up, None; res["lower_only"] = evaluate(M, TAG + "_loonly", ("std",)); M.up = up; lo, M.lo = M.lo, None; res["upper_only"] = evaluate(M, TAG + "_uponly", ("std",)); M.lo = lo; save(M, TAG, res)
    N = int(os.environ.get("TEXN", "4")); H2 = Hh + 2 * PAD
    for S in (M.up, M.lo):
        for q in S.parameters(): q.requires_grad_(False)
    M.tex_p = [torch.zeros(1, 1, H2 // N + 1, Ww // N + 1, device=dev, requires_grad=True) for _ in (0, 1)]
    def settex(): M.tex = [Fn.interpolate(t, (H2, Ww), mode="bicubic", align_corners=True)[0] for t in M.tex_p]
    M.settex = settex; settex(); train(M, ITS, texonly=True, tag="tex"); settex(); M.tex = [t.detach() for t in M.tex]; res[f"strands+tex{N}"] = evaluate(M, TAG + "_tex", md); save(M, TAG + "_tex", res); print(json.dumps({k: {a: b["hp_r"] for a, b in v.items()} for k, v in res.items()}))
if __name__ == "__main__": main()
