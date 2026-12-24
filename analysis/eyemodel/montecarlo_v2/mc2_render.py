"""Lash Monte Carlo v2: a TRUE 3D differentiable forward model (nvdiffrast; TOOLS/DSM/venv), built from Valentin's Unity rig export.

Image formation for one view (a crop of the picture at FULL resolution, the camera's own pixels):
  geometry   every lash = a 3D TUBE MESH (6 sides, per-vertex radius = width / 2, tapering) along its smooth 3D centre line, moved by the
             view's lid pose; the occluders (head proxy, lid-margin strip, globe: Unity meshes) are rasterised in the same z-buffer, so a
             lash behind the lid skin is hidden in 3D, not by a 2D rule.
  coverage   rasterised at ss x ss sub-pixels (default 3) with nvdiffrast's analytic antialiasing (edge gradients: Laine et al. 2020),
             box-filtered to camera pixels: alpha = rho x (fraction of the pixel covered by the tube).
  defocus    thin lens with the glint-measured optics (focus 73 mm, aperture 3.2 mm: REVIEW/a_f531): blur-circle diameter
             c = A F |z - s| / (z s) (px), Gaussian sigma = c / 4, combined with the camera PSF 1.1 px (GLINT_SHAPE). Each pixel's lash
             depth z (interpolated on the tube) assigns its alpha softly to depth layers of fixed sigma; each layer is blurred with its
             own Gaussian; transmission T = prod_layers (1 - blurred alpha).
  motion     the exposure (e ~ 0.35 frame, blur_model) is integrated over sub-step lid poses: T averaged.
  shading    linear radiance L = B * T * Sh + l_lash * (1 - T); grey = 14 + 241 L^0.45 (the camera's tone curve, blur_model).
             B = the lash-free background (see mc2_background), Sh = the LED shadow ratio on the receiver: for every LED of the refit
             rig (Unity export: positions, cos^n beams, intensities), its irradiance at the visible surface point (n.l / r^2, beam)
             times the lash transmission along the ray to the LED (LED-view shadow map of the lashes, soft by the LED radius), summed
             over LEDs and divided by the same sum without lashes.
  glints     (export check) the LEDs' glint twins as spheres reflected in the cornea mesh of the G-buffer (exact mirror ray test).
Notation: picture px as mc2_scene (pixel centres at integers)."""
import os, math, numpy as np, torch, torch.nn.functional as Fn
import nvdiffrast.torch as dr
import mc2_scene as SC
FOCUS, APER, SIG0 = 73.0, 3.2, 1.1
BLACK, SPAN, GAM = 14.0, 241.0, 0.45
SIG_LEVELS = (1.06, 1.3, 1.6, 2.0, 2.5, 3.3, 4.7, 6.7, 9.5)   # total sigma levels (finer at the sharp end: measured lash blur 1.5-2 px)
NEAR, FAR = 30.0, 300.0
dev = torch.device("cuda")

def enc(Y): return BLACK + SPAN * torch.clamp(Y, 1e-6, None) ** GAM
def dec(g): return torch.clamp((torch.as_tensor(g, dtype=torch.float32) - BLACK) / SPAN, 1e-4, None) ** (1.0 / GAM)
def T(a, dt=torch.float32): return torch.as_tensor(np.asarray(a), dtype=dt, device=dev)

def defocus_sigma(z, focus=FOCUS, aper=APER, F=4764.1):
    return aper * F * (z - focus).abs() / (z * focus) / 4.0

# ------------------------------------------------------------------------------------------------------------ tubes
def tube_mesh(P, R, sides=6):
    """P (N, K, 3) centre lines, R (N, K) radii -> vertices (N*K*sides, 3), triangles (N*(K-1)*sides*2, 3) int32, vertex lash id.
    Frame: n = unit(cross(t, a)), b = cross(t, n), a = the coordinate axis least aligned with the lash's mean direction."""
    N, K, _ = P.shape
    t = torch.cat([P[:, 1:2] - P[:, 0:1], P[:, 2:] - P[:, :-2], P[:, -1:] - P[:, -2:-1]], 1); t = t / (t.norm(dim=-1, keepdim=True) + 1e-9)
    md = (P[:, -1] - P[:, 0]).abs(); ax = torch.zeros_like(md); ax.scatter_(1, md.argmin(1, keepdim=True), 1.0)
    n = torch.cross(t, ax[:, None].expand_as(t), dim=-1); n = n / (n.norm(dim=-1, keepdim=True) + 1e-9); b = torch.cross(t, n, dim=-1)
    a = torch.arange(sides, device=P.device) * (2 * math.pi / sides); ca, sa = torch.cos(a), torch.sin(a)
    V = P[:, :, None] + R[:, :, None, None] * (ca[None, None, :, None] * n[:, :, None] + sa[None, None, :, None] * b[:, :, None])   # N, K, S, 3
    i = torch.arange(K - 1, device=P.device)[:, None]; s = torch.arange(sides, device=P.device)[None]
    v00 = i * sides + s; v01 = i * sides + (s + 1) % sides; v10 = v00 + sides; v11 = v01 + sides
    tri = torch.stack([torch.stack([v00, v10, v01], -1), torch.stack([v01, v10, v11], -1)], 2).reshape(-1, 3)        # per lash
    off = (torch.arange(N, device=P.device) * K * sides)[:, None, None]
    tri = (tri[None] + off).reshape(-1, 3).int()
    lid = torch.arange(N, device=P.device)[:, None].expand(N, K * sides).reshape(-1)
    return V.reshape(-1, 3), tri, lid

# ------------------------------------------------------------------------------------------------------------ camera
class View:
    """a crop (x0, y0, w, h) of the picture at ss sub-pixels per pixel, with the scene camera"""
    def __init__(s, cam, x0, y0, w, h, ss=3):
        s.cam, s.x0, s.y0, s.w, s.h, s.ss = cam, int(x0), int(y0), int(w), int(h), int(ss)
        s.C, s.fw, s.up, s.rt = T(cam.pos), T(cam.fwd), T(cam.up), T(cam.rt); s.F = float(cam.F)
    def proj(s, P):
        v = P - s.C; z = (v * s.fw).sum(-1); sx = SC.W / 2 + s.F * (v * s.rt).sum(-1) / z; sy = SC.H / 2 + s.F * (v * s.up).sum(-1) / z
        return torch.stack([SC.W - 1 - sx, SC.H - sy], -1), z
    def clip(s, P):
        """perspective-correct clip coordinates of rig points P (n, 3) for this crop"""
        v = P - s.C; z = (v * s.fw).sum(-1); vr = (v * s.rt).sum(-1); vu = (v * s.up).sum(-1)
        # x_pic * z = (W - 1 - W/2) z - F vr ; ndc_x = 2 (x_pic - x0 + 0.5) / w - 1  (linear in v after multiplying by z)
        xz = (SC.W - 1 - SC.W / 2) * z - s.F * vr; yz = (SC.H - SC.H / 2) * z - s.F * vu
        cx = 2 * (xz - (s.x0 - 0.5) * z) / s.w - z; cy = 2 * (yz - (s.y0 - 0.5) * z) / s.h - z
        a = (FAR + NEAR) / (FAR - NEAR); b = -2 * FAR * NEAR / (FAR - NEAR)
        return torch.stack([cx, cy, a * z + b, z], -1)
    @property
    def res(s): return [s.h * s.ss, s.w * s.ss]
    def pix_grid(s):
        """picture px coordinates of the sub-pixel centres (H*ss, W*ss, 2)"""
        xs = s.x0 - 0.5 + (torch.arange(s.w * s.ss, device=dev) + 0.5) / s.ss; ys = s.y0 - 0.5 + (torch.arange(s.h * s.ss, device=dev) + 0.5) / s.ss
        return torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1)
    def rays(s):
        """unit ray directions (rig) through the sub-pixel centres"""
        g = s.pix_grid(); sx = SC.W - 1 - g[..., 0]; sy = SC.H - g[..., 1]
        d = s.fw + ((sx - SC.W / 2) / s.F)[..., None] * s.rt + ((sy - SC.H / 2) / s.F)[..., None] * s.up
        return d / d.norm(dim=-1, keepdim=True)

def box(x, ss):
    """(..., H*ss, W*ss) -> (..., H, W) mean"""
    if ss == 1: return x
    sh = x.shape; return x.reshape(*sh[:-2], sh[-2] // ss, ss, sh[-1] // ss, ss).mean((-3, -1))

def gauss_blur(img, sig):
    """img (B, H, W), separable Gaussian, sigma in px (scalar)"""
    r = max(1, int(math.ceil(3 * sig))); x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype); k = torch.exp(-0.5 * (x / sig) ** 2); k = k / k.sum()
    im = img[:, None]; im = Fn.conv2d(Fn.pad(im, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1)); im = Fn.conv2d(Fn.pad(im, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return im[:, 0]

# ------------------------------------------------------------------------------------------------------------ renderer
class Renderer:
    def __init__(s, scene, occluder_roles=("head", "margin", "sclera", "iris")):
        s.scene = scene; s.glctx = dr.RasterizeCudaContext()
        V, N, Tr, R = scene.merged(list(occluder_roles)); s.occ_roles = list(occluder_roles)
        s.oV, s.oN, s.oT, s.oR = T(V), T(N), T(Tr, torch.int32), T(R, torch.long)
        cV, cN, cT, _ = scene.merged(["cornea"]); s.cV, s.cN, s.cT = (T(cV), T(cN), T(cT, torch.int32)) if len(cT) else (None, None, None)
        s.leds = [L for L in scene.leds() if L["kind"] == "led"]
        s.glints = [L for L in scene.leds() if L["kind"] in ("glint", "image")]

    # -------------------------------------------------------------------------------- G-buffer of occluders (+ lashes)
    def raster(s, view, lashV=None, lashT=None):
        """rasterise occluders (+ lash tubes) in one z-buffer. Returns rast (1, Hs, Ws, 4), number of occluder triangles"""
        V, Tr = s.oV, s.oT; no = Tr.shape[0]
        if lashV is not None and lashV.shape[0]:
            Tr = torch.cat([Tr, lashT + V.shape[0]], 0); V = torch.cat([V, lashV], 0)
        clip = view.clip(V)[None].contiguous()
        rast, _ = dr.rasterize(s.glctx, clip, Tr.contiguous(), resolution=view.res)
        return rast, clip, Tr, no

    def gbuffer(s, view):
        """occluders only: visible role per sub-pixel (-1 = nothing), rig position, normal"""
        rast, clip, Tr, no = s.raster(view)
        tid = rast[..., 3].long() - 1
        role = torch.where(tid >= 0, s.oR[tid.clamp(min=0)], torch.full_like(tid, -1))[0]
        pos, _ = dr.interpolate(s.oV[None].contiguous(), rast, s.oT); nrm, _ = dr.interpolate(s.oN[None].contiguous(), rast, s.oT)
        nrm = nrm / (nrm.norm(dim=-1, keepdim=True) + 1e-9)
        return dict(role=role, pos=pos[0], nrm=nrm[0], rast=rast)

    # -------------------------------------------------------------------------------- lashes
    def lash_layers(s, view, P, R, rho, sides=6, focus=None, aper=None):
        focus = FOCUS if focus is None else focus; aper = APER if aper is None else aper
        """P (N, K, 3) lash centre lines, R radii (N, K) mm, rho (N) darkness -> transmission T (h, w) at camera pixels (defocus +
        PSF applied), coverage-weighted lash depth map (for figures), raw alpha (h, w) before blur"""
        if P.shape[0] == 0:
            one = torch.ones(view.h, view.w, device=dev); return one, torch.zeros_like(one), torch.zeros_like(one)
        V, Tl, lid = tube_mesh(P, R, sides)
        rast, clip, Tr, no = s.raster(view, V, Tl)
        tid = rast[..., 3:4].long() - 1; is_l = (tid >= no).float()
        # per-vertex attributes for the merged mesh: [is lash * rho, camera depth]
        z_all = torch.cat([(s.oV - view.C) @ view.fw, (V - view.C) @ view.fw])
        rho_v = torch.cat([torch.zeros(s.oV.shape[0], device=dev), rho[lid]])
        attr = torch.stack([rho_v, z_all], -1)[None].contiguous()
        A, _ = dr.interpolate(attr, rast, Tr)
        a_ss = A[..., 0:1] * is_l
        a_ss = dr.antialias(a_ss.contiguous(), rast, clip, Tr)                 # edge gradients wrt lash vertices
        z_ss = A[0, ..., 1] * is_l[0, ..., 0]
        # antialiasing spreads lash coverage onto neighbouring occluder pixels, whose lash depth reads 0: give them the nearest lash
        # depth (5 x 5 max-pool), else the focus distance (no defocus). (Bug before 2026-12-24 06:00: depth 0 -> the widest blur level.)
        zn = Fn.max_pool2d(z_ss[None, None], 5, 1, 2)[0, 0]; z_use = torch.where(z_ss > 0, z_ss, torch.where(zn > 0, zn, torch.full_like(zn, focus)))
        sig_ss = torch.sqrt(defocus_sigma(z_use, focus, aper, view.F) ** 2 + SIG0 ** 2)
        lv = torch.tensor(SIG_LEVELS, device=dev); ls = torch.log(sig_ss.clamp(SIG_LEVELS[0], SIG_LEVELS[-1]))   # levels start at 1.06 when SIG0 = 1.06
        lvl = torch.log(lv); i0 = (torch.searchsorted(lvl, ls.contiguous()) - 1).clamp(0, len(SIG_LEVELS) - 2).float()   # piecewise-linear in log sigma
        lo_, hi_ = lvl[i0.long()], lvl[i0.long() + 1]; f = ((ls - lo_) / (hi_ - lo_)).clamp(0, 1)
        a0 = a_ss[0, ..., 0]
        layers = []
        for k in range(len(SIG_LEVELS)):
            wk = torch.where(i0 == k, 1 - f, torch.zeros_like(f)) + torch.where(i0 == k - 1, f, torch.zeros_like(f))
            layers.append(box(a0 * wk, view.ss))
        Lr = torch.stack(layers)                                                # (levels, h, w)
        Tt = torch.ones(view.h, view.w, device=dev)
        for k in range(len(SIG_LEVELS)):
            if float(Lr[k].max()) <= 0: continue
            Tt = Tt * (1 - gauss_blur(Lr[k][None], SIG_LEVELS[k])[0].clamp(0, 0.999))
        zmap = box(z_ss * (a0 > 0), view.ss) / box((a0 > 0).float(), view.ss).clamp(min=1e-6)
        return Tt, zmap, box(a0, view.ss)

    # -------------------------------------------------------------------------------- LED shading and lash shadows
    def led_irradiance(s, pos, nrm, shadow_fn=None):
        """sum over the refit LEDs (diffuse role) of cd * beam(theta) * max(0, n.l) / r^2 at points pos (..., 3); shadow_fn(L, pos)
        -> transmission toward that LED"""
        E = torch.zeros(pos.shape[:-1], device=dev)
        for L in s.leds:
            d = T(L["pos"]) - pos; r2 = (d * d).sum(-1); l = d / r2.sqrt()[..., None]
            ct = (-(l * T(L["axis"])).sum(-1)).clamp(min=0); n_exp = math.log(0.5) / math.log(math.cos(math.radians(L["half"])))
            e = L["cd"] * ct ** n_exp * (nrm * l).sum(-1).clamp(min=0) / r2
            if shadow_fn is not None: e = e * shadow_fn(L, pos)
            E = E + e
        return E

    def shadow_ratio(s, view, gb, P, R, rho, res=1024, sides=6):
        """lash shadow ratio Sh (h, w) at camera pixels: irradiance with lash shadows / without, at the visible occluder surfaces"""
        if P.shape[0] == 0: return torch.ones(view.h, view.w, device=dev)
        V, Tl, lid = tube_mesh(P, R, sides); vis = gb["role"] >= 0; pos = gb["pos"]; nrm = gb["nrm"]
        cache = {}
        def tr(L, X):
            key = L["name"]
            if key not in cache:
                Lp = T(L["pos"]); c = (V.mean(0) - Lp); c = c / c.norm()
                upv = T([0.0, 1.0, 0.0]); rt = torch.cross(upv, c, dim=0); rt = rt / rt.norm(); up = torch.cross(c, rt, dim=0)
                dv = V - Lp; zl = dv @ c; ul = (dv @ rt) / zl; vl = (dv @ up) / zl
                half = float(torch.max(ul.abs().max(), vl.abs().max())) * 1.15
                clip = torch.stack([ul / half * zl, vl / half * zl, ((FAR + NEAR) / (FAR - NEAR)) * zl - 2 * FAR * NEAR / (FAR - NEAR), zl], -1)[None].contiguous()
                rast, _ = dr.rasterize(s.glctx, clip, Tl.contiguous(), resolution=[res, res])
                att, _ = dr.interpolate(torch.stack([rho[lid], zl], -1)[None].contiguous(), rast, Tl)
                cov = (rast[..., 3] > 0).float()[0]; op = att[0, ..., 0] * cov; dep = torch.where(cov > 0, att[0, ..., 1], torch.full_like(cov, 1e9))
                cache[key] = (Lp, c, rt, up, half, op, dep)
            Lp, c, rt, up, half, op, dep = cache[key]
            dX = X - Lp; zl = dX @ c; u = (dX @ rt) / zl / half; v = (dX @ up) / zl / half
            # soft shadow: blur the opacity map by the penumbra of a blocker ~ (receiver - blocker) in front of the receiver
            g = torch.stack([u, v], -1)[None]
            o = Fn.grid_sample(gauss_blur(op[None], max(0.6, L["radius"] / (half * float(zl.median())) * res * 0.25))[None], g.view(1, -1, 1, 2), align_corners=False).view(X.shape[:-1])
            d = Fn.grid_sample(dep[None, None], g.view(1, -1, 1, 2), mode="nearest", align_corners=False).view(X.shape[:-1])
            return 1 - o * (d < zl - 0.15).float()
        E0 = s.led_irradiance(pos, nrm); E1 = s.led_irradiance(pos, nrm, tr)
        ratio = torch.where(vis & (E0 > 0), E1 / E0.clamp(min=1e-12), torch.ones_like(E0))
        return box(ratio, view.ss)

    # -------------------------------------------------------------------------------- export check render (no data)
    def preview(s, view, albedo=None, P=None, R=None, rho=None, exposure=1.0):
        """a plain physical render of the exported scene for the Unity comparison: Lambert LED shading (refit LEDs, beams, 1/r^2)
        of the occluder meshes with per-role albedo, the glint twins mirrored in the cornea, and lashes (if given) as dark tubes.
        Returns linear radiance (h, w) and the visible role map (h, w) (majority over sub-pixels)."""
        gb = s.gbuffer(view); role = gb["role"]; pos, nrm = gb["pos"], gb["nrm"]
        alb = albedo or dict(head=0.55, margin=0.55, sclera=0.6, cornea=0.0, iris=0.25)
        a = torch.zeros_like(pos[..., 0])
        for i, r in enumerate(s.occ_roles): a = torch.where(role == i, torch.full_like(a, alb.get(r, 0.4)), a)
        Lr = a * s.led_irradiance(pos, nrm) / math.pi
        # glints: the cornea is a transparent glaze (as in Unity): its own pass, in front of the visible surface; mirror ray from the
        # cornea surface hits an LED glint sphere (glint twins and the mirror image)
        if s.cV is not None:
            rc, _ = dr.rasterize(s.glctx, view.clip(s.cV)[None].contiguous(), s.cT, resolution=view.res)
            cpos, _ = dr.interpolate(s.cV[None].contiguous(), rc, s.cT); cn, _ = dr.interpolate(s.cN[None].contiguous(), rc, s.cT)
            cpos, cn = cpos[0], cn[0] / (cn[0].norm(dim=-1, keepdim=True) + 1e-9); onc = rc[0, ..., 3] > 0
            zc = ((cpos - view.C) * view.fw).sum(-1); zs = torch.where(role >= 0, ((pos - view.C) * view.fw).sum(-1), torch.full_like(zc, 1e9))
            front = onc & (zc < zs + 1e-3)
            d = view.rays(); refl = d - 2 * (d * cn).sum(-1, keepdim=True) * cn
            for L in s.glints:
                c = T(L["pos"]); oc = cpos - c; b = (oc * refl).sum(-1); cc = (oc * oc).sum(-1) - max(L["radius"], 0.1) ** 2      # >= 0.1 mm so the sub-pixel mirror-image glint is sampled (position unchanged)
                hit = (b * b - cc > 0) & (b < 0) & front
                Lr = torch.where(hit, Lr + 50.0, Lr)
        rl = torch.stack([box((role == i).float(), view.ss) for i in range(len(s.occ_roles))])
        Lc = box(Lr, view.ss) * exposure
        if P is not None and P.shape[0]:
            Tt, _, _ = s.lash_layers(view, P, R, rho); Lc = Lc * Tt
        return Lc, rl.argmax(0), rl.max(0).values
