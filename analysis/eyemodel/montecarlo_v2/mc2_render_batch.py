"""Batched (multi-frame) version of mc2_render.Renderer.lash_layers for renderers WITHOUT occluders (the closed views: Renderer(scene,
occluder_roles=())): the same lash set posed differently in B frames, rendered in ONE nvdiffrast call per step (instanced mode: same
triangles, per-frame vertex positions), then the same antialiasing, depth layers and blur levels as lash_layers, on (B, h, w).
Identical image model; used by mc2_fit3 MC2_FAST for the per-frame pose fit (all closed scoring frames at once).
Check: mc2_render_batch.py (__main__) compares against lash_layers frame by frame (values and gradients)."""
import math, torch, torch.nn.functional as Fn
import nvdiffrast.torch as dr
import mc2_render as RD

def lash_layers_batch(R, view, P, Rad, rho, sides=6, focus=None, aper=None):
    """P (B, N, K, 3) the lashes posed per frame; Rad (N, K); rho (N) -> transmission T (B, h, w)"""
    assert R.oT.shape[0] == 0, "batched path: renderers without occluders only"
    focus = RD.FOCUS if focus is None else focus; aper = RD.APER if aper is None else aper
    B, N, K, _ = P.shape; dev = P.device
    if N == 0: return torch.ones(B, view.h, view.w, device=dev)
    V, Tl, lid = RD.tube_mesh(P.reshape(B * N, K, 3), Rad.repeat(B, 1), sides); nv = V.shape[0] // B
    V = V.reshape(B, nv, 3); Tl = Tl[:Tl.shape[0] // B].contiguous(); lid = lid[:nv]
    clip = view.clip(V.reshape(-1, 3)).reshape(B, nv, 4).contiguous()
    rast, _ = dr.rasterize(R.glctx, clip, Tl, resolution=view.res)
    is_l = (rast[..., 3:4] > 0).float()
    z = (V - view.C) @ view.fw; attr = torch.stack([rho[lid][None].expand(B, -1), z], -1).contiguous()
    A, _ = dr.interpolate(attr, rast, Tl)
    a_ss = dr.antialias((A[..., 0:1] * is_l).contiguous(), rast, clip, Tl)
    z_ss = A[..., 1] * is_l[..., 0]
    zn = Fn.max_pool2d(z_ss[:, None], 5, 1, 2)[:, 0]; z_use = torch.where(z_ss > 0, z_ss, torch.where(zn > 0, zn, torch.full_like(zn, focus)))
    sig_ss = torch.sqrt(RD.defocus_sigma(z_use, focus, aper, view.F) ** 2 + RD.SIG0 ** 2)
    lv = torch.tensor(RD.SIG_LEVELS, device=dev); ls = torch.log(sig_ss.clamp(RD.SIG_LEVELS[0], RD.SIG_LEVELS[-1]))
    lvl = torch.log(lv); i0 = (torch.searchsorted(lvl, ls.contiguous()) - 1).clamp(0, len(RD.SIG_LEVELS) - 2).float()
    lo_, hi_ = lvl[i0.long()], lvl[i0.long() + 1]; f = ((ls - lo_) / (hi_ - lo_)).clamp(0, 1)
    a0 = a_ss[..., 0]; Tt = torch.ones(B, view.h, view.w, device=dev)
    for k in range(len(RD.SIG_LEVELS)):
        wk = torch.where(i0 == k, 1 - f, torch.zeros_like(f)) + torch.where(i0 == k - 1, f, torch.zeros_like(f))
        Lk = RD.box(a0 * wk, view.ss)
        if float(Lk.max()) <= 0: continue
        Tt = Tt * (1 - RD.gauss_blur(Lk, RD.SIG_LEVELS[k]).clamp(0, 0.999))
    return Tt

if __name__ == "__main__":
    import os, sys, numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mc2_gpu; mc2_gpu.acquire("batched render check")
    import mc2_scene as SC, mc2_data as DA
    RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06
    z = np.load(DA.OUT + "step3/fit5/closed.npz"); P0 = torch.tensor(z["P3"], dtype=torch.float32, device=RD.dev)
    Rad = torch.full(P0.shape[:2], 0.045, device=RD.dev) * torch.linspace(1, 0.35, 21, device=RD.dev)[None]; rho = torch.full((len(P0),), 0.4, device=RD.dev)
    scene = SC.Scene(); Rc = RD.Renderer(scene, occluder_roles=()); v = RD.View(scene.cam, 480, 100, 520, 375, ss=2)
    shifts = [torch.tensor([dx, dy, 0.0], device=RD.dev) for dx, dy in ((0, 0), (0.3, 0.1), (-0.4, 0.2), (0.1, -0.3))]
    Pb = torch.stack([P0 + s for s in shifts]).requires_grad_(True)
    Tb = lash_layers_batch(Rc, v, Pb, Rad, rho); (Tb * torch.arange(Tb.numel(), device=RD.dev).reshape(Tb.shape).float().sin()).sum().backward(); gb = Pb.grad.clone()
    md, mg = 0.0, 0.0
    for j, s in enumerate(shifts):
        Pj = (P0 + s).clone().requires_grad_(True); Tj = Rc.lash_layers(v, Pj, Rad, rho)[0]
        (Tj * torch.arange(Tb.numel(), device=RD.dev).reshape(Tb.shape)[j].float().sin()).sum().backward()
        md = max(md, float((Tj - Tb[j]).abs().max())); mg = max(mg, float((Pj.grad - gb[j]).abs().max() / (Pj.grad.abs().max() + 1e-12)))
    print(f"BATCH CHECK: max |T batch - T single| {md:.2e}; max relative gradient difference {mg:.2e}")
