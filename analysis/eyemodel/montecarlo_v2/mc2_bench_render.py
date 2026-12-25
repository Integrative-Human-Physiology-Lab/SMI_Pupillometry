"""Micro-benchmark of one nvdiffrast lash render (mc2_render.Renderer.lash_layers) on an f531 tile and a closed tile, fwd and fwd+bwd,
with ~80 strands of fit5, and its parts (tube mesh, raster, interpolate, antialias, the 9 blur levels). CUDA-synchronised wall times."""
import os, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("render micro-benchmark")
import numpy as np, torch, torch.nn.functional as Fn
import mc2_scene as SC, mc2_render as RD, mc2_data as DA
import nvdiffrast.torch as dr
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06; dev = RD.dev
z = np.load(DA.OUT + "step3/fit5/closed.npz"); P0 = torch.tensor(z["P3"], dtype=torch.float32, device=dev)
P0 = torch.cat([P0, P0 + torch.tensor([0.3, 0.0, 0.0], device=dev)])[:80]; N = len(P0)
Rr = torch.full(P0.shape[:2], 0.045, device=dev) * torch.linspace(1, 0.35, 21, device=dev)[None]; rho = torch.full((N,), 0.4, device=dev)
scene = SC.Scene(); Rf = RD.Renderer(scene); Rc = RD.Renderer(scene, occluder_roles=())
tiles = DA.tiles(); vf = RD.View(scene.cam, *tiles[1][1:5], ss=3); vcl = RD.View(scene.cam, 480, 100, 520, 375, ss=2)   # closed-tile SIZE and ss (placed over the f531 lashes so they are in view)
def T(f, n=10):
    f(); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t0) / n * 1000
out = {}
with torch.no_grad():
    for nm_, R_, v_ in (("f531", Rf, vf), ("closed", Rc, vcl)):
        Tt_, _, a_ = R_.lash_layers(v_, P0, Rr, rho); print(nm_, "lash coverage sum", float(a_.sum()), "T min", float(Tt_.min()), "grad enabled", torch.is_grad_enabled(), flush=True)
for nm, R, v in (("f531 tile (560x575, ss3, occluders)", Rf, vf), ("closed tile (520x375, ss2)", Rc, vcl)):
    out[nm + " fwd"] = T(lambda: R.lash_layers(v, P0, Rr, rho))
    def fb():
        P = P0.clone().requires_grad_(True); Tt = R.lash_layers(v, P, Rr, rho)[0]; Tt.sum().backward()
    out[nm + " fwd+bwd"] = T(fb)
    V, Tl, lid = RD.tube_mesh(P0, Rr); out[nm + " part: tube_mesh"] = T(lambda: RD.tube_mesh(P0, Rr))
    out[nm + " part: raster"] = T(lambda: R.raster(v, V, Tl)); rast, clip, Tr, no = R.raster(v, V, Tl)
    attr = torch.rand(1, clip.shape[1], 2, device=dev)
    out[nm + " part: interpolate"] = T(lambda: dr.interpolate(attr, rast, Tr)); A, _ = dr.interpolate(attr, rast, Tr)
    out[nm + " part: antialias"] = T(lambda: dr.antialias(A[..., :1].contiguous(), rast, clip, Tr))
    a0 = torch.rand(v.h * v.ss, v.w * v.ss, device=dev)
    def blur():
        for k, sg in enumerate(RD.SIG_LEVELS): RD.gauss_blur(RD.box(a0, v.ss)[None], sg)
    out[nm + " part: 9 blur levels"] = T(blur)
    out[nm + " sub-pixels (M)"] = v.h * v.ss * v.w * v.ss / 1e6
for k, val in out.items(): print(f"{k}: {val:.2f}" + ("" if "M)" in k else " ms"), flush=True)
