"""Differentiable Shadow Mapping (Worchel & Alexa, CVPR 2023) for the BN lash scene with the AUTHORS' pipeline end to end:
diffshadow 0.1.1 (TOOLS/DSM/src) render_shadow_map -> filter_shadow_map(antialias=True, kernel) -> compute_visibility, on the
REAL nvdiffrast 0.4.0 CUDA rasteriser (dr.RasterizeCudaContext, dr.interpolate, dr.antialias), built here with CUDA 12.4 + MSVC 14.44.
This replaces T7's pure-PyTorch stand-in (dsm_core.py: Gaussian splat of strand points + analytic globe depth) and keeps its API
(Frame(lash_tuple, None, rec, L0).visibility(Le, sigma_f=None)), so T7's gradient check and fit run unchanged on the same scenes.

Geometry (units mm, geom_bn eye frame, globe centre at the origin, as T7):
- lashes: each detector strand (lash3d bundle, posed per frame; dsm/data/<rid>.npz) becomes a closed 6-sided TUBE mesh, radius =
  the strand's measured width / 2 at each point (T7's width_mm). Strands longer than 15 mm end to end are dropped (as T7).
- globe: a UV sphere r 12 mm (256 x 128 quads; chord sag 0.001 mm), so the shadow map's background depth is the rasterised globe,
  and its silhouette edge is antialiased by nvdiffrast (the term T7's splat lacked).
- light: diffshadow SpotLights, look-at from Le toward the lash/receiver centroid, fov fixed per frame from the start light (as T7),
  near 1 mm, far |Le| + 50 mm, NMAP x NMAP map (default 2048: 0.02 mm per texel at the lashes, lashes 4-10 texels wide).
- filter: the same Gaussian as T7 (1.2 deg source penumbra at an 8 mm caster gap), passed to diffshadow.filter_shadow_map.
- receivers: moved BIAS = 0.15 mm toward the light (T7's depth bias), then diffshadow.compute_visibility (VSM, Chebyshev).
"""
import importlib, math, sys, numpy as np, torch
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/TOOLS/DSM/src")
import nvdiffrast.torch as dr
import diffshadow as ds
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T7_new_families/code")
import dsm_core as T7                         # T7's helpers reused verbatim: sdir, densify (not used for meshes), exact_visibility, seg_dist
DEV = "cuda"; NMAP = 2048; SRC_ALPHA = T7.SRC_ALPHA; GAP_MM = T7.GAP_MM; BIAS = 0.15; VAR_MIN = 1e-3; NSIDE = 6
sdir = T7.sdir; densify = T7.densify; exact_visibility = T7.exact_visibility; seg_dist = T7.seg_dist
_CTX = None
def ctx():
    global _CTX
    if _CTX is None: _CTX = dr.RasterizeCudaContext(device=DEV)
    return _CTX
def _sphere(r=12.0, nu=256, nv=128):
    th = np.linspace(0, np.pi, nv + 1); ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij"); V = np.stack([r * np.sin(T) * np.cos(P), r * np.cos(T), r * np.sin(T) * np.sin(P)], -1).reshape(-1, 3)
    F = []
    for i in range(nv):
        for j in range(nu):
            a = i * nu + j; b = i * nu + (j + 1) % nu; c = (i + 1) * nu + j; d = (i + 1) * nu + (j + 1) % nu; F += [[a, c, b], [b, c, d]]
    return V.astype(np.float32), np.array(F, np.int32)
SPH_V, SPH_F = _sphere()
def strand_polylines(lash, strand, point, width):
    out = []
    for s in np.unique(strand):
        i = np.where(strand == s)[0]; i = i[np.argsort(point[i])]
        if len(i) < 2 or np.linalg.norm(lash[i[-1]] - lash[i[0]]) > 15: continue
        out.append((lash[i], width[i]))
    return out
def tube_mesh(polys, nside=NSIDE):
    """closed tubes (with end caps) around each polyline; radius = width/2 per point; parallel-transported frames"""
    V, F = [], []; off = 0
    for q, w in polys:
        n = len(q); t = np.gradient(q, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        a = np.cross(t[0], [0.0, 1.0, 0.0]); a = a if np.linalg.norm(a) > 1e-6 else np.cross(t[0], [1.0, 0.0, 0.0]); a /= np.linalg.norm(a)
        rings = []
        for k in range(n):
            if k: a = a - (a @ t[k]) * t[k]; a /= max(np.linalg.norm(a), 1e-9)
            b = np.cross(t[k], a); ang = 2 * np.pi * np.arange(nside) / nside
            rings.append(q[k] + (w[k] / 2) * (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b))
        R = np.concatenate(rings); V += [R, q[[0]], q[[-1]]]; c0 = off + n * nside; c1 = c0 + 1
        for k in range(n - 1):
            for j in range(nside):
                a0 = off + k * nside + j; a1 = off + k * nside + (j + 1) % nside; b0 = a0 + nside; b1 = a1 + nside; F += [[a0, b0, a1], [a1, b0, b1]]
        for j in range(nside):
            F += [[c0, off + (j + 1) % nside, off + j], [c1, off + (n - 1) * nside + j, off + (n - 1) * nside + (j + 1) % nside]]
        off += n * nside + 2
    return np.concatenate(V).astype(np.float32), np.array(F, np.int32)
class Frame:
    def __init__(s, lash, width, rec, L0, step=0.02, with_globe=True):
        if isinstance(lash, tuple): polys = strand_polylines(*lash)
        else: raise ValueError("pass (lash, strand, point, width_mm)")
        s.polys = polys; lv, lf = tube_mesh(polys); s.n_lash_tri = len(lf)
        if with_globe: V = np.concatenate([lv, SPH_V]); F = np.concatenate([lf, SPH_F + len(lv)])
        else: V, F = lv, lf
        s.V = torch.tensor(V, device=DEV)[None]; s.F = torch.tensor(F, device=DEV)
        s.P = torch.tensor(np.concatenate([q for q, _ in polys]), dtype=torch.float32, device=DEV)
        s.rec = torch.tensor(rec, dtype=torch.float32, device=DEV)
        s.target = torch.tensor(np.r_[s.P.cpu().numpy(), rec[::50]].mean(0), dtype=torch.float32, device=DEV)
        with torch.no_grad():
            L0t = torch.tensor(L0, dtype=torch.float32, device=DEV); f = s.target - L0t; f = f / f.norm()
            r = torch.linalg.cross(f, torch.tensor([0.0, 1.0, 0.0], device=DEV)); r = r / r.norm(); u = torch.linalg.cross(r, f)
            allp = torch.cat([s.P, s.rec]) - L0t; z = allp @ f; th = torch.maximum((allp @ r / z).abs().max(), (allp @ u / z).abs().max())
            s.tanh = float(th) * 1.15
        s.fovy = 2 * math.degrees(math.atan(s.tanh))
    def light(s, Le):
        view = ds.create_lookat_matrix(Le[None], s.target[None], torch.tensor([[0.0, 1.0, 0.0]], device=DEV), device=DEV)
        far = Le.norm().detach() + 50.0
        return ds.SpotLights(view, torch.tensor([s.fovy], device=DEV), torch.tensor([1.0], device=DEV), far[None], (NMAP, NMAP))
    def shadow_map(s, Le, sigma_f=None, antialias=True):
        L = s.light(Le); sm = ds.render_shadow_map(ctx(), s.V, s.F, None, L, method=ds.ShadowMethod.VarianceShadowMaps)
        if sigma_f is None: sigma_f = 0.5 * SRC_ALPHA * GAP_MM / float(Le.norm()) / (2 * s.tanh / NMAP)
        ker = None
        if sigma_f > 0.3:
            KR = int(math.ceil(3 * sigma_f)); t_ = torch.arange(-KR, KR + 1, device=DEV, dtype=torch.float32); k1 = torch.exp(-t_ ** 2 / (2 * sigma_f ** 2)); ker = k1[:, None] * k1[None]; ker = ker / ker.sum()
        return ds.filter_shadow_map(sm, antialias=antialias, kernel=ker), L
    def visibility(s, Le, sigma_f=None, return_map=False, antialias=True):
        sm, L = s.shadow_map(Le, sigma_f, antialias)
        toL = Le[None] - s.rec; recb = s.rec + BIAS * toL / toL.norm(dim=1, keepdim=True)
        vis = ds.compute_visibility(sm, recb[None, None, None], variance_min=VAR_MIN).reshape(-1)
        if return_map: return vis, sm
        return vis
