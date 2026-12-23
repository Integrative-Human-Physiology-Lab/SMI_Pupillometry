"""Fitting and held-out scoring for bm_core.BlurModel (repo .venv)."""
import math, time, numpy as np, torch
import bm_core as BC
dev = BC.dev

def charb(r, eps=2.0): return torch.sqrt(r * r + eps * eps) - eps

class FrameData:
    def __init__(s, M, t):
        s.t = t; s.box = BC.frame_box(M, t)
        with torch.no_grad(): _, src = M.render(t, s.box, nsub=1)
        X0, X1, Y0, Y1 = s.box; s.obs_np = M.R.frame(t)[Y0:Y1, X0:X1]
        s.mask_np = BC.eval_mask(M.R, src, s.obs_np)
        s.obs = torch.as_tensor(s.obs_np.astype(np.float32), device=dev); s.mask = torch.as_tensor(s.mask_np, device=dev)

def data_loss(M, fd):
    pred, _ = M.render(fd.t, fd.box); r = (pred - fd.obs)[fd.mask]; return charb(r).mean(), pred

def fit_shared(M, frames, fds, iters=600, batch=2, lam=(1.0, 1.0, 50.0, 0.01), lrs=None, log=None, seed=0):
    """all model parameters on the training frames (latent, background, lash radiance, per-frame pose and bias)"""
    lrs = lrs or dict(theta=0.05, bg=0.02, l_lash=0.02, dpose=0.003, bias=0.01, loge=0.01, rs=0.01)
    groups = [{"params": [getattr(M, k)], "lr": v} for k, v in lrs.items() if hasattr(M, k) and getattr(M, k).requires_grad]
    opt = torch.optim.Adam(groups); rng = np.random.default_rng(seed); t0 = time.time()
    for it in range(iters):
        opt.zero_grad(); tot = 0.0
        for t in rng.choice(frames, min(batch, len(frames)), replace=False):
            l, _ = data_loss(M, fds[int(t)]); (l / batch).backward(); tot += float(l) / batch
        pr = M.priors(*lam); pr.backward(); opt.step()
        if log and (it % 100 == 0 or it == iters - 1): log(f"  it {it} data {tot:.3f} prior {float(pr):.3f} e {float(M.e):.3f} rs {float(M.rs):.3f} l_lash {float(M.l_lash.exp()):.4f} ({time.time() - t0:.0f}s)")
    return M

def grid_pose(M, fd, grid=None):
    """coarse search of the frame's lid-angle offset (slide 0), loss after a median grey offset; sets M.dpose[t] = (best, 0, 0)"""
    import os
    grid = (np.array([0.0]) if os.environ.get("BM_SMOKE") else np.arange(-6.0, 6.01, 0.5)) if grid is None else grid
    t = fd.t; best = (np.inf, 0.0)
    with torch.no_grad():
        for da in grid:
            M.dpose[t] = torch.tensor([da, 0.0, 0.0], device=dev); pred, _ = M.render(t, fd.box)
            r = (pred - fd.obs)[fd.mask]; r = r - r.median(); l = float(charb(r).mean())
            if l < best[0]: best = (l, float(da))
        M.dpose[t] = torch.tensor([best[1], 0.0, 0.0], device=dev)
    return best[1]

def fit_testtime(M, fd, iters=120, pose=True):
    """held-out frame: ONLY its own pose refinement (3) and bias field (9) are fitted, everything else frozen (same for every predictor)"""
    t = fd.t; keep = {n: p.requires_grad for n, p in M.named_parameters()}
    for n, p in M.named_parameters(): p.requires_grad_(n in ("bias", "dpose"))
    with torch.no_grad(): M.bias[t] = 0; M.dpose[t] = 0
    if pose: grid_pose(M, fd)
    opt = torch.optim.Adam([{"params": [M.bias], "lr": 0.02}] + ([{"params": [M.dpose], "lr": 0.004}] if pose else []))
    for it in range(iters):
        opt.zero_grad(); l, _ = data_loss(M, fd); l.backward()
        with torch.no_grad():                                                # only frame t moves
            for p in (M.bias, M.dpose):
                g = p.grad; m = torch.zeros_like(g); m[t] = 1; g.mul_(m)
        opt.step()
    for n, p in M.named_parameters(): p.requires_grad_(keep[n])
    return M

def score(M, fd, band_only=True):
    with torch.no_grad(): pred, src = M.render(fd.t, fd.box)
    p = pred.cpu().numpy(); m = fd.mask_np; r = p[m] - fd.obs_np[m].astype(np.float32)
    return dict(rmse=float(np.sqrt(np.mean(r ** 2))), mae=float(np.mean(np.abs(r))), n=int(m.sum())), p
