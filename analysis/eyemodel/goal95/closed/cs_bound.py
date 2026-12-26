"""Model-free bound for ANY static lash picture: build frames are aligned to one another (6-dof pose + smooth bend D, groupwise), stacked (weighted median)
in the closed reference, and scored on held-out TRAIN frames with the unchanged standard fit (6-dof pose + 3x3 gain; the bend of the held-out frame is
predicted from the build frames, never fitted, except in the 'oracle' rows). usage: cs_bound.py build TAG [rounds] | cs_bound.py eval TAG ; env DEV=1 (val = 10 train frames), ALL=1"""
import sys; MODE, TAG = sys.argv[1], sys.argv[2]
from cs_core import *
SH = 13.36 + 2.0; H2 = Hh + 2 * PAD; NG = [int(x) for x in os.environ.get("NG", "5,13").split(",")]
cy, cx = torch.meshgrid(torch.arange(Y0 - PAD, Y0 - PAD + H2, device=dev, dtype=torch.float32), torch.arange(0, Ww, device=dev, dtype=torch.float32), indexing="ij")
def shell(r=SH):
    dr = ray(cx, cy); b = (dr * C0).sum(-1); cc = (C0 * C0).sum() - r * r; return C0 + dr * (-b - torch.sqrt(torch.clamp(b * b - cc, min=1e-4)))[..., None]
XS = shell()
def fwd(p, D):
    """canonical canvas px -> frame px"""
    u, v, _ = proj(XS @ Rt(p).T + p[3:6]); 
    if D is not None: d = field(D[None])[0]; u, v = u + d[0], v + d[1]
    return u, v
def fr(img, u, v, mode="bicubic"):
    g = torch.stack([u / (Ww - 1) * 2 - 1, (v - Y0) / (Hh - 1) * 2 - 1], -1)[None]; return Fn.grid_sample(img[None, None], g, mode=mode, padding_mode="border", align_corners=True)[0, 0]
def inside(u, v): return ((v >= Y0) & (v <= Y0 + Hh - 1) & (u >= 0) & (u <= Ww - 1)).float()
def hpm(x, m, s=6.0): return (x - gblur((x * m)[None, None], s)[0, 0] / gblur(m[None, None], s)[0, 0].clamp(min=1e-2)) * m
def blurm(x, s): return x if s <= 0 else gblur(x[None, None], s)[0, 0]
def wmed(S, W):
    """weighted median over frames, chunked by rows; S (n,H,W)"""
    out = np.zeros(S.shape[1:], np.float32); ok = W.sum(0)
    for r in range(0, S.shape[1], 24):
        s, w = S[:, r:r + 24], W[:, r:r + 24]; o = np.argsort(s, 0); c = np.cumsum(np.take_along_axis(w, o, 0), 0); k = (c >= 0.5 * c[-1:]).argmax(0); out[r:r + 24] = np.take_along_axis(np.take_along_axis(s, o, 0), k[None], 0)[0]
    return out, ok
def warp(g, p, D):
    with torch.no_grad(): u, v = fwd(p, D); i = inside(u, v); m = fr(mskT[g], u, v, "bilinear") * i; return fr(obsT[g], u, v).cpu().numpy().astype(np.float32), ((m > 0.95).float() * 0.99 + 0.01 * i).cpu().numpy().astype(np.float32)
CF = float(os.environ.get('CF', '3'))      # coarse-to-fine: difference image blurred by CF px at the start, 0 from 60 % of the iterations
def align(g, p, D, T, Tm, its, lr=0.03, pri=(0.02, 0.05), sm=0.004):
    """pose + bend of one build frame against the current stack (high-pass images, robust)"""
    p = p.clone(); d0 = torch.zeros(6, device=dev, requires_grad=True); D = D.clone().requires_grad_(); op = torch.optim.Adam([dict(params=[d0], lr=lr * 0.5), dict(params=[D], lr=lr * 5)])
    for i_ in range(its):
        bs = CF * max(0.0, 1 - i_ / (0.6 * its)); bs = 0 if bs < 0.5 else bs; op.zero_grad(); u, v = fwd(p + d0, D); m = fr(mskT[g], u, v, "bilinear") * inside(u, v) * Tm; a = fr(obsT[g], u, v)
        l = (charb(blurm(hpm(a, m) - hpm(T, m), bs)) * (1 + bs) * m).sum() / m.sum() + pri[0] * (d0[:3] ** 2).sum() + pri[1] * (d0[3:] ** 2).sum() + sm * (((D[:, 1:] - D[:, :-1]) ** 2).mean() + ((D[:, :, 1:] - D[:, :, :-1]) ** 2).mean()) + 1e-3 * (D ** 2).mean()
        l.backward(); op.step()
    return (p + d0).detach(), D.detach(), float(l)
if __name__ == "__main__" and MODE == "build":
    RO = int(sys.argv[3]) if len(sys.argv) > 3 else 5; ITS = int(os.environ.get("ITS", "60")); S = TR if not os.environ.get("SUB") else TR[::int(os.environ["SUB"])]
    P = {g: T32(pose0(g)) for g in S}; D = {g: torch.zeros(2, *NG, device=dev) for g in S}
    if os.environ.get("MODEL"):    # start = the motion of a strand model fitted on the same build frames only
        zz = np.load(OUT95 + f"str_{os.environ['MODEL']}.npz"); gm = [int(x) for x in zz["TR"]]; assert not set(gm) & set(HE); P = {g: T32(zz["p"][gm.index(g)]) for g in S}; D = {g: T32(np.einsum("k,kchw->chw", zz["z"][gm.index(g)], zz["PU"])) for g in S}
    if os.environ.get("WARMB"):    # start poses / bends of further frames: GP on (time, own margin pose) from a finished build
        zz = np.load(OUT95 + f"bound_{os.environ['WARMB']}.npz"); gs = zz["g"].astype(float); q0 = np.stack([pose0(int(g)) for g in gs])
        def gpw(g, Y, tl, pl, nz):
            Y = Y.reshape(len(gs), -1); f = lambda ps: ps[:, [0, 2, 3, 4]] / np.array(pl); k = lambda ta, A, tb, B: 0.3 * np.exp(-0.5 * (ta[:, None] - tb[None]) ** 2 / tl ** 2) + 0.7 * np.exp(-0.5 * ((A[:, None] - B[None]) ** 2).sum(-1)); A = f(q0); mu = Y.mean(0)
            return ((k(np.array([float(g)]), f(pose0(g)[None]), gs, A) @ np.linalg.solve(k(gs, A, gs, A) + nz * np.eye(len(gs)), Y - mu))[0] + mu).astype(np.float32)
        P = {g: T32(pose0(g) + gpw(g, zz["P"] - q0, 20.0, (1.6, 1.0, 0.6, 0.6), 0.1)) for g in S}; D = {g: T32(gpw(g, zz["D"], 80.0, (3.2, 2.0, 1.2, 1.2), 0.03).reshape(zz["D"].shape[1:])) for g in S}
    w = np.array([WT[g] for g in S], np.float32)[:, None, None]; t0 = time.time()
    for r in range(RO + 1):
        st = [warp(g, P[g], D[g]) for g in S]; C = np.stack([a for a, _ in st]); W = np.stack([m for _, m in st]) * w; T, ok = wmed(C, W); cr = np.median([hp_corr(c, T, (m > 0.5)) for c, m in list(zip(C, W / w))[::max(1, len(S) // 25)]])
        print("round", r, "build frames vs stack hp_r %.3f" % cr, f"{time.time()-t0:.0f}s", flush=True); np.savez_compressed(OUT95 + f"bound_{TAG}.npz", T=T, ok=ok, g=S, P=np.stack([P[g].cpu().numpy() for g in S]), D=np.stack([D[g].cpu().numpy() for g in S]), w=w[:, 0, 0])
        if r == RO: break
        Tt, Tm = T32(T), T32((ok > 0.15 * w.sum()).astype(np.float32))
        for g in S: P[g], D[g], _ = align(g, P[g], D[g], Tt, Tm, ITS)
        mD = sum(D.values()) / len(S); D = {g: D[g] - mD for g in S}; gpu_lock.between()
