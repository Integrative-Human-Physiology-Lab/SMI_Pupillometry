"""SHADOW REMOVER (IDEAS #179): a network that estimates the dimming layer T (log units, >= 0) that lashes and clumps throw on the eye; picture without shadow = black + (picture - black) * exp(T).
Trained on real open frames of 4 people with planted shadows (single lashes, clumps with holes sharing a tip, broad lid shade), noise and 4x4 rounding like the recorder; tested on the other 4 people. Only a dimming layer can be changed, nothing is painted.
First loss (plain mean error) gave a net that always said 'no shadow'; now shadow and no-shadow areas count equally. Shape safety: pupils are bent by known odd shapes during training, so round is never the safe guess; tested in shadow_remover_test.py. Data stay on this PC. Tricks used: planted truth, people left out, clumps with holes, recorder rounding. Left out: movement (one frame only), 3D lashes, real recorder.
usage: crops | train FOLD minutes"""
import os, sys, time, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); O = "D:/Komisaruk_Lab/Iris Study/EDGE_RELIABILITY/shadow_goal/"; FOLD = {"A": ("BN", "CL", "DB", "KC"), "B": ("LU", "ML", "NS", "WT")}; S = 704      # people a fold is TRAINED on
def data():
    sys.path.insert(0, os.path.join(HERE, "eyemodel", "goal95_physics")); c = os.getcwd(); os.chdir(sys.path[0]); from px_common import DAT; d = os.path.abspath(DAT) + "/"; os.chdir(c); return d
def crops():
    D = np.load(O + "points.npy", allow_pickle=True); d = data(); C = {}; X = []; M = []; z = np.load(d + "cover_BNL_meta.npz"); ix = {int(f): i for i, f in enumerate(z["W"])}; nb = {ix[int(q[1])]: (ix[int(q[2])], ix[int(q[3])]) for q in z["PK"]}
    for m in D:
        t = m["tag"]; f = m["f"]; R = float(np.median(np.hypot(*(m["P"] - m["c"]).T)))
        if t not in C: C[t] = np.load(d + ("cover_BNL.npy" if t == "BNL" else f"local_cache_{t}.npy"), mmap_mode="r")
        for i in (nb.get(f, ()) if t == "BNL" else (f - 1, f + 1)):
            im = np.asarray(C[t][i]); x, y = (int(round(v)) - S // 2 for v in m["c"]); p = np.pad(im, S // 2, mode="edge")[y + S // 2:y + S // 2 + S, x + S // 2:x + S // 2 + S]
            if p.shape == (S, S) and np.percentile(p, 90) > 25: X.append(p); M.append((t, i, R))
    np.save(O + "remover_crops.npy", np.array(X)); np.save(O + "remover_meta.npy", np.array(M, object), allow_pickle=True); from collections import Counter; print(len(X), Counter(t[:2] for t, *_ in M), "pupil radius", np.percentile([r for *_, r in M], [5, 50, 95]).round())
def net_(c=40):
    import torch.nn as nn, torch, torch.nn.functional as F
    class DC(nn.Module):
        def __init__(s, a, b): super().__init__(); s.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU()); s.k = nn.Conv2d(a, b, 1)
        def forward(s, x): return s.f(x) + s.k(x)
    class Net(nn.Module):
        def __init__(s): super().__init__(); w = [c, 2 * c, 4 * c, 6 * c, 6 * c]; s.d = nn.ModuleList([DC(2 if i == 0 else w[i - 1], w[i]) for i in range(5)]); s.u = nn.ModuleList([DC(w[i + 1] + w[i], w[i]) for i in (3, 2, 1, 0)]); s.o = nn.Conv2d(c, 1, 1); nn.init.constant_(s.o.bias, -2.)
        def forward(s, x):
            h = []
            for i, d in enumerate(s.d): x = d(x if i == 0 else F.max_pool2d(x, 2)); h.append(x)
            for i, u in enumerate(s.u): x = u(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), h[3 - i]], 1))
            return F.softplus(s.o(x).float())
    return Net()
def prep(J):      # J: B,1,H,W grey 0-255 at half size -> 2 channels
    import torch; L = torch.log(J.clamp(0, 255) + 6); m = L.flatten(1).median(1)[0].view(-1, 1, 1, 1); return torch.cat([(L - m), J / 128 - 1], 1)
def blur(I, s):
    import torch, torch.nn.functional as F; r = int(3 * s) + 1; x = torch.arange(-r, r + 1, device=I.device).float(); g = torch.exp(-x * x / 2 / s / s); g /= g.sum(); c = I.shape[1]; return F.conv2d(F.conv2d(F.pad(I, (r, r, r, r), mode="replicate"), g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c), g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
def shadows(B, H, R, dev):
    """dimming layer at half size: lines at 6 softness levels; clumps = lines that share a tip, with a partly filled web; lid shade from above. R = pupil radius (half px)"""
    import torch; U = lambda a, b, *s: a + (b - a) * torch.rand(*s, device=dev); SG = (1., 1.6, 2.4, 3.4, 4.8, 7.); T = torch.zeros(B, 1, H, H, device=dev); M = 120; u = torch.linspace(0, 1, M, device=dev)
    for k, sg in enumerate(SG):
        K = int(torch.randint(1, 7, (1,))); on = (torch.rand(B, K, device=dev) < .6).float(); t = U(-math.pi * .95, -.05 * math.pi, B, K); rr = R.view(B, 1) * U(.3, 1.6, B, K); end = torch.stack([H / 2 + rr * torch.cos(t), H / 2 + rr * torch.sin(t)], -1)
        cl = torch.rand(B, 1, device=dev) < .4; end = torch.where(cl[..., None], end[:, :1] + torch.randn(B, K, 2, device=dev) * 5, end); a = -math.pi / 2 + U(-.7, .7, B, 1) + torch.randn(B, K, device=dev) * U(.08, .5, B, 1); L = U(40, 220, B, K); bend = U(-1., 1., B, K); th = a[..., None] + bend[..., None] * u; P = end[:, :, None] + (torch.stack([torch.cos(th), torch.sin(th)], -1) * (L[..., None, None] / M)).cumsum(2)
        w = on[..., None] * U(.05, .55, B, K, 1) * (1 - (1 - u) ** 6) * L[..., None] / M; q = P.round().long(); ok = ((q >= 0) & (q < H)).all(-1); i = torch.arange(B, device=dev).view(B, 1, 1) * H * H + q[..., 1].clamp(0, H - 1) * H + q[..., 0].clamp(0, H - 1); T = T + blur(torch.zeros(B * H * H, device=dev).index_add(0, i.flatten(), (w * ok).flatten()).view(B, 1, H, H), sg) * 2.5066 * sg
    n = blur(torch.randn(B, 1, H, H, device=dev), 9.); n = n / n.flatten(1).std(1).view(B, 1, 1, 1); web = (torch.rand(B, 1, 1, 1, device=dev) < .35) * U(0, 1.2, B, 1, 1, 1); T = T + web * T * torch.sigmoid(n * 3)
    y = torch.arange(H, device=dev).view(1, 1, H, 1) - (H / 2 - R.view(B, 1, 1, 1) * U(.2, 1.6, B, 1, 1, 1)) + torch.linspace(-1, 1, H, device=dev).view(1, 1, 1, H) * U(-30, 30, B, 1, 1, 1); T = T + (torch.rand(B, 1, 1, 1, device=dev) < .5) * U(0, .8, B, 1, 1, 1) * torch.sigmoid(-y / U(4, 25, B, 1, 1, 1)); keep = (torch.rand(B, 1, 1, 1, device=dev) < .88).float(); return T.clamp(max=1.6) * keep
def bend_(I, R, dev, amp=.05):       # known odd pupil shapes: radius changes with angle, fading out away from the edge
    import torch, torch.nn.functional as F; B, _, H, _ = I.shape; g = torch.arange(H, device=dev).float() - H / 2 + .5; y, x = torch.meshgrid(g, g, indexing="ij"); r = (x * x + y * y).sqrt(); t = torch.atan2(y, x); f = 0
    for k in (2, 3, 4, 5, 7, 9): f = f + amp / k ** .7 * torch.randn(B, 1, 1, device=dev) * torch.cos(k * t + 6.283 * torch.rand(B, 1, 1, device=dev))
    w = torch.exp(-((r[None] - R.view(B, 1, 1)) / (.5 * R.view(B, 1, 1))) ** 2); s = 1 - f * w; return F.grid_sample(I, torch.stack([x * s, y * s], -1) / (H / 2), mode="bilinear", padding_mode="border", align_corners=False)
def recorder(I, dev):                 # noise + rounding of 4x4 blocks
    import torch; B, _, H, W = I.shape; I = I + torch.randn_like(I) * (.5 + 2 * torch.rand(B, 1, 1, 1, device=dev)); k = torch.arange(4, device=dev).float(); D = torch.cos((2 * k[None] + 1) * k[:, None] * math.pi / 8) * math.sqrt(.5); D[0] /= math.sqrt(2); b = I.view(B, H // 4, 4, W // 4, 4).permute(0, 1, 3, 2, 4); f = D @ b @ D.T; q = (.625 * 2 ** ((20 + 12 * torch.rand(B, device=dev)) / 6)).view(B, 1, 1, 1, 1); dc = f[..., :1, :1].clone(); f = torch.sign(f) * torch.floor(f.abs() / q + 1 / 3) * q; f[..., :1, :1] = dc; return (D.T @ f @ D).permute(0, 1, 3, 2, 4).reshape(B, 1, H, W).clamp(0, 255).round()
def make(X, R, dev):
    import torch, torch.nn.functional as F; I = X.to(dev).float()[:, None]; R = R.to(dev).float(); B = len(I)
    if torch.rand(1) < .5: I = I.flip(3)
    I = bend_(I, R, dev); blk = torch.quantile(I[:, :, ::4, ::4].flatten(1), .005, 1).view(B, 1, 1, 1); T = shadows(B, S // 2, R / 2, dev); Tf = F.interpolate(T, scale_factor=2, mode="bilinear", align_corners=False); J = recorder(blk + (I - blk) * torch.exp(-Tf), dev); return prep(F.avg_pool2d(J, 2)), T
def train(fold, minutes):
    sys.path.insert(0, os.path.join(HERE, "eyemodel", "montecarlo_v2")); import mc2_gpu; mc2_gpu.acquire("shadow remover " + fold); import torch; dev = "cuda"; M = np.load(O + "remover_meta.npy", allow_pickle=True); who = np.array([m[0][:2] for m in M]); X = np.load(O + "remover_crops.npy", mmap_mode="r"); K = [np.flatnonzero(who == p) for p in FOLD[fold]]; K = [k for k in K if len(k)]; RR = np.array([float(m[2]) for m in M]); torch.manual_seed(5); g = np.random.default_rng(5); n = net_().to(dev).to(memory_format=torch.channels_last); ema = {k: v.clone() for k, v in n.state_dict().items()}; opt = torch.optim.AdamW(n.parameters(), 1.5e-3, weight_decay=1e-3); sc = torch.amp.GradScaler(); t0 = time.time(); i = 0; h = S // 2; yy, xx = np.mgrid[:h, :h] - h / 2 + .5; rad = torch.from_numpy(np.hypot(xx, yy)).float().to(dev)[None, None]; log = []; ba = 5
    while True:
        f = (time.time() - t0) / 60 / minutes
        if f >= 1: break
        for q in opt.param_groups: q["lr"] = 1.5e-3 * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * f)))
        b = np.sort([g.choice(K[g.integers(len(K))]) for _ in range(ba)]); x, T = make(torch.from_numpy(np.stack([X[k] for k in b])), torch.from_numpy(RR[b]), dev); Rb = torch.from_numpy(RR[b] / 2).float().to(dev).view(-1, 1, 1, 1); w = .15 + torch.exp(-((rad - Rb) / 14) ** 2) * 2 + (rad < 1.6 * Rb) * .5
        with torch.autocast("cuda", torch.float16): p = n(x.to(memory_format=torch.channels_last))
        sh = T > .02; e = (p - T).abs(); q_ = e * e / (e + .1); l1 = (w * e).sum() / w.sum(); l = (w * q_ * sh).sum() / (w * sh).sum().clamp(min=1) + (w * q_ * ~sh).sum() / (w * ~sh).sum() + .5 * (w * (blur(p, 3.) - blur(T, 3.)) ** 2).sum() / w.sum() * 4; opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); sc.step(opt); sc.update(); i += 1; log.append((float(l1), float((w * T).sum() / w.sum())))
        with torch.no_grad():
            for k, v in n.state_dict().items(): ema[k].lerp_(v, .003) if v.is_floating_point() else ema[k].copy_(v)
        if i % int(os.environ.get('EV', 500)) == 0: a = np.mean(log[-int(os.environ.get('EV', 500)):], 0); print("%s step %d, %.1f min, left over %.4f of %.4f shadow = %.2f, %.1f GB" % (fold, i, (time.time() - t0) / 60, *a, a[0] / a[1], torch.cuda.max_memory_allocated() / 2 ** 30), flush=True); torch.save(ema, O + f"remover_{fold}{os.environ.get('TAG', '')}.pt")
    torch.save(ema, O + f"remover_{fold}{os.environ.get('TAG', '')}.pt"); mc2_gpu.release(); print("END remover", fold, flush=True)
if __name__ == "__main__": crops() if sys.argv[1] == "crops" else train(sys.argv[2], float(sys.argv[3]))
