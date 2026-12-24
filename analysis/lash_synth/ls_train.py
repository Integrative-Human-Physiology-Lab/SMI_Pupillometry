"""lash_synth/ls_train.py -- ONLINE synthetic training of LashNet (a) and LashFree (b) on the local GPU, one time-boxed chunk per call.
Each step renders a fresh batch of synthetic 3-frame sequences on the GPU (ls_scene; nothing is stored, nothing from the study is
read) and takes one optimiser step of both networks. Chunks resume from the checkpoint; ls_train_driver.py runs several with GPU-lock
releases in between.
    python ls_train.py --minutes 25 [--bs 4] [--size 256]"""
import os, sys, time, json, argparse, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/"
ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--size", type=int, default=256)
ap.add_argument("--lr_a", type=float, default=1e-4); ap.add_argument("--lr_b", type=float, default=4e-4); ap.add_argument("--ckpt", default=OUT + "weights/ckpt_train.pt")
ap.add_argument("--max_steps", type=int, default=100000)
a = ap.parse_args()
import ls_gpu; ls_gpu.acquire("train chunk")
import torch, torch.nn.functional as F
import ls_scene as LS, ls_nets as N
dev = "cuda"; torch.backends.cudnn.benchmark = True
A, B = N.LashNet(pretrained=True).to(dev), N.LashFree().to(dev)
oA = torch.optim.AdamW(A.parameters(), lr=a.lr_a, weight_decay=1e-4); oB = torch.optim.AdamW(B.parameters(), lr=a.lr_b, weight_decay=1e-4)
scaler = torch.amp.GradScaler("cuda"); step = 0; hist = []
if os.path.exists(a.ckpt):
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    A.load_state_dict(ck["A"]); B.load_state_dict(ck["B"]); oA.load_state_dict(ck["oA"]); oB.load_state_dict(ck["oB"]); scaler.load_state_dict(ck["scaler"]); step = ck["step"]; hist = ck.get("hist", [])
    print(f"resumed at step {step}", flush=True)
log = open(OUT + "logs/train.log", "a")
def save():
    tmp = a.ckpt + ".tmp"; torch.save(dict(A=A.state_dict(), B=B.state_dict(), oA=oA.state_dict(), oB=oB.state_dict(), scaler=scaler.state_dict(), step=step, hist=hist), tmp)
    os.replace(tmp, a.ckpt)
    torch.save(A.state_dict(), OUT + "weights/lashnet_latest.pt"); torch.save(B.state_dict(), OUT + "weights/lashfree_latest.pt")

def lr_at(s, base, warm=300, total=a.max_steps): return base * min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(s, total) / total)) * 0.9 + 0.1)

TKEYS = ("alpha", "shadow", "refl", "ocos", "osin", "lashfree", "sdf", "fiss")
def render_ok(seed):
    """one training sequence; a render with any non-finite value is logged and re-drawn (seed + 5e6)"""
    for tries in range(4):
        rng = np.random.default_rng(seed); p = LS.sample_params(rng)
        if rng.random() < 0.08: p["lash"] = dict(strands=[], clumps=[], strays=[])          # lash-free sequences: no hallucination
        x0, y0 = LS.lash_window(p, rng, a.size, a.size)
        with torch.no_grad(): o = LS.render_seq(p, x0, y0, a.size, a.size, dev=dev, noise_seed=seed)
        if all(bool(torch.isfinite(o[k]).all()) for k in ("obs",) + TKEYS): return o, rng
        open(OUT + "logs/nan_seeds.txt", "a").write(f"{seed} window {x0} {y0}\n"); seed += 5_000_000
    raise RuntimeError("4 non-finite renders in a row")

def recal_bn(n=40):
    """re-estimate LashNet's BatchNorm running statistics (cumulative average over n fresh batches, train-mode forward, no grad)"""
    for m in A.modules():
        if isinstance(m, torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None
    A.train()
    with torch.no_grad():
        for j in range(n):
            X, _ = batch(10_000_000 + j)
            with torch.autocast("cuda", dtype=torch.float16): A(X)
    for m in A.modules():
        if isinstance(m, torch.nn.BatchNorm2d): m.momentum = 0.1
    bad = sum(int(not torch.isfinite(b).all()) for b in A.buffers()); print(f"BN recalibrated on {n} batches; non-finite buffers {bad}", flush=True)

def batch(step):
    X, T = [], {k: [] for k in TKEYS}
    for i in range(a.bs):
        seed = 1_000_000 + step * a.bs + i
        o, rng = render_ok(seed)
        flip = rng.random() < 0.3
        f = (lambda t: torch.flip(t, [-1])) if flip else (lambda t: t)
        X.append(f(o["obs"]))
        for k in T: T[k].append(f(o[k]) * (-1 if (flip and k == "osin") else 1))
    return torch.stack(X), {k: torch.stack(v) for k, v in T.items()}

def grad_l1(p, t, w):
    dx = lambda z: z[..., :, 1:] - z[..., :, :-1]; dy = lambda z: z[..., 1:, :] - z[..., :-1, :]
    return ((dx(p) - dx(t)).abs() * w[..., :, 1:]).mean() + ((dy(p) - dy(t)).abs() * w[..., 1:, :]).mean()

t_end = time.time() + 60 * a.minutes; t0 = time.time(); n0 = step; tr = 0.0
A.train(); B.train()
while time.time() < t_end and step < a.max_steps:
    tb = time.time(); X, T = batch(step); tr += time.time() - tb
    for g_ in oA.param_groups: g_["lr"] = lr_at(step, a.lr_a)
    for g_ in oB.param_groups: g_["lr"] = lr_at(step, a.lr_b)
    al = T["alpha"]; wor = (al * 3).clamp(0, 1)
    with torch.autocast("cuda", dtype=torch.float16):
        oa = A(X)
    oa = {k: v.float() for k, v in oa.items()}
    l_alpha = (oa["alpha"] - al).abs().mean() + grad_l1(oa["alpha"], al, torch.ones_like(al)) + 2 * ((oa["alpha"] - al).abs() * (al > 0.02)).mean()
    l_sh = (oa["shadow"] - (T["shadow"] / N.SH_SCALE).clamp(0, 1)).abs().mean(); l_rf = (oa["refl"] - (T["refl"] / N.RF_SCALE).clamp(0, 1)).abs().mean()
    l_or = (wor * ((oa["ocos"] - T["ocos"]).abs() + (oa["osin"] - T["osin"]).abs())).sum() / wor.sum().clamp(min=1.0)
    LA = l_alpha + 0.5 * l_sh + 0.5 * l_rf + 0.6 * l_or
    oA.zero_grad(set_to_none=True); scaler.scale(LA).backward(); scaler.unscale_(oA); torch.nn.utils.clip_grad_norm_(A.parameters(), 1.0); scaler.step(oA)
    # (b): weights = 1 + under lashes (dilated) + the TRUE pupil edge band (|sdf| < 0.06 mm, eye opening only)
    with torch.autocast("cuda", dtype=torch.float16):
        ob = B(X)
    lf = ob["lashfree"].float(); under = F.max_pool2d((al > 0.03).float()[:, None], 7, 1, 3)[:, 0]
    edge = ((T["sdf"].abs() < 0.06) & (T["fiss"] > 0.5)).float()
    wb = 1 + 4 * under + 6 * edge
    LB = ((lf - T["lashfree"]).abs() / 255 * wb).mean() + grad_l1(lf / 255, T["lashfree"] / 255, wb) + 0.3 * (ob["alpha_aux"].float() - al).abs().mean()
    oB.zero_grad(set_to_none=True); scaler.scale(LB).backward(); scaler.unscale_(oB); torch.nn.utils.clip_grad_norm_(B.parameters(), 1.0); scaler.step(oB)
    scaler.update(); step += 1
    if step % 25 == 0:
        rec = dict(step=step, LA=float(LA), alpha=float(l_alpha), sh=float(l_sh), rf=float(l_rf), orient=float(l_or), LB=float(LB),
                   lf_mae_under=float(((lf - T["lashfree"]).abs() * under).sum() / under.sum().clamp(min=1)), in_mae_under=float(((X[:, 1] - T["lashfree"]).abs() * under).sum() / under.sum().clamp(min=1)),
                   s_per_step=(time.time() - t0) / (step - n0), render_frac=tr / (time.time() - t0), vram_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
        hist.append(rec); msg = json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}); print(msg, flush=True); log.write(msg + "\n"); log.flush()
    if step % 400 == 0: save()
    ls_gpu.between()
recal_bn(100 if step >= a.max_steps else 25)            # usable eval-mode statistics in every saved checkpoint
save(); print(f"chunk done: step {step}, {(time.time() - t0) / 60:.1f} min", flush=True)
