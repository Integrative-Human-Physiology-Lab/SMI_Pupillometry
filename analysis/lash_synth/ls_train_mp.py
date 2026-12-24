"""lash_synth/ls_train_mp.py -- off-site (Kaggle T4 x2) variant of ls_train.py: render workers (processes) on one GPU fill a queue of
synthetic sequences, the trainer on the other GPU takes the steps (same losses as ls_train.py). Data-free: everything is rendered
from ls_scene's priors; nothing from the study is read. Resumes from --init (synthetic-trained weights) with a fresh cosine schedule.
    LS_NO_LOCK=1 python ls_train_mp.py --hours 8 --out /kaggle/working --init DIR --workers 2 --render_dev cuda:1 --train_dev cuda:0"""
import os, sys, time, json, math, argparse, queue, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

def worker(wid, nw, q, a):
    import torch; torch.cuda.set_device(a.render_dev); import ls_scene as LS
    k = 0
    while True:
        seed = a.seed_base + k * nw + wid; k += 1
        rng = np.random.default_rng(seed); p = LS.sample_params(rng)
        if rng.random() < 0.12: p["lash"] = dict(strands=[], clumps=[], strays=[])          # v3: 12 % lash-free
        x0, y0 = LS.lash_window(p, rng, a.size, a.size)
        try:
            with torch.no_grad(): o = LS.render_seq(p, x0, y0, a.size, a.size, dev=a.render_dev, noise_seed=seed)
        except Exception as e:
            print("render error", seed, repr(e), flush=True); continue
        keys = ("alpha", "shadow", "refl", "ocos", "osin", "lashfree", "sdf", "fiss")
        if not all(bool(torch.isfinite(o[kk]).all()) for kk in ("obs",) + keys):
            print("non-finite render", seed, flush=True); continue
        flip = rng.random() < 0.3
        f = (lambda t: torch.flip(t, [-1])) if flip else (lambda t: t)
        item = {"obs": f(o["obs"]).to(torch.uint8).cpu()}
        for kk in keys: item[kk] = (f(o[kk]) * (-1 if (flip and kk == "osin") else 1)).half().cpu()
        q.put(item)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--hours", type=float, default=8); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--render_dev", default="cuda:1"); ap.add_argument("--train_dev", default="cuda:0")
    ap.add_argument("--out", default="/kaggle/working"); ap.add_argument("--init", default=""); ap.add_argument("--lr_a", type=float, default=6e-5); ap.add_argument("--lr_b", type=float, default=2.5e-4)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--seed_base", type=int, default=20_000_000); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch, torch.nn.functional as F, torch.multiprocessing as mp
    import ls_nets as N
    if torch.cuda.device_count() < 2: a.render_dev = a.train_dev = "cuda:0"              # single-GPU session
    os.makedirs(a.out + "/weights", exist_ok=True); log = open(a.out + "/train_mp.log", "a")
    def P(*s):
        m = " ".join(str(x) for x in s); print(m, flush=True); log.write(m + "\n"); log.flush()
    ctx = mp.get_context("spawn"); q = ctx.Queue(maxsize=48)
    ws = [ctx.Process(target=worker, args=(i, a.workers, q, a), daemon=True) for i in range(a.workers)]
    for w in ws: w.start()
    dev = a.train_dev; A, B = N.LashNet(pretrained=not a.init).to(dev), N.LashFree().to(dev)
    if a.init:
        A.load_state_dict(torch.load(a.init + "/lashnet_init.pt", map_location=dev, weights_only=True)); B.load_state_dict(torch.load(a.init + "/lashfree_init.pt", map_location=dev, weights_only=True))
        P("init from", a.init)
    oA = torch.optim.AdamW(A.parameters(), lr=a.lr_a, weight_decay=1e-4); oB = torch.optim.AdamW(B.parameters(), lr=a.lr_b, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda"); hist = []
    def lr_at(s, base, warm=200): return base * min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.9 + 0.1)
    def get_batch():
        items = [q.get(timeout=600) for _ in range(a.bs)]
        X = torch.stack([it["obs"] for it in items]).to(dev).float(); T = {k: torch.stack([it[k] for it in items]).to(dev).float() for k in items[0] if k != "obs"}
        return X, T
    def grad_l1(p, t, w):
        dx = lambda z: z[..., :, 1:] - z[..., :, :-1]; dy = lambda z: z[..., 1:, :] - z[..., :-1, :]
        return ((dx(p) - dx(t)).abs() * w[..., :, 1:]).mean() + ((dy(p) - dy(t)).abs() * w[..., 1:, :]).mean()
    def save(tag="latest"):
        torch.save(A.state_dict(), a.out + f"/weights/lashnet_{tag}.pt"); torch.save(B.state_dict(), a.out + f"/weights/lashfree_{tag}.pt")
        json.dump(hist, open(a.out + "/train_hist.json", "w"))
    def recal_bn(n):
        for m in A.modules():
            if isinstance(m, torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None
        A.train()
        with torch.no_grad():
            for _ in range(n):
                X, _ = get_batch()
                with torch.autocast("cuda", dtype=torch.float16): A(X)
        for m in A.modules():
            if isinstance(m, torch.nn.BatchNorm2d): m.momentum = 0.1
        P("BN recalibrated on", n, "batches; non-finite buffers", sum(int(not torch.isfinite(b).all()) for b in A.buffers()))
    t0 = time.time(); t_end = t0 + 3600 * a.hours; step = 0; tq = 0.0; last_save = t0
    A.train(); B.train()
    while time.time() < t_end and step < a.steps:
        tb = time.time(); X, T = get_batch(); tq += time.time() - tb
        for g_ in oA.param_groups: g_["lr"] = lr_at(step, a.lr_a)
        for g_ in oB.param_groups: g_["lr"] = lr_at(step, a.lr_b)
        al = T["alpha"]; wor = (al * 3).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.float16): oa = A(X)
        oa = {k: v.float() for k, v in oa.items()}
        l_alpha = (oa["alpha"] - al).abs().mean() + grad_l1(oa["alpha"], al, torch.ones_like(al)) + 2 * ((oa["alpha"] - al).abs() * (al > 0.02)).mean()
        l_sh = (oa["shadow"] - (T["shadow"] / N.SH_SCALE).clamp(0, 1)).abs().mean(); l_rf = (oa["refl"] - (T["refl"] / N.RF_SCALE).clamp(0, 1)).abs().mean()
        l_or = (wor * ((oa["ocos"] - T["ocos"]).abs() + (oa["osin"] - T["osin"]).abs())).sum() / wor.sum().clamp(min=1.0)
        LA = l_alpha + 0.5 * l_sh + 0.5 * l_rf + 0.6 * l_or
        oA.zero_grad(set_to_none=True); scaler.scale(LA).backward(); scaler.unscale_(oA); torch.nn.utils.clip_grad_norm_(A.parameters(), 1.0); scaler.step(oA)
        with torch.autocast("cuda", dtype=torch.float16): ob = B(X)
        lf = ob["lashfree"].float(); under = F.max_pool2d((al > 0.03).float()[:, None], 7, 1, 3)[:, 0]
        edge = ((T["sdf"].abs() < 0.06) & (T["fiss"] > 0.5)).float(); wb = 3 * (1 - under) + 5 * under + 6 * edge     # v3 (as ls_train.py)
        LB = (((lf - T["lashfree"]).abs() / 255 * wb).mean() + grad_l1(lf / 255, T["lashfree"] / 255, wb) + 0.3 * (ob["alpha_aux"].float() - al).abs().mean()
              + 2.0 * (torch.relu(lf - T["lashfree"] - 3.0) / 255).mean())
        oB.zero_grad(set_to_none=True); scaler.scale(LB).backward(); scaler.unscale_(oB); torch.nn.utils.clip_grad_norm_(B.parameters(), 1.0); scaler.step(oB)
        scaler.update(); step += 1
        if step % 50 == 0:
            rec = dict(step=step, LA=float(LA), alpha=float(l_alpha), sh=float(l_sh), rf=float(l_rf), orient=float(l_or), LB=float(LB),
                       lf_mae_under=float(((lf - T["lashfree"]).abs() * under).sum() / under.sum().clamp(min=1)), in_mae_under=float(((X[:, 1] - T["lashfree"]).abs() * under).sum() / under.sum().clamp(min=1)),
                       s_per_step=(time.time() - t0) / step, wait_frac=tq / (time.time() - t0), qsize=q.qsize() if hasattr(q, "qsize") else -1, vram_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20)
            hist.append(rec); P(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))
        if time.time() - last_save > 900: save(); last_save = time.time()
        if a.smoke and step >= 30: break
    recal_bn(10 if a.smoke else 100); save(); P(f"done: {step} steps in {(time.time() - t0) / 3600:.2f} h")
    for w in ws: w.terminate()

if __name__ == "__main__":
    main()
