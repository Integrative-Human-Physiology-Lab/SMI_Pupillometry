"""Held-out frame prediction on one reopening (repo .venv, GPU via the shared lock).
Folds: the valid run before the steady frame is split by alternate frames (A: held-out = odd positions, B: even); the steady frame is
always training (and the anchor of baselines a / b0). Predictors, all with the SAME test-time fit (the held-out frame's own pose
refinement 3 + bias field 9; nothing else):
  a   steady frame warped by the lid pose, skin depth, no exposure integration
  b0  same + exposure integration (e) + camera blur
  K1  fitted latent (1 layer at the skin) + coarse background, exposure integration, defocus
  K4  fitted latent, 4 depth layers (0, 2, 4, 6 mm in front of the skin), exposure integration, depth-dependent defocus
Exposure fraction e: chosen on the TRAINING frames of the fold with b0 (grid), then used by every blurred predictor.
usage: bm_run.py rid fold(A|B) [predictors comma list] [iters]"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import bm_core as BC, bm_fit as BF, gpu_lock
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"
rid, fold = sys.argv[1], sys.argv[2]; preds = (sys.argv[3] if len(sys.argv) > 3 else "K4,K1,b0,a").split(","); iters = int(sys.argv[4]) if len(sys.argv) > 4 else 500
os.makedirs(f"{OUT}/runs", exist_ok=True); tag = f"{rid}_{fold}"
logf = open(f"{OUT}/runs/{tag}.log", "a")
def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
gpu_lock.acquire()
R = BC.Reo(rid); pre = [t for t in R.run if t != R.il]
test = [t for i, t in enumerate(pre) if (i % 2 == 1) == (fold == "A")]; train = [t for t in R.run if t not in test]
log(f"== {tag} {time.ctime()} run {R.run.tolist()} train {train} test {test} speed(deg/frame) {dict(zip(R.run.tolist(), np.round(R.speed[R.run], 2).tolist()))}")
res_path = f"{OUT}/runs/{tag}.json"; RES = json.load(open(res_path)) if os.path.exists(res_path) else {}
RES.update(dict(rid=rid, fold=fold, train=[int(t) for t in train], test=[int(t) for t in test], speed={int(t): float(R.speed[t]) for t in R.run}))

# ---- exposure fraction: learned jointly with the latent on the TRAINING frames (K4, then K1 learns its own); b0 uses K4's value.
E_INIT = 0.32
def held_out(M, name, save_pred=False):
    out = {}
    for t in test:
        fd = BF.FrameData(M, t); s0, _ = BF.score(M, fd); BF.fit_testtime(M, fd, iters=80); s1, p = BF.score(M, fd)
        out[int(t)] = dict(no_refit=s0, refit=s1, speed=float(R.speed[t]), box=list(fd.box), dpose=M.dpose[t].tolist())
        log(f"  {name} t{t} speed {R.speed[t]:.2f}: rmse {s0['rmse']:.2f} -> {s1['rmse']:.2f} (n {s1['n']})")
        if save_pred: np.savez_compressed(f"{OUT}/runs/{tag}_{name}_pred_t{t}.npz", pred=p.astype(np.float16), obs=fd.obs_np, mask=fd.mask_np, box=np.array(fd.box))
    return out

for name in preds:
    t0 = time.time()
    if name in ("a", "b0", "s0"):
        e = RES.get("e_learned", {}).get("K4", E_INIT)
        M = BC.BlurModel(R, [0.0], R.run, e=e, bg_mode="smooth" if name == "s0" else "steady", use_alpha=False, blur=(name != "a")); log(f"  {name}: e = {e:.3f}")
    else:
        depths = [0.0] if name.startswith("K1") else [0.0, 2.0, 4.0, 6.0]
        lam = (1.0, 4.0, 50.0, 0.1) if name.endswith("tv") else (1.0, 1.0, 50.0, 0.1)
        M = BC.BlurModel(R, depths, R.run, e=E_INIT, learn_e=True, rs="learn" if name.endswith("rs") else None)
        fds = {int(t): BF.FrameData(M, t) for t in train}

        BF.fit_shared(M, train, fds, iters=iters, log=log, lam=lam)
        tr = {int(t): BF.score(M, fds[int(t)])[0]["rmse"] for t in train}; e = float(M.e); RES.setdefault("e_learned", {})[name] = e; RES.setdefault("rs_learned", {})[name] = float(M.rs); log(f"  {name} train rmse {tr} e {e:.3f}")
        np.savez_compressed(f"{OUT}/runs/{tag}_{name}_latent.npz", alpha=M.alpha().detach().cpu().numpy()[0].astype(np.float16), bg=M.bg.detach().cpu().numpy(),
                            l_lash=float(M.l_lash), depths=np.array(M.d), lat_box=np.array(R.lat_box), sig_def=np.array(M.sig_def), dpose=M.dpose.detach().cpu().numpy(), e=e,
                            note="alpha (K, 2H, 2W) on the steady frame's picture px: sample i at pic x0 - 0.25 + i/2; layer k at d_k mm in front of the skin sphere")
        RES.setdefault("train_rmse", {})[name] = tr
    RES.setdefault("heldout", {})[name] = held_out(M, name, save_pred=True)
    RES.setdefault("time_s", {})[name] = time.time() - t0
    json.dump(RES, open(res_path, "w"), indent=1)
    del M; torch.cuda.empty_cache()
log(f"== {tag} done {time.ctime()}")
