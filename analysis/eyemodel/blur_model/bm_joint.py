"""JOINT fits over the three high-rotation reopenings (repo .venv, GPU lock). One latent lash layer (K4, 0/2/4/6 mm) in the
REFERENCE steady lid frame (LS784); every other reopening maps its steady picture px into it by a learnable affine (initialised by
fullrec's lash-band registration of the two steady frames, lash_register.register) + a learnable per-layer shift (the parallax
between the two steady lid poses). Each reopening keeps its own background, lash radiance, exposure, pose and bias.
modes:
  jointA        training = the fold-A training frames of all three; held-out = their fold-A test frames (compare: separate K4, fold A)
  loro <rid>    leave-one-reopening-out for the FAST frames: the latent is trained on all valid frames of the other two reopenings
                + only the SLOW frames (lid speed < 1 deg/frame, incl. steady) of <rid>; held-out = <rid>'s fast frames.
                Same-frames controls: K4 fitted on <rid>'s slow frames alone, and baselines a / b0 (all with the same test-time fit).
usage: bm_joint.py jointA | loro <rid>"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0]); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/code")
import bm_core as BC, bm_fit as BF, gpu_lock
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; REF = "LS784"; ALL = ["LS784", "R53", "R19"]
mode = sys.argv[1]; target = sys.argv[2] if len(sys.argv) > 2 else None; tag = mode if mode == "jointA" else f"loro_{target}"
SMOKE = bool(os.environ.get("BM_SMOKE")); tag = ("smoke_" + tag) if SMOKE else tag      # CPU smoke test: 2 iterations, 1 held-out frame, no lock
logf = open(f"{OUT}/runs/{tag}.log", "a")
def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
import lash_register as LR
if mode == "loro" and target == "R53":   # skipped: R53's lash-band registration fails, and the fallback (latent ECC) would leak its own fast frames; also GPU time
    print("loro R53 skipped (registration would leak the held-out fast frames)"); sys.exit(0)
(None if SMOKE else gpu_lock.acquire()); RES = dict(mode=mode, target=target)
Rs = {r: BC.Reo(r) for r in ALL}
def split(R, fold="A"):
    pre = [t for t in R.run if t != R.il]; test = [t for i, t in enumerate(pre) if (i % 2 == 1) == (fold == "A")]; return [int(t) for t in R.run if t not in test], [int(t) for t in test]
if mode == "jointA":
    TR = {r: split(Rs[r])[0] for r in ALL}; TE = {r: split(Rs[r])[1] for r in ALL}
else:
    TR = {r: [int(t) for t in Rs[r].run] for r in ALL if r != target}; R = Rs[target]
    TR[target] = [int(t) for t in R.run if R.speed[t] < 1.0]; TE = {target: [int(t) for t in R.run if R.speed[t] >= 1.0 and t != R.il]}
if SMOKE: TE = {r: v[:1] for r, v in TE.items()}; TR = {r: v[-2:] for r, v in TR.items()}
log(f"== {tag} {time.ctime()} train {TR} test {TE}")
# ---- models
M = {}; M[REF] = BC.BlurModel(Rs[REF], [0.0, 2.0, 4.0, 6.0], Rs[REF].run, e=0.32, learn_e=True)
gref = Rs[REF].frame(Rs[REF].il); bref = Rs[REF].border.astype(np.float32)
for r in ALL:
    if r == REF: continue
    m = BC.BlurModel(Rs[r], [0.0, 2.0, 4.0, 6.0], Rs[r].run, e=0.32, learn_e=True)
    A, cc, how = LR.register(gref, bref, Rs[r].frame(Rs[r].il), Rs[r].border.astype(np.float32))     # REF steady px -> r steady px
    if cc < 0.4:   # lash-band registration failed (R53): ECC between the SEPARATE fold-A K4 latents (bm_strands, training frames only)
        jf = f"{OUT}/strands_A_K4_reglat.json"; J = json.load(open(jf)) if os.path.exists(jf) else {}
        rec = J.get("repeat", {}).get(f"{REF}-{r}")
        if rec and rec["ecc"] > 0.4:
            A, cc, how = np.array(rec["affine"], np.float32), rec["ecc"], "ECC of the separate fold-A K4 latents" + (" (LEAK: those latents saw this reopening's fast frames)" if mode == "loro" and r == target else "")
    Ai = np.linalg.inv(np.r_[A.astype(np.float64), [[0, 0, 1]]])[:2]; m.share_latent(M[REF], Ai); M[r] = m
    RES.setdefault("init_affine", {})[r] = dict(A_ref_to_r=A.tolist(), ncc=cc, method=how); log(f"  {r}: steady registration to {REF}: {how} NCC {cc:.3f}")
fds = {r: {t: BF.FrameData(M[r], t) for t in TR[r]} for r in TR}
params = [{"params": [M[REF].theta], "lr": 0.05}]
for r, m in M.items():
    params += [{"params": [m.bg], "lr": 0.02}, {"params": [m.l_lash], "lr": 0.02}, {"params": [m.dpose], "lr": 0.003}, {"params": [m.bias], "lr": 0.01}, {"params": [m.loge], "lr": 0.01}]
    if hasattr(m, "Amap"): params += [{"params": [m.Amap], "lr": 3e-4}, {"params": [m.lshift], "lr": 0.05}]
opt = torch.optim.Adam(params); rng = np.random.default_rng(0); lam = (1.0, 1.0, 50.0, 0.1); iters = 2 if SMOKE else (900 if mode == "jointA" else 500); t0 = time.time()
pairs = [(r, t) for r in TR for t in TR[r]]
for it in range(iters):
    opt.zero_grad(); tot = 0
    for k in rng.choice(len(pairs), 2, replace=False):
        r, t = pairs[k]; l, _ = BF.data_loss(M[r], fds[r][t]); (l / 2).backward(); tot += float(l) / 2
    pr = sum(m.priors(*lam) for r, m in M.items() if r in TR or r == REF)
    for r, m in M.items():
        if hasattr(m, "lshift"): pr = pr + 0.01 * (m.lshift ** 2).sum()
    pr.backward(); opt.step()
    if it % 100 == 0 or it == iters - 1: log(f"  it {it} data {tot:.3f} prior {float(pr):.3f} e {[round(float(m.e), 3) for m in M.values()]} ({time.time() - t0:.0f}s)")
for r, m in M.items():
    if hasattr(m, "Amap"): log(f"  {r}: Amap {np.round(m.Amap.detach().cpu().numpy(), 3).tolist()} layer shifts {np.round(m.lshift.detach().cpu().numpy(), 2).tolist()}")
np.savez_compressed(f"{OUT}/runs/{tag}_latent.npz", alpha=M[REF].alpha().detach().cpu().numpy()[0].astype(np.float16), lat_box=np.array(Rs[REF].lat_box), depths=np.array(M[REF].d),
                    amaps=np.array([M[r].Amap.detach().cpu().numpy() if hasattr(M[r], "Amap") else np.eye(2, 3) for r in ALL]), rids=np.array(ALL))
def held(m, r, name):
    out = {}
    for t in TE[r]:
        fd = BF.FrameData(m, t); s0, _ = BF.score(m, fd); BF.fit_testtime(m, fd, iters=2 if SMOKE else 80); s1, p = BF.score(m, fd)
        out[t] = dict(no_refit=s0, refit=s1, speed=float(Rs[r].speed[t])); log(f"  {name} {r} t{t} speed {Rs[r].speed[t]:.2f}: rmse {s0['rmse']:.2f} -> {s1['rmse']:.2f}")
        np.savez_compressed(f"{OUT}/runs/{tag}_{name}_{r}_pred_t{t}.npz", pred=p.astype(np.float16), obs=fd.obs_np, mask=fd.mask_np, box=np.array(fd.box))
    return out
for r in TE: RES.setdefault("heldout", {}).setdefault("joint", {})[r] = held(M[r], r, "joint")
if mode == "loro":
    R = Rs[target]; del M; torch.cuda.empty_cache()
    ms = BC.BlurModel(R, [0.0, 2.0, 4.0, 6.0], R.run, e=0.32, learn_e=True); f2 = {t: BF.FrameData(ms, t) for t in TR[target]}
    BF.fit_shared(ms, TR[target], f2, iters=2 if SMOKE else 500, log=log, lam=lam); e_own = float(ms.e); log(f"  own-slow K4 e {e_own:.3f}")
    RES["heldout"]["own_slow_K4"] = {target: held(ms, target, "own_slow_K4")}; del ms; torch.cuda.empty_cache()
    for name in ("b0", "a"):
        mb = BC.BlurModel(R, [0.0], R.run, e=e_own, bg_mode="steady", use_alpha=False, blur=(name == "b0")); RES["heldout"][name] = {target: held(mb, target, name)}
json.dump(RES, open(f"{OUT}/runs/{tag}.json", "w"), indent=1); log(f"== {tag} done {time.ctime()}")
