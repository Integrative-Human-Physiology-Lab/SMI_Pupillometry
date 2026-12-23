import sys, time, numpy as np, torch
sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import bm_core as BC, bm_fit as BF, gpu_lock
gpu_lock.acquire()
R = BC.Reo("LS784")
M = BC.BlurModel(R, [0.0], R.run, bg_mode="steady", use_alpha=False, blur=True)
for t in (5, 7, 12):
    fd = BF.FrameData(M, t); s0, _ = BF.score(M, fd); t0 = time.time(); BF.fit_testtime(M, fd, iters=100); s1, _ = BF.score(M, fd)
    print("b0", t, s0, "->", s1, "dpose", M.dpose[t].tolist(), f"{time.time()-t0:.1f}s", flush=True)
M = BC.BlurModel(R, [0.0, 2.0, 4.0, 6.0], R.run)
print("sig_def video px per layer", M.sig_def, "latent", M.HL, M.WL)
fd = BF.FrameData(M, 5); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
for _ in range(3):
    l, _ = BF.data_loss(M, fd); l.backward()
torch.cuda.synchronize(); print("K4 fwd+bwd", (time.time() - t0) / 3, "s; peak MB", torch.cuda.max_memory_allocated() / 1e6, "loss", float(l))
