"""Sanity test: baseline (a) steady frame warped by the lid pose (no blur) and (b0) with exposure integration, per frame RMSE."""
import sys, time, numpy as np, torch
sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
import bm_core as BC, gpu_lock
gpu_lock.acquire()
rid = sys.argv[1] if len(sys.argv) > 1 else "LS784"
R = BC.Reo(rid); print(rid, "run", R.run, "lat_box", R.lat_box, "speed", np.round(R.speed[R.run], 2))
for name, kw in [("a_noblur", dict(blur=False)), ("b0_e0.32", dict(blur=True, e=0.32))]:
    M = BC.BlurModel(R, [0.0], R.run, bg_mode="steady", use_alpha=False, **kw)
    for t in R.run:
        box = BC.frame_box(M, t); t0 = time.time()
        with torch.no_grad(): pred, src = M.render(t, box)
        obs = R.frame(t)[box[2]:box[3], box[0]:box[1]].astype(np.float32); m = BC.eval_mask(R, src, obs.astype(np.uint8))
        p = pred.cpu().numpy(); g = np.median(obs[m]) - np.median(p[m])
        print(f"{name} t{t} a={R.coef[t,0]:.1f} box {box} n {m.sum()} rmse {np.sqrt(np.mean((p[m]-obs[m])**2)):.2f} rmse(offset) {np.sqrt(np.mean((p[m]+g-obs[m])**2)):.2f}  {time.time()-t0:.2f}s", flush=True)
