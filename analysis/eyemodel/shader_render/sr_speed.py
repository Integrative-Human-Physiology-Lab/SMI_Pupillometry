"""(d) speed of the shader renderer on the f531 band (1451 x 352 full px), 150 lashes x 20 segments: full renders / s (camera only;
with LED shadows) and single-lash proposals / s (camera only; with shadows), the mean proposal rectangle, and the fast-path
consistency (accumulated log-lik vs a full recompute after 300 accepted moves). GPU (lock). Writes _scratch/speed.json."""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sr_gpu; sr_gpu.acquire("speed")
import torch, sr_lash as SL, sr_validate as V
OUT = V.OUT; dev = torch.device("cuda"); Z = np.load(OUT + "views/f531_lashes_v1fit.npz")
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
z = np.load(OUT + "views/f531_data.npz"); d = {k: z[k] for k in z.files}
for k in ("x0", "y0", "w", "h", "Cd"): d[k] = int(d[k])
d["sig_rcv"] = float(d["sig_rcv"]); d["cam_F"] = float(d["cam_F"]); d["name"] = str(d["name"]); Vd = SL.StaticView(d, "cuda")
P, wv, rho = T(Z["P"]), T(Z["wv"]), T(Z["rho"]); N0 = P.shape[0]; reps = int(np.ceil(150 / N0))
big = dict(P=torch.cat([P + torch.tensor([0.35 * (r - reps / 2), 0, 0], device=dev) for r in range(reps)])[:150].contiguous(),
           wv=torch.cat([wv] * reps)[:150].contiguous(), rho=torch.cat([rho] * reps)[:150].contiguous())
res = dict(lashes=150, segments=3000, band=[Vd.w, Vd.h], lashes_in_v1_fit=int(N0))
def rate(fn, secs=3.0):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.time(); n = 0
    while time.time() - t < secs: fn(); n += 1
    torch.cuda.synchronize(); return n / (time.time() - t)
with torch.no_grad():
    for sh in (False, True):
        R = SL.LashRenderer(Vd, l_lash_grey=float(Z["l_grey"]), shadows=sh, glint_bites=False)
        res[f"full_renders_per_s_shadows_{sh}"] = rate(lambda: R.render(big))
        R.set_state(big); rng = np.random.default_rng(1); areas = []; acc = 0
        def prop():
            global acc
            i = int(rng.integers(150)); L = R.state["lashes"]
            new = dict(P=L["P"][i:i + 1] + torch.tensor([0.0, 0.03, 0.0], device=dev) * float(rng.normal()), wv=L["wv"][i:i + 1], rho=L["rho"][i:i + 1])
            dl = R.propose(i, new); sl = R._pending[2]; areas.append((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start))
            if dl > -1.0: R.accept(); acc += 1
        res[f"proposals_per_s_shadows_{sh}"] = rate(prop); res[f"mean_rect_px_shadows_{sh}"] = float(np.mean(areas))
        ll_acc = R.state["ll"]; ll_full = R.set_state(R.state["lashes"]); res[f"fastpath_ll_drift_shadows_{sh}"] = [ll_acc, ll_full]
        print(sh, {k: v for k, v in res.items() if str(sh) in k}, flush=True)
res["vram_peak_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
json.dump(res, open(OUT + "_scratch/speed.json", "w"), indent=1); print(json.dumps(res))
