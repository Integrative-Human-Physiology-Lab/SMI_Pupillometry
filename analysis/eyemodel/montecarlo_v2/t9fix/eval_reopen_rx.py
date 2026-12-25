# COPY of T9_cuda_tools/code/eval_reopen.py (montecarlo_v2 t9fix, 2026-12-24) with ONE change: the f531 pose sign, rx0 = +Mf2o[1,2]/15.5 = +4.01 deg
# (with - the f531 root line lands 107 px off the open-reference border; with + at the same offset as on the f531 border). Imports resolve to the T9 code dir.
import sys as _sy, os as _os; _sy.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); _sy.path.insert(1, r"D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code")   # t9fix first: its gpu_lock shim (shared registry)
"""Held-out REOPENING frames (+ f531) for strand models AND the closure agent's V19 volume, same test-time protocol as cl12's f531
branch, but with a COARSER test-time background (32 px nodes instead of 8): with 8 px nodes the background alone reproduces lash-scale
structure (gh1 / gh2 / V19 all score ~0.87-0.91 on f531 and their predictions look identical), so it cannot rank lash models.
Targets: the Monte Carlo agent's held-out reopenings R19, LS784, R53 (frames t <= 14, i.e. the moving part, whose MC pose is rigid to
<= 2 px; mh_views2.py), pose = that rigid pose; and f531 (pose Rx(rx0)). Per target: 6-dof pose refinement + 3 x 3 gain + coarse
background, 300 Adam steps; mask = lash band (border - 280 .. + 25), glints out. Score hp_r (sigma 6 px) and RMSE.
usage: eval_reopen.py OUT.json MODEL.npz[:label] ... [V19]"""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); import gpu_lock   # lock BEFORE any CUDA import
if __name__ == "__main__": gpu_lock.acquire("eval_reopen"); gpu_lock.cap()
import sys, os, json, numpy as np, torch
from gh_eval import fit_and_score, apply, Fixed
from gh_lash import render as render_strands
from c1data import *
T9 = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/"
def load_V(nm):
    z = np.load(OUT + f"tomo/{nm}.npz", allow_pickle=True); v = Volume(list(z["depths"]), ybox=tuple(z["ybox"]))
    with torch.no_grad():
        a = np.clip(z["alpha"].astype(np.float32), 1e-6, 1 - 1e-6); v.theta.copy_(T32(np.log(a / (1 - a)))[None]); v.l_lash.copy_(torch.tensor(float(np.log(z["l_lash"]))))
    v.theta.requires_grad_(False); v.l_lash.requires_grad_(False); return v
def main():
    outp = sys.argv[1]; specs = sys.argv[2:]; V2 = np.load(T9 + "mh/views/views2.npz", allow_pickle=True)
    D = C1(); rx0 = +float(D.Mf2o[1, 2]) / 15.5
    tg = []
    for i, (nm, grp) in enumerate(zip(V2["name"], V2["group"])):
        if grp == "heldout_reopen" and int(str(nm).split("_t")[1]) <= 14: tg.append((str(nm), i))
    S531 = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S531 = np.where(np.isfinite(S531), S531, np.nanmedian(S531)); fb = np.load(FULLREC + "f531_border.npy")
    res = {}
    for spec in specs:
        if spec == "V19": lab, model, kind = "V19", load_V("V19"), "V"
        else:
            p, lab = spec.rsplit(":", 1) if spec.count(":") > 1 else (spec, os.path.basename(spec)[:-4]); model, kind = Fixed(np.load(p, allow_pickle=True)), "S"
        rows = []
        for nm, i in tg + [("f531", -1)]:
            gpu_lock.between(); gpu_lock.guard(600, "eval")
            if i >= 0:
                im = V2["img"][i].astype(np.float32); b = float(V2["border"][i]); bb = np.full(WP, b)
                p_ = V2["pose"][i]; base = Rz(T32(p_[2]) * D2R) @ Ry(T32(p_[1]) * D2R) @ Rx(T32(p_[0]) * D2R); t0 = T32(p_[3:6])
            else:
                im = S531; bb = np.nan_to_num(fb, nan=np.nanmedian(fb)); b = float(np.median(bb)); base = Rx(T32(rx0) * D2R); t0 = T32([0, 0, 0])
            y0 = int(max(0, b - 300)); y1 = int(min(HP, b + 60)); box = (0, WP, y0, y1); obs = im[y0:y1]
            yy = np.arange(y0, y1)[:, None]; m = (yy > bb[None] - 280) & (yy < bb[None] + 25) & ~glint_mask(obs)
            bg = CoarseBG(lashfree(obs), node=32)
            if kind == "V": fn = lambda dp, bias: render(model, *apply(base, t0, dp), box, bg(), bias)[0]
            else: fn = lambda dp, bias: render_strands(model, *apply(base, t0, dp), box, bg(), bias)[0]
            r, _ = fit_and_score(fn, obs, m, iters=300, extra=tuple(bg.parameters())); rows.append(dict(target=nm, **r)); torch.cuda.empty_cache()
            print(lab, nm, round(r["hp_r"], 3), round(r["rmse"], 2), flush=True)
        ro = [r for r in rows if r["target"] != "f531"]
        res[lab] = dict(n_reopen=len(ro), reopen_hp_r_median=float(np.median([r["hp_r"] for r in ro])), reopen_rmse_median=float(np.median([r["rmse"] for r in ro])),
                        f531_node32=[r for r in rows if r["target"] == "f531"][0], frames=rows)
        print(lab, json.dumps({k: v for k, v in res[lab].items() if k != "frames"}), flush=True)
    old = json.load(open(outp)) if os.path.exists(outp) else {}; old.update(res); json.dump(dict(old, note=__doc__), open(outp, "w"), indent=1)
if __name__ == "__main__":
    main()
