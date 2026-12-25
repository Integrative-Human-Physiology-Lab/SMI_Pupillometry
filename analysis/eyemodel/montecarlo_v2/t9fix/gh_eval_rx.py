# COPY of T9_cuda_tools/code/gh_eval.py (montecarlo_v2 t9fix, 2026-12-24) with ONE change: the f531 pose sign, rx0 = +Mf2o[1,2]/15.5 = +4.01 deg
# (with - the f531 root line lands 107 px off the open-reference border; with + at the same offset as on the f531 border). Imports resolve to the T9 code dir.
import sys as _sy, os as _os; _sy.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); _sy.path.insert(1, r"D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code")   # t9fix first: its gpu_lock shim (shared registry)
"""Held-out frame prediction for strand models, with the closure agent's protocol (cl12_eval.py, reproduced here line for line
for the strand predictors): same targets (closed_held[::3] + creep_held + the f531 block median), same masks, same test-time fit
(pose refinement dpose (3 rot deg, 3 trans mm) on top of the frame's cl7 o T_CO pose + 3 x 3 gain field; f531 also a coarse
background; 150 / 300 Adam steps, same priors), same scores (hp_r = fine-structure correlation, sigma 6 px; RMSE grey).
Strands are rendered with the Gaussian Haircut rasteriser exactly as in gh_lash.render (thin-lens defocus per Gaussian).
usage: gh_eval.py MODEL.npz [label]   (MODEL = gh_lash output: pts, thick, opac, l_lash, tco, bgc)  -> <MODEL>_eval.json, _pred.npz"""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); import gpu_lock   # lock BEFORE any CUDA import
if __name__ == "__main__": gpu_lock.acquire(_o.path.basename(_s.argv[0]) + " " + " ".join(_s.argv[1:3])); gpu_lock.cap()
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock
from gh_lash import *
from c1data import C1
def fit_and_score(render_fn, obs, mask, iters=150, extra=()):
    dpose = torch.zeros(6, device=dev, requires_grad=True); bias = torch.zeros(3, 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([dict(params=[dpose], lr=0.02), dict(params=[bias] + list(extra), lr=0.02)]); o = T32(obs); m = T32(mask)
    for _ in range(iters):
        opt.zero_grad(); p = render_fn(dpose, bias); l = ((torch.sqrt((p - o) ** 2 + 4) - 2) * m).sum() / m.sum() + 0.1 * (dpose[:3] ** 2).sum() + 1.0 * (dpose[3:] ** 2).sum()
        l.backward(); opt.step()
    with torch.no_grad(): p = render_fn(dpose, bias).cpu().numpy()
    return dict(hp_r=hp_corr(p, obs, mask), rmse=float(np.sqrt(np.mean((p - obs)[mask] ** 2))), dpose=dpose.detach().cpu().numpy().round(3).tolist()), p
def apply(Rm, tv, dpose):
    Rd = Rz(dpose[2] * D2R) @ Ry(dpose[1] * D2R) @ Rx(dpose[0] * D2R); return Rd @ Rm, Rd @ tv + dpose[3:6]
class Fixed(torch.nn.Module):
    def __init__(s, z):
        super().__init__(); P = z["pts"]; s.root = T32(P[:, 0]); s.dirs = T32(np.diff(P, axis=1)); s.lthick = T32(np.log(z["thick"])); s.extra = torch.zeros(len(P), dtype=torch.bool, device=dev)
        op = np.clip(z["opac"], 1e-5, 1 - 1e-5); s.lopac = T32(np.log(op / (1 - op))); s.l_lash = torch.tensor(float(np.log(z["l_lash"])), device=dev)
    pts = Lashes.pts; gaussians = Lashes.gaussians
def main():
    path = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(path)[:-4]; z = np.load(path, allow_pickle=True)
    gpu_lock.acquire("gh_eval " + label)
    D = C1(); sets = json.loads(str(z["sets"])); tco = [float(x) for x in z["tco"]]; YC0 = int(z["YC0"]); BC = T32(z["bgc"]); LS = Fixed(z)
    targets = [("closed_held", g) for g in sets["closed_held"][::3]] + [("creep_held", g) for g in sets["creep_held"]]
    res = []; keep = {}
    for kind, g in targets:
        gpu_lock.between(); gpu_lock.guard(800, 'eval frame')
        im = D.frame(g); m = D.mask_closed(im); obs = im[YC0:]; box = (0, WP, YC0, HP)
        if m.sum() < 2000: continue
        R0, t0 = D.pose_closed(g, tco)
        f = lambda dp, b: render(LS, *apply(R0, t0, dp), box, BC, b)[0]
        r, p = fit_and_score(f, obs, m); res.append(dict(set=kind, frame=int(g), **{label: r}))
        if g in (sets["creep_held"][0], sets["creep_held"][len(sets["creep_held"]) // 2], sets["closed_held"][0]): keep[f"{g}_{label}"] = p; keep[f"{g}_obs"] = obs
        print(kind, g, round(r["hp_r"], 3), round(r["rmse"], 2), flush=True)
    S = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S = np.where(np.isfinite(S), S, np.nanmedian(S))[:600]
    fb = np.load(FULLREC + "f531_border.npy"); yy = np.arange(600)[:, None]; mf = (yy > fb[None] - 280) & (yy < fb[None] + 25) & ~glint_mask(S)
    rx0 = +float(D.Mf2o[1, 2]) / 15.5; box = (0, WP, 0, 600); bg = CoarseBG(lashfree(S)); base = Rx(T32(rx0) * D2R)
    fn = lambda dp, b: render(LS, *apply(base, T32([0, 0, 0]), dp), box, bg(), b)[0]
    f531, p = fit_and_score(fn, S, mf, iters=300, extra=tuple(bg.parameters())); keep[f"f531_{label}"] = p; keep["f531_obs"] = S
    print("f531", round(f531["hp_r"], 3), round(f531["rmse"], 2), flush=True)
    summ = {k: dict(n=len([r for r in res if r["set"] == k]), hp_r_median=float(np.median([r[label]["hp_r"] for r in res if r["set"] == k])),
                    rmse_median=float(np.median([r[label]["rmse"] for r in res if r["set"] == k]))) for k in ("closed_held", "creep_held")}
    json.dump(dict(note=__doc__, model=path, label=label, frames=res, summary=summ, f531=f531), open(path[:-4] + "_eval.json", "w"), indent=1)
    np.savez_compressed(path[:-4] + "_eval_pred.npz", **keep); print(json.dumps(summ), flush=True)
if __name__ == "__main__":
    main()
