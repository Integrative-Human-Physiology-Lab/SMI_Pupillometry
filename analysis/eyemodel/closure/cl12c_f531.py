"""Step 4d: the open f531 view as a held-out target, done properly (cl12 had the initial lid angle with the WRONG sign: f531's
lid sits 62 px HIGHER than O's, i.e. +4 deg, not -4; and its 8-px test-time background alone already reached hp_r 0.91).
Every predictor: the same grid over the lid angle rx in -2 .. +10 deg (1 deg) and yaw ry in -4 .. +4 (2 deg), then 300 Adam steps
on the 6-dof pose + gain + a coarse background with 32-px nodes (cannot draw lash-scale structure; the bg-only control
measures what it explains). Mask: f531 lash band (border - 280 .. + 25), glints excluded. Metric hp_r (sigma 6) and, stricter, hp3_r
(sigma 3: lash-width structure only). Predictors: V (volume), V1 (one shell) if given, bg_only (no lashes), rigid_bg (O image
mapped on the skin shell, with the same background as shading correction). usage: cl12c_f531.py VOL [VOL1]"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cl12_eval as E
from cl_tomo import *
def main():
    E.gpu_lock.acquire("closure (LASH_MATCH/closure agent) cl12c f531 " + E.VN)
    S = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S = np.where(np.isfinite(S), S, np.nanmedian(S))[:600]
    fb = np.load(FULLREC + "f531_border.npy"); yy = np.arange(600)[:, None]; mf = (yy > fb[None] - 280) & (yy < fb[None] + 25) & ~glint_mask(S)
    box = (0, WP, 0, 600); z3 = T32([0, 0, 0]); I3 = torch.eye(3, device=dev); O_lin = T32(dec(E.ORF["O"])); Obg = T32(lashfree(E.ORF["O"][:600]))
    empty = Volume([3.0], ybox=(0, 640))
    with torch.no_grad(): empty.theta.fill_(-30.0)
    empty.theta.requires_grad_(False)
    preds = [("V", E.VOL)] + ([("V1", E.VOL1[0])] if E.VOL1 else []) + [("bg_only", empty), ("rigid_bg", None)]
    res = {}; keep = {}
    o = T32(S); m = T32(mf)
    for nm, vol in preds:
        def mk(base, bg):
            if vol is None: return lambda dp, b: enc(E.warp_image(O_lin, I3, z3, *E.apply(base, z3, dp), box) * bg() / Obg * torch.exp(Fn.interpolate(b[None, None], size=(600, WP), mode="bilinear", align_corners=True)[0, 0]))
            return lambda dp, b: render(vol, *E.apply(base, z3, dp), box, bg(), b)[0]
        best = None
        for rx in np.arange(-2, 10.1, 1.0):
            for ry in (-4, -2, 0, 2, 4):
                base = Ry(T32(ry) * D2R) @ Rx(T32(rx) * D2R); bg = CoarseBG(lashfree(S), node=32)
                with torch.no_grad(): p = mk(base, bg)(torch.zeros(6, device=dev), torch.zeros(3, 3, device=dev)); l = float(((torch.sqrt((p - o) ** 2 + 4) - 2) * m).sum() / m.sum())
                if best is None or l < best[0]: best = (l, rx, ry)
        base = Ry(T32(best[2]) * D2R) @ Rx(T32(best[1]) * D2R); bg = CoarseBG(lashfree(S), node=32)
        r, p = E.fit_and_score(nm, mk(base, bg), S, mf, iters=300, extra=tuple(bg.parameters()))
        r["hp3_r"] = hp_corr(p, S, mf, sig=3.0); r["grid_start"] = [best[1], best[2]]; res[nm] = r; keep[nm] = p
        print(nm, "start rx %.0f ry %.0f" % (best[1], best[2]), "hp_r %.3f hp3_r %.3f rmse %.2f" % (r["hp_r"], r["hp3_r"], r["rmse"]), flush=True)
    keep["obs"] = S
    json.dump(dict(note=__doc__, volume=E.VN, results=res), open(OUT + f"tomo/eval_f531_{E.VN}.json", "w"), indent=1); np.savez_compressed(OUT + f"tomo/eval_f531_{E.VN}_pred.npz", **keep)
if __name__ == "__main__":
    main()
