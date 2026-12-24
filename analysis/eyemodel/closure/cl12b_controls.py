"""Step 4c: controls for cl12. The volume predictors carry a background: closed frames the full-resolution camera-fixed Bc
learned on the closed TRAINING frames, f531 a coarse (8 px nodes) field fitted at test time. Could the background alone explain the
held-out fine structure? 'bg_only' = the same render with ALL opacity removed, the same test-time fit (pose is then irrelevant,
gain field + for f531 the coarse field). Also f531 with a 16-px-node background (V_bg16, bg16_only), and the 2D-rigid
predictor WITH the same fitted coarse background (rigid_bg). usage: cl12b_controls.py VOL"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cl12_eval as E
from cl_tomo import *
def main():
    E.gpu_lock.acquire("closure (LASH_MATCH/closure agent) cl12b controls " + E.VN)
    empty = Volume([3.0], ybox=(0, 640))
    with torch.no_grad(): empty.theta.fill_(-30.0)
    empty.theta.requires_grad_(False)
    ev = json.load(open(OUT + f"tomo/eval_{E.VN}.json")); out = dict(frames=[])
    for row in ev["frames"]:
        g = row["frame"]; im = E.frame(g); m = E.mask_closed(im); obs = im[E.YC0:]; box = (0, WP, E.YC0, HP); R0, t0 = E.closed_pose(g, E.ZV)
        f = lambda dp, b: render(empty, *E.apply(R0, t0, dp), box, E.BC, b)[0]
        r, _ = E.fit_and_score("bg_only", f, obs, m); out["frames"].append(dict(set=row["set"], frame=g, bg_only=r, V=row["V"]["hp_r"])); print(row["set"], g, "bg_only %.3f V %.3f" % (r["hp_r"], row["V"]["hp_r"]), flush=True)
    S = np.load(DET + "_cache/blk_481_581.npz")["median"].astype(np.float32); S = np.where(np.isfinite(S), S, np.nanmedian(S))[:600]
    fb = np.load(FULLREC + "f531_border.npy"); yy = np.arange(600)[:, None]; mf = (yy > fb[None] - 280) & (yy < fb[None] + 25) & ~glint_mask(S)
    rx0 = -float(E.Mf2o[1, 2]) / 15.5; box = (0, WP, 0, 600); f5 = {}
    for node in (8, 16):
        for nm, vol in (("V", E.VOL), ("bg_only", empty)):
            bg = CoarseBG(lashfree(S), node=node); base = Rx(T32(rx0) * D2R)
            fn = lambda dp, b, vol=vol, bg=bg: render(vol, *E.apply(base, T32([0, 0, 0]), dp), box, bg(), b)[0]
            f5[f"{nm}_node{node}"], _ = E.fit_and_score(nm, fn, S, mf, iters=300, extra=tuple(bg.parameters()))
        bg = CoarseBG(lashfree(S), node=node); base = Rx(T32(rx0) * D2R); I3 = torch.eye(3, device=dev); z3 = T32([0, 0, 0]); O_lin = T32(dec(E.ORF["O"]))
        # rigid with the coarse field as a multiplicative shading correction (relative to the lash-free O)
        Obg = T32(lashfree(E.ORF["O"][:600]))
        fn = lambda dp, b, bg=bg: enc(E.warp_image(O_lin, I3, z3, *E.apply(base, z3, dp), box) * bg() / Obg * torch.exp(Fn.interpolate(b[None, None], size=(600, WP), mode="bilinear", align_corners=True)[0, 0]))
        f5[f"rigid_bg_node{node}"], _ = E.fit_and_score("rigid_bg", fn, S, mf, iters=300, extra=tuple(bg.parameters()))
        print("f531 node", node, {k: round(v["hp_r"], 3) for k, v in f5.items() if k.endswith(str(node))}, flush=True)
    for kind in ("closed_held", "creep_held"):
        rr = [r for r in out["frames"] if r["set"] == kind]; out[kind] = dict(bg_only_median=float(np.median([r["bg_only"]["hp_r"] for r in rr])), V_median=float(np.median([r["V"] for r in rr])),
                                                                            V_minus_bg_median=float(np.median([r["V"] - r["bg_only"]["hp_r"] for r in rr])), n=len(rr))
    out["f531"] = f5; out["note"] = __doc__
    json.dump(out, open(OUT + f"tomo/eval_controls_{E.VN}.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k not in ("frames", "note")}, indent=1))
if __name__ == "__main__":
    main()
