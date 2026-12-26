"""Controls for cs_clump2: (1) is clip 3 just clip 2 again? move clip 2's own centrelines by the best affine to clip 3; (2) harder test: shape fitted WITHOUT clip 2 (clips 1 + 5 only) predicts clips 2 and 3;
(3) shape fitted with clip 5 dropped (uncertain link); (4) chance = the 3D prediction shifted sideways. usage: cs_clump3.py"""
import cs_clump2 as M; from cs_clump2 import *
def aff_from(src, g):
    P0 = T[src][1]; tp, tq = tile(T[src][0]), tile(T[g][0]); G_ = T32(np.c_[(P0 - P0.mean(0)) / sc, np.ones(len(P0))]); q = P0 - P0.mean(0) + T[g][1].mean(0); Q = T32(T[g][1]); ab = []
    for k in (0, 1):
        B = T32(np.linalg.lstsq(G_.numpy(), q, rcond=None)[0]).requires_grad_(True); op = torch.optim.Adam([B], lr=.3); a, b = torch.as_tensor(tp == k), torch.as_tensor(tq == k)
        for i in range(400): op.zero_grad(); l = two(G_ @ B, Q, 12. * (1 - i / 400) + 2.5, a, b); l.backward(); op.step()
        ab.append(score((G_ @ B).detach().numpy(), T[g][1], tp != k, tq != k))
    return summ(ab)
out = {"clip2_centrelines_affine_to_clip3": aff_from("clip2", "clip3"), "affine_clip1_to": {g: half2(None, g, True) for g in ("clip2", "clip3")}}; print(json.dumps(out), flush=True)
for nm, F in (("all three", ("clip1b", "clip2", "clip5")), ("without clip 2", ("clip1b", "clip5")), ("without clip 5", ("clip1b", "clip2"))):
    M.FITG = F; R = []
    for start, seed in ((1., 0), (5., 2)):
        c, ps, l = fit(start, seed); X = lift2(height(c)); r = dict(start=start, loss=l["total"], tip=c.sum(1).numpy().round(1).tolist(), pred={g: half2(X, g) for g in ("clip2", "clip3") if g not in F})
        p3 = fitpose(X, "clip3", init2(X, "clip3"))[0]; P = move(X, p3).numpy(); r["chance_clip3"] = float(np.mean([summ([score(P + [s, 0], T["clip3"][1])])["median_px"] for s in (-30, -22, -15, 15, 22, 30)])); R.append(r); print(nm, json.dumps(r), flush=True)
    out[nm] = R
json.dump(out, open(O + "clump3d_controls.json", "w"), indent=1)
