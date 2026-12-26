"""Planted version of the 'halves' control (cs_passage_ctl.py: mean height per lash fitted from the first half of the passage's frames against the second half; nothing was planted there). Same frames, lashes, turns; KNOWN heights
(the fitted ones: sd kept, order shuffled over the lashes) and noise like the residuals; plus the case of equal heights. usage: cs_halves.py N"""
from cs_passage import *; import cs_passage as c
n = ARG[1]; fr, Q, ok, nm, ref = loadn(n); W = ok.float(); c.CEN0 = Q[:, ref].reshape(-1, 2).mean(0); F_ = len(fr); s = min([fit("3d", Q, W, ref, h0, 2.) for h0 in (1.5, 5.)], key=lambda r: r["loss"]); HP = lambda h: torch.einsum("nc,lc->ln", BZ, h).mean(1).numpy(); half = [list(range(0, F_ // 2 + 1)), list(range(F_ // 2, F_))]; out = {}; h0 = HP(s["h"]); sdr = h0.std()
def halves(q, tru=None):
    m = [HP(min([fit("3d", q[:, k], W[:, k], int(np.argmin([abs(i - ref) for i in k])), h, 2., its=500) for h in (1.5, 5.)], key=lambda r: r["loss"])["h"]) for k in half]; f = HP(min([fit("3d", q, W, ref, h, 2., its=500) for h in (1.5, 5.)], key=lambda r: r["loss"])["h"]); return dict(halves_corr=round(float(np.corrcoef(*m)[0, 1]), 2), full_vs_truth=None if tru is None or tru.std() < .01 else round(float(np.corrcoef(f, tru)[0, 1]), 2), spread_sd=round(float(f.std()), 2), turns=[round(float(abs(s["ps"][k[-1], 0] - s["ps"][k[0], 0])), 1) for k in half])
out["real tracks"] = halves(Q); print(n, "real", out["real tracks"], flush=True)
for lab, sd in (("planted, spread as fitted", sdr), ("planted, all equal", 0.)):
    for noise in (.5, 1.2):
        R = []
        for k in range(2):
            rg = np.random.default_rng(k); a = T32(rg.permutation(h0 - h0.mean()) * (sd > 0) + 2.5); h = T32([-1.2, -.2, .6, .8])[None] + a[:, None]; P = view("3d", s["uv"], h, s["ps"]); q = torch.stack([torch.stack([T32(rsm(P[l, f].numpy(), NQ)) for f in range(F_)]) for l in range(len(Q))]); t = F.normalize(q[..., -1:, :] - q[..., :1, :], dim=-1); nr = torch.stack([-t[..., 1], t[..., 0]], -1); x = torch.linspace(-1, 1, NQ)[None, None, :, None]; z = lambda s_, *sh: T32(rg.normal(0, s_, sh)); q = q + nr * (z(noise, len(Q), F_, 1, 1) + x * z(noise * .7, len(Q), F_, 1, 1)); R.append(halves(q, HP(h)))
        out[f"{lab}, noise {noise}"] = dict(halves_corr=[r["halves_corr"] for r in R], full_vs_truth=[r["full_vs_truth"] for r in R], spread_sd=[r["spread_sd"] for r in R]); print(n, lab, noise, out[f"{lab}, noise {noise}"], flush=True)
json.dump(out, open(O + f"halves_{n}.json", "w"), indent=1)
