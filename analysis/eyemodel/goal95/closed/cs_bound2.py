"""Two free pictures (lid-moving U x camera-fixed B, one value per pixel): the most general STATIC lash picture with the two known motions. Every build frame has its own
pose and its own smooth bend of each layer (nodes NG); a held-out frame gets both from the build frames (GP on time + own margin pose), as in the standard test.
usage: cs_bound2.py TAG ITS [rows] ; env DEV=1, ALL=1, NG=5,13 | 9,25, INIT2=tag of a finished run (start), EVALONLY=1"""
import sys
from cs_core import *
TAG, NIT = sys.argv[1], int(sys.argv[2]); ROWS = (sys.argv[3] if len(sys.argv) > 3 else "std,blur,o115,o58,o29,o58dec,o29dec").split(","); NG = tuple(int(x) for x in os.environ.get("NG", "5,13").split(",")); H2 = Hh + 2 * PAD; R_U = 13.36 + 2.0; torch.manual_seed(0); rng = np.random.default_rng(0); n = len(TR)
def gpm(gs, Y, w, g, tl, pl, nz, wt=0.3):
    q0 = np.stack([pose0(int(h)) for h in gs]); f = lambda ps: ps[:, [0, 2, 3, 4]] / np.array(pl); t = np.array(gs, float); A = f(q0); Yf = Y.reshape(len(gs), -1); mu = np.average(Yf, 0, w)
    k = lambda ta, A, tb, B: wt * np.exp(-0.5 * (ta[:, None] - tb[None]) ** 2 / tl ** 2) + (1 - wt) * np.exp(-0.5 * ((A[:, None] - B[None]) ** 2).sum(-1)); q = f(np.stack([pose0(int(h)) for h in g]))
    return ((k(np.array(g, float), q, t, A) @ np.linalg.solve(k(t, A, t, A) + nz * np.diag(1 / np.maximum(w, 1e-3)), Yf - mu)) + mu).reshape(len(g), *Y.shape[1:]).astype(np.float32)
GPP = dict(tl=20.0, pl=(1.6, 1.0, 0.6, 0.6), nz=0.1); GPE = dict(tl=80.0, pl=(3.2, 2.0, 1.2, 1.2), nz=0.03); WV = np.array([WT[g] for g in TR]); up_ = lambda E: Fn.interpolate(T32(E), size=NG, mode="bicubic", align_corners=True)
if os.environ.get("INIT2"): z0 = np.load(OUT95 + f"bound2_{os.environ['INIT2']}.npz"); g0 = [int(x) for x in z0["TR"]]; w_ = z0["w"]; P_, EU_, EB_, b_ = z0["P"], z0["EU"], z0["EB"], z0["b"]
else: z0 = np.load(OUT95 + "tmpl_d_K4.npz"); g0 = [int(x) for x in z0["TR"]]; w_ = np.ones(len(g0)); P_, EU_, EB_, b_ = z0["p"], np.einsum("nk,kchw->nchw", z0["z"], z0["PU"]), np.einsum("nk,kchw->nchw", z0["z"], z0["PB"]), z0["b"]
assert not set(g0) & set(HE); q0_ = np.stack([pose0(g) for g in g0]); G_ = lambda x: x.requires_grad_()
if g0 == TR: P = G_(T32(P_)); EU = G_(up_(EU_)); EB = G_(up_(EB_)); b = G_(T32(b_))
else: P = G_(T32(np.stack([pose0(g) for g in TR]) + gpm(g0, P_ - q0_, w_, TR, **GPP))); EU = G_(up_(gpm(g0, EU_, w_, TR, **GPE))); EB = G_(up_(gpm(g0, EB_, w_, TR, **GPE))); b = G_(T32(gpm(g0, b_, w_, TR, **GPE)))
U = G_(T32(z0["U"])); B = G_(T32(z0["B"])); smo = lambda D: ((D[..., 1:, :] - D[..., :-1, :]) ** 2).mean() + ((D[..., 1:] - D[..., :-1]) ** 2).mean()
def model(p, tv, fu, fb, bb, U=None, B=None, sh=None):
    u, v = back(p, tv, R_U); d = samp_l(fu, u, v); e = samp_l(fb, qx, qy); U, B = (globals()["U"] if U is None else U), (globals()["B"] if B is None else B)
    if sh is not None: U, B = [x + sh * (x - gblur(x[None], 1.5)[0]) for x in (U, B)]
    return enc(torch.exp(samp(B, qx + e[0], qy + e[1])[0] + samp(U, u + d[0], v + d[1])[0]) * gainf(bb))
def fit(g, p0, eu, eb, extra=None, split=None, its=150, UB=(None, None)):
    dp = G_(torch.zeros(6, device=dev)); bb = G_(torch.zeros(3, 3, device=dev)); ps = [dict(params=[dp, bb], lr=0.02)]; sh = dD = None
    if extra == "blur": sh = G_(torch.zeros(1, device=dev)); ps.append(dict(params=[sh], lr=0.05))
    elif extra is not None: dD = G_(torch.zeros(2, 2, *extra, device=dev)); ps.append(dict(params=[dD], lr=0.1))
    op = torch.optim.Adam(ps); o, m = obsT[g], mskT[g]; m = m if split is None else m * T32(TILE == split); f0 = field(torch.stack([eu, eb])).detach()
    def R(): f = f0 if dD is None else f0 + field(dD); return model(*compose(p0, dp), f[0], f[1], bb, *UB, sh=sh)
    for _ in range(its):
        op.zero_grad(); p = R(); l = (charb(p - o) * m).sum() / m.sum() + 0.1 * (dp[:3] ** 2).sum() + 1.0 * (dp[3:] ** 2).sum()
        if dD is not None: l = l + 0.004 * smo(dD) * 2 + 1e-3 * (dD ** 2).mean()
        l.backward(); op.step()
    with torch.no_grad(): p = R().cpu().numpy()
    mk = MA[ix[g]] if split is None else MA[ix[g]] & (TILE != split); return hp_corr(p, IA[ix[g]], mk), p, (dp.detach().cpu().numpy(), None if sh is None else float(sh), None if dD is None else dD.detach().cpu().numpy())
def evalall(rows, its=150, tag=TAG):
    global U, B
    res, keep, fits = {}, {}, {}; p_ = P.detach().cpu().numpy(); q0 = np.stack([pose0(g) for g in TR]); PH = gpm(TR, p_ - q0, WV, HE, **GPP) + np.stack([pose0(g) for g in HE]); UH, BH = [gpm(TR, E.detach().cpu().numpy(), WV, HE, **GPE) for E in (EU, EB)]
    ub = (U.detach(), B.detach()); mir = tuple(torch.flip(x, [2]) for x in ub)
    for i, g in enumerate(HE):
        a = (T32(PH[i]), T32(UH[i]), T32(BH[i])); r = {}
        for row in rows:
            x = None if row == "std" else "blur" if row == "blur" else (round(H2 / int(row.strip("odec"))) + 1, round(Ww / int(row.strip("odec"))) + 1); im = mir if row.endswith("dec") else ub
            r[row], keep[f"{row}_{g}"], fits[f"{row}_{g}"] = fit(g, *a, extra=x, its=its, UB=im)
            if row.startswith("o"): r[row + "_tile"] = float(np.mean([fit(g, *a, extra=x, split=k, its=its, UB=im)[0] for k in (0, 1)]))
        res[g] = r; print(g, {k: round(v, 3) for k, v in r.items()}, flush=True); gpu_lock.between()
    md = {k: float(np.median([r[k] for r in res.values()])) for k in res[HE[0]]}; print(tag, "MEDIAN", {k: round(v, 3) for k, v in md.items()}, flush=True); return md, res, keep, fits
if __name__ == "__main__":
    if not os.environ.get("EVALONLY"):
        op = torch.optim.Adam([dict(params=[U, B], lr=0.01), dict(params=[P], lr=0.004), dict(params=[EU, EB], lr=0.03), dict(params=[b], lr=0.01)]); sched = torch.optim.lr_scheduler.LambdaLR(op, lambda i: 1.0 if i < 0.6 * NIT else max(0.03, 1 - (i - 0.6 * NIT) / (0.4 * NIT))); t0 = time.time(); pr = WV / WV.sum(); q0t = P.detach().clone()
        for it in range(NIT):
            op.zero_grad(); idx = rng.choice(n, 6, replace=n < 6, p=pr); L = 0; f = field(torch.cat([EU[idx], EB[idx]]))
            for j, i in enumerate(idx): g = TR[i]; q = model(Rt(P[i]), P[i, 3:6], f[j], f[6 + j], b[i]); L = L + (charb(q - obsT[g]) * (mskT[g] * 0.95 + 0.05)).sum() / mskT[g].sum() / 6
            (L + 0.02 * U.abs().mean() + 0.004 * (smo(EU[idx]) + smo(EB[idx])) + 1e-3 * ((EU[idx] ** 2).mean() + (EB[idx] ** 2).mean()) + 0.05 * ((P - q0t)[idx] ** 2).mean()).backward(); op.step(); sched.step()
            if it % 250 == 0 or it == NIT - 1: print(it, round(float(L), 3), f"{time.time()-t0:.0f}s", flush=True); gpu_lock.between()
        np.savez_compressed(OUT95 + f"bound2_{TAG}.npz", U=U.detach().cpu().numpy(), B=B.detach().cpu().numpy(), P=P.detach().cpu().numpy(), EU=EU.detach().cpu().numpy(), EB=EB.detach().cpu().numpy(), b=b.detach().cpu().numpy(), TR=TR, HE=HE, w=WV)
    md, res, keep, fits = evalall(ROWS, its=int(os.environ.get("EITS", "150")))
    json.dump(dict(tag=TAG, dev=DEV, n_build=n, NG=NG, median=md, per=res), open(OUT95 + f"bound2_{TAG}_eval.json", "w"), indent=1); np.savez_compressed(OUT95 + f"bound2_{TAG}_pred.npz", **keep); import pickle; pickle.dump(fits, open(OUT95 + f"bound2_{TAG}_fits.pkl", "wb"))
