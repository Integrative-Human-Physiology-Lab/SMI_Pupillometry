"""Scores of the model-free stack (cs_bound.py build TAG) on the held-out frames HE. usage: cs_bound_eval.py eval TAG [rows]"""
from cs_bound import *
z_ = np.load(OUT95 + f"bound_{TAG}.npz"); S = [int(x) for x in z_["g"]]; P, D_, w0 = z_["P"], z_["D"], z_["w"]; T, ok = z_["T"], z_["ok"]; q0 = np.stack([pose0(g) for g in S])
ROWS = (sys.argv[3] if len(sys.argv) > 3 else "static,noD,near2,near4,near8,blur,o115,o58,o29,o58dec,o29dec").split(",")
def gp(g, Y, tl, pl, nz, wt):
    f = lambda ps: ps[:, [0, 2, 3, 4]] / np.array(pl); t = np.array(S, float); A, q = f(q0), f(pose0(g)[None]); k = lambda ta, A, tb, B: wt * np.exp(-0.5 * (ta[:, None] - tb[None]) ** 2 / tl ** 2) + (1 - wt) * np.exp(-0.5 * ((A[:, None] - B[None]) ** 2).sum(-1))
    Y = Y.reshape(len(S), -1); mu = np.average(Y, 0, w0); K_ = k(t, A, t, A) + nz * np.diag(1 / np.maximum(w0, 1e-3)); return ((k(np.array([float(g)]), q, t, A) @ np.linalg.solve(K_, Y - mu))[0] + mu).astype(np.float32)
def pose_i(g): return T32(pose0(g) + gp(g, P - q0, 20.0, (1.6, 1.0, 0.6, 0.6), 0.1, 0.3))
def bend_i(g): return T32(gp(g, D_, 80.0, (3.2, 2.0, 1.2, 1.2), 0.03, 0.3).reshape(D_.shape[1:]))
def inv(p, d):
    """frame px -> canonical px, with the smooth bend d (H2,Ww,2 field on the canvas) inverted by fixed point"""
    Rm, tv = p; u, v = back(Rm, tv, SH)
    for _ in range(3 if d is not None else 0): e = samp_l(d, u, v); u, v = back(Rm, tv, SH, ray(qx - e[0], qy - e[1]))
    return u, v
def rend(img, p, d, b, sh=None):
    im = img if sh is None else img + sh * (img - gblur(img[None], 1.5)[0]); u, v = inv(p, d); return enc(T32(1.0) * torch.clamp((samp(im, u, v)[0] - BLACK) / SPAN, min=1e-4) ** (1 / GAM) * gainf(b))
def fit(g, img, p0, d0, extra=None, split=None, its=150, sm=0.004):
    """the standard fit; extra: None | 'blur' (one sharpness number) | (ny,nx) free bend nodes of the scored frame itself (ORACLE)"""
    dp = torch.zeros(6, device=dev, requires_grad=True); b = torch.zeros(3, 3, device=dev, requires_grad=True); ps = [dict(params=[dp, b], lr=0.02)]; sh = dD = None
    if extra == "blur": sh = torch.zeros(1, device=dev, requires_grad=True); ps.append(dict(params=[sh], lr=0.05))
    elif extra is not None: dD = torch.zeros(2, *extra, device=dev, requires_grad=True); ps.append(dict(params=[dD], lr=0.1))
    op = torch.optim.Adam(ps); o, m = obsT[g], mskT[g]; m = m if split is None else m * T32(TILE == split); f0 = field(d0[None])[0].detach() if d0 is not None else None
    def R():
        d = f0 if dD is None else (0 if f0 is None else f0) + field(dD[None])[0]; return rend(img, compose(p0, dp), d, b, sh)
    for _ in range(its):
        op.zero_grad(); p = R(); l = (charb(p - o) * m).sum() / m.sum() + 0.1 * (dp[:3] ** 2).sum() + 1.0 * (dp[3:] ** 2).sum()
        if dD is not None: l = l + sm * (((dD[:, 1:] - dD[:, :-1]) ** 2).mean() + ((dD[:, :, 1:] - dD[:, :, :-1]) ** 2).mean()) + 1e-3 * (dD ** 2).mean()
        l.backward(); op.step()
    with torch.no_grad(): p = R().cpu().numpy()
    mk = MA[ix[g]] if split is None else MA[ix[g]] & (TILE != split); return hp_corr(p, IA[ix[g]], mk), p
_c = {}
def near(g, k, D=D_):
    i = np.argsort([abs(s - g) for s in S])[:k]
    for j in i:
        if j not in _c: _c[j] = warp(S[j], T32(P[j]), T32(D[j]))
    C = np.stack([_c[j][0] for j in i]); W = np.stack([_c[j][1] for j in i]) * w0[i][:, None, None]; return C.mean(0) if k <= 2 else wmed(C, W)[0]
if __name__ == "__main__":
    A = lambda x: T32(x)[None]; res = {}; keep = {}; TT = A(T); Mi = lambda t: torch.flip(t, [2]); HEs = HE[:2] if os.environ.get("QUICK") else HE; its = 4 if os.environ.get("QUICK") else 150; t0 = time.time()
    if "noD" in ROWS: st = [warp(g, T32(P[i]), None) for i, g in enumerate(S)] if len(S) < 60 else None; T0 = A(wmed(np.stack([a for a, _ in st]), np.stack([m for _, m in st]) * w0[:, None, None])[0]) if st else None
    za = np.load(OUT95 + "frames_all.npz"); ax = {int(g): i for i, g in enumerate(za["g"])}; aI = za["I"]
    def aff(s, d, m):
        M = np.eye(2, 3, dtype=np.float32)
        try: _, M = cv2.findTransformECC(cv2.GaussianBlur(d, (0, 0), 1.5), cv2.GaussianBlur(s, (0, 0), 1.5), M, cv2.MOTION_AFFINE, (3, 200, 1e-6), m.astype(np.uint8), 5)
        except cv2.error: pass
        return cv2.warpAffine(s, M, (d.shape[1], d.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    for g in HEs:
        p0, d0 = pose_i(g), bend_i(g); r = {}; o = IA[ix[g]].astype(np.float32); nb = [aI[ax[k]].astype(np.float32) for k in (g - 1, g + 1) if k in ax]
        if nb: r["r1"] = float(np.mean([hp_corr(aff(s, o, MA[ix[g]]), o, MA[ix[g]]) for s in nb]))
        for row in ROWS:
            if row == "static": r[row], keep[f"static_{g}"] = fit(g, TT, p0, d0, its=its)
            elif row == "noD": 
                if T0 is not None: r[row], _ = fit(g, T0, p0, None, its=its)
            elif row.startswith("near"): r[row], keep[f"{row}_{g}"] = fit(g, A(near(g, int(row[4:]))), p0, d0, its=its)
            elif row == "blur": r[row], _ = fit(g, TT, p0, d0, "blur", its=its)
            elif row.startswith("o"):
                px = int(row.strip("odec")); nn = (round(H2 / px) + 1, round(Ww / px) + 1); im = Mi(TT) if row.endswith("dec") else TT
                r[row], keep[f"{row}_{g}"] = fit(g, im, p0, d0, nn, its=its); r[row + "_tile"] = float(np.mean([fit(g, im, p0, d0, nn, split=k, its=its)[0] for k in (0, 1)]))
        res[g] = r; print(g, {k: round(v, 3) for k, v in r.items()}, f"{time.time()-t0:.0f}s", flush=True); gpu_lock.between()
    md = {k: float(np.median([r[k] for r in res.values() if k in r])) for k in next(iter(res.values()))}; print("MEDIAN", {k: round(v, 3) for k, v in md.items()}, "noise ceiling sqrt(r1)", round(md.get("r1", np.nan) ** .5, 3))
    if not os.environ.get("QUICK"): json.dump(dict(tag=TAG, dev=DEV, n_build=len(S), median=md, per=res), open(OUT95 + f"bound_{TAG}_eval.json", "w"), indent=1); np.savez_compressed(OUT95 + f"bound_{TAG}_pred.npz", **keep)
