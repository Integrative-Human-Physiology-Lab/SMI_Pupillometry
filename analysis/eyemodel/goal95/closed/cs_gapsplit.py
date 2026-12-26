"""Where does the strand model lose score on held-out TRAIN frames? The unchanged standard fit, then the same fit with ONE extra freedom of the scored frame at a time (oracle rows;
tile rows: freedom fitted on half of a 40-px checkerboard, scored on the other half). Saves pictures + strand cover per frame for cs_classes.py. usage: cs_gapsplit.py MODEL [rows]"""
from cs_eval import *
TAG = sys.argv[1]; ROWS = (sys.argv[2] if len(sys.argv) > 2 else "std,z,sharp,o115,o58,o29,o58sharp").split(","); M = load_model(TAG); H2 = Hh + 2 * PAD; res, keep = {}, {}; ITS = int(os.environ.get("EITS", "150"))
assert not set(int(x) for x in np.load(OUT95 + f"str_{TAG}.npz")["TR"]) & set(HE); smo = lambda D: ((D[..., 1:, :] - D[..., :-1, :]) ** 2).mean() + ((D[..., 1:] - D[..., :-1]) ** 2).mean()
F0 = tuple(f.detach() for f in M.fields()); m0 = [None if S is None else S.m.data.clone() for S in (M.up, M.lo)]; K0 = M.K
def run(g, row, split=None):
    p0, zz = INITF(M, g); px = [int(c) for c in __import__("re").findall(r"o(\d+)", row)]; dp = torch.zeros(6, device=dev, requires_grad=True); b = torch.zeros(3, 3, device=dev, requires_grad=True); ps = [dict(params=[dp, b], lr=0.02)]; dD = sh = dz = None
    if px: nn = (round(H2 / px[0]) + 1, round(Ww / px[0]) + 1); dD = torch.zeros(2, 2, *nn, device=dev, requires_grad=True); ps.append(dict(params=[dD], lr=0.1)); Fb = [Fn.interpolate(f, size=nn, mode="bicubic", align_corners=True) for f in F0]
    if "sharp" in row: sh = torch.zeros(1, device=dev, requires_grad=True); ps.append(dict(params=[sh], lr=0.05))
    if row == "z": dz = torch.zeros_like(zz, requires_grad=True); ps.append(dict(params=[dz], lr=0.02))
    for S, m in zip((M.up, M.lo), m0): S.m.data = torch.cat([m, torch.zeros_like(m[:, :1])], 1) if px else m
    M.K = K0 + 1 if px else K0; op = torch.optim.Adam(ps); o, m = obsT[g], mskT[g]; m = m if split is None else m * T32(TILE == split)
    def R():
        z = zz if dz is None else zz + dz; F = F0
        if px: z = torch.cat([z, torch.ones(1, device=dev)]); F = tuple(torch.cat([Fb[i], dD[i:i + 1]]) for i in (0, 1))
        p = M.render(*compose(p0, dp), z, b, F); return p if sh is None else p + sh * (p - gblur(p[None, None], 1.5)[0, 0])
    for _ in range(ITS):
        op.zero_grad(); p = R(); l = (charb(p - o) * m).sum() / m.sum() + 0.1 * (dp[:3] ** 2).sum() + 1.0 * (dp[3:] ** 2).sum()
        if dz is not None: l = l + 0.02 * (dz ** 2).sum()
        if px: l = l + 0.008 * smo(dD) + 1e-3 * (dD ** 2).mean()
        l.backward(); op.step()
    with torch.no_grad():
        p = R().cpu().numpy(); cov = None
        if row in ("std", "o58") and split is None:   # number of strands over a pixel (thin, unit opacity each) -> cover and crossings
            z = zz; F = F0
            if px: z = torch.cat([z, torch.ones(1, device=dev)]); F = tuple(torch.cat([Fb[i], dD[i:i + 1]]) for i in (0, 1))
            cov = np.zeros((2, Hh, Ww), np.uint8); Rm, tv = compose(p0, dp)
            for k, (S, Fx) in enumerate(((M.up, F[0]), (M.lo, F[1]))):
                w, a, r = S.attrs(); q = S.place(Rm, tv, z, Fx, M.K, M.smot)[0].cpu().numpy(); wd = torch.sqrt(w ** 2 + PSF ** 2 + .5).mean(1).cpu().numpy()
                for q_, w_ in zip(q, wd): t = np.zeros((Hh, Ww), np.uint8); cv2.polylines(t, [np.round(q_ * 16).astype(np.int32)], False, 1, max(2, int(round(3 * w_))), cv2.LINE_8, 4); cov[k] += t
    mk = MA[ix[g]] if split is None else MA[ix[g]] & (TILE != split); return hp_corr(p, IA[ix[g]], mk), p, cov, None if sh is None else float(sh)
for g in HE:
    r = {}
    for row in ROWS:
        r[row], keep[f"{row}_{g}"], cov, sh = run(g, row)
        if cov is not None: keep[f"cov_{row}_{g}"] = cov
        if sh is not None: r[row + "_amt"] = sh
        if row not in ("std", "sharp"): r[row + "_tile"] = float(np.mean([run(g, row, k)[0] for k in (0, 1)]))
    res[g] = r; print(g, {k: round(v, 3) for k, v in r.items()}, flush=True); gpu_lock.between()
md = {k: float(np.median([r[k] for r in res.values()])) for k in res[HE[0]]}; print(TAG, "MEDIAN", {k: round(v, 3) for k, v in md.items()}, flush=True)
json.dump(dict(tag=TAG, dev=DEV, median=md, per=res), open(OUT95 + f"gapsplit_{TAG}.json", "w"), indent=1); np.savez_compressed(OUT95 + f"gapsplit_{TAG}_pred.npz", **keep)
