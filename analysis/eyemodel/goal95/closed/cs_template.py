"""Rung 2: canonical 2D templates (two layers: lid-moving U = log transmittance / gain, camera-fixed B), low-rank smooth deformation. NOT a lash model.
usage: cs_template.py TAG K [its] ; env ONE=1 single lid-moving layer; BSM = blur sigma forced on B (px, 0 = free)"""
from cs_core import *
TAG, K = sys.argv[1], int(sys.argv[2]); NIT = int(sys.argv[3]) if len(sys.argv) > 3 else 1500; BSM = float(os.environ.get("BSM", "0")); ONE = os.environ.get("ONE") == "1"; TWO_ONLY_B = os.environ.get("NOU") == "1"
torch.manual_seed(0); np.random.seed(0); n = len(TR); R_U = 13.36 + 2.0
med = np.median(IA[[ix[g] for g in TR]], 0); lm = np.log(dec(med)); lmP = np.pad(lm, ((PAD, PAD), (0, 0)), mode="edge")
U = torch.zeros(1, Hh + 2 * PAD, Ww, device=dev, requires_grad=True); B = T32(lmP)[None].clone().requires_grad_()
if ONE: U.data = T32(lmP)[None]; B.data = B.data * 0
p = T32(np.stack([pose0(g) for g in TR])).requires_grad_(); p_init = p.detach().clone()
z = (0.1 * torch.randn(n, max(K, 1), device=dev)).requires_grad_(); PU = torch.zeros(max(K, 1), 2, 5, 13, device=dev, requires_grad=True); PB = torch.zeros(max(K, 1), 2, 4, 9, device=dev, requires_grad=True)
b = torch.zeros(n, 3, 3, device=dev, requires_grad=True)
with torch.no_grad():
    if K: PU.normal_(0, 0.3); PB.normal_(0, 0.1)
def fields(): return field(PU * 1.0), field(PB)
def model(Rm, tv, zz, bb, FU, FB):
    u, v = back(Rm, tv, R_U); ub, vb = qx, qy
    if K:
        du = samp_l((zz[:, None, None, None] * FU).sum(0), u, v); u, v = u + du[0], v + du[1]
        db = samp_l((zz[:, None, None, None] * FB).sum(0), qx, qy); ub, vb = qx + db[0], qy + db[1]
    Bi = B if BSM == 0 else gblur(B[None], BSM)[0]; s = samp(Bi, ub, vb)[0]
    if not TWO_ONLY_B: s = s + samp(U, u, v)[0]
    return enc(torch.exp(s) * gainf(bb))
if __name__ == "__main__":
    op = torch.optim.Adam([dict(params=[U, B], lr=0.02), dict(params=[p], lr=0.02), dict(params=[z], lr=0.03), dict(params=[PU, PB], lr=0.05), dict(params=[b], lr=0.01)])
    t0 = time.time(); sched = torch.optim.lr_scheduler.LambdaLR(op, lambda i: 1.0 if i < 0.6 * NIT else max(0.05, 1 - (i - 0.6 * NIT) / (0.4 * NIT)))
    for it in range(NIT):
        op.zero_grad(); tot = 0; FU, FB = fields(); idx = np.random.permutation(n)[:6]; L = 0
        for i in idx:
            q = model(Rt(p[i]), p[i, 3:6], z[i], b[i], FU, FB); g = TR[i]; L = L + (charb(q - obsT[g]) * (mskT[g] * 0.95 + 0.05)).sum() / mskT[g].sum() / 6
        reg = 1e-2 * (z ** 2).mean() + 1e-3 * ((p - p_init) ** 2).mean() + 1e-3 * ((PU[..., 1:, :] - PU[..., :-1, :]) ** 2).mean() + 1e-3 * ((PU[..., 1:] - PU[..., :-1]) ** 2).mean() + (0 if ONE else 0.02 * U.abs().mean())
        (L + reg).backward(); op.step(); sched.step()
        if ONE: B.data.zero_()
        if it % 300 == 0 or it == NIT - 1: print(it, round(float(L), 3), f"{time.time()-t0:.0f}s", flush=True); gpu_lock.between()
    for q in (U, B, PU, PB): q.requires_grad_(False)
    FU, FB = fields(); out = {}; zt = z.detach(); pt = p.detach()
    for mode in ("std", "tile") + (("std+z",) if K else ()):
        R = []; keep = {}
        for g in HE:
            zz = interp_lat(g, zt, TR); p0 = interp_lat(g, pt, TR); fn = lambda dp, bb, zf: model(*compose(p0, dp), zz if zf is None else zf, bb, FU, FB)
            if mode == "tile": a = [std_fit(fn, g, None, split=k)[0] for k in (0, 1)]; R.append(dict(frame=g, hp_r=np.mean([q["hp_r"] for q in a]), rmse=np.mean([q["rmse"] for q in a]))); continue
            r, im = std_fit(fn, g, None if mode == "std" else zz); R.append(r); keep[str(g)] = im
        out[mode] = summ(R); print(TAG, mode, out[mode], flush=True); np.savez_compressed(OUT95 + f"tmpl_{TAG}_{mode.replace('+','_')}_pred.npz", **keep)
    json.dump(dict(tag=TAG, K=K, NIT=NIT, dev=DEV, BSM=BSM, one=ONE, res=out), open(OUT95 + f"tmpl_{TAG}.json", "w"), indent=1)
    np.savez_compressed(OUT95 + f"tmpl_{TAG}.npz", U=U.cpu().numpy(), B=B.cpu().numpy(), p=pt.cpu().numpy(), z=zt.cpu().numpy(), PU=PU.cpu().numpy(), PB=PB.cpu().numpy(), b=b.detach().cpu().numpy(), TR=TR, HE=HE)
