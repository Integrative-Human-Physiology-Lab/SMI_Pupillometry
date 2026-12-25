"""Do the C1 lashes exist in ANOTHER closure (42822-42942, even block, 11 min earlier)? One rigid head-vs-goggle offset (6 dof lid + 6 dof lower lashes) is learnt on ALIGN frames, from many starts along
the lid; every start gets its rx/rz/ty from the lid margin alone. Then the STANDARD per-frame fit on later TEST frames. Lash identity test: only one start may fit; the best start >= 2 deg away is the
wrong-lash null (same strands, same freedom). No-lash control: same procedure without strands. Strands, latents (C1 mean) and background are frozen. usage: cs_c4.py TAG"""
from cs_eval import *
TAG = sys.argv[1]; z4 = np.load(OUT95 + "frames_C4.npz"); G4 = z4["g"].tolist(); AL = [42846, 42854, 42862, 42870, 42878, 42886]; TE = list(range(42898, 42938, 4)); X0 = 800
if os.environ.get("SMOKE"): AL, TE = AL[:2], TE[:2]
Mk = z4["M"].copy(); Mk[:, :, :X0] = False; YM = z4["Y"]; obs = {g: T32(z4["I"][G4.index(g)]) for g in AL + TE}; mk = {g: Mk[G4.index(g)] for g in AL + TE}; mt = {g: T32(m) for g, m in mk.items()}
M = load_model(TAG); F = M.fields(); zz = M.z.detach().mean(0); UP, LO = M.up, M.lo
def T6(d): return Rt(d), d[3:6]
def comp(a, b): return b[0] @ a[0], b[0] @ a[1] + b[1]
xc = torch.arange(500, Ww, 10, device=dev).float(); D0 = ray(xc, MYt[xc.long()]); bb = (D0 * C0).sum(-1); P0 = C0 + D0 * (-bb - torch.sqrt(bb * bb - (C0 * C0).sum() + R_SK ** 2))[:, None]
ym = np.nanmedian(np.array([YM[G4.index(g)] for g in AL]), 0); tx = np.arange(X0, Ww - 5, 10); tx = tx[np.isfinite(ym[tx])]; P0 = P0[torch.isfinite(P0).all(1)]; print('margin columns', len(tx), 'of the canonical margin', len(P0)); ty = T32(ym[tx]); txT = T32(tx)
def margin_start(ry):
    d = torch.zeros(3, device=dev, requires_grad=True); op = torch.optim.Adam([d], lr=0.05)
    for _ in range(300):
        R, t = T6(torch.stack([d[0], T32(ry), d[1], d[2] * 0, d[2], d[2] * 0])); u, v, _z = proj(P0 @ R.T + t); i = torch.searchsorted(u.detach().contiguous(), txT).clamp(1, len(u) - 1); f = ((txT - u[i - 1]) / (u[i] - u[i - 1]).clamp(min=1.0)).clamp(-3, 3); y = v[i - 1] + f * (v[i] - v[i - 1])
        l = charb(y - ty).mean() + 0.3 * d[2] ** 2; op.zero_grad(); l.backward(); op.step()
    d = d.detach(); return torch.stack([d[0], T32(ry), d[1], d[2] * 0, d[2], d[2] * 0]), float((y - ty).abs().median())
def align(s0, lash, frames, its):
    M.up, M.lo = (UP, LO) if lash else (None, None); du = s0.clone().requires_grad_(True); dl = s0.clone().requires_grad_(True); pf = torch.zeros(len(frames), 6, device=dev, requires_grad=True); b = torch.zeros(len(frames), 3, 3, device=dev, requires_grad=True)
    op = torch.optim.Adam([dict(params=[du, dl], lr=0.03), dict(params=[pf, b], lr=0.02)])
    for it in range(its):
        op.zero_grad(); k = it % len(frames); g = frames[k]
        if lash: LO.off = T6(dl)
        p = M.render(*comp(T6(du), T6(pf[k])), zz, b[k], F); l = (charb(p - obs[g]) * mt[g]).sum() / mt[g].sum() + 0.1 * (pf[k, :3] ** 2).sum() + (pf[k, 3:] ** 2).sum() + 0.01 * ((du - s0) ** 2).sum() + 0.01 * ((dl - s0) ** 2).sum(); l.backward(); op.step()
    sc = []
    with torch.no_grad():
        if lash: LO.off = T6(dl.detach())
        for k, g in enumerate(frames): sc.append(hp_corr(M.render(*comp(T6(du), T6(pf[k])), zz, b[k], F).cpu().numpy(), z4["I"][G4.index(g)], mk[g]))
    return du.detach(), dl.detach(), float(np.median(sc))
def test(du, dl, lash, name):
    M.up, M.lo = (UP, LO) if lash else (None, None); R = []
    if lash: LO.off = T6(dl)
    for g in TE:
        dp = torch.zeros(6, device=dev, requires_grad=True); b = torch.zeros(3, 3, device=dev, requires_grad=True); op = torch.optim.Adam([dp, b], lr=0.02)
        for _ in range(150): op.zero_grad(); p = M.render(*comp(T6(du), T6(dp)), zz, b, F); l = (charb(p - obs[g]) * mt[g]).sum() / mt[g].sum() + 0.1 * (dp[:3] ** 2).sum() + (dp[3:] ** 2).sum(); l.backward(); op.step()
        with torch.no_grad(): p = M.render(*comp(T6(du), T6(dp)), zz, b, F).cpu().numpy()
        o = z4["I"][G4.index(g)]; R.append(dict(frame=g, hp_r=hp_corr(p, o, mk[g]), rmse=float(np.sqrt(((p - o)[mk[g]] ** 2).mean())))); keep[f"{name}_{g}"] = p
    s = summ(R); print("TEST", name, s, flush=True); return s
keep = {}; prof = []; STEP = 4.0 if os.environ.get("SMOKE") else 0.5
for ry in np.arange(-10, 10.01, STEP):
    s0, e = margin_start(float(ry)); du, dl, sc = align(s0, True, AL[:3], 90); prof.append((float(ry), e, float(du[1]), sc, du, dl)); print(f"start ry {ry:5.1f} margin err {e:.1f}px -> ry {float(du[1]):.2f} align hp_r {sc:.3f}", flush=True)
prof.sort(key=lambda q: -q[3]); best = prof[0]; wrong = next(q for q in prof if abs(q[2] - best[2]) >= 2); out = dict(tag=TAG, align=AL, test=TE, x_from=X0, profile=sorted([q[:4] for q in prof]))
for nm, q, lash in (("same_lashes_best", best, True), ("wrong_lashes_null", wrong, True), ("no_lash_control", best, False)):
    s0 = q[4] if lash else margin_start(q[0])[0]; du, dl, sc = align(s0, lash, AL, 600 if not os.environ.get("SMOKE") else 20); print(nm, "lid offset", du.cpu().numpy().round(2), "lower", dl.cpu().numpy().round(2), "align", round(sc, 3)); out[nm] = dict(align=sc, du=du.tolist(), dl=dl.tolist(), test=test(du, dl, lash, nm))
a, b = z4["I"], G4; out["noise_ceiling_neighbour"] = float(np.median([hp_corr((a[b.index(g) - 1] + a[b.index(g) + 1]) / 2, a[b.index(g)], mk[g]) for g in TE]))
sfx = "_smoke" if os.environ.get("SMOKE") else ""; np.savez_compressed(OUT95 + f"c4_{TAG}{sfx}_pred.npz", **keep); json.dump(out, open(OUT95 + f"c4_{TAG}{sfx}.json", "w"), indent=1); print(json.dumps({k: v["test"]["hp_r"] for k, v in out.items() if isinstance(v, dict)}), out["noise_ceiling_neighbour"])
