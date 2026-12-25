"""INVERSE: the streaks are the data (streaks_f531.json), no traced lash. Each streak point P on the eye, a light L and a caster distance s give a caster X = P + s (L - P)/|L - P|;
X moves with the lid (tilt or slide) and its shadow must stay on a dark streak in every other lid opening. Score = darkness on the predicted curve minus 11 px beside it,
averaged over samples. s per streak chosen on FIT blocks (even), score on HELD-OUT blocks (odd). NULL: 200 displaced sets (every streak moved by its own 8-22 px
across, -10..10 along), same search. Second part: which traced lash lies on each streak's shadow ray, per light, against displaced streaks. -> inverse_streaks.json"""
from px_casters import *
from scipy.spatial.transform import Rotation as Ro
torch.set_num_threads(1); J0 = json.load(open(OUT + "streaks_f531.json")); ST_ = {k: np.array(v["points"])[::3] - [235, 0] for k, v in J0["streaks"].items()}; NAMES = [k for k in "BCD"]; DIR = unit(np.array([-.36, 1.])); NRM = np.array([DIR[1], -DIR[0]]); rg = np.random.default_rng(8); g_ = np.load(DAT + "hour_meta.npz")["g"]
sel = []
for t in (True, False):
    for lo in np.arange(-7, 13, 1.25): k = np.where((tr == t) & (R[:, 1] >= lo) & (R[:, 1] < lo + 1.25))[0]; sel += list(rg.choice(k, min(6, len(k)), replace=False))
sel = np.array(sel); fit = tr[sel]; op = R[sel, 1]; X0, Y0_ = z["x"][0, 0], z["y"][0, 0]; FM = []
for i in sel:
    j = int(R[i, 0]); D = -np.log(np.clip(nblur(z["W"][j], 5) / z["gain"][j] / z["A"], .05, 5)).astype(np.float32); D = np.where(np.isfinite(D), D, np.nan); sh = lambda d: cv2.warpAffine(D, np.float32([[1, 0, -d * NRM[0] / 2], [0, 1, -d * NRM[1] / 2]]), D.shape[::-1], borderValue=np.nan); FM.append(D - .5 * (sh(11) + sh(-11)))
FM = np.array(FM); print("samples fit", fit.sum(), "held", (~fit).sum(), flush=True)
def dirv(a, e, r=100.): a, e = np.radians(a), np.radians(e); return r * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
LG = {(a, e): dirv(a, e) for a in range(-40, 81, 20) for e in range(-40, 41, 20)}; LG.update({n: S[n] for n in ("LED_N_near", "LED_N_far", "T_mirror", "other_unit_N", "other_unit_T")}); LK = list(LG); SS = np.array([0., 1, 2, 3, 4.5, 6, 8]); RV = {k: Ro.from_rotvec(k * ML._rv[sel]).as_matrix() for k in (0, 1)}
def look(q):                                                   # q (n, ..., 2) f531 px in sample n -> streak contrast (nan outside)
    out = np.full(q.shape[:-1], np.nan, np.float32); u, v = (q[..., 0] - X0) / 2, (q[..., 1] - Y0_) / 2; ok = np.isfinite(u) & np.isfinite(v); ui, vi = np.round(np.nan_to_num(u)).astype(int), np.round(np.nan_to_num(v)).astype(int); ok &= (ui >= 0) & (vi >= 0) & (ui < FM.shape[2]) & (vi < FM.shape[1]); n = np.broadcast_to(np.arange(len(q)).reshape((-1,) + (1,) * (q.ndim - 2)), ui.shape); out[ok] = FM[n[ok], vi[ok], ui[ok]]; return out
def curves(L, k, s, P):
    X = P + s * unit(L - P); Y = ML._root[sel][:, None] + np.einsum("pj,nij->npi", X - P531.T - ML._r0, RV[k]) + TJ[sel][:, None]; o = np.broadcast_to(L, Y.shape); d = unit(Y - o); t = sph(o, d, TJ[sel][:, None], SCL_R)[0]; Q = o + t[..., None] * d; return proj(np.einsum("npj,njl->npl", Q - TJ[sel][:, None], RJ[sel]) @ P531.R.T + P531.T)
def table(strk):
    """-> score (light, motion, streak, s, sample)"""
    out = np.full((len(LK), 2, len(strk), len(SS), len(sel)), np.nan, np.float32); PP = [eye_hit(rays(p[:, 0], p[:, 1]), P531)[0] for p in strk]
    for a, l in enumerate(LK):
        for k in (0, 1):
            for b, P in enumerate(PP):
                for c, s in enumerate(SS): v = look(curves(LG[l], k, s, P)); n = np.isfinite(v).mean(1); out[a, k, b, c] = np.where(n > .5, np.nansum(v, 1) / np.maximum(np.isfinite(v).sum(1), 1), np.nan)
    return out
def best(T):
    f = np.nanmean(T[..., fit], -1); f = np.where(np.isfinite(T[..., fit]).mean(-1) > .5, f, -9); c = f.argmax(-1); t = np.take_along_axis(T, c[..., None, None], -2)[..., 0, :]; return f.max(-1).mean(-1), c, np.nanmean(t, 2)          # fit score, s index per streak, per-sample score mean over streaks
if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore"); T = table([ST_[k] for k in NAMES]); F, C, V = best(T); H_ = np.nanmean(V[..., ~fit], -1); eye = np.mean([np.nanmean(look(np.broadcast_to(ST_[k], (len(sel),) + ST_[k].shape))[~fit]) for k in NAMES]); print("held-out score if the streaks were painted on the eye: %.3f" % eye); print("light: fit / held (caster distance mm of B, C, D) slide | tilt")
    for a in np.argsort(-F.max(1)): print("  %-14s" % str(LK[a]), " | ".join("%.3f / %.3f %s" % (F[a, k], H_[a, k], SS[C[a, k]].tolist()) for k in (0, 1)))
    NU = []; t0 = time.time()
    for q in range(200): D = [ST_[k] + rg.choice([-1, 1]) * rg.uniform(8, 22) * NRM + rg.uniform(-10, 10) * DIR for k in NAMES]; f, c, v = best(table(D)); h = np.nanmean(v[..., ~fit], -1); NU.append((f, h)); print(q, "%.0fs" % (time.time() - t0), flush=True) if q % 50 == 0 else None
    NF_ = np.array([n[0] for n in NU]); NH = np.array([n[1] for n in NU]); a, k = np.unravel_index(F.argmax(), F.shape); nb = np.array([h[np.unravel_index(f.argmax(), f.shape)] for f, h in NU]); print("CHOSEN on fit blocks:", LK[a], "tilt" if k else "slide", "held %.3f | displaced streaks, same search: median %.3f p95 %.3f max %.3f, p %.3f" % (H_[a, k], np.median(nb), np.percentile(nb, 95), nb.max(), (1 + (nb >= H_[a, k]).sum()) / 201))
    # solution set: within noise of the best on held-out blocks (bootstrap over minutes)
    mn = (g_[R[sel, 0].astype(int)] // 1800)[~fit]; ub, iv = np.unique(mn, return_inverse=True); W_ = np.stack([np.bincount(rg.integers(0, len(ub), len(ub)), minlength=len(ub))[iv] for _ in range(2000)]).astype(float); X = np.nan_to_num(V[..., ~fit].reshape(-1, (~fit).sum())); m = X.mean(1); b = m.argmax(); lo = np.percentile((X[b] - X) @ W_.T / W_.sum(1), 5, axis=1); kp = lo <= 0; cells = [(LK[i // 2], i % 2) for i in range(len(X))]; print("KEPT %d of %d light x motion combinations (minutes %d):" % (kp.sum(), len(kp), len(ub)), [(str(cells[i][0]), "tilt" if cells[i][1] else "slide", round(float(m[i]), 3)) for i in np.argsort(-m) if kp[i]])
    print("caster-distance range allowed per streak (held-out, within noise of that streak's best), for the physical lights:"); RNG = {}
    for i, l in enumerate(LK):
        if isinstance(l, tuple): continue
        for k in (0, 1):
            r = []
            for q, n in enumerate(NAMES): x = np.nan_to_num(T[i, k, q][:, ~fit], nan=0.); bb = x.mean(1).argmax(); l5 = np.percentile((x[bb] - x) @ W_.T / W_.sum(1), 5, axis=1); r.append(SS[l5 <= 0].tolist())
            RNG[f"{l}|{k}"] = r; print("  ", l, "tilt " if k else "slide", dict(zip(NAMES, r)))
    json.dump(dict(lights=[str(l) for l in LK], fit=F.tolist(), held=H_.tolist(), eye_fixed=float(eye), chosen=[str(LK[a]), int(k)], p=float((1 + (nb >= H_[a, k]).sum()) / 201), null=nb.tolist(), kept=[[str(cells[i][0]), int(cells[i][1])] for i in np.where(kp)[0]], ranges=RNG), open(OUT + "inverse_streaks.json", "w"), indent=1)
