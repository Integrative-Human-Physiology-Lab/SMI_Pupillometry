"""C: do the lashes explain the fine shadow map? one affine map (6 numbers) from the camera-visible lash band to the map. modes: prep | plant | real | anchor"""
import px_fine_test as T; from px_fine_test import *
from px_fine import *
from scipy.ndimage import map_coordinates as mc
ZN = dict(open_nasal=(920, 1200, 15, 130, -150, -5), open_temporal=(0, 180, 15, 130, -150, -5), close_nasal=(900, 1180, 15, 150, -130, -3))
BD = np.array([[-120, 120], [-1.2, 1.2], [-.3, .3], [-120, -8], [-1.4, 0], [-.4, .4]])   # x' = x + a + b d + c (x - xc); d' = e + f d + g (x - xc), px
def prep():
    """lash darkness pictures in lash-fixed coordinates: rows d = -170..0 px"""
    x, y = np.meshgrid(np.arange(1451.), np.arange(-170, 1.)); hpd = lambda a: cv2.GaussianBlur(a, (0, 0), 3) - cv2.GaussianBlur(a, (0, 0), 18); z = np.load(DAT + "fine_prep.npz"); Z = {k: z[k] for k in z.files}; mm, _ = hour(); s = 0
    for k in range(0, len(Z["g"]), 6): im = np.asarray(mm[Z["i"][k]]).astype(np.float32) / 128; dx, dy = lid_shift(Z["C"][k], x.ravel()); s = s + np.log(np.maximum(np.minimum(sm(im, x.ravel() + dx, y.ravel() + np.interp(x.ravel(), np.arange(363) * 4., Z["ref_lid"]) + dy, 0), 235).reshape(x.shape), 20) - 13)
    n = len(range(0, len(Z["g"]), 6)); Lo = -hpd((s / n).astype(np.float32)) / .45; c = np.load(DAT + "fine_prep_close.npz"); B = np.load(DAT + "clipb_frames.npz"); GB = B["g"].tolist(); rl = np.interp(np.arange(1451.), np.arange(363) * 4., c["ref_lid"]); s = 0; m = 0
    for g, C in zip(c["g"], c["C"]):
        if g in GB: s = s + np.log(np.maximum(np.minimum(sm(B["A"][GB.index(g)].astype(np.float32), x.ravel() + C[1], (y + rl[None]).ravel() + C[4], 0), 235).reshape(x.shape), 20) - 13); m += 1
    np.savez(DAT + "fine_lash.npz", open=Lo, close=-hpd((s / m).astype(np.float32)) / .45); print(n, m)
def target(zone, F):
    a, b, c, d = ZN[zone][:4]; i, j = np.where(np.outer((GX >= a) & (GX < b), (GD >= c) & (GD < d)) & np.isfinite(F)); return i, j, GX[i], GD[j]
def rowdem(j, v): n = np.bincount(j, minlength=NDD); s = np.apply_along_axis(lambda q: np.bincount(j, q, NDD), -1, v); return v - (s / np.maximum(n, 1))[..., j]
def warp(L, q, x, d, xc, roll=0, flip=False):
    q = np.atleast_2d(q); X = x + q[:, :1] + q[:, 1:2] * d + q[:, 2:3] * (x - xc); Y = q[:, 3:4] + q[:, 4:5] * d + q[:, 5:6] * (x - xc); X = (2 * xc - X if flip else X) + roll; X = np.mod(X, 1450) if roll else X; return mc(L, [Y + 170, X], order=1, cval=0.)
def search(L, F, zone, roll=0, flip=False, n=12000, seed=0):
    """best correlation of -darkness(L warped) with the map; lash points above the band count as empty"""
    r = np.random.default_rng(seed); i, j, x, d = target(zone, F); xc = np.mean(ZN[zone][:2]); y = rowdem(j, F[i, j]); y = y / np.linalg.norm(y)
    def sc(q): v = -warp(L, q, x, d, xc, roll, flip); v = rowdem(j, v); return (v @ y) / np.maximum(np.linalg.norm(v, axis=1), 1e-6)
    q = BD[:, 0] + (BD[:, 1] - BD[:, 0]) * r.random((n, 6)); s = np.concatenate([sc(q[k:k + 1000]) for k in range(0, n, 1000)]); o = np.argsort(-s)[:40]; q, s = q[o], s[o]; w = (BD[:, 1] - BD[:, 0]) * .06
    for _ in range(14):
        c = np.clip(q[:, None] + r.normal(size=(len(q), 25, 6)) * w, BD[:, 0], BD[:, 1]).reshape(-1, 6); t = sc(c).reshape(len(q), 25); b = t.argmax(1); up = t[np.arange(len(q)), b] > s; q[up] = c.reshape(len(q), 25, 6)[np.arange(len(q)), b][up]; s = np.maximum(s, t.max(1)); w = w * .82
    k = s.argmax(); return float(s[k]), q[k]
def nulls(L, F, zone): R = np.r_[np.linspace(150, 1300, 20)]; return [search(L, F, zone, roll=float(k))[0] for k in R] + [search(L, F, zone, flip=True)[0]]
def maps():
    return dict(open=np.load(DAT + "fine_halves.npz")["rigid_real"], close=np.load(DAT + "fine_halves_close.npz")["best_real"])
def plant():
    M = maps(); LL = np.load(DAT + "fine_lash.npz"); out = {}
    for zone in ZN:
        k = zone.split("_")[0]; L = LL[k]; F = M[k]; N = (F[0] + F[2] - 2 * F[1]) / 6 ** .5 / 3 ** .5; m = F.mean(0); i, j, x, d = target(zone, m); xc = np.mean(ZN[zone][:2]); sdm = np.nanstd(m[i, j]); sdn = np.nanstd(N[i, j]); out[zone] = dict(map_sd=float(sdm), noise_sd=float(sdn), plants=[])
        for sd in (1.5, 3.):
            for seed in range(3):
                r = np.random.default_rng(seed + 7); q = np.array([r.uniform(-60, 60), r.uniform(-.6, .6), r.uniform(-.15, .15), r.uniform(-60, -15), r.uniform(-1., -.4), r.uniform(-.2, .2)]); v = rowdem(j, -warp(L, q, x, d, xc)[0]); P = np.full_like(m, np.nan); P[i, j] = v / v.std() * sdn * sd + np.nan_to_num(N[i, j]); s, qq = search(L, P, zone); nn = nulls(L, P, zone); e = np.hypot(*(np.stack([qq[0] + qq[1] * d + qq[2] * (x - xc), qq[3] + qq[4] * d + qq[5] * (x - xc)]) - np.stack([q[0] + q[1] * d + q[2] * (x - xc), q[3] + q[4] * d + q[5] * (x - xc)]))); o = dict(sd=sd, r=round(s, 3), null_max=round(max(nn), 3), beats=bool(s > max(nn)), map_error_px=round(float(np.median(e)), 1)); out[zone]["plants"].append(o); print(zone, o, flush=True)
    json.dump(out, open(OUT + "fine_lash_plant.json", "w"), indent=1); print({k: (v["map_sd"], v["noise_sd"]) for k, v in out.items()})
def spacing(v, st):
    v = v - v.mean(); a = np.correlate(v, v, "full")[len(v) - 1:]; a = a / a[0]; k = [q for q in range(2, len(a) - 1) if a[q] > a[q - 1] and a[q] >= a[q + 1] and q * st >= 14]; return (round(k[0] * st), round(float(a[k[0]]), 2)) if k else None
def real():
    M = maps(); LL = np.load(DAT + "fine_lash.npz"); out = {}
    for zone in ZN:
        k = zone.split("_")[0]; L = LL[k]; m = M[k].mean(0); s, q = search(L, m, zone); nn = nulls(L, m, zone); a, b, c, d = ZN[zone][:4]; xs = (GX >= a) & (GX < b); sp_s = [spacing(np.nan_to_num(m[xs][:, np.argmin(abs(GD - e))]), 7) for e in (20, 40, 60, 90)]; sp_l = [spacing(L[170 + e, a:b], 1) for e in (-20, -40, -60, -90)]; out[zone] = dict(r=round(s, 3), map=q.round(3).tolist(), null_mean=round(float(np.mean(nn)), 3), null_max=round(max(nn), 3), n_ge=int(np.sum(np.array(nn) >= s)), n_null=len(nn), at_bound=[int(z) for z in np.where((q - BD[:, 0] < .01 * (BD[:, 1] - BD[:, 0])) | (BD[:, 1] - q < .01 * (BD[:, 1] - BD[:, 0])))[0]], spacing_shadow_px=sp_s, spacing_lash_px=sp_l, PASS=bool(s > max(nn))); print(zone, json.dumps(out[zone]), flush=True)
    json.dump(out, open(OUT + "fine_lash_real.json", "w"), indent=1)
def anchor():
    """Valentin's marks fix the shift; scored on the lashes that were not used. everything in 50009 coordinates (closing map)"""
    TR = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/phone_map/tracks.json")); c = np.load(DAT + "fine_prep_close.npz"); m = np.load(DAT + "fine_halves_close.npz")["best_real"].mean(0); rl = c["ref_lid"]; Cg = {int(g): C for g, C in zip(c["g"], c["C"])}; HMc = float(np.median(c["C"][:, 4])); off = np.array([235., 0]); LN = ["K1", "K2", "K3", "N4", "N5"]; g0 = 49997 if 49997 in Cg else min((g for g in Cg if 49990 < g < 50019), key=lambda g: abs(g - 49997)); sh = Cg[g0][[1, 4]]; h = Cg[g0][4] - HMc
    rs = lambda p, n=15: np.stack([np.interp(np.linspace(0, 1, n), np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))] / np.hypot(*np.diff(p, axis=0).T).sum(), p[:, q]) for q in (0, 1)], 1)
    las = {l: rs(np.array(TR["b"][str(g0)][l]) - off - sh) for l in LN}; mark = rs(np.array([[1297.3, 712.4], [1225, 802.8]]) - off - sh); pj = json.load(open(DAT + "partly.json")); S_ = {}
    for n in ("Sa", "Sc"):
        p = pj["50009"][n] if "50009" in pj else pj[n]; S_[n] = rs(np.array(p, float)[:, :2] - (off if np.array(p, float)[:, 0].max() > 1216 else 0) - Cg.get(50009, np.zeros(5))[[1, 4]])
    from scipy.interpolate import RegularGridInterpolator as RI
    f = RI((GX, GD), m, bounds_error=False, fill_value=np.nan)
    def dk(p, law=(0, -.3)):
        d = p[:, 1] - np.interp(p[:, 0], np.arange(363) * 4., rl); q = ramp(np.maximum(d, 0)) * h; return f(np.stack([p[:, 0] - law[0] * q, d - law[1] * q], 1))
    def score(ls, dv):
        v = [];
        for l in ls: e = dk(las[l][-9:] + dv[-9:]); v.append(-np.nanmean(e) if np.isfinite(e).sum() >= 4 else np.nan)
        return v
    orient = lambda s: s if s[-1, 1] > s[0, 1] else s[::-1]
    strk = {"mark": orient(mark), "Sa": orient(S_["Sa"]), "Sc": orient(S_["Sc"])}; las = {l: orient(p) for l, p in las.items()}; arms = {}
    for l in LN:
        for s, p in strk.items(): dv = np.tile((p - las[l]).mean(0), (15, 1)); v = score([q for q in LN if q != l], dv); arms[f"{l}->{s}"] = dict(shift=dv[0].round(1).tolist(), darkness={q: round(float(e), 4) for q, e in zip([q for q in LN if q != l], v)}, mean=round(float(np.nanmean(v)), 4) if np.isfinite(v).any() else None, n=int(np.isfinite(v).sum()))
    out = dict(frame=g0, arms=arms); r = np.random.default_rng(0)
    for a in ("K3->mark", "K2->Sa", "K3->Sc"):                 # shuffled lashes: each unmarked lash moved along the lid by its own random amount
        l = a[:2]; dv = np.tile(arms[a]["shift"], (15, 1)); ot = [q for q in LN if q != l]; N = []
        for _ in range(2000): N.append(np.nanmean([-np.nanmean(dk(las[q][-9:] + dv[-9:] + [r.uniform(25, 120) * r.choice([-1, 1]), 0])) for q in ot]))
        N = np.array(N); N = N[np.isfinite(N)]; w = [v["mean"] for k, v in arms.items() if k != a and v["mean"] is not None]; out[a] = dict(mean=arms[a]["mean"], n=arms[a]["n"], p_shuffled=round(float((1 + (N >= arms[a]["mean"]).sum()) / (1 + len(N))), 3) if arms[a]["mean"] is not None else None, wrong_anchors_ge=int(sum(q >= arms[a]["mean"] for q in w)) if arms[a]["mean"] is not None else None, n_wrong=len(w))
    out["marked streak itself, darkness"] = float(-np.nanmean(dk(strk["mark"]))); print(json.dumps(out, indent=0)); json.dump(out, open(OUT + "fine_lash_anchor.json", "w"), indent=1)
if __name__ == "__main__": globals()[sys.argv[1]]()
