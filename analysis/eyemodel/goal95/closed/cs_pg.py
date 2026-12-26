"""Heights of the LINKED lashes across the slow passages (passage_tracks.json, a530171f8cb3f799e). One 3D shape per linked lash for all passages, one lid pose per frame; only the distance across the line counts.
usage: cs_pg.py planted | pair | pass [tier]     tier: 7 (all members confirmed) | 22 (3+ passages) | 35 (all groups)
planted = known heights put into simulated tracks with the real frames, gaps and noise: can this fit find them? pair = heights fitted in each passage ALONE, compared for the same lash (shuffled links = chance).
pass = one whole passage held out: shapes from the other passages, pose of each held frame from half of the lashes, score on the other half."""
from cs_passage import *; import cs_passage as c
J = json.load(open(CEN + "passage_tracks.json")); PS = {p["passage"]: p for p in J["passages"]}; TRK = {(n, t["track"]): t for n, p in PS.items() for t in p["tracks"]}; GR = [[(str(a), b) for a, b in g] for g in J["groups"]]; GR = [[m for m in g if m in TRK] for g in GR]
def tier(t): g = [x for x in GR if len(x) >= 2]; return [x for x in g if all(TRK[m]["reliable"] for m in x)] if t == 7 else [x for x in g if len({m[0] for m in x}) >= 3] if t == 22 else g
def curves(items):
    """items: list of lists of (passage, track) = one lash each -> dict of flat arrays"""
    Q, li, fr, sd = [], [], [], []
    for l, g in enumerate(items):
        for m in g:
            for f, v in TRK[m]["frames"].items():
                if v["measured"] and len(v["xy"]) > 3: Q.append(rsm(np.array(v["xy"], float) - [235, 0], NQ)); li.append(l); fr.append((m[0], int(f))); sd.append(v["sd"])
    F = sorted(set(fr)); return dict(Q=T32(np.array(Q)), li=torch.tensor(li), fi=torch.tensor([F.index(x) for x in fr]), F=F, sd=T32(np.array(sd)), n=len(items))
REFP = "56291"
def across(P, Q):
    """across-line distance; points beyond the model's ends are left out (weight 0)"""
    e0, e1 = P[:, :1] + 6 * F.normalize(P[:, :1] - P[:, 2:3], dim=-1), P[:, -1:] + 6 * F.normalize(P[:, -1:] - P[:, -3:-2], dim=-1); P_ = torch.cat([e0, P, e1], 1); a, b = P_[:, None, :-1], P_[:, None, 1:]; q = Q[:, :, None]; tr = ((q - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-4); t = tr.clamp(0, 1)[..., None]
    d2, k = ((q - a - t * (b - a)) ** 2).sum(-1).add(1e-6).min(-1); t_ = tr.gather(-1, k[..., None])[..., 0]; out = ((k == 0) & (t_ < 0)) | ((k == P_.shape[1] - 2) & (t_ > 1)); return d2.sqrt(), (~out).float()
def init(D):
    """rough: longest piece of each lash, moved to the reference frame by common shifts; per frame shift"""
    Q, li, fi, F_ = D["Q"], D["li"], D["fi"], D["F"]; mid = Q.mean(1); nF = len(F_); ref = max([i for i, f in enumerate(F_) if f[0] == REFP] or range(nF), key=lambda i: int((fi == i).sum())); sh = torch.full((nF, 2), torch.nan); sh[ref] = 0; tab = torch.full((D["n"], nF, 2), torch.nan); tab[li, fi] = mid
    for _ in range(nF):
        kn = ~torch.isnan(sh[:, 0]); base = torch.nanmedian(tab[:, kn] - sh[kn], 1)[0]; todo = [(int(torch.isfinite(tab[:, i, 0] - base[:, 0]).sum()), i) for i in range(nF) if not kn[i]]
        if not todo: break
        m, i = max(todo); sh[i] = torch.nanmedian(tab[:, i] - base, 0)[0] if m else 0
    q0 = np.zeros((D["n"], 4, 2)); ln = (Q[:, 1:] - Q[:, :-1]).norm(dim=-1).sum(1)
    q0 += np.array([[1200, 430], [1210, 440], [1220, 450], [1230, 460]], float)      # lashes without any curve: a dummy, never scored
    for l in sorted(set(li.tolist())): k = torch.nonzero(li == l)[:, 0]; j = int(k[ln[k].argmax()]); q0[l] = np.linalg.lstsq(BZ.numpy(), rsm((Q[j] - sh[fi[j]]).numpy(), NC_), rcond=None)[0]
    return T32(q0), sh, ref
def hsurf(co, uv): p = (torch.einsum("nc,lcd->lnd", BZ, uv) - CC) / 100; x, y = p[..., 0], p[..., 1]; s = torch.linspace(0, 1, NC_)[None].expand_as(x); return torch.einsum("lnk,k->ln", torch.stack([torch.ones_like(x), x, y, x * x, x * y, y * y, s, s * s], -1), co)
CC = T32([1250., 440.])
def lashH(uv, H):
    p = torch.einsum("nc,lcd->lnd", BZ, uv); r = ray(p[..., 0].reshape(-1), p[..., 1].reshape(-1)); b = (r * C0).sum(-1); return (C0 + r * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (13.36 + H.reshape(-1)) ** 2, min=1e-3)))[:, None]).reshape(len(uv), NC_, 3)
def heights(m, g, uv): return torch.einsum("nc,lc->ln", BZ, g) if m == "own" else torch.einsum("nc,c->n", BZ, g)[None].expand(len(uv), -1) if m == "one" else hsurf(g, uv) if m == "surf" else g if m == "given" else torch.full((len(uv), NC_), .1)
def proj_(m, uv, g, ps, li, fi, s=None, dr=None):
    if m in ("aff", "drift"):
        p = (torch.einsum("nc,lcd->lnd", BZ, uv) - CC) / 100; x, y = p[..., 0], p[..., 1]; o = torch.einsum("knb,kbd->knd", torch.stack([torch.ones_like(x), x, y], -1)[li], ps.reshape(len(ps), 3, 2)[fi]) + p[li] * 100 + CC
        return o + (torch.einsum("nc,lc->ln", BZ, g)[li] * s[fi][:, None])[..., None] * dr if m == "drift" else o
    X = lashH(uv, heights(m, g, uv)); Y = torch.einsum("kni,kji->knj", X[li], RmB(ps)[fi]) + ps[fi][:, None, 3:6]; u, v, _ = proj(Y.reshape(-1, 3)); return torch.stack([u, v], 1).reshape(len(li), NC_, 2)
SDP = lambda slip: T32([20, 12, 12, slip, slip, slip])
def fitg(D, m, hs=3., slip=1., its=700, uv=None, g=None, frozen=False, use=None, th=0., ini=None, uvfix=None):
    Q, li, fi = D["Q"], D["li"], D["fi"]; q0, sh, ref = ini if ini else init(D); nF = len(D["F"]); fl = m in ("aff", "drift"); ps = torch.zeros(nF, 6)
    if fl: ps[:, :2] = sh
    else: ps[:, 0] = -sh[:, 1] / 11.5; ps[:, 3] = sh[:, 0] / 48
    e0 = sh[sh[:, 1].argmax()] - sh[sh[:, 1].argmin()]; e0 = e0 / e0.norm(); s = (sh @ e0) / 40; a = np.radians(th); dr = T32([e0[0] * np.cos(a) - e0[1] * np.sin(a), e0[0] * np.sin(a) + e0[1] * np.cos(a)])
    ps.requires_grad_(True); par = [dict(params=[ps], lr=.5 if fl else .04)]; fz = uv is not None; uv = q0.clone() if uv is None else uv.clone(); b0 = uv.clone()
    if g is None: g = {"own": T32(np.tile([.33 * hs, .66 * hs, hs, hs], (D["n"], 1))), "one": T32([.33 * hs, .66 * hs, hs, hs]), "surf": T32([hs, 0, 0, 0, 0, 0, 0, 0]), "drift": torch.zeros(D["n"], 4)}.get(m, torch.zeros(1))
    else: g = g.clone()
    if not fz: uv.requires_grad_(True); par.append(dict(params=[uv], lr=.2))
    if not frozen and m in ("own", "one", "surf", "drift"): g.requires_grad_(True); par.append(dict(params=[g], lr=.2 if m == "drift" else .04))
    op = torch.optim.Adam(par); sc = torch.optim.lr_scheduler.LambdaLR(op, lambda i: 1 if i < .65 * its else .15); w = 1 / D["sd"] ** 2; w = w if use is None else w * use; wf = torch.zeros(nF).index_add(0, fi, w); w = w / wf[fi].clamp(min=1e-6) / nF
    for i in range(its):
        r = 25. * max(0, 1 - i / (.5 * its)) ** 2 + 3; op.zero_grad(); d, o = across(proj_(m, uv, g, ps, li, fi, s, dr), Q); l = (((d ** 2 / (1 + d ** 2 / r ** 2)) * o).sum(1) / o.sum(1).clamp(min=4) * w).sum()
        if not fl: l = l + 2e-3 * ((ps / SDP(slip)) ** 2).sum(1).mean()
        if not frozen and m == "own": l = l + 1e-3 * (((g - 3) / 3) ** 2).mean() + 3e-3 * ((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).mean() + .05 * (torch.relu(-g) ** 2).mean()
        if m == "drift" and not frozen: l = l + 1e-5 * (g ** 2).mean() + 3e-5 * ((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).mean()
        if not fz: l = l + 10 * (ps[ref] ** 2).mean() + 1e-4 * ((uv - b0) ** 2).mean()
        l.backward(); op.step(); sc.step()
    with torch.no_grad(): d, o = across(proj_(m, uv, g, ps, li, fi, s, dr), Q); H = heights(m, g, uv) if not fl else None
    return dict(m=m, uv=uv.detach(), g=g.detach(), H=None if H is None else H.detach(), ps=ps.detach(), d=d, o=o, loss=float(l), ini=(q0, sh, ref), dr=dr, s=s)
def sub(D, k, F_=None):
    """subset of curves; frames renumbered, lashes kept"""
    F_ = sorted({D["F"][i] for i in D["fi"][k].tolist()}); return dict(Q=D["Q"][k], li=D["li"][k], fi=torch.tensor([F_.index(D["F"][i]) for i in D["fi"][k].tolist()]), F=F_, sd=D["sd"][k], n=D["n"])
def pc(d, o): x = d[o > 0]; return [round(float(x.median()), 2), round(float(x.quantile(.9)), 2)] if len(x) else [np.nan, np.nan]
def best(D, m, **k): return min([fitg(D, m, hs=h, **k) for h in ((1.5, 5.) if m in ("own", "one", "surf") else (3.,))], key=lambda r: r["loss"])
def flatten(h, xy):   # a common height and a tilt across the picture trade against the lid pose: removed before comparing
    A = np.c_[np.ones(len(h)), xy / 100]; return h - A @ np.linalg.lstsq(A, h, rcond=None)[0]
def alone(D, n, slip=1., m="own"):
    k = torch.tensor([D["F"][i][0] == n for i in D["fi"].tolist()]); S = sub(D, torch.nonzero(k)[:, 0]); r = best(S, m, slip=slip); return r, sorted(set(S["li"].tolist())), S
def alone_(D, n): return sub(D, torch.nonzero(torch.tensor([D["F"][i][0] == n for i in D["fi"].tolist()]))[:, 0])
def simulate(D, base, hsd, noise, rg):
    """the same frames, gaps and poses; true shapes = the fitted pictures with KNOWN heights; noise = per track constant (sd noise) + per frame (0.5 px) + bend, across the line"""
    Hh_ = base["g"].clone(); mean = T32(rg.normal(0, hsd, (D["n"], 1))); Ht = torch.clamp(T32([1., 2., 3., 3.])[None] + mean, min=.1); P = proj_("own", base["uv"], Ht, base["ps"], D["li"], D["fi"]); q = D["Q"]; d2 = (q[:, :, None] - P[:, None]).norm(dim=-1); a = d2.argmin(1 + 1); foot = torch.stack([P[i][a[i]] for i in range(len(q))]); t = P[:, 2:] - P[:, :-2]; t = torch.cat([t[:, :1], t, t[:, -1:]], 1); t = F.normalize(torch.stack([t[i][a[i]] for i in range(len(q))]), dim=-1); nr = torch.stack([-t[..., 1], t[..., 0]], -1)
    ps_ = [D["F"][i][0] for i in D["fi"].tolist()]; key = {k: rg.normal(0, noise, 2) for k in set(zip(D["li"].tolist(), ps_))}; x = np.linspace(-1, 1, NQ); off = np.array([key[(l, p)][0] + key[(l, p)][1] * x + rg.normal(0, .5) + rg.normal(0, .5) * x for l, p in zip(D["li"].tolist(), ps_)]); return dict(D, Q=foot + T32(off)[..., None] * nr), Ht
def mh(r): return (r["H"].mean(1)).numpy(), torch.einsum("nc,lcd->lnd", BZ, r["uv"]).mean(1).numpy()
def cc(a, b): return float(np.corrcoef(a, b)[0, 1]) if len(a) > 3 else np.nan
if __name__ == "__main__" and ARG[1] == "pair":
    T = int(ARG[2]); D = curves(tier(T)); names = sorted({f[0] for f in D["F"]}); R = {n: alone(D, n) for n in names}; out = {}; allp = []; rg = np.random.default_rng(0); hv = {}
    for n in names: r, ls, S = R[n]; h, xy = mh(r); hv[n] = {l: (h[l], xy[l]) for l in ls}; print(n, "lashes", len(ls), "px", pc(r["d"], r["o"]), "heights sd %.2f" % h[ls].std(), "turn", (r["ps"][:, 0].max() - r["ps"][:, 0].min()).item().__round__(1), flush=True)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ls = sorted(set(hv[a]) & set(hv[b]))
            if len(ls) < 6: continue
            xy = np.array([hv[a][l][1] for l in ls]); xy = xy - xy.mean(0); x, y = (flatten(np.array([hv[n][l][0] for l in ls]), xy) for n in (a, b)); ch = [cc(x, rg.permutation(y)) for _ in range(500)]; allp.append((cc(x, y), len(ls), float((np.array(ch) >= cc(x, y)).mean()))); out[f"{a}-{b}"] = dict(n=len(ls), corr=round(allp[-1][0], 2), p_shuffled=round(allp[-1][2], 3), sd_diff_mm=round(float((x - y).std()), 2), sd_mm=[round(float(x.std()), 2), round(float(y.std()), 2)]); print(a, b, out[f"{a}-{b}"], flush=True)
    def wm(pm):
        v, w = [], []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ls = sorted(set(hv[a]) & set(hv[b]))
                if len(ls) < 6: continue
                xy = np.array([hv[a][l][1] for l in ls]); xy = xy - xy.mean(0); x, y = (flatten(np.array([pm[n][l] for l in ls]), xy) for n in (a, b)); v.append(cc(x, y)); w.append(len(ls))
        return np.average(v, weights=w)
    def shuf(n): k = list(hv[n]); q = rg.permutation(len(k)); return {l: hv[n][k[j]][0] for l, j in zip(k, q)}
    if allp: ch = np.array([wm({n: shuf(n) for n in names}) for _ in range(2000)]); out["overall"] = dict(corr=round(float(wm({n: {l: v[0] for l, v in hv[n].items()} for n in names})), 2), chance95=round(float(np.percentile(ch, 95)), 2), p=float((ch >= wm({n: {l: v[0] for l, v in hv[n].items()} for n in names})).mean())); print("OVERALL", out["overall"])
    if allp: out["weighted mean corr"] = round(float(np.average([p[0] for p in allp], weights=[p[1] for p in allp])), 2); print("TIER", T, "weighted mean correlation of heights between passages", out["weighted mean corr"])
    json.dump(out, open(O + f"pg_pair_{T}.json", "w"), indent=1)
if __name__ == "__main__" and ARG[1] == "planted":
    T = int(ARG[2]); D = curves(tier(T)); base = best(D, "own"); names = sorted({f[0] for f in D["F"]}); out = {}
    for noise in (.5, 1.2):
        for hsd in (1.3, 0.):
            C1, C2, C3 = [], [], []
            for s in range(3):
                rg = np.random.default_rng(100 + s); S, Ht = simulate(D, base, hsd, noise, rg); tru = torch.einsum("nc,lc->ln", BZ, Ht).mean(1).numpy(); r = fitg(S, "own"); h, xy = mh(r); xy = xy - xy.mean(0); C1.append(cc(flatten(h, xy), flatten(tru, xy)) if hsd else flatten(h, xy).std()); hh = {}
                for n in names: q, ls, _ = alone(S, n); hh[n] = (mh(q)[0], ls)
                for i, a in enumerate(names):
                    if hsd and len(hh[a][1]) >= 6: C2.append(cc(flatten(hh[a][0][hh[a][1]], xy[hh[a][1]]), flatten(tru[hh[a][1]], xy[hh[a][1]])))
                    for b in names[i + 1:]:
                        ls = sorted(set(hh[a][1]) & set(hh[b][1])); 
                        if len(ls) >= 6: C3.append(cc(*(flatten(hh[n][0][ls], xy[ls]) for n in (a, b))))
            out[f"noise {noise} px, true height sd {hsd} mm"] = dict(all_passages=("corr with truth" if hsd else "false height sd mm", round(float(np.median(C1)), 2)), one_passage_corr_with_truth=round(float(np.median(C2)), 2) if C2 else None, between_passages_corr=round(float(np.median(C3)), 2)); print(list(out.items())[-1], flush=True)
    json.dump(out, open(O + f"pg_planted_{T}.json", "w"), indent=1)
if __name__ == "__main__" and ARG[1] == "pass":
    T = int(ARG[2]); D = curves(tier(T)); names = sorted({f[0] for f in D["F"]}); out = {}
    for held in names:
        isin = torch.tensor([D["F"][i][0] == held for i in D["fi"].tolist()]); tr, te = sub(D, torch.nonzero(~isin)[:, 0]), sub(D, torch.nonzero(isin)[:, 0]); sl = sorted(set(tr["li"].tolist()) & set(te["li"].tolist()))
        if len(sl) < 6: print(held, "only", len(sl), "lashes seen elsewhere: left out"); continue
        res = {}; own = best(tr, "own"); H = own["H"]; mir = (H.mean() * 2 - H).clamp(0, 12); LL = torch.zeros(D["n"]); LL[sl] = 1
        M_ = {"3D own heights": own, "3D one common profile": best(tr, "one"), "3D smooth height surface (8 numbers)": best(tr, "surf"), "3D mirrored heights": dict(own, m="given", g=mir), "3D all on the skin": best(tr, "skin"), "flat + affine": best(tr, "aff"), "flat + own drift along the lid motion": fitg(tr, "drift", th=0), "flat + own drift across the lid motion": fitg(tr, "drift", th=90)}
        per = {}
        for nm, r in M_.items():
            E = []
            for z in (0, 1):
                a = torch.zeros(D["n"]); a[sl[z::2]] = 1; q0, sh, ref = init(te); tabm = torch.einsum("nc,lcd->lnd", BZ, r["uv"]).mean(1); shf = torch.stack([torch.nanmedian(torch.stack([te["Q"][k].mean(0) - tabm[te["li"][k]] for k in torch.nonzero((te["fi"] == i) & (a[te["li"]] > 0))[:, 0].tolist()] or [torch.full((2,), torch.nan)]), 0)[0] for i in range(len(te["F"]))]); shf = torch.where(torch.isnan(shf), torch.zeros(()), shf); dr = None
                f = fitg(te, r["m"], uv=r["uv"], g=r["g"], frozen=True, use=a[te["li"]], ini=(q0, shf, 0), its=500, th=0 if "along" in nm else 90 if "across" in nm else 0); k = (a[te["li"]] == 0) & (LL[te["li"]] > 0); E.append((f["d"][k], f["o"][k], te["li"][k]))
            d, o, l = (torch.cat([e[i] for e in E]) for i in range(3)); res[nm] = pc(d, o); per[nm] = [float(d[l == q][o[l == q] > 0].median()) if (o[l == q] > 0).any() else np.nan for q in sl]
        out[held] = dict(lashes=len(sl), px=res, own_better_than={k: f"{int(np.sum(np.array(per['3D own heights']) < np.array(v)))}/{len(sl)}" for k, v in per.items() if k != "3D own heights"}); print("HELD PASSAGE", held, "lashes", len(sl), res, "| own better:", out[held]["own_better_than"], flush=True)
    json.dump(out, open(O + f"pg_pass_{T}.json", "w"), indent=1)
if __name__ == "__main__" and ARG[1] == "null":
    """the 'pair' number itself on simulated tracks: all lashes equally high, and height sd 0.6 mm -> what the real correlation must beat"""
    T = int(ARG[2]); D = curves(tier(T)); base = best(D, "own"); names = sorted({f[0] for f in D["F"]}); out = {}
    for hsd in (0., .6):
        V, SD = [], []
        for s in range(5):
            rg = np.random.default_rng(300 + s); S, Ht = simulate(D, base, hsd, .8, rg); hv = {}
            for n in names: q = fitg(alone_(S, n), "own"); h, xy = mh(q); ls = sorted(set(q["li_"])) if "li_" in q else sorted({l for l, i in zip(S["li"].tolist(), S["fi"].tolist()) if S["F"][i][0] == n}); hv[n] = {l: (h[l], xy[l]) for l in ls}
            v, w = [], []
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    ls = sorted(set(hv[a]) & set(hv[b]))
                    if len(ls) < 6: continue
                    xy = np.array([hv[a][l][1] for l in ls]); xy = xy - xy.mean(0); x, y = (flatten(np.array([hv[n][l][0] for l in ls]), xy) for n in (a, b)); v.append(cc(x, y)); w.append(len(ls)); SD += [x.std(), y.std()]
            V.append(round(float(np.average(v, weights=w)), 2)); print(T, "height sd", hsd, "seed", s, "overall corr", V[-1], "sd of heights %.2f" % np.median(SD), flush=True)
        out[f"height sd {hsd}"] = dict(overall_corr=V, height_sd_found=round(float(np.median(SD)), 2))
    print("NULL", T, out); json.dump(out, open(O + f"pg_null_{T}.json", "w"), indent=1)
