"""PUPIL_LASHAWARE validation on the three windows (lash-aware 'la' vs the plain posterior vs the record), same frames.

usage: python la_validate.py inj <window>      injection recovery (both methods), overall, in the pull's core, ON THE LASH RAYS
       python la_validate.py record <window>   lash-aware vs plain vs the record's gradient edge, on the lash rays and elsewhere
       python la_validate.py holdout <window>  held-out frames: predictions of both methods, each scored on BOTH likelihoods
Lash rays = the rays a data strand touches in that frame (from the la orig run; the same frames in every config)."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import la_data as LD, la_model as LM, pp_data as D, pp_model as PM, pp_run as RN
import pp_validate as PV
OUT = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE"; VAL = OUT + "/validation"; os.makedirs(VAL, exist_ok=True)
TH = np.arange(360) + 0.5

def load(key, cfg, method):
    if method == "la": p = "%s/runs/%s/la/%s.npz" % (OUT, key, cfg)
    elif cfg in D.INJ or cfg == "orig": p = "%s/runs/%s/%s.npz" % (D.OUT, key, cfg)
    else: p = "%s/runs_plain/%s/%s.npz" % (OUT, key, cfg)
    return dict(np.load(p)) if os.path.exists(p) else None

def lash_rays(key):
    Z = load(key, "orig", "la"); return Z['strand_rays'] if Z is not None else None

def inj(key):
    w = D.window_info(key); x0, y0, _, _ = D.roi(w); LRm = lash_rays(key); rows = []; series = {}
    _, Cw = LD.truth_delta(w, "re_zero"); Cc = Cw - [x0, y0]
    for method in ("la", "plain"):
        Z = load(key, "re_zero", method)
        if Z is None: continue
        fr = np.where(np.all(np.isfinite(Cc), 1) & Z['site_ok'])[0]; mz, sz = PV.about(Z, Cc[fr], fr)
        for cfg, c in LD.ALL_INJ.items():
            if cfg == "re_zero": continue
            Rc = load(key, cfg, method)
            if Rc is None: continue
            dl, _ = LD.truth_delta(w, cfg); dl = dl[fr]; dl = 0.5 * (dl + np.roll(dl, -1, 1))
            mc, sc = PV.about(Rc, Cc[fr], fr); d = mc - mz; err = d - dl; ssum = np.sqrt(sc ** 2 + sz ** 2)
            mode = c['mode']; zones = {"all": np.ones((len(fr), 360), bool)}
            if mode.startswith("sec"):
                a = float(mode[3:].split("w")[0]); zones["core"] = np.broadcast_to(PV.angdist(TH, a) <= 10, (len(fr), 360))
            lr = LRm[fr] if LRm is not None else np.zeros((len(fr), 360), bool)
            zones["lash_rays"] = lr; zones["not_lash_rays"] = ~lr
            if "core" in zones: zones["core_lash"] = zones["core"] & lr; zones["core_nolash"] = zones["core"] & ~lr
            for zn, msk in zones.items():
                msk = msk & np.isfinite(d)
                if msk.sum() < 20: continue
                A = dl[msk]; Dd = d[msk]; E = err[msk]; S2 = ssum[msk]
                gain = float(np.sum(Dd * A) / np.sum(A * A)) if np.mean(A * A) > 0.05 else np.nan   # only where the injected move is material
                if c.get('ramp'): on = A > 0.99 * c['A']; gain = float(np.mean(Dd[on]) / np.mean(A[on])) if on.any() else np.nan
                rows.append(dict(method=method, cfg=cfg, zone=zn, n=int(msk.sum()), gain=gain, bias=float(np.mean(E)), rms_err=float(np.sqrt(np.mean(E ** 2))),
                                 post_sd=float(np.sqrt(np.mean(sc[msk] ** 2))), z_sd=float(np.std(E / S2)), cover95=float(np.mean(np.abs(E) < 1.96 * S2))))
            if mode in ("scale", "trans0"):   # negative controls: the shape residual after removing the true low-order move
                B4 = PV.inj_basis()[:, :3]; res = []
                for i in range(len(fr)):
                    ok = np.isfinite(d[i])
                    if ok.sum() < 180: continue
                    co, *_ = np.linalg.lstsq(B4[ok], d[i, ok], rcond=None); r_ = d[i] - B4 @ co; res.append((r_, lr[i]))
                if res:
                    Rr = np.array([r for r, _ in res]); Lr = np.array([l for _, l in res])
                    rows.append(dict(method=method, cfg=cfg, zone="shape_residual_lash_rays", n=int(Lr.sum()), rms_err=float(np.sqrt(np.nanmean(Rr[Lr] ** 2))) if Lr.any() else np.nan,
                                     bias=float(np.nanmean(Rr[Lr])) if Lr.any() else np.nan))
                    rows.append(dict(method=method, cfg=cfg, zone="shape_residual_other", n=int((~Lr).sum()), rms_err=float(np.sqrt(np.nanmean(Rr[~Lr] ** 2))), bias=float(np.nanmean(Rr[~Lr]))))
            if mode.startswith("sec295"):
                core = PV.angdist(TH, 295) <= 10
                series["%s_%s" % (method, cfg)] = dict(frames=fr.tolist(), truth=np.nanmean(dl[:, core], 1).tolist(), rec=np.nanmean(d[:, core], 1).tolist(),
                                                       sd=np.sqrt(np.nanmean(ssum[:, core] ** 2, 1)).tolist(), lash_frac=lr[:, core].mean(1).tolist())
    json.dump(dict(rows=rows, series=series), open("%s/inj_%s.json" % (VAL, key), "w"), indent=1)
    for r in rows:
        if r['zone'] in ("core", "core_lash", "lash_rays", "all", "shape_residual_lash_rays", "shape_residual_other"): print(key, r)
    return rows

def record(key):
    w = D.window_info(key); x0, y0, _, _ = D.roi(w); rec = D.record(w); LRm = lash_rays(key); out = {}
    R = rec['gradient']['R']; C = rec['gradient']['C'][:, :2] - [x0, y0]; fr = w['rec_wf']
    Zl = load(key, "orig", "la"); Zp = load(key, "orig", "plain")
    okf = np.all(np.isfinite(C), 1) & Zl['site_ok'][fr] & Zp['site_ok'][fr]
    ml, sl = PV.about(Zl, C[okf], fr[okf]); mp, sp = PV.about(Zp, C[okf], fr[okf]); Rr = R[okf]; lr = LRm[fr[okf]]
    for zn, msk in (("lash_rays", lr), ("other", ~lr)):
        def st(a, b):
            d = (a - b)[msk]; d = d[np.isfinite(d)]
            return dict(n=int(len(d)), median=float(np.median(d)) if len(d) else None, mad=float(np.median(np.abs(d - np.median(d)))) if len(d) else None,
                        rms=float(np.sqrt(np.mean(d ** 2))) if len(d) else None, frac_gt3=float(np.mean(np.abs(d) > 3)) if len(d) else None)
        out[zn] = dict(la_minus_record=st(ml, Rr), plain_minus_record=st(mp, Rr), la_minus_plain=st(ml, mp),
                       sd_la=float(np.nanmedian(sl[msk])) if msk.any() else None, sd_plain=float(np.nanmedian(sp[msk])) if msk.any() else None)
    # all frames (full rate), la vs plain about C*
    Lall = lash_rays(key); d = Zl['rmean'] - Zp['rmean']; ok = Zl['site_ok'] & Zp['site_ok']
    out['all_frames_la_minus_plain'] = dict(lash_rays=dict(median=float(np.median(d[ok][Lall[ok]])) if Lall[ok].any() else None,
                                                           rms=float(np.sqrt(np.mean(d[ok][Lall[ok]] ** 2))) if Lall[ok].any() else None, n=int(Lall[ok].sum())),
                                            other=dict(median=float(np.median(d[ok][~Lall[ok]])), rms=float(np.sqrt(np.mean(d[ok][~Lall[ok]] ** 2)))),
                                            sd_la_lash=float(np.median(Zl['rsd'][ok][Lall[ok]])) if Lall[ok].any() else None,
                                            sd_plain_lash=float(np.median(Zp['rsd'][ok][Lall[ok]])) if Lall[ok].any() else None,
                                            frac_frames_with_lash=float(Lall.any(1).mean()), lash_ray_frac=float(Lall.mean()))
    if 'ppres' in Zl:
        pp = Zl['ppres'].astype(float); out['posterior_presence_on_lash_rays'] = dict(median=float(np.nanmedian(pp)), p10=float(np.nanpercentile(pp, 10)) if np.isfinite(pp).any() else None,
                                                                                    p90=float(np.nanpercentile(pp, 90)) if np.isfinite(pp).any() else None)
    np.savez_compressed("%s/record_%s.npz" % (VAL, key), ml=ml, mp=mp, sl=sl, sp=sp, rec=Rr, lr=lr, frames=fr[okf])
    json.dump(out, open("%s/record_%s.json" % (VAL, key), "w"), indent=1); print(key, json.dumps(out, indent=1)); return out

def _tables(key, method):
    if method == "la": od = "%s/runs/%s/la" % (OUT, key)
    else: od = "%s/runs/%s" % (D.OUT, key)
    Tz = np.load(od + "/tables_orig.npz"); ref = json.load(open(od + "/ref.json"))
    return [dict(L=Tz['L'][k].astype(np.float32), rho0=Tz['rho0'][k], n=Tz['n'][k]) for k in range(len(Tz['L']))], ref

def holdout(key):
    """each record analysis frame held out from each method's own inference (its own tables, tau, hyperparameters fixed);
    the predicted outline scored on the held-out frame's pixels under BOTH likelihoods (whole frame and the lash rays)"""
    w = D.window_info(key); LRm = lash_rays(key); res = {}; preds = {}
    for method in ("la", "plain"):
        Ts, ref = _tables(key, method); Z = load(key, "orig", method)
        mu0, P0inv = RN.weak_prior(ref['rref']); ho = [k for k in w['rec_wf'] if Z['site_ok'][k] and 0 < k < w['n'] - 1]
        use = Z['site_ok'].copy(); use[ho] = False
        _, _, ms, Ps, _, _, _ = RN.infer(Ts, use, Z['rho0'], mu0, P0inv, ref['mu0'], ref['hp'], fit_hp=False)
        # predictions about each method's C*; both methods share C* (la reuses the plain run's C* and band placement)
        preds[method] = {k: (PM.B @ ms[k], np.sqrt(np.einsum('ij,jk,ik->i', PM.B, Ps[k], PM.B))) for k in ho}; res[method + "_ho"] = ho
    common = sorted(set(res['la_ho']) & set(res['plain_ho'])); Tl, _ = _tables(key, "la"); Tp, _ = _tables(key, "plain")
    rows = []
    for k in common:
        r = dict(frame=int(k), lash=bool(LRm[k].any()))
        for tn, TT in (("la_lik", Tl), ("plain_lik", Tp)):
            T = TT[k]; m = LRm[k]
            for meth in ("la", "plain"):
                rr = preds[meth][k][0]; r["%s_on_%s" % (meth, tn)] = float(PM.table_eval(T, rr))
                if m.any():
                    q = (rr - T['rho0'] - PM.G[0]) / 0.25; q = np.clip(q, 0, len(PM.G) - 1.0001); i = np.floor(q).astype(int); f = q - i; j = np.arange(360)
                    val = T['L'][j, i] * (1 - f) + T['L'][j, i + 1] * f; r["%s_on_%s_lashrays" % (meth, tn)] = float(val[m].sum())
        # calibration of each method on its own frame (own single-frame MAP vs prediction)
        for meth, TT in (("la", Tl), ("plain", Tp)):
            T = TT[k]; mu0, P0inv = RN.weak_prior(float(np.median(T['rho0'])))
            s0 = PM.robust_init(T, T['rho0'], P0inv, mu0); so, Lo, _ = PM.frame_map(T, s0, P0inv, mu0); own = PM.B @ so
            own_sd = np.sqrt(np.einsum('ij,jk,ik->i', PM.B, np.linalg.inv(Lo + P0inv), PM.B)); pr, psd = preds[meth][k]
            z = (own - pr) / np.sqrt(psd ** 2 + own_sd ** 2); v = T['n'] >= 20
            r[meth + "_zsd"] = float(np.std(z[v])); r[meth + "_cover"] = float(np.mean(np.abs(z[v]) < 1.96))
            if LRm[k].any(): r[meth + "_zsd_lash"] = float(np.std(z[LRm[k] & v])); r[meth + "_cover_lash"] = float(np.mean(np.abs(z[LRm[k] & v]) < 1.96))
        rows.append(r)
    S = {}
    for tn in ("la_lik", "plain_lik"):
        for suf in ("", "_lashrays"):
            a = [r["la_on_%s%s" % (tn, suf)] - r["plain_on_%s%s" % (tn, suf)] for r in rows if ("la_on_%s%s" % (tn, suf)) in r]
            if a: S["la_minus_plain_on_%s%s" % (tn, suf)] = dict(median=float(np.median(a)), mean=float(np.mean(a)), frac_la_better=float(np.mean(np.array(a) > 0)), n=len(a))
    for meth in ("la", "plain"):
        for f in ("zsd", "cover", "zsd_lash", "cover_lash"):
            v = [r[meth + "_" + f] for r in rows if (meth + "_" + f) in r]
            if v: S["%s_%s" % (meth, f)] = float(np.median(v))
    S['n_frames'] = len(rows); S['n_lash_frames'] = int(sum(r['lash'] for r in rows))
    json.dump(dict(summary=S, rows=rows), open("%s/holdout_%s.json" % (VAL, key), "w"), indent=1); print(key, json.dumps(S, indent=1)); return S

if __name__ == "__main__":
    {"inj": inj, "record": record, "holdout": holdout}[sys.argv[1]](sys.argv[2])
