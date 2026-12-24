"""PUPIL_POSTERIOR validation.

usage: python pp_validate.py inj <window>        (1) injection recovery: gain, bias, noise, calibration per angle zone
       python pp_validate.py record <window>     (2) posterior vs the record's gradient edge (FINALFIX = corrected GUI)
       python pp_validate.py holdout <window>    (3) held-out frame prediction vs baselines
All radii are compared about a centre that is the SAME for every config of a window: the injection warp centre (the record's
centre interpolated in time, inj_run.geom_at), so gains are 'about a fixed point' as in INJECTION."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU-only worker (GPU rules 2026-12-23)
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pp_data as D, pp_model as PM, pp_run as RN
VAL = D.OUT + "/validation"; os.makedirs(VAL, exist_ok=True)
TH_DEG = np.arange(360) + 0.5

def load(key, cfg):
    p = "%s/runs/%s/%s.npz" % (D.OUT, key, cfg)
    return dict(np.load(p)) if os.path.exists(p) else None

def about(Rz, centres, frames_):
    """posterior mean / SD of r about per-frame centres (crop coords) from the stored samples"""
    m = np.full((len(frames_), 360), np.nan); s = np.full_like(m, np.nan)
    for i, k in enumerate(frames_):
        if not np.all(np.isfinite(centres[i])): continue
        R = PM.radii_about(Rz['samples'][k].astype(float), Rz['cstar'], centres[i]); m[i] = R.mean(0); s[i] = R.std(0)
    return m, s

def angdist(a, b): return np.abs((a - b + 180) % 360 - 180)

def inj(key):
    w = D.window_info(key); x0, y0, _, _ = D.roi(w)
    Z = load(key, "re_zero"); assert Z is not None
    _, Cw = D.truth_delta(w, "re_zero"); Cc = Cw - [x0, y0]
    fr = np.where(np.all(np.isfinite(Cc), 1) & Z['site_ok'])[0]
    mz, sz = about(Z, Cc[fr], fr)
    rows = []; ts = {}
    for cfg, c in D.INJ.items():
        if cfg == "re_zero": continue
        Rc = load(key, cfg)
        if Rc is None: continue
        dl, _ = D.truth_delta(w, cfg); dl = dl[fr]
        dl = 0.5 * (dl + np.roll(dl, -1, 1))                 # truth at the record's (j + 0.5) deg angles
        mc, sc = about(Rc, Cc[fr], fr); d = mc - mz; err = d - dl; ssum = np.sqrt(sc ** 2 + sz ** 2)
        mode = c['mode']
        zones = {}
        if mode.startswith("sec"):
            a = float(mode[3:]); core = angdist(TH_DEG, a) <= 10; off = angdist(TH_DEG, a) >= 60
            zones = dict(core=core, off=off)
        elif mode == "cos2":
            zones = dict(all=np.ones(360, bool))
        for zn, msk in zones.items():
            A = dl[:, msk]; Dd = d[:, msk]; E = err[:, msk]; S2 = ssum[:, msk]; S1 = sc[:, msk]
            ok = np.isfinite(Dd)
            if zn == "off":
                gain = np.nan
            elif c.get('ramp'):
                on = A.max(1) > 0.99 * c["A"]; gain = np.nanmean(Dd[on]) / np.nanmean(A[on])
            else:
                gain = np.nansum(Dd * A) / np.nansum(A * A * ok)
            # per-frame noise: SD over frames of the frame-mean error in the zone; and per-angle-frame RMS error
            rows.append(dict(cfg=cfg, zone=zn, gain=float(gain), bias=float(np.nanmean(E)), rms_err=float(np.sqrt(np.nanmean(E ** 2))),
                             sd_frame=float(np.nanstd(np.nanmean(E, 1))), post_sd=float(np.sqrt(np.nanmean(S1 ** 2))),
                             post_sd_pair=float(np.sqrt(np.nanmean(S2 ** 2))), z_sd=float(np.nanstd(E / S2)), z_sd_single=float(np.nanstd(E / S1)),
                             cover95=float(np.nanmean(np.abs(E) < 1.96 * S2)), n_frames=int(ok.any(1).sum())))
        if c.get('ramp'):
            a = float(mode[3:]); core = angdist(TH_DEG, a) <= 10
            ts[cfg] = dict(truth=np.nanmean(dl[:, core], 1).tolist(), rec=np.nanmean(d[:, core], 1).tolist(), frames=fr.tolist(),
                           sd=np.sqrt(np.nanmean(ssum[:, core] ** 2, 1)).tolist())
        if mode == "cos2":
            c2 = np.cos(2 * np.radians(TH_DEG)); ok = np.isfinite(d)
            amp = [np.nansum(np.where(ok[i], d[i] * c2, 0)) / np.sum(c2[ok[i]] ** 2) for i in range(len(fr)) if ok[i].sum() > 180]
            rows.append(dict(cfg=cfg, zone="cos2_projection", gain=float(np.mean(amp) / c['A']), sd_frame=float(np.std(amp)), n_frames=len(amp)))
    json.dump(dict(rows=rows, ramp=ts), open("%s/inj_%s.json" % (VAL, key), "w"), indent=1)
    for r in rows: print(key, r)
    return rows

def record_cmp(key, thr_px=1.5, thr_z=3.0):
    w = D.window_info(key); x0, y0, _, _ = D.roi(w); rec = D.record(w); Rz = load(key, "orig")
    out = {}
    for meth in ("gradient", "intensity"):
        R = rec[meth]['R']; C = rec[meth]['C'][:, :2] - [x0, y0]; fr = w['rec_wf']
        okf = np.all(np.isfinite(C), 1) & Rz['site_ok'][fr]
        m, s = about(Rz, C[okf], fr[okf]); Rr = R[okf]
        d = m - Rr; z = d / s; ok = np.isfinite(d)
        dis = ok & (np.abs(d) > thr_px) & (np.abs(z) > thr_z)
        # per-frame low-order term: the record's own k=1 (centre) is not removed here; report median, MAD, and the k>=2 residual
        dd = np.where(ok, d, np.nan)
        out[meth] = dict(n_frames=int(okf.sum()), n_pts=int(ok.sum()), median=float(np.nanmedian(dd)), mad=float(np.nanmedian(np.abs(dd - np.nanmedian(dd)))),
                         rms=float(np.sqrt(np.nanmean(dd ** 2))), frac_disagree=float(dis.sum() / ok.sum()), post_sd_median=float(np.nanmedian(s)),
                         rec_valid_frac=float(ok.sum() / (okf.sum() * 360)), post_where_rec_missing_sd=float(np.nanmedian(np.where(~np.isfinite(Rr), s, np.nan))))
        if meth == "gradient":
            fi, ai = np.where(dis); order = np.argsort(-np.abs(d[dis]))
            out['disagree_list'] = [dict(frame=int(fr[okf][fi[o]]), rec_row=int(np.where(okf)[0][fi[o]]), ang=int(ai[o]), d=float(d[fi[o], ai[o]]),
                                         sd=float(s[fi[o], ai[o]])) for o in order]
            # angular distribution of disagreements
            out['disagree_by_10deg'] = np.bincount(ai // 10, minlength=36).tolist()
            np.savez_compressed("%s/record_%s.npz" % (VAL, key), d=d, s=s, frames=fr[okf], rec=Rr, m=m)
    json.dump(out, open("%s/record_%s.json" % (VAL, key), "w"), indent=1)
    print(key, {k: v for k, v in out.items() if k not in ('disagree_list',)})
    return out

def holdout(key):
    """hold out every record analysis frame (every STEP-th frame): drop its site, predict its outline from the others
    through the temporal prior (hyperparameters from the orig fit, unchanged), and score the prediction on the held-out
    frame's own pixels (the tempered table log-likelihood = the profile pixel fit) against baselines."""
    w = D.window_info(key); od = "%s/runs/%s" % (D.OUT, key); ref = json.load(open(od + "/ref.json"))
    Tz = np.load(od + "/tables_orig.npz"); Rz = load(key, "orig")
    n = w['n']; Ts = [dict(L=Tz['L'][k].astype(np.float32), rho0=Tz['rho0'][k], n=Tz['n'][k]) for k in range(n)]
    mu0, P0inv = RN.weak_prior(ref['rref'])
    ho = [k for k in w['rec_wf'] if Rz['site_ok'][k] and 0 < k < n - 1]
    use = Rz['site_ok'].copy(); use[ho] = False
    # the full inference (sites, cavity-conditioned refits, smoother) WITHOUT the held-out frames; hyperparameters and
    # calibration fixed at the orig fit
    sites, smap_h, ms, Ps, _, _, _ = RN.infer(Ts, use, Tz['rho0'], mu0, P0inv, ref['mu0'], ref['hp'], fit_hp=False)
    x0, y0, _, _ = D.roi(w); rec = D.record(w); cst = Rz['cstar']
    res = []
    for k in ho:
        i = int(np.where(w['rec_wf'] == k)[0][0]); T = Ts[k]
        def wmap(j):   # a frame's own pixels alone (weak prior, no temporal model)
            s0 = PM.robust_init(Ts[j], Ts[j]['rho0'], P0inv, mu0); return PM.B @ PM.frame_map(Ts[j], s0, P0inv, mu0)[0]
        s0 = PM.robust_init(T, T['rho0'], P0inv, mu0); so, Lo, _ = PM.frame_map(T, s0, P0inv, mu0); own = PM.B @ so
        own_sd = np.sqrt(np.einsum('ij,jk,ik->i', PM.B, np.linalg.inv(Lo + P0inv), PM.B))
        pred = PM.B @ ms[k]; psd = np.sqrt(np.einsum('ij,jk,ik->i', PM.B, Ps[k], PM.B))
        # baseline A: no temporal model - the mean of the neighbouring frames' own MAPs (t-1, t+1)
        nb = [wmap(j) for j in (k - 1, k + 1) if Rz['site_ok'][j]]
        bA = np.mean(nb, 0) if nb else None
        # baseline B: the record's gradient edge at the neighbouring analysis frames (i-1, i+1), k<=4 fit, about C*
        bB = []
        for ii in (i - 1, i + 1):
            if not (0 <= ii < len(w['rec_wf'])): continue
            Rr = rec['gradient']['R'][ii]; C = rec['gradient']['C'][ii]; ok = np.isfinite(Rr)
            if ok.sum() < 90 or not np.isfinite(C[0]): continue
            co, *_ = np.linalg.lstsq(inj_basis()[ok], Rr[ok], rcond=None); rfit = inj_basis() @ co
            pts_x = C[0] - x0 + rfit * np.cos(PM.TH) - cst[0]; pts_y = C[1] - y0 + rfit * np.sin(PM.TH) - cst[1]
            ang = np.arctan2(pts_y, pts_x) % (2 * np.pi); rad = np.hypot(pts_x, pts_y); o = np.argsort(ang)
            bB.append(np.interp(PM.TH, np.r_[ang[o][-1] - 2 * np.pi, ang[o], ang[o][0] + 2 * np.pi], np.r_[rad[o][-1], rad[o], rad[o][0]]))
        bB = np.mean(bB, 0) if bB else None
        valid = T['n'] >= 20
        def score(r): return None if r is None else float(PM.table_eval(T, r))
        def rms(r): return None if r is None else float(np.sqrt(np.mean((r - own)[valid] ** 2)))
        # predictive calibration on the frame's own edge: z per ray (own MAP uncertainty from the stored posterior SD)
        z = (own - pred) / np.sqrt(psd ** 2 + own_sd ** 2)
        res.append(dict(frame=int(k), ll_post=score(pred), ll_nbmap=score(bA), ll_record=score(bB), ll_own=score(own),
                        rms_post=rms(pred), rms_nbmap=rms(bA), rms_record=rms(bB), pred_sd=float(np.median(psd[valid])),
                        z_sd=float(np.std(z[valid])), cover95=float(np.mean(np.abs(z[valid]) < 1.96))))
    json.dump(res, open("%s/holdout_%s.json" % (VAL, key), "w"), indent=1)
    def summ(f):
        v = [r[f] for r in res if r[f] is not None]; return (round(float(np.median(v)), 3), len(v)) if v else None
    S = {f: summ(f) for f in ("ll_post", "ll_nbmap", "ll_record", "ll_own", "rms_post", "rms_nbmap", "rms_record", "pred_sd", "z_sd", "cover95")}
    pair = lambda a, b: [ra[a] - ra[b] for ra in res if ra[a] is not None and ra[b] is not None]
    S['post_minus_record_ll'] = (float(np.median(pair("ll_post", "ll_record"))), float(np.mean(np.array(pair("ll_post", "ll_record")) > 0))) if pair("ll_post", "ll_record") else None
    S['post_minus_nbmap_ll'] = (float(np.median(pair("ll_post", "ll_nbmap"))), float(np.mean(np.array(pair("ll_post", "ll_nbmap")) > 0))) if pair("ll_post", "ll_nbmap") else None
    json.dump(S, open("%s/holdout_%s_summary.json" % (VAL, key), "w"), indent=1); print(key, S)
    return S

_IB = None
def inj_basis():
    global _IB
    if _IB is None: _IB = np.column_stack([np.ones(360)] + [f(k * PM.TH) for k in range(1, 5) for f in (np.cos, np.sin)])
    return _IB


def summary(key):
    """the measurement itself (orig): posterior SD by angle zone, N_eff, data dof, calibration and hyperparameters"""
    w = D.window_info(key); Rz = load(key, "orig"); ref = json.load(open("%s/runs/%s/ref.json" % (D.OUT, key)))
    sd = Rz['rsd'].astype(float); n = Rz['nray']; ok = Rz['site_ok']
    occl = n < 20                                  # rays with no usable pixels (lid / glint cover the whole band)
    up = (TH_DEG > 240) & (TH_DEG < 300); gl = angdist(TH_DEG, 0 if w['eye'] == "LEFT" else 180) < 15
    S = dict(frames=int(w['n']), frames_with_site=int(ok.sum()), blink_frames=int(w['blink'].sum()),
             sd_median=float(np.median(sd[ok])), sd_p90=float(np.percentile(sd[ok], 90)),
             sd_visible_rays=float(np.median(sd[ok][~occl[ok]])), sd_hidden_rays=float(np.median(sd[ok][occl[ok]])) if occl[ok].any() else None,
             frac_hidden_rays=float(occl[ok].mean()), sd_upper_240_300=float(np.median(sd[ok][:, up])), sd_glint_side=float(np.median(sd[ok][:, gl])),
             sd_blink_frames=float(np.median(sd[~ok])) if (~ok).any() else None,
             neff_median=float(np.nanmedian(Rz['neff'][ok])), neff_range=[float(np.nanpercentile(Rz['neff'][ok], 5)), float(np.nanpercentile(Rz['neff'][ok], 95))],
             dof_median=float(np.nanmedian(Rz['dof'])), acc_ind=float(np.nanmedian(Rz['acc'][:, 0])), acc_rw=float(np.nanmedian(Rz['acc'][:, 1])),
             blur_s_median=float(np.median(Rz['sbest'])), tau_ray=ref['tau_ray'], tau_theta=ref['tau_theta'], tau_rho_pix=ref['tau_rho_pix'],
             tau_theta_pix=ref['tau_theta_pix'], hp={k: float(np.exp(v)) for k, v in ref['hp'].items()})
    json.dump(S, open("%s/summary_%s.json" % (VAL, key), "w"), indent=1); print(key, S); return S

if __name__ == "__main__":
    {"inj": inj, "record": record_cmp, "holdout": holdout, "summary": summary}[sys.argv[1]](sys.argv[2])
