"""PUPIL_LASHAWARE production summary (measurement + validation only; NO condition effects, NO statistics).

usage: python la_summary.py      -> validation/prod_summary.json, pictures/LASH_FREQ.png
Per subject-eye: how often a lash crosses the edge annulus (frames, angles), strand appearance, posterior SDs on and off lash
rays, and on the L Scratch block the lash-aware vs plain posterior vs the record's gradient edge (about the record's centre).
BN_070622 LEFT: how often the confident global-model lashes reach the +-15 px annulus (the secondary variant's reach).
Valentin's sanity features: their distance from the pupil edge (they are tests only, never inputs)."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import la_strands as LS, la_data as LD, pp_data as D
OUT = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE"; PROD = OUT + "/prod"
TH = np.radians(np.arange(360) + 0.5)

def per_eye(d):
    S = dict(blocks={}); A = dict(n=0, nb=0, fr_lash=0, ray_frac=[], nstr=[], Tc=[], k0=[], p=[], sd_l=[], sd_o=[])
    for f in sorted(glob.glob(d + "/*.npz")):
        if f.endswith("_plain.npz"): continue
        b = os.path.basename(f)[:-4]; Z = np.load(f); M = json.load(open(f.replace(".npz", "_strands.json")))['strands']
        ok = ~Z['blink']; sr = Z['strand_rays']; has = sr.any(1) & ok
        rm = Z['rmean'].astype(float); X_ = rm * np.cos(TH); Y_ = rm * np.sin(TH)                 # outline about its OWN centroid
        rc = np.hypot(X_ - X_.mean(1, keepdims=True), Y_ - Y_.mean(1, keepdims=True)); med = np.median(rc, 1)
        qc = ((rc.max(1) - rc.min(1)) > 0.4 * med) | (np.median(Z['rsd'].astype(float), 1) > 3.0) | ~Z['site_ok']   # implausible outline / failed frame
        S['blocks'][b] = dict(frames=int(len(ok)), open_frames=int(ok.sum()), frac_frames_lash=float(has.sum() / max(ok.sum(), 1)),
                              frac_angles_lash=float(sr[ok].mean()) if ok.any() else None, frac_qc_fail=float((qc & ok).sum() / max(ok.sum(), 1)))
        A.setdefault('qc', 0); A['qc'] += int((qc & ok).sum())
        A['n'] += len(ok); A['nb'] += int(ok.sum()); A['fr_lash'] += int(has.sum()); A['ray_frac'].append(sr[ok])
        for m, o in zip(M, ok):
            if not o: continue
            A['nstr'].append(m['n_str']); A['Tc'] += m['Tc']; A['k0'] += m['kappa0']; A['p'] += m['p']
        sd = Z['rsd'].astype(float)
        A['sd_l'].append(sd[ok][sr[ok]]); A['sd_o'].append(sd[ok][~sr[ok]])
        pf = f.replace(".npz", "_plain.npz")
        if os.path.exists(pf):
            P = np.load(pf); ml = Z['rmean_reccentre']; mp = P['rmean_reccentre']; R = Z['rec_R']
            m_ = ok & Z['site_ok'] & P['site_ok']; L_ = sr & m_[:, None]; O_ = ~sr & m_[:, None]
            def st(a, b, msk):
                v = (a - b)[msk]; v = v[np.isfinite(v)]
                return dict(n=int(len(v)), median=float(np.median(v)), rms=float(np.sqrt(np.mean(v ** 2))), frac_gt3=float(np.mean(np.abs(v) > 3))) if len(v) else None
            S['plain_block'] = dict(block=b, lash_rays=dict(la_minus_plain=st(ml, mp, L_), la_minus_record=st(ml, R, L_), plain_minus_record=st(mp, R, L_),
                                                             sd_la=float(np.nanmedian(Z['rsd_reccentre'][L_])) if L_.any() else None,
                                                             sd_plain=float(np.nanmedian(P['rsd_reccentre'][L_])) if L_.any() else None),
                                    other_rays=dict(la_minus_plain=st(ml, mp, O_), la_minus_record=st(ml, R, O_), plain_minus_record=st(mp, R, O_)))
    if A['n'] == 0: return None
    rf = np.concatenate(A['ray_frac']) if A['ray_frac'] else np.zeros((0, 360), bool)
    q = lambda v, f=np.median: float(f(v)) if len(v) else None
    p = np.array(A['p'])
    S.update(frac_qc_fail=A.get('qc', 0) / max(A['nb'], 1), frames=A['n'], open_frames=A['nb'], frac_frames_lash=A['fr_lash'] / max(A['nb'], 1), frac_angles_lash=float(rf.mean()) if len(rf) else None,
             lash_angle_hist_10deg=(rf.mean(0).reshape(36, 10).mean(1).round(4).tolist() if len(rf) else None),
             strands_per_lash_frame=q([n for n in A['nstr'] if n > 0], np.mean), Tc_median=q(A['Tc']), kappa0_median=q(A['k0']),
             p_frac_informative=float(np.mean(np.abs(p - 0.5) > 0.05)) if len(p) else None, p_frac_lidborne=float(np.mean(p > 0.55)) if len(p) else None,
             p_frac_globeborne=float(np.mean(p < 0.45)) if len(p) else None,
             sd_lash_rays=q(np.concatenate(A['sd_l'])) if A['sd_l'] and len(np.concatenate(A['sd_l'])) else None, sd_other_rays=q(np.concatenate(A['sd_o'])))
    return S

def bn_model_reach():
    """confident global-model lashes (secondary variant) within 15 px of the lash-aware edge, BN_070622 LEFT analysis frames"""
    d = PROD + "/BN_070622_LEFT"; Lall = np.load("%s/BN_070622_LEFT.npy" % D.LIDB, allow_pickle=True).item(); bref = LD.border_f531(); out = {}
    for f in sorted(glob.glob(d + "/*.npz")):
        if f.endswith("_plain.npz"): continue
        b = os.path.basename(f)[:-4]; bn = [k for k in Lall if LS_san(k) == b][0]; Z = np.load(f); Lb = Lall[bn]; cols = Lb['cols']
        B = Lb['M'][:, [cols.index('ba'), cols.index('bb'), cols.index('bc')]]; c = Z['cstar_full']; near = []; dmin = []
        for k in range(len(B)):
            if Z['blink'][k] or not np.all(np.isfinite(B[k])): continue
            st = LS.bn_model_strands(B[k], bref, 0, 0, "measured", c, Z['rmean'][k].astype(float), keep_r=1e4, weak=True)
            if not st: continue
            dd = min(float(np.min(np.abs(np.hypot(s['P'][:, 0] - c[0], s['P'][:, 1] - c[1]) - LS.r0_at(c, Z['rmean'][k].astype(float), s['P'][:, 0], s['P'][:, 1])))) for s in st)
            dmin.append(dd); near.append(dd < 15)
        out[b] = dict(frames=len(near), frac_within_15px=float(np.mean(near)) if near else None, median_min_dist_px=float(np.median(dmin)) if dmin else None,
                      p5_min_dist_px=float(np.percentile(dmin, 5)) if dmin else None)
    return out

def LS_san(s): return "".join(c if c.isalnum() else "_" for c in s)

def sanity():
    S = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/SANITY/sanity_features.json")); f = PROD + "/BN_070622_LEFT/L_Scratch.npz"
    if not os.path.exists(f): return None
    Z = np.load(f); k = 70; c = Z['cstar_full']; r = Z['rmean'][k].astype(float); out = []
    for ft in S['features']:
        P = np.asarray(ft['polyline_picture_px'], float) + [235, 0]
        dist = np.abs(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) - LS.r0_at(c, r, P[:, 0], P[:, 1]))
        out.append(dict(id=ft['id'], status=ft['status'], min_dist_to_edge_px=float(dist.min()), within_15px=bool(dist.min() < 15)))
    return out

def main():
    res = {}
    for d in sorted(glob.glob(PROD + "/*_*")):
        s = per_eye(d)
        if s is not None: res[os.path.basename(d)] = s
    out = dict(per_eye=res)
    try: out['bn_model_reach'] = bn_model_reach()
    except Exception as e: out['bn_model_reach'] = "error: %r" % e
    out['sanity'] = sanity()
    json.dump(out, open(OUT + "/validation/prod_summary.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ks = list(res); fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].bar(range(len(ks)), [100 * res[k]['frac_frames_lash'] for k in ks], color="tab:purple"); ax[0].set_xticks(range(len(ks))); ax[0].set_xticklabels(ks, rotation=70, fontsize=8)
    ax[0].set_ylabel("% of open analysis frames with a lash on the edge"); ax[0].set_title("how often a lash crosses the +-15 px edge annulus")
    for k in ks:
        h = res[k]['lash_angle_hist_10deg']
        if h and max(h) > 0.002: ax[1].plot(np.arange(5, 360, 10), 100 * np.array(h), label=k, lw=1)
    ax[1].set_xlabel("edge angle (deg, image coords: 270 = up)"); ax[1].set_ylabel("% of frames the angle is a lash ray"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + "/pictures/LASH_FREQ.png", dpi=110)
    print(json.dumps({k: dict(frac_frames=round(v['frac_frames_lash'], 3), frac_angles=v['frac_angles_lash']) for k, v in res.items()}, indent=1))

if __name__ == "__main__":
    main()
