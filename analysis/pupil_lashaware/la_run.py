"""PUPIL_LASHAWARE window runner (the three validation windows of PUPIL_POSTERIOR: BN_L, WT_L, LU_R; full-rate frames).

usage: python la_run.py <window> <cfg> [variant]
  cfg     orig | an injection config (pp_data.INJ + la_data.INJ_LA)
  variant la  (PRIMARY: local, data-driven lash strands in the +-15 px edge annulus, rendered into the edge likelihood)
          lam (SECONDARY: la + a weak prior from the global BN lash model where it is confident; BN_L only) [+ ':optics']
Identical to pupil_posterior's pp_run except the tables: the ray centre C* and the band placement rho0 are the plain run's
(same frames, so the two runs are directly comparable); the lash component of the occluder mask is removed and bright specks are
not masked where a strand is rendered; tau (calibration from the video) and the temporal hyperparameters are refitted on
orig for this likelihood and fixed for every injection run."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, time, warnings, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
import torch; torch.set_num_threads(4)
warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import la_model as LM, la_strands as LS, la_render as LR, la_data as LD
import pp_data as D, pp_model as PM, pp_occluders as OC, pp_run as RN

OUT = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE"

def strands_for(w, F, k, cst, rho_k, bpf, x0, y0, variant, pst, g, border_ref=None, speck=None):
    S_ = LS.detect(g, cst, rho_k, pst, speck=speck, border=bpf[k], x0=x0, y0=y0)
    nb = [np.asarray(F[j]) for j in (k - w['STEP'], k + w['STEP']) if 0 <= j < w['n']]
    for s in S_: s['p'], s['motion'] = LS.presence(s, g, nb, cst, rho_k, bpf[k], x0, y0)
    if variant.startswith("lam"):
        opt = variant.split(":")[1] if ":" in variant else "measured"
        S_ += LS.bn_model_strands(bpf[k], border_ref, x0, y0, opt, cst, rho_k, keep_r=-19.0, weak=True)
    return S_

def tables(w, F, bpf, x0, y0, cst, rho, rref, variant, border_ref, log=None):
    T = []; meta = []; t0 = time.time()
    for k in range(w['n']):
        g = np.asarray(F[k]); bd = bpf[k] if np.all(np.isfinite(bpf[k])) else None
        pi, S, parts = OC.occlusion(g, x0, y0, bd, cst, rref, w['eye'])
        pst = np.maximum.reduce([parts['lid'], parts['glint'], parts['family']])
        st = strands_for(w, F, k, cst, rho[k], bpf, x0, y0, variant, pst, g, border_ref, parts["speck"]) if not w['blink'][k] else []
        if st:
            H, W_ = g.shape; _, umap = LR.render_map(st, H, W_)
            spk = np.where(umap > 0.3, 0, parts['speck'])
        else: spk = parts['speck']
        pi2 = np.maximum.reduce([pst, spk]).astype(np.float32)
        Tk = LM.frame_tables_la(g, pi2, S, cst, rho[k], st); T.append(Tk)
        meta.append(dict(n_str=len(st), n_data=sum(s['kind'] == 'data' for s in st), n_model=sum(s['kind'] == 'model' for s in st),
                         p=[s['p'] for s in st], Tc=[s.get('Tc', np.nan) for s in st], kappa0=[s['kappa0'] for s in st],
                         P=[np.asarray(s['P']).tolist() for s in st], sig=[float(np.asarray(s['s'])[0]) for s in st], kind=[s['kind'] for s in st],
                         rays=(Tk['mix']['rays'].tolist() if Tk['mix'] is not None else []),
                         motion=[s.get('motion') for s in st]))
        if k % 100 == 0: print("  %s tables %d/%d %.1fs" % (w['key'], k, w['n'], time.time() - t0), flush=True)
    return T, meta

def run(key, cfg, variant="la"):
    w = D.window_info(key); vtag = variant.replace(":", "_"); od = "%s/runs/%s/%s" % (OUT, key, vtag); os.makedirs(od, exist_ok=True)
    F = LD.frames(w, cfg); rec = D.record(w); bpf = D.border_per_frame(w, rec); x0, y0, _, _ = D.roi(w)
    pod = "%s/runs/%s" % (D.OUT, key); pref = json.load(open(pod + "/ref.json"))
    cst = np.array(pref['cstar']); rho = np.load(pod + "/ref_rho0.npy"); rref = pref['rref']
    border_ref = LD.border_f531() if (variant.startswith("lam") and key == "BN_L") else None
    t0 = time.time(); n = w['n']; use = ~w['blink']
    T, meta = tables(w, F, bpf, x0, y0, cst, rho, rref, variant, border_ref)
    mu0, P0inv = RN.weak_prior(rref)
    if cfg == "orig":
        pk = np.array([PM.peak_stats(t)[0] for t in T]); pv = np.array([PM.peak_stats(t)[1] for t in T])
        cal = PM.temporal_calibration(pk, pv, use)
        ref = dict(cstar=cst.tolist(), rref=rref, cal={str(k): v for k, v in cal.items()}, tau_ray=cal[2]['tau_ray'], tau_theta=cal[2]['tau_theta'])
    else:
        ref = json.load(open("%s/ref.json" % od))
    tau = ref['tau_ray'] * ref['tau_theta']
    for t in T: t['L'] = LM.finalize(t, tau)
    print("  tables done %.1fs; tau_ray %.2f tau_theta %.2f; frames with strands %d/%d" % (time.time() - t0, ref['tau_ray'], ref['tau_theta'],
          sum(m['n_str'] > 0 for m in meta), n), flush=True)
    if cfg == "orig":
        np.savez_compressed("%s/tables_orig.npz" % od, L=np.array([t['L'] for t in T]).astype(np.float16), rho0=np.array([t['rho0'] for t in T]),
                            n=np.array([t['n'] for t in T]))
    mu_ = None if cfg == "orig" else ref['mu0']; hp = RN.HP0 if cfg == "orig" else ref['hp']
    sites, smap, ms, Ps, hp, ll, mu = RN.infer(T, use, rho, mu0, P0inv, mu_, hp, fit_hp=(cfg == "orig"))
    if cfg == "orig":
        ref['hp'] = {k: float(v) for k, v in hp.items()}; ref['hp_ll'] = float(ll); ref['mu0'] = float(mu[0])
        json.dump(ref, open("%s/ref.json" % od, "w"), indent=1)
    rng = np.random.default_rng(12345); NS = 200
    samp = np.zeros((n, NS, PM.NP), np.float32); acc = np.full((n, 2), np.nan); ppres = np.full((n, PM.NANG), np.nan)
    for k in range(n):
        if sites[k] is None:
            Lc = np.linalg.cholesky(Ps[k] + 1e-9 * np.eye(PM.NP)); samp[k] = ms[k] + rng.standard_normal((NS, PM.NP)) @ Lc.T; continue
        mc, Jc = RN.cavity(ms[k], Ps[k], sites[k]); X, a = PM.mcmc_frame(T[k], mc, Jc, ms[k], Ps[k], rng)
        samp[k] = X[rng.choice(len(X), NS, replace=False)]; acc[k] = a
        pp = LM.posterior_presence(T[k], PM.B @ X.mean(0), tau)
        if pp is not None: ppres[k, pp[0]] = pp[1]
    R = samp.astype(np.float64) @ PM.B.T
    neff = np.array([PM.n_eff(R[k]) for k in range(n)])
    np.savez_compressed("%s/%s.npz" % (od, cfg), samples=samp, rmean=R.mean(1).astype(np.float32), rsd=R.std(1).astype(np.float32),
                        ms=ms.astype(np.float32), smap=smap.astype(np.float32), acc=acc, neff=neff, cstar=cst, rho0=rho.astype(np.float32),
                        site_ok=np.array([s is not None for s in sites]), blink=w['blink'], ll=ll, ppres=ppres.astype(np.float16),
                        strand_rays=np.array([np.isin(np.arange(360), m['rays']) for m in meta]))
    json.dump(meta, open("%s/%s_strands.json" % (od, cfg), "w"))
    print("done %s %s %s %.1fs median SD %.3f px N_eff %.1f" % (key, cfg, variant, time.time() - t0, np.median(R.std(1)), np.nanmedian(neff)), flush=True)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "la")
