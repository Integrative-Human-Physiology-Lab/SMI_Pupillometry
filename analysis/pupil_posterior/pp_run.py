"""PUPIL_POSTERIOR runner: one window x one config -> per-frame posterior of r(theta).

usage: python pp_run.py <window key> <cfg>     (cfg = orig | an injection config of pp_data.INJ)
The 'orig' run of a window fixes everything the injection runs reuse unchanged (so they differ only in the pixels):
the ray centre C*, the per-frame reference radii (band placement), the likelihood calibration (tau) and the temporal
hyperparameters (empirical Bayes on the orig frames).

Steps: tables (untempered) -> calibration from the video (orig) -> tempered + per-ray outlier mixture -> per-frame Laplace
sites (weak prior) -> [smoother -> cavity -> conditional MAP per frame -> new site] x 2 (hyperparameters refit each time on
orig) -> per-frame MCMC on the exact tables with the cavity prior. Frames the record flags as blinks get no site (the
temporal prior carries the outline through them)."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU-only worker (GPU rules 2026-12-23)
import os, sys, json, time, warnings, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
import torch; torch.set_num_threads(4)
warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pp_data as D, pp_model as PM, pp_occluders as OC

RUNS = D.OUT + "/runs"
HP0 = dict(sd0=np.log(30.0), tc0=np.log(30.0), sd1=np.log(15.0), tc1=np.log(10.0), sds=np.log(1.5), tcs=np.log(60.0),
           sdb=np.log(0.7), tcb=np.log(60.0))

def weak_prior(rbar):
    """weak per-frame prior for the first Laplace sites (only regularises unobserved directions)"""
    P = np.empty(PM.NP); P[PM.GROUP == 0] = 80.0 ** 2; P[PM.GROUP == 1] = 40.0 ** 2
    P[PM.GROUP == 2] = (12.0 * 2.0 / PM.KIDX[PM.GROUP == 2]) ** 2; P[PM.GROUP == 3] = 6.0 ** 2
    mu = np.zeros(PM.NP); mu[0] = rbar; return mu, np.diag(1.0 / P)

def tables_pass(w, F, bpf, x0, y0, cstar, rho0s, rref, cfg, frames_=None):
    T = [None] * w['n']; t0 = time.time()
    for k in (range(w['n']) if frames_ is None else frames_):
        bd = bpf[k] if np.all(np.isfinite(bpf[k])) else None
        pi, S, parts = OC.occlusion(np.asarray(F[k]), x0, y0, bd, cstar, rref, w['eye'])
        T[k] = PM.frame_tables(np.asarray(F[k]), pi, S, cstar, rho0s[k])
        if k % 100 == 0: print("  %s %s tables %d/%d %.1fs" % (w['key'], cfg, k, w['n'], time.time() - t0), flush=True)
    return T

def references(w, F, bpf, x0, y0):
    """locator per frame (dark blob) -> C* and the per-frame reference radii along the rays from C*"""
    els = []; prev = None
    for k in range(w['n']):
        bd = bpf[k]; bc = None
        if np.all(np.isfinite(bd)):   # border in crop coords: y' = poly(x' + x0) - y0
            xs = np.linspace(0, F.shape[2], 50); bc = np.polyfit(xs, np.polyval(bd, xs + x0) - y0, 2)
        el = PM.dark_blob(np.asarray(F[k]), bc, prev) if not w['blink'][k] else None; els.append(el)
        if el is not None: prev = el
    E = np.array([e if e is not None else [np.nan] * 5 for e in els])
    cstar = np.nanmedian(E[:, :2], 0); rho0s = np.zeros((w['n'], PM.NANG)); last = None
    for k in range(w['n']):
        if np.all(np.isfinite(E[k])): last = PM.ellipse_radius_from(cstar, E[k])
        rho0s[k] = last if last is not None else np.nan
    first = np.where(np.isfinite(rho0s[:, 0]))[0][0]; rho0s[:first] = rho0s[first]
    return cstar, rho0s, E

def cavity(ms_k, Ps_k, site):
    Lam, hv = site; Ji = np.linalg.inv(Ps_k); Jc = Ji - Lam; Jc = 0.5 * (Jc + Jc.T)
    ev = np.linalg.eigvalsh(Jc)
    if ev.min() <= 1e-8: Jc = Jc + np.eye(PM.NP) * (1e-6 - min(ev.min(), 0))
    return np.linalg.solve(Jc, Ji @ ms_k - hv), Jc

def infer(T, use, rho1, mu0, P0inv, mu_k0, hp, fit_hp, iters=3):
    """sites + smoother: weak-prior Laplace sites, then (smoother -> cavity -> conditional MAP -> new site) repeated;
    hyperparameters refit by empirical Bayes each round when fit_hp"""
    n = len(T); sites = [None] * n; smap = np.full((n, PM.NP), np.nan)
    for k in np.where(use)[0]:
        s0 = PM.robust_init(T[k], rho1[k], P0inv, mu0); s, Lam, hv = PM.frame_map(T[k], s0, P0inv, mu0); sites[k] = (Lam, hv); smap[k] = s
    mu = mu0.copy(); mu[0] = np.nanmedian(smap[:, 0]) if mu_k0 is None else mu_k0
    for it in range(iters):
        if fit_hp:
            hp, ll = PM.fit_hyper(sites, mu, hp)
            print("  iter %d hyper:" % it, {k: round(float(np.exp(v)), 3) for k, v in hp.items()}, "ll %.1f" % ll, flush=True)
        ms, Ps, ll = PM.smoother(sites, mu, hp)
        if it == iters - 1: break
        for k in np.where(use)[0]:
            mc, Jc = cavity(ms[k], Ps[k], sites[k]); s, Lam, hv = PM.frame_map(T[k], mc.copy(), Jc, mc); sites[k] = (Lam, hv); smap[k] = s
    return sites, smap, ms, Ps, hp, ll, mu

def run(key, cfg):
    w = D.window_info(key); od = "%s/%s" % (RUNS, key); os.makedirs(od, exist_ok=True)
    F = D.frames(w, cfg); rec = D.record(w); bpf = D.border_per_frame(w, rec); x0, y0, _, _ = D.roi(w)
    t0 = time.time(); n = w['n']; use = ~w['blink']
    if cfg == "orig":
        cstar, rho0s, E = references(w, F, bpf, x0, y0); rref = float(np.nanmedian(rho0s))
        T = tables_pass(w, F, bpf, x0, y0, cstar, rho0s, rref, cfg)
        # re-centre the band where the edge peak sits > 10 px off the reference (pass 2), on the frame's robust fit
        mu0, P0inv = weak_prior(rref); rho1 = rho0s.copy()
        for k in np.where(use)[0]:
            s0 = PM.robust_init(T[k], rho0s[k], P0inv, mu0); r = PM.B @ s0
            if np.nanmax(np.abs(r - rho0s[k])) > 10: rho1[k] = r
        redo = np.where(np.any(np.abs(rho1 - rho0s) > 1e-6, 1))[0]
        if len(redo): T2 = tables_pass(w, F, bpf, x0, y0, cstar, rho1, rref, cfg, redo); [T.__setitem__(k, T2[k]) for k in redo]
        pk = np.array([PM.peak_stats(t)[0] for t in T]); pv = np.array([PM.peak_stats(t)[1] for t in T])
        cal = PM.temporal_calibration(pk, pv, use)
        tau_r_pix, tau_t_pix, ac, act = PM.tau_from_stats([T[k]['stats'] for k in np.where(use)[0]])
        ref = dict(cstar=cstar.tolist(), rref=rref, n_redo=int(len(redo)), tau_rho_pix=tau_r_pix, tau_theta_pix=tau_t_pix,
                   cal={str(k): v for k, v in cal.items()})
        # adopted: lag 2 (lag 1 shares P-frame copies; lag >= 2 is stable, see cal)
        ref['tau_ray'] = cal[2]['tau_ray']; ref['tau_theta'] = cal[2]['tau_theta']
        np.save("%s/ref_rho0.npy" % od, rho1)
    else:
        ref = json.load(open("%s/ref.json" % od)); cstar = np.array(ref['cstar']); rref = ref['rref']
        rho1 = np.load("%s/ref_rho0.npy" % od); T = tables_pass(w, F, bpf, x0, y0, cstar, rho1, rref, cfg)
        mu0, P0inv = weak_prior(rref)
    tau = ref['tau_ray'] * ref['tau_theta']
    for t in T: t['L'] = PM.robust_floor(t['L'] / tau)
    print("  tables done %.1fs; tau_ray %.2f tau_theta %.2f (pixel ac: rho %.2f theta %.2f)" % (time.time() - t0, ref['tau_ray'], ref['tau_theta'],
          ref['tau_rho_pix'], ref['tau_theta_pix']), flush=True)
    if cfg == "orig":
        np.savez_compressed("%s/tables_orig.npz" % od, L=np.array([t['L'] for t in T]).astype(np.float16), rho0=np.array([t['rho0'] for t in T]),
                            n=np.array([t['n'] for t in T]), sig2=np.array([t['sig2'] for t in T]))
    mu_ = None if cfg == "orig" else ref['mu0']; hp = HP0 if cfg == "orig" else ref['hp']
    sites, smap, ms, Ps, hp, ll, mu = infer(T, use, rho1, mu0, P0inv, mu_, hp, fit_hp=(cfg == "orig"))
    if cfg == "orig":
        ref['hp'] = {k: float(v) for k, v in hp.items()}; ref['hp_ll'] = float(ll); ref['mu0'] = float(mu[0])
        json.dump(ref, open("%s/ref.json" % od, "w"), indent=1)
    # per-frame MCMC on the exact tables with the cavity prior
    rng = np.random.default_rng(12345); NS = 200
    samp = np.zeros((n, NS, PM.NP), np.float32); acc = np.full((n, 2), np.nan); dof = np.full(n, np.nan); floored = np.full(n, np.nan)
    for k in range(n):
        if sites[k] is None:
            Lc = np.linalg.cholesky(Ps[k] + 1e-9 * np.eye(PM.NP)); samp[k] = ms[k] + rng.standard_normal((NS, PM.NP)) @ Lc.T; continue
        mc, Jc = cavity(ms[k], Ps[k], sites[k])
        X, a = PM.mcmc_frame(T[k], mc, Jc, ms[k], Ps[k], rng)
        samp[k] = X[rng.choice(len(X), NS, replace=False)]; acc[k] = a
        Cpost = np.cov(X.T); dof[k] = float(np.trace(sites[k][0] @ Cpost))
        r = PM.B @ X.mean(0)
        floored[k] = float(np.mean(T[k]['L'][np.arange(PM.NANG), np.clip(np.rint((r - T[k]['rho0'] - PM.G[0]) / 0.25).astype(int), 0, len(PM.G) - 1)] < np.log(PM.EPS_RAY) + 0.7))
        if k % 100 == 0: print("  mcmc %d acc %.2f/%.2f %.1fs" % (k, a[0], a[1], time.time() - t0), flush=True)
    R = samp.astype(np.float64) @ PM.B.T                     # (n, NS, 360) about C*
    neff = np.array([PM.n_eff(R[k]) for k in range(n)])
    np.savez_compressed("%s/%s.npz" % (od, cfg), samples=samp, rmean=R.mean(1).astype(np.float32), rsd=R.std(1).astype(np.float32),
                        ms=ms.astype(np.float32), Psd=np.sqrt(np.einsum('tii->ti', Ps)).astype(np.float32), smap=smap.astype(np.float32),
                        acc=acc, dof=dof, neff=neff, cstar=cstar, rho0=rho1.astype(np.float32), floored=floored,
                        sbest=np.array([t['sbest'] for t in T]), sig2=np.array([t['sig2'] for t in T]), nray=np.array([t['n'] for t in T]),
                        site_ok=np.array([s is not None for s in sites]), blink=w['blink'], ll=ll)
    print("done %s %s %.1fs  median SD %.3f px  N_eff %.1f  dof %.1f  floored rays %.3f" % (key, cfg, time.time() - t0, np.median(R.std(1)),
          np.nanmedian(neff), np.nanmedian(dof), np.nanmedian(floored)), flush=True)

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
