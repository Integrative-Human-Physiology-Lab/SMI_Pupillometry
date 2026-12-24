"""SPATIAL sequential Monte Carlo along the lid-margin arc (Valentin: "construct the lashes from left to right, or right to left"),
in the spirit of the SMC neuron tracer (Radojevic & Meijering 2019) but stepping along the root line instead of along a neurite.
Repo .venv, GPU via the lock.

State: particle = the anchors (detector v6.1 lashes, refined marks; common to every particle) + the NON-anchor lashes placed so far.
Step k covers the root-arc increment [s_k, s_k + ds) (ds 0.4 mm), in the sweep's direction (temporal -> nasal or nasal -> temporal):
  for each particle, M candidate extensions are drawn:
    n_new ~ the prior count of the increment given the anchors already rooted there: P(n) ∝ Poisson(n_anchor + n; lambda_k ds),
            n <= 3 (lambda_k: the prior mean density of the third, mc_rjmcmc.M_DENS);
    each new lash: root s ~ U(increment), marks from q = 1/2 population prior + 1/2 NEIGHBOUR-CONDITIONED (take-off / curl / yaw /
            length around the last placed lash in the sweep direction: orientation continuity along the margin; sd 8 deg, 6 deg/mm,
            8 deg, 1 mm), other marks from the prior;
  importance weight of a candidate = exp(dll) * exp(-dU) * p(m) / q(m)   (dll = forward-model log-likelihood change of the image
            region the new lashes affect, over ALL sweep views, on the particle's own canvas: the anchors + its placed lashes;
            dU = the interaction energy with the placed lashes: root spacing and orientation smoothness, mc_rjmcmc);
  one candidate is kept per particle in proportion to its weight and the particle weight is multiplied by the MEAN candidate
  weight (multiple-proposal SMC; the estimator stays unbiased);
  systematic resampling when the ESS falls below P / 2. The ESS of every step is logged.
Future lashes (not yet placed) are ignored by the weights, as in any sequential decomposition: the sweep direction therefore matters
where a lash's image overlaps lashes rooted further along (the tangle) - comparing the two directions measures exactly that.
Output: sweep_<dir>.json: per-step ESS, final particles (marks, weights), counts per third.
usage: mc_sweep.py GROUP DIR(tn|nt) SEED OUT_DIR [P M]"""
import sys, os, json, time, math, numpy as np, torch
import mc_geom as MG, mc_render as MR, mc_views as MV, mc_rjmcmc as RJ, mc_gpu
dev = MG.dev; PAD, H2, W2 = MR.PAD, MR.H2, MR.W2
SH = [2, 3, 4, 5, 8]; SH_SD = np.array([1.0, 8.0, 2.0, 8.0, 2.0])          # shape marks for the neighbour-conditioned proposal

SWEEP_VIEWS = {"A": ["f531", "C1_stack", "C1_g63426", "C1_g63434", "C1_g63440", "C1_g62610", "C1_g63500", "R16_t18", "R16_t08", "R18_t18", "R18_t08", "R30_t18", "R30_t06", "R47_t18", "R47_t09"],
               "B": ["f531", "C2_g31056", "C2_g31086", "C2_g31121", "C2_g31148", "C2_g31286", "C2_g31400", "R17_t18", "R17_t08", "R20_t18", "R20_t10", "R45_t18", "R45_t08"]}

def main():
    group, direc, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; P = int(sys.argv[5]) if len(sys.argv) > 5 else 24; Mc = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed); logf = open(f"{out}/sweep_{group}_{direc}_s{seed}.log", "w")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
    mc_gpu.acquire(); A = MG.anchors(); RL = MG.RootLine(A)
    names = [n for n in SWEEP_VIEWS[group] if os.path.exists(MV.OUTV + n + ".npz")]; V = [MV.load_view(n) for n in names]
    tr = None
    VS = MR.ViewSet(V, sigma_n=4.74, ll_scale=0.0082)                     # the f531 calibration of the RJMCMC (residual rms, correlation area)
    z = np.load(MG.OUT + "anchor_marks.npz"); MA = z["marks_refined"]
    # the prior / proposal machinery of the RJMCMC (one State object, used for densities only)
    St = RJ.State(RL, VS, list(MA), [True] * len(MA), rng, T0=1.0); S_anchor = VS.S.clone()
    log(f"== sweep {group} {direc} seed {seed} P {P} M {Mc}: {len(V)} views {names}; anchors {len(MA)}; ll(anchors) {St.ll:.1f}")
    ds = 0.4; edges = np.arange(St.lo[0], St.hi[0] + 1e-9, ds); steps = list(range(len(edges) - 1))
    if direc == "nt": steps = steps[::-1]
    parts = [[] for _ in range(P)]; logw = np.zeros(P); ess_log = []; a_s = MA[:, 0]
    def neigh_last(pl):
        return pl[-1] if pl else None
    t0 = time.time()
    peaks = []
    for k in steps:
        peaks.append(mc_gpu.guard(f"step {k}", log=log))
        s0, s1 = edges[k], edges[k + 1]; th = St.third(0.5 * (s0 + s1)); lam = RJ.M_DENS[th] * ds; na = int(((a_s >= s0) & (a_s < s1)).sum())
        pn = np.array([math.exp(-lam) * lam ** (na + n) / math.factorial(na + n) for n in range(4)]); pn /= pn.sum()
        new_logw = np.zeros(P); chosen = []
        for p in range(P):
            cands, lws = [], []
            prev = neigh_last(parts[p]) if parts[p] else None
            for c in range(Mc):
                n = int(rng.choice(4, p=pn)); ms = []; lq = 0.0
                for _ in range(n):
                    sv = rng.uniform(s0, s1); m = St.sample_marks(sv)
                    nbc = prev is not None and int(round(m[11])) == 0     # neighbour-conditioned shape only for regular-type candidates
                    if nbc and rng.random() < 0.5:
                        m[SH] = prev[SH] + rng.normal(0, SH_SD)
                    lp = St.log_mark(m)
                    if not np.isfinite(lp): ms = None; break
                    lprior_marks = lp - math.log(St.lam[th])                          # log p(m | psi) (truncated normals)
                    # q(m) = 1/2 p(m) + 1/2 N(shape | prev) p(other marks): the 'other marks' factor is shared, so the ratio uses the shape part
                    if nbc:
                        ln_nb = RJ.State._lnorm(None, m[SH], prev[SH], SH_SD)
                        laws = [St.mark_law(j, th, 0) for j in SH]                 # regular-type prior of the shape marks (L, th, k0, psi, k1)
                        lp_shape = sum(RJ.log_tn(m[j], *lw[1:]) for j, lw in zip(SH, laws))
                        lq += math.log(0.5 * math.exp(lp_shape) + 0.5 * math.exp(ln_nb) + 1e-300) - lp_shape
                    ms.append(m)
                if ms is None: continue
                # interaction with placed lashes + anchors
                dU = 0.0; placed = list(MA) + parts[p]
                for j, m in enumerate(ms):
                    others = placed + ms[:j]
                    for o in others:
                        if abs(o[0] - m[0]) < 0.5: dU += RJ.U_pair(m, o)
                cands.append((ms, -dU - lq))
            if not cands: chosen.append([]); new_logw[p] = -np.inf; continue
            # likelihood deltas on the particle's canvas (anchors + placed lashes), all candidates
            VS.S.copy_(S_anchor)
            if parts[p]:
                near = [m for m in parts[p] if abs(m[0] - 0.5 * (s0 + s1)) < 3.0]
                for m_ in near:                                                     # one patch per lash (no patch truncation)
                    g = VS.geom(RL, torch.as_tensor(np.array([m_]), dtype=torch.float32)); org, Ph, Pw = VS.union_patch([g]); idx = VS.patch_index(org, Ph, Pw)
                    VS.S.view(-1).index_add_(0, idx.reshape(-1), torch.log1p(-VS.alpha_patch(g, org, Ph, Pw)).sum(0).reshape(-1))
            for ms, lr in cands:
                d = VS.delta(None, St.g(ms))[0] if ms else 0.0; lws.append(d + lr)
            lws = np.array(lws); mx = lws.max(); w = np.exp(lws - mx); j = int(rng.choice(len(w), p=w / w.sum()))
            chosen.append(cands[j][0]); new_logw[p] = mx + math.log(w.mean())
        for p in range(P): parts[p] = parts[p] + [np.asarray(m) for m in chosen[p]] if direc == "tn" else [np.asarray(m) for m in chosen[p]] + parts[p]
        logw += new_logw; wn = np.exp(logw - logw.max()); wn /= wn.sum(); ess = 1.0 / np.sum(wn ** 2); ess_log.append(float(ess))
        if ess < P / 2:
            u = (rng.random() + np.arange(P)) / P; idx = np.searchsorted(np.cumsum(wn), u).clip(0, P - 1)
            parts = [list(parts[i]) for i in idx]; logw = np.zeros(P)
        if k % 5 == 0 or k == steps[-1]:
            cnt = np.mean([len(pp) for pp in parts]); log(f"step s {s0:.1f}-{s1:.1f} mm (third {th}, anchors {na}): ESS {ess:.1f}, mean new lashes so far {cnt:.1f} ({time.time() - t0:.0f} s; peak VRAM {max(peaks):.0f} MiB)")
        # for the 'nt' direction the last placed lash in sweep order is the FIRST of the list
        if direc == "nt":
            for p in range(P): parts[p] = parts[p]
    wn = np.exp(logw - logw.max()); wn /= wn.sum()
    def thirds(pl):
        allm = list(MA) + pl; c = [0, 0, 0]
        for m in allm:
            if 0 <= m[0] <= RL.length: c[St.third(m[0])] += 1
        return c
    C = np.array([thirds(pp) for pp in parts]); mean = (C * wn[:, None]).sum(0)
    res = dict(group=group, direction=direc, seed=seed, P=P, M=Mc, ds=ds, views=names, ess=ess_log, weights=wn.tolist(), counts=C.tolist(), mean_counts=mean.tolist(),
               particles=[[m.tolist() for m in pp] for pp in parts], anchors=len(MA), secs=time.time() - t0, edges=edges.tolist())
    json.dump(res, open(f"{out}/sweep_{group}_{direc}_s{seed}.json", "w"))
    log(f"DONE {direc}: weighted mean counts per third (T, C, N) incl. anchors {np.round(mean, 1).tolist()}; min ESS {min(ess_log):.1f}; {time.time() - t0:.0f} s")

if __name__ == "__main__": main()
