"""Toy check of the RJMCMC ratios (detailed balance) with the LIKELIHOOD SWITCHED OFF: the chain must then sample the PRIOR exactly.
With the interaction off (U = 0) and the intensities fixed, the number of non-anchor lashes in third k is Poisson(lambda_k len_k) and
the shape types follow PI_TYPE; anchors never change the count. Tested move sets: (1) birth / death only, (2) + split / merge,
(3) + every other move (local, swaps, type switch). CPU, no images.
usage: mc_toy.py"""
import os, sys, math, json, numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import mc_geom as MG, mc_rjmcmc as RJ
from scipy import stats
RL = MG.RootLine(MG.anchors())

class FakeVS:
    """no data: every move has likelihood change 0"""
    def rebuild(s, *a, **k): pass
    def total_ll(s, per_view=False): return 0.0
    def delta(s, g_old, g_new): return 0.0, None
    def commit(s, st): pass
    def geom(s, RL, M): return None

def run(moves, n_steps=400000, seed=0, n_anchor=10):
    RJ.W_REP = 0.0; RJ.W_AL = 0.0                                            # interaction off
    rng = np.random.default_rng(seed); S = RJ.State.__new__(RJ.State)
    S.RL, S.VS, S.rng = RL, FakeVS(), rng
    RJ.HI = np.array([RL.length + 0.5, 0.8, 12.0, 60.0, 40.0, 50.0, 0.18, 1.0, 40.0, 0.85, 90.0, 6.0, 1.5]); S.lo, S.hi = RJ.LO, RJ.HI
    S.lam = RJ.M_DENS.copy(); S.mu = {k: (np.array(v[0], float) if np.ndim(v[0]) else np.full(3, v[0])) if k in ("L", "th", "psi") else v[0] for k, v in RJ.HYP.items()}
    S.len3 = np.array(RL.third_len, float); S.len3[0] += 1.0; S.len3[2] += 0.5
    S.T = 1.0; S.r = None; S.cl_s = np.zeros(0); S.mix = (0.3, 0.7, 0.0); S.step = {k: np.array(v) for k, v in RJ.STEP0.items()}; S.acc = {}; S.tries = {}
    S.M = [S.sample_marks(rng.uniform(0, RL.length), t=0) for _ in range(n_anchor)]; S.anchor = [True] * n_anchor; S.ll = 0.0
    S.P_MOVE = moves; counts = []; types = []
    for it in range(n_steps):
        S.step_one()
        if it % 20 == 0:
            A = np.array(S.M); free = ~np.array(S.anchor); th = np.array([S.third(v) for v in A[free, 0]]) if free.any() else np.zeros(0, int)
            counts.append([int((th == k).sum()) for k in range(3)]); types.extend(np.round(A[free, 11]).astype(int).tolist())
    C = np.array(counts)[len(counts) // 5:]; expect = S.lam * S.len3
    out = dict(moves=list(moves), expected_mean=expect.round(2).tolist(), observed_mean=C.mean(0).round(2).tolist(), expected_var=expect.round(2).tolist(), observed_var=C.var(0).round(2).tolist(),
               type_freq=np.round(np.bincount(types, minlength=7) / max(1, len(types)), 4).tolist(), type_prior=RJ.PI_TYPE.tolist(), acc={k: f"{S.acc.get(k, 0)}/{S.tries.get(k, 0)}" for k in sorted(S.tries)})
    # chi-square test of the count distribution of the central third against Poisson (binned)
    k = C[:, 1]; lamc = expect[1]; edges = np.arange(int(max(0, lamc - 4 * math.sqrt(lamc))), int(lamc + 4 * math.sqrt(lamc)) + 2)
    obs = np.histogram(k, bins=edges)[0]; exp_ = np.diff(stats.poisson.cdf(edges - 1, lamc)) * len(k); good = exp_ > 5
    out["central_count_poisson_chi2_p_naive"] = float(stats.chisquare(obs[good], exp_[good] * obs[good].sum() / exp_[good].sum()).pvalue)
    return out

if __name__ == "__main__":
    res = {}
    res["birth_death"] = run(dict(birth=0.5, death=0.5))
    res["birth_death_split_merge"] = run(dict(birth=0.3, death=0.3, split=0.2, merge=0.2))
    res["all_moves"] = run(dict(birth=0.13, death=0.13, split=0.06, merge=0.06, swap=0.05, dswap=0.03, switch=0.06, local=0.48))
    for k, v in res.items(): print(k, json.dumps(v))
    json.dump(res, open(MG.OUT + "REVIEW/toy_detailed_balance.json", "w"), indent=1)
