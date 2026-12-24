"""Marked point process of upper lashes (BN_070622 LEFT), sampled by reversible-jump MCMC with likelihood tempering (repo .venv, GPU).

OBJECTS: 3D lash curves, 8 marks (mc_geom): root arc s on the root line (fullrec's f531 lash line), root offset dr, length L,
take-off th, curl k, yaw psi, width w, darkness rho.  The number of lashes is unknown.
DATA TERM: the forward-model likelihood (mc_render) over ALL training views of the group (f531, slow reopening frames, closure
views) at once; composite-likelihood scale ll_scale = 1 / (residual correlation area) (estimated during burn-in, then frozen).
PRIOR (density w.r.t. the unit-rate Poisson process on [s range] x K, K = the mark box):
  intensity lambda_k per mm in third k (temporal / central / nasal as fullrec: f531 root column vs pupil column +- 250 px),
      lambda_k ~ Gamma(4, 4 / m_k), m = (5, 6, 3) / mm (Kerbiriou et al. 2024 Fig. 19 via BENCHMARK T7: ~130 upper lashes, temporal
      dense, nasal sparse; CV 0.5);
  marks | psi: independent truncated normals, mean per third for L, th, psi and global for k, dr, w, rho; hyper-means with normal
      hyperpriors (L: 7.6 +- 2 mm, BENCHMARK T5/T7 focus 70 mm);
  interaction U (Lacoste et al. 2005 / Descombes 2009 style pair potential, soft): root repulsion w_r (1 - d / 0.12 mm)_+^2 on
      d = |(ds, ddr)|, and neighbour-orientation smoothness w_a ((dth / 40)^2 + (dpsi / 40)^2)(1 - |ds| / 0.5)_+ for |ds| < 0.5 mm.
  ANCHORS (detector v6.1 lashes, curated edits excluded) exist with probability 1 (not proposed for death); all their marks move.
MOVES (Green 1995 acceptance min(1, pi' q' / (pi q) |J|), all with |J| = 1 by construction):
  birth / death         uniform death over non-anchor lashes; births from q_b(s, m) = [eps / |S| + (1 - eps) r(s)] p(m | psi):
                        r(s) = 'birth near the residual' (where data minus model is darkest, per 0.1 mm root bin; frozen between
                        refreshes and during sampling), marks from the population prior;
  split / merge         one lash <-> two with |ds| < 0.6 mm (the tangle move: two crossing lashes vs one): children
                        xi_a, xi_b ~ N(xi, Sigma), parent ~ N((xi_a + xi_b) / 2, Sigma / 2) (explicit densities both ways;
                        Richardson & Green 1997 style without moment matching, so the Jacobian is 1);
  tail swap             exchange (L, th, k, psi) of two neighbouring lashes (|ds| < 1 mm): the crossing re-pairing move
                        (SOAX / Xu 2014 junction re-pairing, as an involution);
  depth swap            exchange dr of two neighbours;
  local                 random walk on one mark group (root (s, dr) / shape (th, k) / (psi, L) / appearance (w, rho)), symmetric;
  hyper                 Gibbs: lambda_k | n_k ~ Gamma(4 + n_k, 4 / m_k + len_k); hyper-means | marks normal-normal
                        (the interaction's normalising constant is ignored in these updates: an approximation).
TEMPERING: pi_T ∝ exp(ll / T) prior, T from T0 down to 1 geometrically over the annealing sweeps, then sampling at T = 1.
usage: mc_rjmcmc.py GROUP SEED OUTDIR [anneal_sweeps sample_sweeps]"""
import sys, os, json, time, math, numpy as np, torch
import mc_geom as MG, mc_render as MR, mc_views as MV
dev = MG.dev; T64 = MG.T64

LO = np.array([-1.0, -0.8, 1.0, -80.0, -20.0, -50.0, 0.04, 0.2, -20.0, 0.15, -90.0, 0.0, -1.5]); HI = None    # HI set from the root line
NAMES = MG.MARKS; NM = 13; CONT = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12])             # continuous marks; column 11 = type
SIG_SPLIT = np.array([0.15, 0.2, 1.0, 8.0, 3.0, 8.0, 0.01, 0.08, 3.0, 0.05, 5.0, 0.2])           # over CONT
GROUPS = [(0, 1, 12), (3, 4, 8), (5, 2), (6, 7), (9, 10)]
STEP0 = {0: [0.10, 0.10, 0.10], 1: [4.0, 1.5, 1.5], 2: [4.0, 0.4], 3: [0.008, 0.05], 4: [0.05, 8.0]}
M_DENS = np.array([5.0, 6.0, 3.0]); A_DENS = 4.0
# hyper-means (prior mean, prior sd, population sd). th: Kerbiriou et al. 2024 Fig. 19h pitch about -46 deg in their root frame (radial
# normal), the robust anchor fits give a median -24 here -> prior mean -35 +- 15; psi per third (T, C, N) from Fig. 19i (yaw rises
# from about 0 nasally to about +11 deg temporally); curl: Fig. 19b x 19c total turn about 0.36 rad (21 deg) over the lash ->
# about 3 deg / mm; L: 7.6 mm (BENCHMARK T5 focus 70 mm; Kerbiriou's 7.5 mm default)
HYP = dict(L=(7.6, 1.5, 1.5), th=(-35.0, 15.0, 15.0), psi=((11.0, 6.0, 0.0), 10.0, 12.0), k=(3.0, 3.0, 3.0), dr=(0.0, 0.3, 0.3), w=(0.10, 0.03, 0.025), rho=(0.7, 0.2, 0.15))
# SHAPE-TYPE MIXTURE (Valentin: exceptions exist but are unlikely -> small prior probabilities, the data can select them):
TYPES = ["regular", "kinked", "straight", "S-curve", "misdirected", "short", "twin"]
PI_TYPE = np.array([0.92, 0.015, 0.015, 0.01, 0.015, 0.02, 0.005])
W_REP, D0, W_AL = 3.0, 0.12, 0.3

def _Phi(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def log_tn(x, mu, sd, lo, hi):
    """log truncated-normal density (normaliser included)"""
    z = _Phi((hi - mu) / sd) - _Phi((lo - mu) / sd); return -0.5 * ((x - mu) / sd) ** 2 - math.log(sd * math.sqrt(2 * math.pi) * max(z, 1e-300))

class State:
    def __init__(s, RL, VS, M0, anchor, rng, T0=30.0):
        s.RL, s.VS, s.rng = RL, VS, rng
        global HI
        HI = np.array([RL.length + 0.5, 0.8, 12.0, 60.0, 40.0, 50.0, 0.18, 1.0, 40.0, 0.85, 90.0, 6.0, 1.5]); s.lo, s.hi = LO, HI
        s.M = [np.asarray(m, float) for m in M0]; s.anchor = list(anchor)
        s.lam = M_DENS.copy(); s.mu = {k: (np.array(v[0], float) if np.ndim(v[0]) else np.full(3, v[0])) if k in ("L", "th", "psi") else v[0] for k, v in HYP.items()}
        s.len3 = np.array(RL.third_len, float); s.len3[0] += 1.0; s.len3[2] += 0.5            # s range [-1, length + 0.5]
        s.T = T0; s.r = None; s.cl_s = np.zeros(0); s.mix = (0.3, 0.7, 0.0); s.step = {k: np.array(v) for k, v in STEP0.items()}
        s.acc = {}; s.tries = {}
        s.VS.rebuild(RL, T64(np.array(s.M))); s.ll = s.VS.total_ll()
    # ---------------------------------------------------------------- prior pieces
    def third(s, sv): return int(np.searchsorted(s.RL.third_bounds[1:3], sv, side="right"))
    def mark_mu_sd(s, j, th):
        nm = NAMES[j]; key = {"dr": "dr", "L": "L", "th": "th", "k0": "k", "k1": "k", "psi": "psi", "w": "w", "rho": "rho"}[nm]; mu = s.mu[key]
        return (mu[th] if np.ndim(mu) else mu), HYP[key][2]
    def mark_law(s, j, th, t):
        """prior law of continuous mark j for shape type t: ('tn', mu, sd, lo, hi) or ('u', lo, hi)"""
        nm = NAMES[j]
        if nm == "fk": return ("u", 0.15, 0.85)                                  # pseudo-prior in every type, the kink position
        if nm == "ka": return ("tn", 0.0, 35.0, -90.0, 90.0)                    # kink angle (active in type 1 only; pseudo-prior otherwise)
        if nm == "dv": return ("tn", 0.0, 0.6, -1.5, 1.5)                        # root across the margin face (margin ~2 mm wide)
        mu, sd = s.mark_mu_sd(j, th); lo, hi = s.lo[j], s.hi[j]
        if nm in ("k0", "k1"):
            if t == 2: return ("tn", 0.0, 0.7, lo, hi)                           # straight
            if t == 3: return ("tn", 6.0, 4.0, 0.0, hi) if nm == "k0" else ("tn", -6.0, 4.0, lo, 0.0)   # S-curve: up then down
            return ("tn", mu, sd, -1.0, hi)                                       # curls UP (Valentin; Kerbiriou: upper lashes curve upward)
        if t == 4 and nm in ("th", "psi"): return ("u", lo, hi)                  # misdirected: any take-off / yaw
        if t == 5 and nm == "L": return ("u", 1.0, 4.0)                          # short / broken (or regrowing) lash
        if nm == "L": return ("tn", mu, sd, 2.0, hi)
        return ("tn", mu, sd, lo, hi)
    def log_mark(s, m):
        """log lambda(s) + log pi_type + log p(continuous marks | type), -inf outside the box"""
        if np.any(m[CONT] < s.lo[CONT]) or np.any(m[CONT] > s.hi[CONT]): return -np.inf
        t = int(round(m[11])) if len(m) > 11 else 0; th = s.third(m[0]); out = math.log(s.lam[th]) + math.log(PI_TYPE[t])
        for j in CONT[1:]:
            law = s.mark_law(j, th, t)
            if law[0] == "u":
                if not (law[1] <= m[j] <= law[2]): return -np.inf
                out -= math.log(law[2] - law[1])
            else:
                if not (law[3] <= m[j] <= law[4]): return -np.inf
                out += log_tn(m[j], law[1], law[2], law[3], law[4])
        return out
    def sample_marks(s, sv, t=None):
        th = s.third(sv); t = int(s.rng.choice(len(PI_TYPE), p=PI_TYPE)) if t is None else t; m = np.zeros(NM); m[0] = sv; m[11] = t
        for j in CONT[1:]:
            law = s.mark_law(j, th, t)
            if law[0] == "u": m[j] = s.rng.uniform(law[1], law[2]); continue
            for _ in range(1000):
                x = s.rng.normal(law[1], law[2])
                if law[3] <= x <= law[4]: m[j] = x; break
            else: m[j] = np.clip(law[1], law[3], law[4])
        return m
    def U_with(s, m, exclude=()):
        """interaction energy of mark vector m with all lashes except the indices in exclude"""
        if not s.M: return 0.0
        A = np.array(s.M); keep = np.ones(len(A), bool); keep[list(exclude)] = False; A = A[keep]
        if len(A) == 0: return 0.0
        ds = np.abs(A[:, 0] - m[0]); near = ds < 0.5
        if not near.any(): return 0.0
        A = A[near]; ds = ds[near]; d = np.hypot(ds, A[:, 1] - m[1])
        twin = (np.round(A[:, 11]) == 6) | (round(m[11]) == 6) if A.shape[1] > 11 else np.zeros(len(A), bool)
        rep = W_REP * np.clip(1 - d / D0, 0, None) ** 2 * (~twin)
        al = W_AL * (((A[:, 3] - m[3]) / 40.0) ** 2 + ((A[:, 5] - m[5]) / 40.0) ** 2) * np.clip(1 - ds / 0.5, 0, None)
        return float((rep + al).sum())
    # ---------------------------------------------------------------- likelihood deltas
    def g(s, ms): return s.VS.geom(s.RL, torch.as_tensor(np.array(ms), dtype=torch.float32)) if len(ms) else None
    def try_move(s, kind, old_idx, new_marks, log_rest):
        """old_idx: indices removed; new_marks: list added. log_rest = log prior ratio + log proposal ratio. Metropolis-Hastings."""
        s.tries[kind] = s.tries.get(kind, 0) + 1
        if not np.isfinite(log_rest): return False
        d, st = s.VS.delta(s.g([s.M[i] for i in old_idx]), s.g(new_marks))
        la = d / s.T + log_rest
        if math.log(s.rng.random() + 1e-300) < la:
            s.VS.commit(st); s.ll += d; s.acc[kind] = s.acc.get(kind, 0) + 1
            an = [s.anchor[i] for i in old_idx]
            for i in sorted(old_idx, reverse=True): del s.M[i]; del s.anchor[i]
            for k, m in enumerate(new_marks):
                s.M.append(np.asarray(m, float)); s.anchor.append(an[k] if k < len(an) else False)
            return True
        return False
    # ---------------------------------------------------------------- birth proposal density over s
    # mixture over s: eps uniform + w_res r(s) (residual, piecewise constant on 0.1 mm bins) + w_cl closure births (Gaussians sd
    # 0.25 mm at the roots of the lashes found in the closure agent's clean closed stack, closure_births.json); w_cl = 0 when the
    # group has no closure views
    def q_s(s, sv):
        S0, S1 = s.lo[0], s.hi[0]; u = 1.0 / (S1 - S0); w_u, w_r, w_c = s.mix
        out = w_u * u
        if s.r is not None:
            b = int(np.clip((sv - S0) / 0.1, 0, len(s.r) - 1)); out += w_r * s.r[b] / 0.1
        else: out += w_r * u
        if w_c > 0: out += w_c * float(np.mean(np.exp(-0.5 * ((sv - s.cl_s) / 0.25) ** 2) / (0.25 * math.sqrt(2 * math.pi))))
        return out
    def draw_s(s):
        S0, S1 = s.lo[0], s.hi[0]; w_u, w_r, w_c = s.mix; u = s.rng.random()
        if u < w_u or (u < w_u + w_r and s.r is None): return s.rng.uniform(S0, S1)
        if u < w_u + w_r:
            b = s.rng.choice(len(s.r), p=s.r); return S0 + (b + s.rng.random()) * 0.1
        return float(s.rng.choice(s.cl_s) + s.rng.normal(0, 0.25))
    # ---------------------------------------------------------------- moves
    P_MOVE = dict(birth=0.13, death=0.13, split=0.06, merge=0.06, swap=0.05, dswap=0.03, switch=0.06, local=0.48)
    def switch(s):
        """change one lash's shape type (marks kept; the type-specific laws change; fk / ka carry pseudo-priors, so the dimension is
        fixed). Proposal: a uniformly chosen other type (symmetric)."""
        n = len(s.M)
        if n == 0: return False
        i = int(s.rng.integers(n)); m = s.M[i].copy(); t = int(round(m[11])); m[11] = float(s.rng.choice([k for k in range(len(PI_TYPE)) if k != t]))
        lp = s.log_mark(m)
        if not np.isfinite(lp): s.tries["switch"] = s.tries.get("switch", 0) + 1; return False
        lr = lp - s.log_mark(s.M[i]) - (s.U_with(m, exclude=[i]) - s.U_with(s.M[i], exclude=[i]))
        return s.try_move("switch", [i], [m], lr)
    def free_idx(s): return [i for i, a in enumerate(s.anchor) if not a]
    def birth(s):
        sv = s.draw_s(); m = s.sample_marks(sv); nf = len(s.free_idx())
        lp = s.log_mark(m)
        if not np.isfinite(lp): return False
        # pi'/pi prior part: lambda(s) p(m) exp(-dU); proposal: q_s(s) p(m) -> p(m) cancels
        lr = math.log(s.lam[s.third(sv)]) - s.U_with(m) - math.log(s.q_s(sv)) + math.log(s.P_MOVE["death"] / s.P_MOVE["birth"]) - math.log(nf + 1)
        return s.try_move("birth", [], [m], lr)
    def death(s):
        F = s.free_idx()
        if not F: return False
        i = F[s.rng.integers(len(F))]; m = s.M[i]
        lr = -math.log(s.lam[s.third(m[0])]) + s.U_with(m, exclude=[i]) + math.log(s.q_s(m[0])) + math.log(s.P_MOVE["birth"] / s.P_MOVE["death"]) + math.log(len(F))
        return s.try_move("death", [i], [], lr)
    def _pairs(s, M, anchor):
        A = np.array(M); n = len(A); out = []
        if n < 2: return out
        o = np.argsort(A[:, 0])
        for a in range(n):
            for b in range(a + 1, n):
                i, j = o[a], o[b]
                if A[j, 0] - A[i, 0] >= 0.6: break
                if not (anchor[i] and anchor[j]) and round(A[i, 11]) == round(A[j, 11]): out.append((min(i, j), max(i, j)))
        return out
    def _lnorm(s, x, mu, sd): return float(np.sum(-0.5 * ((x - mu) / sd) ** 2 - np.log(sd * math.sqrt(2 * math.pi))))
    def split(s):
        n = len(s.M)
        if n == 0: return False
        i = int(s.rng.integers(n)); m = s.M[i]
        a = m.copy(); b = m.copy(); a[CONT] += s.rng.normal(0, SIG_SPLIT); b[CONT] += s.rng.normal(0, SIG_SPLIT)
        if abs(a[0] - b[0]) >= 0.6: s.tries["split"] = s.tries.get("split", 0) + 1; return False
        la, lb, lm = s.log_mark(a), s.log_mark(b), s.log_mark(m)
        if not (np.isfinite(la) and np.isfinite(lb)): s.tries["split"] = s.tries.get("split", 0) + 1; return False
        c = 1.0 if s.anchor[i] else 2.0
        # new configuration's pair count (for the reverse merge)
        M2 = [x for k, x in enumerate(s.M) if k != i] + [a, b]; A2 = [x for k, x in enumerate(s.anchor) if k != i] + [s.anchor[i], False]
        npairs = len(s._pairs(M2, A2))
        dU = s.U_with(a, exclude=[i]) + s.U_with(b, exclude=[i]) + U_pair(a, b) - s.U_with(m, exclude=[i])
        lq_rev = math.log(s.P_MOVE["merge"]) - math.log(npairs) + s._lnorm(m[CONT], (a[CONT] + b[CONT]) / 2, SIG_SPLIT / math.sqrt(2))
        lq_fwd = math.log(s.P_MOVE["split"]) - math.log(n) + math.log(c) + s._lnorm(a[CONT], m[CONT], SIG_SPLIT) + s._lnorm(b[CONT], m[CONT], SIG_SPLIT)
        lr = la + lb - lm - dU + lq_rev - lq_fwd
        return s.try_move("split", [i], [a, b], lr)
    def merge(s):
        P = s._pairs(s.M, s.anchor)
        if not P: return False
        i, j = P[s.rng.integers(len(P))]; a, b = s.M[i], s.M[j]
        m = a.copy(); m[CONT] = (a[CONT] + b[CONT]) / 2 + s.rng.normal(0, SIG_SPLIT / math.sqrt(2)); lm = s.log_mark(m)
        if not np.isfinite(lm): s.tries["merge"] = s.tries.get("merge", 0) + 1; return False
        anc = s.anchor[i] or s.anchor[j]; c = 1.0 if anc else 2.0; n2 = len(s.M) - 1
        dU = s.U_with(m, exclude=[i, j]) - (s.U_with(a, exclude=[i, j]) + s.U_with(b, exclude=[i, j]) + U_pair(a, b))
        lq_fwd = math.log(s.P_MOVE["merge"]) - math.log(len(P)) + s._lnorm(m[CONT], (a[CONT] + b[CONT]) / 2, SIG_SPLIT / math.sqrt(2))
        lq_rev = math.log(s.P_MOVE["split"]) - math.log(n2) + math.log(c) + s._lnorm(a[CONT], m[CONT], SIG_SPLIT) + s._lnorm(b[CONT], m[CONT], SIG_SPLIT)
        lr = lm - s.log_mark(a) - s.log_mark(b) - dU + lq_rev - lq_fwd
        # keep the anchor flag on the merged lash: put the anchor first among the removed
        old = [i, j] if s.anchor[i] or not s.anchor[j] else [j, i]
        return s.try_move("merge", old, [m], lr)
    def _neigh(s, i, rad=1.0):
        A = np.array(s.M); return [j for j in np.where(np.abs(A[:, 0] - A[i, 0]) < rad)[0] if j != i]
    def swap(s, cols, kind):
        n = len(s.M)
        if n < 2: return False
        i = int(s.rng.integers(n)); N = s._neigh(i)
        if not N: return False
        j = int(N[s.rng.integers(len(N))]); a, b = s.M[i].copy(), s.M[j].copy(); a[cols], b[cols] = s.M[j][cols], s.M[i][cols]
        la, lb = s.log_mark(a), s.log_mark(b)
        dU = s.U_with(a, exclude=[i, j]) + s.U_with(b, exclude=[i, j]) + U_pair(a, b) - (s.U_with(s.M[i], exclude=[i, j]) + s.U_with(s.M[j], exclude=[i, j]) + U_pair(s.M[i], s.M[j]))
        lr = la + lb - s.log_mark(s.M[i]) - s.log_mark(s.M[j]) - dU                      # symmetric selection (neighbour sets unchanged)
        old = [i, j] if s.anchor[i] or not s.anchor[j] else [j, i]; new = [a, b] if old[0] == i else [b, a]
        return s.try_move(kind, old, new, lr)
    def local(s):
        n = len(s.M)
        if n == 0: return False
        i = int(s.rng.integers(n)); gi = int(s.rng.integers(len(GROUPS))); cols = list(GROUPS[gi]); m = s.M[i].copy()
        m[cols] += s.rng.normal(0, s.step[gi])
        lp = s.log_mark(m)
        if not np.isfinite(lp): s.tries[f"local{gi}"] = s.tries.get(f"local{gi}", 0) + 1; return False
        lr = lp - s.log_mark(s.M[i]) - (s.U_with(m, exclude=[i]) - s.U_with(s.M[i], exclude=[i]))
        return s.try_move(f"local{gi}", [i], [m], lr)
    def step_one(s):
        u = s.rng.random(); c = 0
        for k, p in s.P_MOVE.items():
            c += p
            if u < c: break
        if k == "birth": return s.birth()
        if k == "death": return s.death()
        if k == "split": return s.split()
        if k == "merge": return s.merge()
        if k == "swap": return s.swap([2, 3, 4, 5, 8, 9, 10, 11], "swap")      # shape + type exchanged; roots (s, dr, dv) stay
        if k == "dswap": return s.swap([1], "dswap")
        if k == "switch": return s.switch()
        return s.local()
    # ---------------------------------------------------------------- hyper (Gibbs)
    def hyper(s):
        A = np.array(s.M) if s.M else np.zeros((0, 8)); th = np.array([s.third(v) for v in A[:, 0]]) if len(A) else np.zeros(0, int)
        for k in range(3):
            n = int((th == k).sum()); s.lam[k] = s.rng.gamma(A_DENS + n, 1.0 / (A_DENS / M_DENS[k] + s.len3[k]))
        reg = (np.round(A[:, 11]) == 0) if len(A) else np.zeros(0, bool)
        for key, j in (("L", 2), ("th", 3), ("psi", 5)):
            m0, s0, sd = HYP[key]
            for k in range(3):
                mk = m0[k] if np.ndim(m0) else m0; x = A[(th == k) & reg, j]; m0k = mk; prec = 1 / s0 ** 2 + len(x) / sd ** 2; mean = (m0k / s0 ** 2 + x.sum() / sd ** 2) / prec; s.mu[key][k] = s.rng.normal(mean, 1 / math.sqrt(prec))
        for key, j in (("k", 4), ("dr", 1), ("w", 6), ("rho", 7)):
            m0, s0, sd = HYP[key]; x = A[reg, j] if key == "k" else A[:, j]
            if key == "k": x = np.r_[x, A[reg, 8]]
            prec = 1 / s0 ** 2 + len(x) / sd ** 2; mean = (m0 / s0 ** 2 + x.sum() / sd ** 2) / prec; s.mu[key] = s.rng.normal(mean, 1 / math.sqrt(prec))
    # ---------------------------------------------------------------- residual birth map
    def refresh_r(s, nbin_draws=6):
        """r(s): residual darkness (obs darker than the current prediction) under prior lashes rooted in each 0.1 mm bin, summed over
        views; normalised. Prior lashes drawn once per bin from the current population prior."""
        S0, S1 = s.lo[0], s.hi[0]; nb = int(math.ceil((S1 - S0) / 0.1)); sc = np.zeros(nb)
        VS = s.VS; H2, W2, PAD = MR.H2, MR.W2, MR.PAD
        with torch.no_grad():
            T = torch.exp(VS.S); pred = MG.enc(VS.B * T + VS.l_lash * (1 - T)); R = ((pred - VS.obs).clamp(min=0) * VS.mask)
            ms = np.array([s.sample_marks(S0 + (b + s.rng.random()) * 0.1) for b in range(nb) for _ in range(nbin_draws)])
            for c in range(0, len(ms), 48):
                g = VS.geom(s.RL, T64(ms[c:c + 48])); q = g[0]                               # (n, V, S, K, 2)
                qi = q[:, :, 0].round().long(); x = qi[..., 0].clamp(0, W2 - 1) + PAD; y = qi[..., 1].clamp(0, H2 - 1) + PAD
                vv = torch.arange(VS.V, device=dev)[None, :, None].expand_as(x)
                val = R[vv, y, x].mean((1, 2)).cpu().numpy(); sc[(c // nbin_draws):(c // nbin_draws) + len(val) // nbin_draws] += val.reshape(-1, nbin_draws).mean(1)
        sc = np.maximum(sc, 0) + 1e-3 * sc.max() + 1e-9; s.r = sc / sc.sum()
    def counts(s):
        A = np.array(s.M) if s.M else np.zeros((0, 8)); th = np.array([s.third(v) for v in A[:, 0]]) if len(A) else np.zeros(0, int)
        inside = (A[:, 0] >= 0) & (A[:, 0] <= s.RL.length) if len(A) else np.zeros(0, bool)
        return [int(((th == k) & inside).sum()) for k in range(3)]

FOCUS_RANGE, APER_RANGE = (68.0, 76.0), (2.5, 5.0)      # uniform priors spanning blur_model (70 / 4.49) and GLINT_SHAPE (about 73 / 3.2)
def optics_move(S, VS, RL, rng, log=None):
    """random-walk Metropolis on the global camera optics (focus distance, aperture): every lash's defocus changes, so the
    likelihood is recomputed by a full rebuild; the old maps are restored on rejection. Reflection at the bounds keeps it symmetric."""
    def refl(x, lo, hi):
        while x < lo or x > hi: x = 2 * lo - x if x < lo else 2 * hi - x
        return x
    f0, a0 = MG.FOCUS, MG.APER; f1 = refl(f0 + rng.normal(0, 0.6), *FOCUS_RANGE); a1 = refl(a0 + rng.normal(0, 0.2), *APER_RANGE)
    S_old = VS.S.clone(); ll_old = S.ll
    MG.FOCUS, MG.APER = f1, a1; VS.rebuild(RL, torch.as_tensor(np.array(S.M), dtype=torch.float32)); ll_new = VS.total_ll()
    S.tries["optics"] = S.tries.get("optics", 0) + 1
    if math.log(rng.random() + 1e-300) < (ll_new - ll_old) / S.T:
        S.ll = ll_new; S.acc["optics"] = S.acc.get("optics", 0) + 1; return True
    MG.FOCUS, MG.APER = f0, a0; VS.S.copy_(S_old); S.ll = ll_old; del S_old; return False

def U_pair(a, b):
    ds = abs(a[0] - b[0])
    if ds >= 0.5: return 0.0
    twin = len(a) > 11 and (round(a[11]) == 6 or round(b[11]) == 6)
    d = math.hypot(ds, a[1] - b[1]); return (0.0 if twin else W_REP * max(0.0, 1 - d / D0) ** 2) + W_AL * (((a[3] - b[3]) / 40) ** 2 + ((a[5] - b[5]) / 40) ** 2) * (1 - ds / 0.5)

def lash_depths(RL, M):
    """f531-camera axial depth of every lash's vertices (mm), for the optics-vs-depth dependence"""
    with torch.no_grad():
        P, _ = MG.lash_curves(RL, torch.as_tensor(np.array(M), dtype=torch.float32)); cam = MG.Cam(MG.REF_T)
        v = P.to(cam.C.device) - cam.C; return ((v * cam.Fw).sum(-1)).mean(1).cpu().numpy()

def ess(x):
    """effective sample size (Geyer initial positive sequence)"""
    x = np.asarray(x, float); n = len(x)
    if n < 10 or np.std(x) == 0: return float(n)
    x = x - x.mean(); f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]; s = 0.0
    for k in range(1, n - 1, 2):
        p = ac[k] + ac[k + 1]
        if p < 0: break
        s += p
    return float(n / (1 + 2 * s))

def residual_corr_area(VS, v=0):
    """correlation area (half px) of the masked residual of view v: sum of the normalised autocorrelation over |lag| <= 12"""
    H2, W2, PAD = MR.H2, MR.W2, MR.PAD
    with torch.no_grad():
        T = torch.exp(VS.S[v]); r = (MG.enc(VS.B[v] * T + VS.l_lash * (1 - T)) - VS.obs[v]) * VS.mask[v]
    r = r.cpu().numpy(); m = VS.mask[v].cpu().numpy() > 0; r[m] -= r[m].mean(); F = np.fft.rfft2(r); ac = np.fft.irfft2(F * np.conj(F), r.shape)
    Fm = np.fft.rfft2(m.astype(float)); cnt = np.fft.irfft2(Fm * np.conj(Fm), r.shape); ac = ac / np.maximum(cnt, 1); ac /= ac[0, 0]
    L = 12; win = np.roll(np.roll(ac, L, 0), L, 1)[:2 * L + 1, :2 * L + 1]; return float(np.clip(win, 0, None).sum()), float(np.sqrt(np.mean(r[m] ** 2)))

def run(group, seed, outdir, n_anneal=300, n_sample=600, T0=30.0, views=None, init="anchors"):
    import mc_gpu
    os.makedirs(outdir, exist_ok=True); logf = open(outdir + "/log.txt", "a")
    def log(msg): print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    mc_gpu.acquire(); rng = np.random.default_rng(seed); torch.manual_seed(seed)
    A = MG.anchors(); RL = MG.RootLine(A)
    names = views or [n for n in MV.list_views(group)]
    V = [MV.load_view(n) for n in names]; V = [v for v in V if "mask" in v]
    VS = MR.ViewSet(V, sigma_n=3.0, ll_scale=1.0)
    z = np.load(MG.OUT + "anchor_marks.npz"); M0 = (z["marks_refined"] if "marks_refined" in z.files else z["marks"]).copy()
    if "marks_refined" not in z.files: M0[:, 6] = 0.10; M0[:, 7] = 0.8
    M0[:, 0] = np.clip(M0[:, 0], LO[0] + 1e-3, RL.length + 0.5 - 1e-3); M0[:, 2] = np.clip(M0[:, 2], 2.01, 11.99); M0[:, 3] = np.clip(M0[:, 3], -79, 59)
    M0[:, 4] = np.clip(M0[:, 4], -19, 39); M0[:, 5] = np.clip(M0[:, 5], -49, 49); M0[:, 1] = np.clip(M0[:, 1], -0.79, 0.79)
    anchor = [True] * len(M0)
    if init == "empty": M0 = M0[:0]; anchor = []
    elif init.startswith("sweep:"):                                              # start from a spatial-SMC particle (highest weight)
        sw = json.load(open(init[6:])); k = int(np.argmax(sw["weights"])); extra = np.array(sw["particles"][k]).reshape(-1, NM)
        M0 = np.r_[M0, extra] if len(extra) else M0; anchor = anchor + [False] * len(extra)
        log(f"   init from sweep {init[6:]} particle {k} (weight {sw['weights'][k]:.3f}): +{len(extra)} lashes")
    t0 = time.time(); S = State(RL, VS, list(M0), anchor, rng, T0=T0)
    log(f"== {group} seed {seed} {time.ctime()}: {len(V)} views, {len(M0)} initial lashes ({sum(anchor)} anchors), ll {S.ll:.1f}, rebuild {time.time() - t0:.1f}s")
    # composite-likelihood calibration: sigma_n = residual rms and ll_scale = 1 / correlation area, from the anchors-only fit
    iv = names.index("f531") if "f531" in names else 0; ca, rms = residual_corr_area(VS, iv); VS.sigma_n = max(2.0, rms); VS.ll_scale = 1.0 / max(ca, 1.0); S.ll = VS.total_ll()
    log(f"   calibration on {names[iv]}: residual rms {rms:.2f} grey, correlation area {ca:.1f} half px -> sigma_n {VS.sigma_n:.2f}, ll_scale {VS.ll_scale:.4f}")
    if any(n.startswith("C1_") for n in names) and os.path.exists(MG.OUT + "closure_births.json"):
        S.cl_s = np.array([b["s"] for b in json.load(open(MG.OUT + "closure_births.json"))["births"]]); S.mix = (0.3, 0.5, 0.2)
        log(f"   closure birth component: {len(S.cl_s)} closed-stack lash roots, mixture (uniform, residual, closure) = {S.mix}")
    S.refresh_r(); trace = []; saved = []; n_total = n_anneal + n_sample
    for sw in range(n_total):
        S.T = max(1.0, T0 * (1.0 / T0) ** (sw / max(1, n_anneal - 1))) if sw < n_anneal else 1.0
        peak = mc_gpu.guard(f"sweep {sw}", log=log); nm = max(60, len(S.M)); ts = time.time()
        for _ in range(nm): S.step_one()
        S.hyper()
        if sw % 2 == 1 and os.environ.get("MC_OPTICS", "1") == "1": optics_move(S, VS, RL, rng)
        if sw < n_anneal and sw % 10 == 9:                                        # adapt local steps (burn-in only) and refresh r(s)
            for gi in range(len(GROUPS)):
                k = f"local{gi}"; a = S.acc.get(k, 0) / max(1, S.tries.get(k, 0)); S.step[gi] *= math.exp(np.clip(a - 0.3, -0.5, 0.5))
            S.refresh_r()
        if sw % 50 == 49: VS.rebuild(RL, T64(np.array(S.M))); ll_new = VS.total_ll(); drift = ll_new - S.ll; S.ll = ll_new
        else: drift = 0.0
        c = S.counts(); ty = np.bincount(np.round(np.array(S.M)[:, 11]).astype(int), minlength=len(PI_TYPE)).tolist() if S.M else [0] * len(PI_TYPE)
        trace.append(dict(sweep=sw, T=S.T, ll=S.ll, n=len(S.M), third=c, types=ty, focus=MG.FOCUS, aperture=MG.APER,
                          mean_lash_depth_mm=float(np.mean(lash_depths(RL, S.M))) if S.M else float("nan"), peak_vram_mib_prev_round=round(peak, 1), lam=S.lam.tolist(), mu={k: (np.round(v, 3).tolist() if np.ndim(v) else round(float(v), 4)) for k, v in S.mu.items()}))
        if sw >= n_anneal and (sw - n_anneal) % 5 == 0: saved.append(dict(sweep=sw, marks=np.array(S.M).tolist(), anchor=list(S.anchor), ll=S.ll))
        if sw % 10 == 0 or sw == n_total - 1:
            acc = {k: f"{S.acc.get(k, 0)}/{S.tries.get(k, 0)}" for k in sorted(S.tries)}
            log(f"sweep {sw} T {S.T:.2f} ll {S.ll:.1f} n {len(S.M)} thirds {c} lam {np.round(S.lam, 2).tolist()} muL {np.round(S.mu['L'], 2).tolist()} focus {MG.FOCUS:.2f} aper {MG.APER:.2f} drift {drift:.2f} ({time.time() - ts:.1f}s/sweep) peakVRAM(prev round) {peak:.0f} MiB acc {acc}")
            json.dump(dict(group=group, seed=seed, views=names, sigma_n=VS.sigma_n, ll_scale=VS.ll_scale, corr_area=ca, trace=trace), open(outdir + "/trace.json", "w"))
            json.dump(dict(samples=saved, root_length=RL.length, third_bounds=RL.third_bounds, third_len=RL.third_len), open(outdir + "/samples.json", "w"))
    post = [t for t in trace if t["sweep"] >= n_anneal]
    summ = {}
    for k, nm in enumerate(("temporal", "central", "nasal")):
        x = np.array([t["third"][k] for t in post]); summ[nm] = dict(median=float(np.median(x)), ci90=np.percentile(x, [5, 95]).tolist(), ess=ess(x))
    x = np.array([sum(t["third"]) for t in post]); summ["total_in_frame"] = dict(median=float(np.median(x)), ci90=np.percentile(x, [5, 95]).tolist(), ess=ess(x))
    log("POSTERIOR counts: " + json.dumps(summ))
    json.dump(summ, open(outdir + "/summary.json", "w"), indent=1)

if __name__ == "__main__":
    g, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    na = int(sys.argv[4]) if len(sys.argv) > 4 else 300; ns = int(sys.argv[5]) if len(sys.argv) > 5 else 600
    vv = os.environ.get("MC_VIEWS"); run(g, seed, out, na, ns, init=os.environ.get("MC_INIT", "anchors"), views=vv.split(",") if vv else None)
