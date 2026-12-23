"""[L13] Sec. 5 strand-based refinement (adapted, substitution S5 in hair.py) applied as a POST-STEP to the final lashes of each
method (detector v2-clip baseline, chai2012, luo2013): every lash vertex (every 4 px) moves along its 2D normal to minimise
  a_orient sum_V e_orient(V)   (Eq. 4, 5; V = the 18 block stacks, O_V = luo2013 orientation map of stack V (3-pass refined,
                                 low confidence filled by the diffused field), sampled at the vertex mapped into stack V by the
                                 detector's flow U_to)
+ a_strand D^2 curv^2         (Eq. 8, 9), a_orient 2e-2, a_strand 1e-4 (Sec. 6), D = 1500 px, Levenberg-Marquardt.
Then the detector's persistence test (d5_classify.persistence: >= 50 % of points within 4 px of a parallel strand of stack k)
is re-run on the refined lashes against the SAME per-stack strands. Writes hair/xview_<tag>.json. (repo .venv; my code only)"""
import os, sys, json, pickle, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import hair as H, d5_classify as D5
from d4b_trace import samp
from scipy.optimize import least_squares
def ori_main(R_ori):
    """per stack: (Ox, Oy, U) - orientation unit vectors in the stack's own geometry + its flow to main"""
    out = []
    for nm in H.blocks():
        r = pickle.load(open(f"{H.OUT}/_cache/luo2013_{nm}.pkl", "rb")); det = pickle.load(open(f"{H.CACHE}/d5_det_{nm}_v2.pkl", "rb"))
        out.append((np.nan_to_num(r["ori"][0].astype(np.float32)), np.nan_to_num(r["ori"][1].astype(np.float32)), np.nan_to_num(det["U"].astype(np.float32)), nm))
    return out
def refine(P0, maps, a_orient=2e-2, a_strand=1e-4, D=1500.0, T_orient=0.5, step=4):
    P = P0[::step].copy()
    if len(P) < 4: return P0, np.nan, np.nan, 0.0
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; Nn = np.c_[-T[:, 1], T[:, 0]]
    def resid(o):
        Q = P + o[:, None] * Nn; seg = np.diff(Q, axis=0); L = np.linalg.norm(seg, axis=1) + 1e-9; mid = 0.5 * (Q[1:] + Q[:-1]); r = []
        for Ox, Oy, U, nm in maps:
            mb = D5.to_block(mid, U); ox = samp(Ox, mb[:, 0], mb[:, 1]); oy = samp(Oy, mb[:, 0], mb[:, 1]); on = np.hypot(ox, oy) + 1e-9
            c = (seg[:, 0] * ox + seg[:, 1] * oy) / (L * on); r.append(np.sqrt(a_orient * np.minimum(1 - c ** 2, T_orient)))     # Eq. (4)
        lp, lm = L[1:], L[:-1]; cv = 2 * np.linalg.norm(seg[1:] / lp[:, None] - seg[:-1] / lm[:, None], axis=1) / (lp + lm)   # Eq. (9)
        return np.nan_to_num(np.r_[np.concatenate(r), np.sqrt(a_strand) * D * cv], nan=np.sqrt(a_orient * T_orient))
    nv = len(maps) * (len(P) - 1); r0 = resid(np.zeros(len(P))); sol = least_squares(resid, np.zeros(len(P)), method="lm", max_nfev=300)
    Q = P + sol.x[:, None] * Nn; return H.resample(Q), float(np.mean(r0[:nv] ** 2) / a_orient), float(np.mean(sol.fun[:nv] ** 2) / a_orient), float(np.median(np.abs(sol.x)))
def main(tag):
    d = pickle.load(open(f"{H.OUT}/_cache/final_{tag}.pkl", "rb")); maps = ori_main(None)
    R = H.detector_blocks() if tag == "detector_v2_clip" else H.run_blocks(tag)
    good = [nm for nm in R if R[nm]["ncc_to_main"] >= 0.6]; others = {nm: R[nm] for nm in good if nm != D5.MAIN}
    lash = [s for s, c in zip(d["reps"], d["cls"]) if c == "lash"]; ref = []; E0 = []; E1 = []; sh = []
    for s in lash:
        Q, e0, e1, m = refine(s["P"], maps); s2 = dict(s); s2["P"] = Q; ref.append(s2); E0.append(e0); E1.append(e1); sh.append(m)
    p0 = D5.persistence(lash, others); p1 = D5.persistence(ref, others)
    f0 = [np.mean(list(p[0].values())) for p in p0]; f1 = [np.mean(list(p[0].values())) for p in p1]; g0 = [np.mean(list(p[1].values())) for p in p0]; g1 = [np.mean(list(p[1].values())) for p in p1]
    res = dict(tag=tag, n_lashes=len(lash), E_orient_before=float(np.nanmean(E0)), E_orient_after=float(np.nanmean(E1)), shift_px_median=float(np.nanmedian(sh)),
               found_again_before=float(np.mean(f0)), found_again_after=float(np.mean(f1)), ridge_again_before=float(np.mean(g0)), ridge_again_after=float(np.mean(g1)))
    json.dump(res, open(f"{H.OUT}/xview_{tag}.json", "w"), indent=1); pickle.dump(ref, open(f"{H.OUT}/_cache/xview_{tag}.pkl", "wb")); print(json.dumps(res), flush=True)
if __name__ == "__main__":
    for t in sys.argv[1:]: main(t)
