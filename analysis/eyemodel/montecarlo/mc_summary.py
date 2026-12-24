"""Tables for RESULTS.md from the run outputs (CPU). usage: mc_summary.py RUN_DIR [RUN_DIR ...] -> prints markdown, writes summary_all.json"""
import sys, os, json, math, numpy as np
import mc_geom as MG, mc_rjmcmc as RJ
from mc_rjmcmc import ess
RL = MG.RootLine(MG.anchors()); L3 = np.array(RL.third_len); L3e = L3 + np.array([1.0, 0.0, 0.5])
rng = np.random.default_rng(0)

def prior_counts(n=200000):
    """prior predictive of the count per third (anchors are 'given' lashes, not extra): Poisson(lambda_k len_k), lambda_k ~ Gamma"""
    out = []
    for k in range(3):
        lam = rng.gamma(RJ.A_DENS, RJ.M_DENS[k] / RJ.A_DENS, n); c = rng.poisson(lam * L3[k]); out.append(np.percentile(c, [5, 50, 95]))
    return np.array(out)

def iv(x): return np.percentile(x, [5, 50, 95])

def summarize(run):
    tr = json.load(open(run + "/trace.json")); T = tr["trace"]; post = [t for t in T if t["T"] == 1.0 and t["sweep"] >= len(T) - sum(1 for t in T if t["T"] == 1.0)]
    n_anneal = len(T) - len(post); out = dict(run=os.path.basename(run), group=tr["group"], views=len(tr["views"]), sigma_n=tr["sigma_n"], ll_scale=tr["ll_scale"], n_sweeps=len(T), n_sample=len(post))
    rows = []
    for t in T[::10] + [T[-1]]:
        rows.append(dict(sweep=t["sweep"], T=round(t["T"], 2), ll=round(t["ll"], 1), n=t["n"], thirds=t["third"], lam=np.round(t["lam"], 2).tolist(), types=t.get("types")))
    out["rounds"] = rows
    C = np.array([t["third"] for t in post]); out["counts"] = {nm: dict(ci90=iv(C[:, k]).tolist(), ess=ess(C[:, k])) for k, nm in enumerate(("temporal", "central", "nasal"))}
    out["counts"]["total"] = dict(ci90=iv(C.sum(1)).tolist(), ess=ess(C.sum(1)))
    lam = np.array([t["lam"] for t in post]); out["lambda_per_mm"] = {nm: dict(ci90=iv(lam[:, k]).tolist(), ess=ess(lam[:, k])) for k, nm in enumerate(("temporal", "central", "nasal"))}
    # population hyper-means
    hm = {}
    for key in ("L", "th", "psi"):
        x = np.array([t["mu"][key] for t in post]); hm[key] = [dict(ci90=iv(x[:, k]).tolist(), ess=ess(x[:, k])) for k in range(3)]
    for key in ("k", "dr", "w", "rho"):
        x = np.array([t["mu"][key] for t in post]); hm[key] = dict(ci90=iv(x).tolist(), ess=ess(x))
    out["hyper"] = hm
    ty = np.array([t["types"] for t in post]) if "types" in post[0] else None
    if ty is not None: out["types_mean_per_sample"] = dict(zip(RJ.TYPES, np.round(ty.mean(0), 2).tolist()))
    # per-lash existence: 0.2 mm root bins, probability that a non-anchor lash is rooted there
    sm = json.load(open(run + "/samples.json"))["samples"]; bins = np.arange(-1, RL.length + 0.51, 0.2); P = np.zeros(len(bins) - 1)
    for s in sm:
        M = np.array(s["marks"]); an = np.array(s["anchor"]); x = M[~an, 0]; h, _ = np.histogram(x, bins); P += h > 0
    out["existence_bins"] = dict(edges=bins.tolist(), p=(P / max(1, len(sm))).tolist())
    out["n_lashes_p_ge_0.5"] = int((P / max(1, len(sm)) >= 0.5).sum()); out["n_lashes_p_ge_0.9"] = int((P / max(1, len(sm)) >= 0.9).sum())
    # held-out
    if os.path.exists(run + "/heldout.json"):
        H = json.load(open(run + "/heldout.json")); ho = {}
        reo = {k: v for k, v in H.items() if not k.startswith("C")}
        for lo, hi, nm in ((0, 1, "<1"), (1, 3.5, "1-3.5"), (3.5, 99, ">=3.5")):
            sel = [v for v in reo.values() if lo <= v["speed"] < hi]
            ho[nm] = dict(n=len(sel), **{p: float(np.mean([v[p] for v in sel])) for p in ("POST", "DET", "BG", "K4")} if sel else {})
            if sel: ho[nm]["POST_beats_K4"] = int(sum(v["POST"] > v["K4"] for v in sel)); ho[nm]["POST_beats_DET"] = int(sum(v["POST"] > v["DET"] for v in sel))
        cl = [v for k, v in H.items() if k.startswith("C")]
        if cl: ho["other_group_closure_views"] = dict(n=len(cl), **{p: float(np.mean([v[p] for v in cl])) for p in ("POST", "DET", "BG")}, POST_beats_DET=int(sum(v["POST"] > v["DET"] for v in cl)))
        out["heldout"] = ho
    return out

if __name__ == "__main__":
    pc = prior_counts(); allr = dict(prior_counts_ci90=dict(zip(("temporal", "central", "nasal"), pc.tolist())), third_len_mm=L3.tolist(),
                                    prior_lambda_ci90=[np.percentile(rng.gamma(RJ.A_DENS, m / RJ.A_DENS, 100000), [5, 50, 95]).tolist() for m in RJ.M_DENS],
                                    prior_hyper=dict(L=[RJ.HYP["L"][0] - 1.645 * RJ.HYP["L"][1], RJ.HYP["L"][0] + 1.645 * RJ.HYP["L"][1]], th=[RJ.HYP["th"][0] - 1.645 * RJ.HYP["th"][1], RJ.HYP["th"][0] + 1.645 * RJ.HYP["th"][1]],
                                                     psi_halfwidth=1.645 * RJ.HYP["psi"][1], k=[RJ.HYP["k"][0] - 1.645 * RJ.HYP["k"][1], RJ.HYP["k"][0] + 1.645 * RJ.HYP["k"][1]]), runs={})
    for r in sys.argv[1:]:
        if os.path.exists(r + "/trace.json"): allr["runs"][os.path.basename(r)] = summarize(r)
    json.dump(allr, open(MG.OUT + "summary_all.json", "w"), indent=1)
    print(json.dumps(allr, indent=1)[:12000])
