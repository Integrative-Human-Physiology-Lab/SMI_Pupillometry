"""Candidate link lash 8 (L12) = h74 at 42966. (1) blind: where do fits that never saw it put L12, relative to h74 and to all other high lines; (2) with CAND=1: cost and heights. usage: [CAND=1] cs_cand.py"""
from cs_joint import *
i8, a8 = LI_["L12"], LI_["A"]; hi = [(k, l) for k, l in enumerate(J["lines"]) if "clip3_high" in l["views"] and l["views"]["clip3_high"].get("xy")]; h74 = [k for k, l in hi if l.get("candidate_identity")][0]
def where(X, ps):
    Y = X[i8] @ RmB(ps)[FI[42966]].T + ps[FI[42966], 3:]; u, v, _ = proj(Y); p = torch.stack([u, v], 1).numpy(); d = {}
    for k, l in hi: q = np.array([z[:2] for z in l["views"]["clip3_high"]["xy"]], float) - [235, 0]; d[k] = float(np.median(np.linalg.norm(q[:, None] - p[None], axis=2).min(1)))
    return d
if os.environ.get("CAND") != "1":
    for t in TOG: r = torch.load(O + f"soft_{t}_3.0.pt"); d = where(r["X"], r["ps"]); o = sorted(d, key=d.get); print("BLIND", t, "h74 at %.1f px, rank %d of %d; nearest line index %d at %.1f px" % (d[h74], o.index(h74) + 1, len(o), o[0], d[o[0]]), "tip lash 8 %.1f" % r["h"][i8, 3], flush=True)
for t in ("lashes", "all"):
    pr = {}; 
    for a in (2.5, 3.5, 4.5, 6.): r = fit(0, 3., atip=a, hs=a, LINE=TOG[t][0], SKIN=TOG[t][1]); pr[a] = round(r["tot"], 1)
    F_ = [fit(0, 3., hs=h, LINE=TOG[t][0], SKIN=TOG[t][1]) for h in (1.5, 4., 6.)]; m = torch.tensor([o[0] == "L12" for o in OBS]); print("CAND", os.environ.get("CAND", "0"), t, "A-tip profile", pr, "| free by start: total", [round(r["tot"], 1) for r in F_], "tip A", [round(float(r["h"][a8, 3]), 1) for r in F_], "tip lash 8", [round(float(r["h"][i8, 3]), 1) for r in F_], "| lash 8 px per view", [[(o[1], round(float(r["d"][k].median()), 1)) for k, o in enumerate(OBS) if o[0] == "L12"] for r in F_[:1]], "h74 px", [round(where(r["X"], r["ps"])[h74], 1) for r in F_], flush=True)
