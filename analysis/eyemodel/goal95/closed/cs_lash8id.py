"""Relative height of arc A and lash 8 (= line 12) from low + high lid. Identity of lash 8 at high lid (h74 at 42966): source 'Valentin, by eye' (followed through 56292-56295; line confirmed by the centreline track), NOT an automatic link.
Paired bootstrap (same draws) with (CAND=1) and without (CAND=0) this identity. usage: CAND=0|1 python cs_lash8id.py [n]"""
import os, sys; NDR = int(sys.argv[1]) if len(sys.argv) > 1 else 16; sys.argv = ["x", "none"]
from cs_joint import *; import cs_joint as J_
CD = os.environ.get("CAND", "0"); rg = np.random.default_rng(11); Q0 = Q.clone(); A_, E_ = LI_["A"], LI_["L12"]; R = []; ALLO = [(o[0], o[1]) for o in OBS]; keys = sorted({k for k in ALLO if k != ("L12", 42966)}) + [("L12", 42966)]; print("CAND", CD, "views of lash 8:", [f for l, f in ALLO if l == "L12"], "curves", len(OBS)); FALL = sorted({f for _, f in keys})
tt_ = torch.linspace(0, 1, NC_); prof = lambda h, i: torch.einsum("nc,c->n", BZ, h[i])
for k in range(NDR):
    dr = {q: (rg.normal(0, 1, 2), rg.normal(0, .7, 2)) for q in keys}; kp = {f: f == 42957 or rg.random() > .3 for f in FALL}; slip = float(rg.choice([1., 3.])); tg = list(TOG)[k % 4]; hs = float(rg.uniform(1.5, 7))
    kp[42966] = True; first = k == 0; t = torch.linspace(-1, 1, NQ)[:, None]
    if first: slip, tg, hs = 3., "all", 3.; kp = {f: True for f in FALL}
    J_.Q = Q0.clone() if first else Q0 + torch.stack([T32(dr[o][0])[None] + t * T32(dr[o][1])[None] for o in ALLO])
    r = J_.fit(0, slip, hs=hs, use=torch.tensor([kp[o[1]] for o in ALLO]), LINE=TOG[tg][0], SKIN=TOG[tg][1]); a, e = prof(r["h"], A_), prof(r["h"], E_)
    d = r["d"][ALLO.index(("L12", 42966))].median().item() if ("L12", 42966) in ALLO else float("nan")
    R.append(dict(terms=tg, slip=slip, start=hs, first=first, A=a.numpy(), L12=e.numpy(), loss=r["loss"], px8high=d, X=r["X"].numpy(), pxall=float(r["d"].median()))); print(k, tg, "slip", slip, "start %.1f" % hs, "A mid/tip %.1f %.1f | lash 8 mid/tip %.1f %.1f | A-8 mid/tip %.1f %.1f | px lash 8 high %.1f all %.1f" % (a[10], a[-1], e[10], e[-1], a[10] - e[10], a[-1] - e[-1], d, R[-1]["pxall"]), flush=True)
    pickle.dump(R, open(O + f"lash8id_cand{CD}" + ("_tie" if os.environ.get("TIE") == "1" else "") + ".pkl", "wb"))
q = lambda v: "%.1f (%.1f to %.1f)" % tuple(np.percentile(v, [50, 5, 95])); B = R[1:]
if B: print("CAND", CD, "SUMMARY median (5-95 %) mm: A tip", q([b["A"][-1] for b in B]), "| 8 tip", q([b["L12"][-1] for b in B]), "| A-8 tip", q([b["A"][-1] - b["L12"][-1] for b in B]), "| A-8 mid", q([b["A"][10] - b["L12"][10] for b in B]), "| corr of A-8 tip with start", round(float(np.corrcoef([b["start"] for b in B], [b["A"][-1] - b["L12"][-1] for b in B])[0, 1]), 2))
