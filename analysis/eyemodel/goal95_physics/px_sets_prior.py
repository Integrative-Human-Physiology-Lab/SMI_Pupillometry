"""companion of closing_3d_sets.json: curves drawn evenly over tip height (6 bins x 10), NOT weighted by the fit between moments; same fields. Also: where the preference for tall lashes comes from."""
import warnings; warnings.filterwarnings("ignore")
from px_sets import *
Z = np.load(DAT + "sets.npz"); J0 = json.load(open(OUT + "closing_3d_sets.json")); LT = {k: np.array(v) for k, v in J0["lights"].items()}; J = {k: v for k, v in J0.items() if k != "lashes"}; J["weighting"] = "none: 10 curves per 1.5 mm bin of tip height"; J["lashes"] = {}; rg = np.random.default_rng(3); mom = {f: m for m, f in FR}
for l in LN:
    X, r, Q, par, C2, fr = (Z[f"{l}_{k}"] for k in ("X", "r", "Q", "par", "chi", "f")); he = par[:, 5]; ms = np.array([mom[int(f)] for f in fr]); print(l, "misfit by tip height bin (0.3-2, 2-4, 4-6, 6-8, 8-9.5 mm):", {m: [round(float(np.median(C2[(he >= a) & (he < b)][:, ms == m])), 2) for a, b in ((.3, 2), (2, 4), (4, 6), (6, 8), (8, 9.5))] for m in np.unique(ms)})
    pick = np.concatenate([rg.permutation(np.where((he >= a) & (he < a + 1.55))[0])[:10] for a in np.arange(.3, 9.3, 1.5)]); q = dict(curve_end_height_mm=he[pick].round(2).tolist(), curve_length_mm=par[pick, 6].round(2).tolist(), curves_mm=X[pick].round(3).tolist(), root_mm=r[pick].round(3).tolist(), shadows={}); J["lashes"][l] = q
    for ln, L in LT.items():
        q["shadows"][ln] = {}
        for j, f in enumerate(fr):
            B = []
            for i in pick: Tg = TG[mom[int(f)]]; Y = place(X[i], r[i], Q[i, j], Tg); d = unit(Y - L); D = sph(np.broadcast_to(L, Y.shape), d, Tg, SCL_R)[0]; p = proj(L + D[:, None] * d) + [235, 0]; p[~np.isfinite(D)] = np.nan; B.append([None if not np.isfinite(v).all() else np.round(v, 1).tolist() for v in p])
            q["shadows"][ln][str(int(f))] = dict(curves=B)
json.dump(J, open(OUT + "closing_3d_sets_unweighted.json", "w"))
