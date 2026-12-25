"""Valentin's hole K2-K3 (50017) -> bright patch (50045): what removes the ~45 px height error? free curved height (3 numbers), light moved up, eye centre / radius, carrying error."""
import os, sys, io, contextlib, numpy as np
D = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/phone_map/"; os.chdir(D); src = open("hole2.py").read().split("sh=lambda")[0]; b = io.StringIO()
exec(src); from scipy.optimize import least_squares
u = (H2[:, 1] - H2[:, 1].min()) / np.ptp(H2[:, 1]); perm = [np.roll(P[::d], r, 0) for d in (1, -1) for r in range(6)]
def fitc(L, hole=H2, patch=P, n=3, matched=True):
    best = (1e9,)
    for q in ([patch] if matched else perm):
        for s in ((1, 3, 0), (3, 3, 0), (2, 6, 0), (6, 6, 0)):
            f = lambda p: np.nan_to_num(cast(L, lift(hole, np.clip(p[0] + (p[1] - p[0]) * u + (4 * p[2] * u * (1 - u) if n > 2 else 0), .05, 11))) - q, nan=200.).ravel() / np.sqrt(6)
            r = least_squares(f, s, bounds=([.1, .1, -4], [10, 10, 4]), diff_step=1e-3); e = float(np.sqrt(2 * r.cost)); c = cast(L, lift(hole, np.clip(r.x[0] + (r.x[1] - r.x[0]) * u + 4 * r.x[2] * u * (1 - u) * (n > 2), .05, 11)))
            if e < best[0]: best = (e, r.x.round(1).tolist(), (c - q).mean(0).round(0).tolist())
    return best
print("rms px, heights top/tip/bow mm, mean left-over (x, y)")
for l, L in LT.items():
    if l != "LED_T": print(l, "straight", fitc(L, n=2), "| curved", fitc(L), "| any corner matching", fitc(L, matched=False))
L0 = LT["LED_N_near"]; c = lift(H2.mean(0)[None], [3.])[0]
for l in ("LED_N_near", "LED_N_far", "other_unit_N"):
    R = [(fitc(LT[l] + [0, d, 0]), d) for d in range(-6, 31, 2)]; k = min(R, key=lambda t: t[0][0]); v = LT[l] + [0, k[1], 0] - c; print(l, "moved up by", k[1], "mm (elevation seen from the lash %.0f deg):" % np.degrees(np.arcsin(v[1] / np.linalg.norm(v))), k[0], "| rms by shift", {d: round(r[0], 1) for r, d in R if d % 4 == 0})
print("free direction, best:", sorted(((round(fitc(dirv(a, e))[0], 1), a, e, fitc(dirv(a, e))[1]) for a in range(20, 91, 10) for e in range(-10, 61, 10)), key=lambda t: t[0])[:6])
for dy in (0, 15, 30, 45): print("hole carried", dy, "px lower than assumed:", fitc(L0, H2 + [0, dy])[:2])
