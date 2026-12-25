"""Slide of windows on the dark patches in the lid-registered maps (px_slide) -> motion laws, held-out px error, and the free light fit."""
from px_common import *
import px_mctest as MT, json
from scipy.optimize import least_squares
z = np.load(DAT + "slide_nasal.npz"); M, bins, PB, EB, N, X, Y = (z[k] for k in ("M", "bins", "PB", "EB", "N", "x", "y")); x0, y0 = X[0, 0], Y[0, 0]; ib = int(np.argmin(np.abs(bins)))
WIN = {"patch tip": (970, 1090, 385, 475), "patch right edge": (1040, 1130, 355, 440), "patch left edge": (935, 1010, 335, 430), "patch streaks": (965, 1085, 330, 410), "2nd group": (1125, 1225, 470, 590), "limbus (eye)": (870, 930, 420, 560)}
def lg(a): return -np.log(np.clip(a, 0.1, 3))
T0 = np.nanmean([lg(M[0, ib]), lg(M[1, ib])], 0)
def samp(a, x, y): return cv2.remap(a.astype(np.float32), ((x - x0) / 2).astype(np.float32), ((y - y0) / 2).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan)
def shift(win, B):
    gx, gy = np.meshgrid(np.arange(win[0], win[1], 2.), np.arange(win[2], win[3], 2.)); t = samp(T0, gx, gy); best = (-1, 0, 0); L_ = lg(B)
    def sc(dx, dy):
        v = samp(L_, gx + dx, gy + dy); k = np.isfinite(v) & np.isfinite(t)
        if k.mean() < 0.7: return -1
        a, b = v[k] - v[k].mean(), t[k] - t[k].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
    for dx in range(-32, 33, 4):
        for dy in range(-60, 61, 4): c = sc(dx, dy); best = max(best, (c, dx, dy))
    for st in (2, 1, .5):
        c, dx, dy = best; best = max((sc(dx + i * st, dy + j * st), dx + i * st, dy + j * st) for i in (-1, 0, 1) for j in (-1, 0, 1))
    return best
def law(c, s, hyp, pose, eye, L=None):
    """slide (px) in the lid-registered map of a pattern at f531 px c for a caster s mm away under hyp"""
    c = np.array([c], float); q = MT.track(c, s, hyp, pose, eye, L); p = c.copy()
    for _ in range(12):
        f = lambda v: MT.track(v, 0.01, "direct", pose, eye); e = q - f(p); J = np.stack([(f(p + [h, 0] if k == 0 else p + [0, h]) - f(p))[0] / h for k, h in ((0, 1.), (1, 1.))], -1); p = p + np.linalg.solve(J, e[0])[None]
    return (p - c)[0]
D = {}
for nm, w in WIN.items():
    D[nm] = dict(c=((w[0] + w[1]) / 2, (w[2] + w[3]) / 2), S=np.array([[shift(w, M[s, b]) if N[s, b] >= 10 else (np.nan,) * 3 for b in range(len(bins))] for s in (0, 1)]))
    print(nm, "\n   a      ", bins, "\n   dx T/H ", D[nm]["S"][0, :, 1], D[nm]["S"][1, :, 1], "\n   dy T/H ", D[nm]["S"][0, :, 2], D[nm]["S"][1, :, 2], "\n   ncc    ", D[nm]["S"][:, :, 0].round(2).tolist())
def obs(nm, s): S = D[nm]["S"][s]; k = np.isfinite(S[:, 0]) & (S[:, 0] > 0.75); return np.where(k)[0], S[k, 1:]
def ref(nm, s, f): return np.array([f(PB[s, b], EB[s, b]) for b in range(len(bins))]) - 0.5 * (f(PB[0, ib], EB[0, ib]) + f(PB[1, ib], EB[1, ib]))
SG = np.array([0.01, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8]); HY = ("direct", "Nnear", "Nfar", "wrong_centre", "wrong_nasal_up", "wrong_nasal_down"); res = {}
print("\nHELD-OUT median 2D error px (s from TRAIN):")
for nm in WIN:
    r = {}; kt, ot = obs(nm, 0); kh, oh = obs(nm, 1)
    if len(kt) < 5 or len(kh) < 5: print(nm, "too few bins"); continue
    r["lid-surface"] = (0, float(np.median(np.linalg.norm(oh, axis=1)))); e = ref(nm, 1, lambda p, q: law(D[nm]["c"], 0, "eye", p, q)); r["eye"] = (0, float(np.median(np.linalg.norm(e[kh] - oh, axis=1))))
    for h in HY:
        E = []
        for s in SG:
            try: E.append((np.median(np.linalg.norm(ref(nm, 0, lambda p, q: law(D[nm]["c"], s, h, p, q))[kt] - ot, axis=1)), s))
            except Exception: E.append((np.nan, s))
        E = [q for q in E if np.isfinite(q[0])]
        if not E: r[h] = None; continue
        s = min(E)[1]; P = ref(nm, 1, lambda p, q: law(D[nm]["c"], s, h, p, q))[kh]; r[h] = (float(s), float(np.median(np.linalg.norm(P - oh, axis=1))), float(np.median(np.abs(P - oh)[:, 0])), float(np.median(np.abs(P - oh)[:, 1])))
    res[nm] = r; print("  %-17s" % nm, {k: None if v is None else tuple(np.round(v, 1).tolist()) for k, v in r.items()})
# ------------------------------------------------- free light, shared by the patch windows (each its own s), TRAIN then HELD-OUT
US = [w for w in ("patch tip", "patch right edge", "patch left edge", "2nd group") if len(obs(w, 0)[0]) >= 5]
def Lp(az, el, r): a, e = np.radians(az), np.radians(el); return r * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
def cost(L, s=0, S_=None):
    tot, out = 0, []
    for w in US:
        k, o = obs(w, s); b = []
        for v in (SG[1:11] if S_ is None else [S_[US.index(w)]]):
            try: P = ref(w, s, lambda p, q: law(D[w]["c"], v, "Nnear", p, q, L))[k]; e = np.sqrt(((P - o) ** 2).sum(1)); b.append((float(np.mean(np.minimum(e, 25))) if np.isfinite(e).all() else 25.0, v))
            except Exception: b.append((25.0, v))
        m = min(b); tot += m[0]; out.append(m[1])
    return tot / len(US), out
G = [(cost(Lp(az, el, r)), az, el, r) for r in (36, 90) for az in range(-20, 81, 10) for el in range(-30, 41, 10)]
G.sort(key=lambda g: g[0][0]); print("\nFREE LIGHT, windows", US, "TRAIN mean error px (best 8):"); [print("   az %3d el %3d r %2d: train %.2f held %.2f  s %s" % (*g[1:], g[0][0], cost(Lp(*g[1:]), 1, g[0][1])[0], g[0][1])) for g in G[:8]]
for nm, L in LED.items(): c, s = cost(L); print("   LED %-6s train %.2f held %.2f s %s" % (nm, c, cost(L, 1, s)[0], s))
np.savez(DAT + "freelight.npz", G=np.array([(g[0][0], *g[1:]) for g in G])); json.dump(res, open(OUT + "step4_slide_nasal.json", "w"), indent=1)
