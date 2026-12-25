"""SETS OF 3D LASHES from the closing-lid frames, NO SHADOW USED (Valentin's idea #73), and where each candidate light would put their shadows.
Lash = traced image curve at 50009 (smoothed to a quadratic) lifted to one smooth quadratic height profile from the root on. Prior: tip height uniform 0.3-9.5 mm; root 0-90 px further back, on the lid
shell (1.36 +- 0.3 mm above the eye); total length < 11 mm (no lower limit: it is given per curve); total turn < 90 deg. Every usable tracked frame then gets its own pose: root shift along the
shell (2, free) + rotation about the root (3, sd 12 deg). Data: in the same moment the 14 tracked points (the tracker allows only shift + rotation in the image, so foreshortening cannot be
seen there); in other moments only distance to the re-traced curve (its ends do not correspond), and for K1 also its visible tip. sd 3 px; frames of one moment count as 2 independent.
-> closing_3d_sets.json (raw px = picture + 235), data/sets.npz"""
import warnings; warnings.filterwarnings("ignore")
from px_partly import *
from scipy.optimize import least_squares
import sys, time
TR = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/phone_map/tracks.json")); LN = ["K1", "K2", "K3", "N4", "N5"]; USE = dict(b=(49996, 50016), b2=(50036, 50049), d=(42613, 42619), e=(42951, 42957)); REF = 50009; TG = dict(b=T[50009], b2=T[50041], d=T[42616], e=T[42955]); K_ = 14; sv = np.linspace(0, 1, K_)
FR = [(m, int(f)) for m, (a, b) in USE.items() for f in sorted(TR[m], key=int) if a <= int(f) <= b]; im2 = lambda m, f, l: np.array(TR[m][str(f)][l]) - [235, 0]
def arc(X): return np.linalg.norm(np.diff(X, axis=-2), axis=-1).sum(-1)
def turn_(X): d = unit(np.diff(X, axis=0)); return np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1)).sum())
def lift(p, h, Tg): d = rays(p[:, 0], p[:, 1]); o = CAM.pos - Tg; b = (d * o).sum(-1); r = SCL_R + h; q = b * b - (o @ o) + r * r; return None if (q < 0).any() else CAM.pos + (-b - np.sqrt(q))[:, None] * d
def ext(p, n0, n1): return np.r_[p[:1] - unit(p[2] - p[0]) * n0, p, p[-1:] + unit(p[-1] - p[-3]) * n1]
def smooth(p): t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; t /= t[-1]; return np.stack([np.polyval(np.polyfit(t, p[:, k], 2), sv) for k in (0, 1)], 1)
def sample(l, n, rg):
    """end height uniform 0.3-9.5 mm (flat and tall equally likely before the limits), one smooth quadratic height profile from the root on; e = hidden part back to the root, px"""
    p = smooth(im2("b", REF, l)); LI = arc(p); out = []; tries = 0
    while len(out) < n and tries < 400000:
        tries += 1; e = rg.uniform(0, 90); hr = 1.36 + rg.normal(0, .3); he = rg.uniform(.3, 9.5); bow = rg.uniform(-3, 3); u0 = e / (e + LI); U = lambda u: hr + (he - hr) * u + 4 * bow * u * (1 - u); ue = np.linspace(0, u0, 5)[:-1]; h = U(u0 + (1 - u0) * sv); hx = np.r_[U(ue), h]
        if hx.min() < .05 or hx.max() > 10: continue
        t = unit(p[1] - p[0]); F = lift(np.r_[p[:1] - t * (e - ue / u0 * e if u0 > 0 else 0 * ue)[:, None], p], hx, TG["b"])
        if F is None: continue
        L = arc(F)
        if L < 11 and turn_(F) < 90: out.append((F[4:], F[0], np.r_[e, hr, bow, he, h[0], h[-1], L]))
    return out, tries
def place(X, r, q, Tg): R0 = np.linalg.norm(r - TG["b"]); u = r[:2] - TG["b"][:2] + q[3:5] * 3; z = -np.sqrt(max(R0 ** 2 - u @ u, 1e-3)); return (X - r) @ Ro.from_rotvec(q[:3] * .21).as_matrix().T + np.r_[u, z] + Tg
def pose(X, r, l, m, f, q0):
    t = im2(m, f, l); Tg = TG[m]
    if m == "b": g = lambda q: np.r_[((proj(place(X, r, q, Tg)) - t) / 3).ravel() / np.sqrt(K_ / 3), q[:3]]
    else: te = ext(t, 90, 90); g = lambda q: np.r_[dcurve(proj(place(X, r, q, Tg)), te) / 3 / np.sqrt(K_ / 3), (proj(place(X, r, q, Tg))[-1] - t[-1]) / 4 if l == "K1" else (proj(place(X, r, q, Tg)).mean(0) - t.mean(0)) / 40, q[:3]]
    o = least_squares(lambda q: np.nan_to_num(g(q), nan=50.), q0, max_nfev=12); return o.x, 2 * o.cost
if __name__ == "__main__":
    n = int(sys.argv[1]); rg = np.random.default_rng(1); LT = dict(PHY); LT.update({f"az{a}_el{e}": dirv(a, e, 60.) for a in (0, 20, 40, 60, 80) for e in (0, 10, 20, 30, 40, 60)}); J = dict(coordinates="raw full-frame px (picture x + 235); 3D: rig mm, goggle frame, at frame 50009", made="before any human shadow label was seen; no shadow used", frames=[f for _, f in FR], lights={k: np.round(v, 2).tolist() for k, v in LT.items()}, light_note="LED_* refit positions; other_unit_* = other goggle unit; azX_elY = free directions at 60 mm (az + nasal, el + up)", lashes={}, note=__doc__); t0 = time.time(); NZ = {}
    for l in LN:
        S, tries = sample(l, n, rg); fr = [(m, f) for m, f in FR if not (m == "e" and l == "K3")]; Q = np.zeros((len(S), len(fr), 5)); C2 = np.zeros((len(S), len(fr)))
        for i, (X, r, _) in enumerate(S):
            q = np.zeros(5); lm = None
            for j, (m, f) in enumerate(fr):
                if m != lm: d0 = im2(m, f, l)[:7].mean(0) - im2("b", REF, l)[:7].mean(0); q = np.r_[np.zeros(3), d0 * [CAM.rt[0], 1] / 57 / 3 * [1, -1] if False else ((lambda c: (lift(c + d0[None], np.array([1.4]), TG[m]) - lift(c, np.array([1.4]), TG["b"]))[0, :2] / 3)(proj(r[None])))]; lm = m
                q, C2[i, j] = pose(X, r, l, m, f, q); Q[i, j] = q
        ms = np.array([m for m, _ in fr]); chi = sum(2 * C2[:, ms == m].mean(1) for m in np.unique(ms)); w = np.exp(-.5 * (chi - chi.min())); w /= w.sum(); par = np.array([s[2] for s in S]); qt = lambda v, w_: np.interp([.05, .5, .95], np.cumsum(w_[np.argsort(v)]) - w_[np.argsort(v)] / 2, np.sort(v)); u = np.ones(len(S)) / len(S)
        print("%s accepted %d of %d tries, chi2 best %.1f median %.1f, effective samples %.0f, %.0fs" % (l, len(S), tries, chi.min(), np.median(chi), 1 / (w ** 2).sum(), time.time() - t0)); print("   height above the eye mm (5/50/95 %%): start prior %s -> motion %s | end prior %s -> motion %s | length %s -> %s" % tuple(qt(par[:, k], v).round(1) for k in (4, 5, 6) for v in (u, w)), "| rotation needed, deg (median by moment)", {m: float(np.degrees(np.linalg.norm(Q[:, ms == m, :3] * .21, axis=2)).mean(1)[np.argsort(-w)[:50]].mean().round(1)) for m in np.unique(ms)}, flush=True)
        pick = rg.choice(len(S), 60, p=w); L_ = dict(curve_end_height_mm=par[pick, 5].round(2).tolist(), curve_length_mm=par[pick, 6].round(2).tolist(), curves_mm=[np.round(S[i][0], 3).tolist() for i in pick], root_mm=[np.round(S[i][1], 3).tolist() for i in pick], height_mm=dict(start_prior=qt(par[:, 4], u).round(2).tolist(), start_motion=qt(par[:, 4], w).round(2).tolist(), end_prior=qt(par[:, 5], u).round(2).tolist(), end_motion=qt(par[:, 5], w).round(2).tolist()), shadows={}); NZ[l + "_X"] = np.array([s[0] for s in S]); NZ[l + "_r"] = np.array([s[1] for s in S]); NZ[l + "_Q"], NZ[l + "_w"], NZ[l + "_f"], NZ[l + "_par"], NZ[l + "_chi"] = Q, w, np.array([f for _, f in fr]), par, C2
        for ln, L in LT.items():
            L_["shadows"][ln] = {}
            for j, (m, f) in enumerate(fr):
                B = []
                for i in pick:
                    Y = place(S[i][0], S[i][1], Q[i, j], TG[m]); d = unit(Y - L); D, tt = sph(np.broadcast_to(L, Y.shape), d, TG[m], SCL_R)[0], None; q = proj(L + D[:, None] * d); q[~np.isfinite(D)] = np.nan; B.append(q)
                B = np.array(B) + [235, 0]; ok = np.isfinite(B[..., 0]).mean(0)
                if ok.max() < .3: L_["shadows"][ln][str(f)] = None; continue
                nz = lambda a: [None if not np.isfinite(v).all() else np.round(v, 1).tolist() for v in a]; L_["shadows"][ln][str(f)] = dict(median=nz(np.nanmedian(B, 0)), p05=nz(np.nanpercentile(B, 5, axis=0)), p95=nz(np.nanpercentile(B, 95, axis=0)), curves=[nz(c) for c in B], lands=np.round(ok, 2).tolist())
        J["lashes"][l] = L_
    json.dump(J, open(OUT + ("closing_3d_sets.json" if n > 50 else "closing_3d_sets_smoke.json"), "w")); np.savez(DAT + "sets.npz", frames=[f for _, f in FR], **NZ); print("done %.0fs" % (time.time() - t0))
