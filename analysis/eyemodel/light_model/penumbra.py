"""H2 test: shadow edge blur vs caster-receiver geometry (repo .venv, CPU; fullrec READ-ONLY).
For every shadow track of every accepted reopening (train + held-out), at the STEADY frame (sharp: no motion blur):
  - caster + depth = the BA anchor (own lash tracks, fit-set light; LOO light for the L Scratch reopenings), as in the fair test;
    caster P (3D), shadow S = cast(P), caster-receiver distance d = |S - P| (mm);
  - spread coefficient g = |J^T n| (px / rad): J = d(shadow image)/d(light direction) (finite differences, light rotated about S),
    n = the streak's across-direction in the image. A uniform disc source of angular radius alpha spreads a thin caster's shadow
    across the streak with standard deviation alpha * g / 2 (projected uniform disc), on top of the lash width + camera blur.
  - measured: the cross profile of the streak in LINEAR light ((grey - 14) / 241)^(1 / 0.4), averaged +-5 px along the streak,
    fitted with a Gaussian dip on a linear background: sigma (px) and contrast A / B.
  - reference: the same measure on the reopening's own LASH tracks (direct view): their sigma = lash width (+ defocus) + camera.
Model: sigma^2 = s0^2 + (alpha g / 2)^2; alpha by robust least squares on sigma^2 vs g^2 (bootstrap over reopenings).
Writes ../penumbra.json, ../penumbra.npz."""
import sys, json, time, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/code")
import fr_model as FM, geom_bn as G
from bundle import cast, sdir, az_el
OFF = 235; D = FM.D; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"; OFFS = FM.DLAM[::2]
DF = json.load(open(f"{D}/distance_fit.json")); LFULL = np.array(DF["light"]["xyz"]); LOO = {k: np.array(v["xyz"]) for k, v in DF["loo"].items()}
def lin(img): return np.clip((img.astype(np.float32) - 14.0) / 241.0, 0, 1) ** (1 / 0.4)
def orient(Lg, x, y):
    gx = cv2.Sobel(cv2.GaussianBlur(Lg, (0, 0), 1.5), cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(cv2.GaussianBlur(Lg, (0, 0), 1.5), cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), 6); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), 6); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), 6)
    xi, yi = int(round(x)), int(round(y)); a, b, c = Jxx[yi, xi], Jxy[yi, xi], Jyy[yi, xi]; th = 0.5 * np.arctan2(2 * b, a - c)
    l1 = 0.5 * (a + c + np.hypot(a - c, 2 * b)); l2 = 0.5 * (a + c - np.hypot(a - c, 2 * b)); return np.array([np.cos(th), np.sin(th)]), float((l1 - l2) / (l1 + l2 + 1e-12))
U = np.arange(-24, 24.01, 1.0); V = np.arange(-5, 5.01, 1.0)
def profile(Lg, x, y, n):
    t = np.array([-n[1], n[0]]); xs = x + U[:, None] * n[0] + V[None] * t[0]; ys = y + U[:, None] * n[1] + V[None] * t[1]
    return map_coordinates(Lg, [ys.ravel(), xs.ravel()], order=1, mode="nearest").reshape(len(U), len(V)).mean(1)
def fit_dip(p):
    def f(q): B, b, A, mu, s = q; return B + b * U - A * np.exp(-(U - mu) ** 2 / (2 * s * s)) - p
    best = None
    for s0 in (2.0, 5.0, 10.0):
        for mu0 in (-3.0, 0.0, 3.0):
            o = least_squares(f, [np.median(p), 0, max(np.median(p) - p.min(), 1e-4), mu0, s0], bounds=([0, -1, 0, -8, 0.7], [2, 1, 2, 8, 20]))
            if best is None or o.cost < best.cost: best = o
    B, b, A, mu, s = best.x; res = best.fun; noise = float(np.std(res)) + 1e-9
    return dict(sigma=float(s), contrast=float(A / max(B, 1e-6)), snr=float(A / noise), mu=float(mu), B=float(B))
def main():
    t0 = time.time(); acc = set(json.load(open(f"{D}/borders_checked.json"))["accepted"]); rows = []; lrows = []
    for rid in FM.REO:
        if rid not in acc: continue
        try: R = FM.Reo(rid)
        except Exception as e: print(rid, "skip", e); continue
        if R.s.shape[1] == 0: continue
        R.set(); L = LOO.get(rid, LFULL); Le = L - R.eyeT; P3 = [R.caster3d(R.lam0 + o) for o in OFFS]
        Pp = np.stack([R.shadow_of(P, L) for P in P3]); img = np.load(f"{D}/windows/{rid}.npy", mmap_mode="r")[R.il]; Lg = lin(img)
        s0 = R.s[R.il]; il = R.il
        for j in range(R.s.shape[1]):
            dd = np.linalg.norm(Pp[:, il] - s0[j], axis=-1); dd = np.where(np.isfinite(dd) & R.cand[j][None], dd, np.inf); oi, kk = np.unravel_index(np.argmin(dd), dd.shape)
            if dd[oi, kk] > 15: continue
            P = P3[oi][il, kk]; S = cast(P[None], Le, R.gT[il])[0]
            if not np.all(np.isfinite(S)): continue
            dist = float(np.linalg.norm(S - P)); x, y = s0[j, 0] - OFF, s0[j, 1]
            if not (30 < x < 1420 and 30 < y < 1050): continue
            n, coh = orient(Lg, x, y); prof = profile(Lg, x, y, n); fd = fit_dip(prof)
            # J: rotate the light about the shadow point by +-0.5 deg in two orthogonal directions
            w = Le - S; r_ = np.linalg.norm(w); w /= r_; a1 = np.cross(w, [0, 1, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(w, a1); J = []
            for a in (a1, a2):
                im = []
                for sgn in (1, -1):
                    Lr = S + r_ * (w + sgn * np.radians(0.5) * a) / np.linalg.norm(w + sgn * np.radians(0.5) * a); Sh = cast(P[None], Lr, R.gT[il])[0]; im.append(G.proj(Sh)[0])
                J.append((im[0] - im[1]) / (2 * np.radians(0.5)))
            J = np.array(J).T; gco = float(np.linalg.norm(J.T @ n))
            rows.append(dict(rid=rid, j=j, x=float(x + OFF), y=float(y), dist_mm=dist, g_px_per_rad=gco, coherence=coh, anchor_px=float(dd[oi, kk]), **fd))
        # reference: lash tracks (direct view) at the steady frame, 2 px or more above the border
        for k in range(0, R.c.shape[1], 12):
            if not R.cok[il, k]: continue
            x, y = R.c[il, k, 0] - OFF, R.c[il, k, 1]
            if not (30 < x < 1420 and 30 < y < 1050): continue
            n, coh = orient(Lg, x, y); fd = fit_dip(profile(Lg, x, y, n)); lrows.append(dict(rid=rid, k=k, coherence=coh, **fd))
        print(rid, "shadows measured", sum(r["rid"] == rid for r in rows), "lashes", sum(r["rid"] == rid for r in lrows), "%.0f s" % (time.time() - t0), flush=True)
    A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "rid"}; rid = np.array([r["rid"] for r in rows])
    np.save(OUT + "_scratch/penumbra_rows.npy", np.array(rows, dtype=object), allow_pickle=True); np.save(OUT + "_scratch/penumbra_lrows.npy", np.array(lrows, dtype=object), allow_pickle=True)
    good = np.isfinite(A["g_px_per_rad"]) & np.isfinite(A["sigma"]) & (A["snr"] > 4) & (A["contrast"] > 0.02) & (A["coherence"] > 0.3) & (np.abs(A["mu"]) < 6) & (A["sigma"] < 19.5)
    Lk = {k: np.array([r[k] for r in lrows]) for k in ("sigma", "contrast", "snr", "coherence", "mu")}; lg = (Lk["snr"] > 4) & (Lk["contrast"] > 0.05) & (Lk["coherence"] > 0.3) & (np.abs(Lk["mu"]) < 6) & (Lk["sigma"] < 19.5)
    def fit_alpha(m):
        g2 = (A["g_px_per_rad"][m] / 2) ** 2; s2 = A["sigma"][m] ** 2
        o = least_squares(lambda q: (q[0] ** 2 + q[1] ** 2 * g2 - s2) / (1 + s2), [5.0, 0.01], loss="soft_l1", f_scale=0.5); return abs(o.x[0]), abs(float(np.degrees(o.x[1])))
    s0, al = fit_alpha(good); rng = np.random.default_rng(0); ur = np.unique(rid[good]); bs = []
    for _ in range(200):
        pick = rng.choice(ur, len(ur)); m = np.zeros(len(rid), bool); w = np.zeros(len(rid))
        idx = np.concatenate([np.where((rid == u) & good)[0] for u in pick]); m = np.zeros(len(rid), bool); m[idx] = True
        try: bs.append(fit_alpha(m)[1])
        except Exception: pass
    gb = np.percentile(A["g_px_per_rad"][good], [10, 50, 90]); db = np.percentile(A["dist_mm"][good], [10, 50, 90])
    # binned: sigma and contrast vs g
    edges = np.percentile(A["g_px_per_rad"][good], np.linspace(0, 100, 6)); binned = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = good & (A["g_px_per_rad"] >= a) & (A["g_px_per_rad"] <= b)
        binned.append(dict(g_range=[float(a), float(b)], dist_mm_median=float(np.median(A["dist_mm"][m])), n=int(m.sum()), sigma_median=float(np.median(A["sigma"][m])), contrast_median=float(np.median(A["contrast"][m])),
                           predicted_sigma_alpha1deg=float(np.sqrt(s0 ** 2 + (np.radians(1) * np.median(A["g_px_per_rad"][m]) / 2) ** 2)), predicted_sigma_alpha25deg=float(np.sqrt(s0 ** 2 + (np.radians(25) * np.median(A["g_px_per_rad"][m]) / 2) ** 2))))
    out = dict(n_shadows=len(rows), n_good=int(good.sum()), n_reopenings=int(len(ur)), alpha_deg=al, alpha_boot_95=np.percentile(bs, [2.5, 50, 97.5]).tolist(), sigma0_px=s0,
               g_px_per_rad_p10_50_90=gb.tolist(), dist_mm_p10_50_90=db.tolist(), shadow_sigma_p10_50_90=np.percentile(A["sigma"][good], [10, 50, 90]).tolist(),
               shadow_contrast_p10_50_90=np.percentile(A["contrast"][good], [10, 50, 90]).tolist(), lash_sigma_p10_50_90=np.percentile(Lk["sigma"][lg], [10, 50, 90]).tolist(), n_lash_good=int(lg.sum()),
               spearman_sigma_vs_g=float(np.corrcoef(np.argsort(np.argsort(A["sigma"][good])), np.argsort(np.argsort(A["g_px_per_rad"][good])))[0, 1]),
               spearman_contrast_vs_g=float(np.corrcoef(np.argsort(np.argsort(A["contrast"][good])), np.argsort(np.argsort(A["g_px_per_rad"][good])))[0, 1]), binned=binned)
    print(json.dumps(out, indent=1), flush=True); json.dump(out, open(OUT + "penumbra.json", "w"), indent=1)
    np.savez_compressed(OUT + "penumbra.npz", rid=rid, good=good, **A, lash_sigma=Lk["sigma"], lash_good=lg)
if __name__ == "__main__":
    main()
