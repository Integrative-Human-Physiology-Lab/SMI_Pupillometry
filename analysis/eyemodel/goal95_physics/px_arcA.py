"""could arc A alone cast a detectable shadow? planted only (PREREG_clump_shadow.md, last section)"""
from px_clump import *
import px_clump as Q
V2 = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/CLUMP3D_BN_LEFT_v2.npz", allow_pickle=True); XA = V2["X_samples"][:, 0].astype(float); T57 = TGL[42955]
import json; from px_holes import im2
OFF = im2("e", 42957, "K1")[-1] - im2("b", 50009, "K1")[-1]; LS = [("N_near", LED["Nnear"]), ("N_far", LED["Nfar"])]
def rotA(dx, dy):
    P = XA.reshape(-1, 3); q = proj(P).mean(0); r = np.zeros(3)
    for _ in range(6):
        f = lambda r: proj((P - T57) @ Ro.from_rotvec(r).as_matrix().T + TC).mean(0) - q - [dx, dy]; e = f(r); J = np.stack([(f(r + v) - e) / 1e-3 for v in (np.array([1e-3, 0, 0]), np.array([0, 1e-3, 0]))], 1); r[:2] -= np.linalg.solve(J, e)
    return Ro.from_rotvec(r).as_matrix()
def points(seed):
    c = ctx(); Z = c["Z"]; ch = chmap(Z, seed); out = []; off = 0
    for k in range(len(Z["g"])):
        p = np.where(Z["M"][k])[0]; q = Z["XY"][k][p].astype(np.float32); C = Z["C"][ch[k]]; own = q[:, 1] - np.interp(q[:, 0], np.arange(363) * 4., Z["lid"][k]); d = q[:, 1] - np.interp(q[:, 0] - C[1], np.arange(363) * 4., Z["ref_lid"]) - C[4]; ok = (own > 2) & (d > 8); out.append((off, p[ok], q[ok], rotA(C[1] - OFF[0], C[4] - OFF[1]))); off += ok.sum()
    y = np.concatenate([np.clip(Z["V"][k][o[1]].astype(np.float32), -.35, .35) for k, o in enumerate(out)]); t = np.concatenate([Z["st"][k] * len(E_) + o[1] for k, o in enumerate(out)]); t = np.unique(t, return_inverse=True)[1]; return out, y, t
def render(pts, X, L, shift):
    """sparse darkness over all points: filtered (rows, vals), raw peak, share of the arc on valid points, physical peak darkness of a .07 mm opaque lash"""
    P, wt = dense(X[None], 40); I, Vv, pk, vis, ph = [], [], [], [], []
    for off, p, q, R in pts:
        Y = (P - T57) @ R.T + TC; e = unit(Y - L); s = sph(np.broadcast_to(L, Y.shape), e, TC, SCL_R)[0]; s = np.where(s > np.linalg.norm(Y - L, axis=1), s, np.nan); u = proj(L + s[:, None] * e) + [shift, 0]; g = np.isfinite(u).all(1)
        if g.sum() < 4: vis.append(0.); continue
        n = np.where((q[:, 0] > u[g, 0].min() - 60) & (q[:, 0] < u[g, 0].max() + 60) & (q[:, 1] > u[g, 1].min() - 60) & (q[:, 1] < u[g, 1].max() + 60))[0]
        if len(n) == 0: vis.append(0.); continue
        a, b = shadow(Y, L, q[n] - np.float32([shift, 0]), wt=wt); vis.append(float((((u[g, None] - q[n][None]) ** 2).sum(-1).min(1) < 36).mean() * g.mean())); I.append(off + n); Vv.append(b); pk.append(np.percentile(shadow(Y, L, u[g] - [shift, 0], wt=wt)[0], 95)); k = s / np.linalg.norm(Y - L, axis=1) - 1; sd = np.sqrt(4 + (.375 * k * PXMM) ** 2 + (.07 * (1 + k) * PXMM) ** 2 / 12); ph.append(np.nanmedian(.07 * (1 + k) * PXMM / np.sqrt(2 * np.pi) / sd))
    return (np.concatenate(I) if I else np.zeros(0, int)), (np.concatenate(Vv) if Vv else np.zeros(0)), (float(np.median(pk)) if pk else 0), float(np.mean(vis)), (float(np.median(ph)) if ph else 0)
def one(seed):
    pts, y, t = points(seed); n = np.bincount(t).astype(float); r = np.random.default_rng(3); SH = np.r_[0, np.r_[np.linspace(25, 200, 20), -np.linspace(25, 200, 20)]]; rows, info = [], []; t0 = time.time()
    for sh in SH:
        for a in range(20):
            for l, L in LS:
                i, v, pk, vis, ph = render(pts, XA[a], L, sh); m = sp.csr_matrix((v, (np.zeros(len(i), int), i)), shape=(1, len(y))); rows.append(m)
                if sh == 0: info.append((a, l, pk, vis, ph))
    D = sp.vstack(rows).tocsr(); TT = sp.csr_matrix((np.ones(len(t)), (np.arange(len(t)), t))); nr = np.sqrt(np.maximum(np.asarray(D.power(2).sum(1)).ravel() - np.asarray((D @ TT).power(2).multiply(1 / n[None]).sum(1)).ravel(), 1e-12)); yd = dem(t, n, y); res = []
    for k in range(20):
        a, l = k, r.integers(2); w = 2 * a + l; p = D[w].toarray().ravel()
        for s in (0, .01, .02, .04, .08):
            z = yd - s * dem(t, n, p) / max(info[w][2], 1e-9); S = -(D @ z) / nr / np.linalg.norm(z); S = np.where(nr > .05 * nr.max(), S, -1).reshape(len(SH), 20, 2); S[:, a] = -1; m = S.reshape(len(SH), -1).max(1); res.append((seed, a, int(l), s, float(m[0]), float(m[1:].max()), int((m[1:] >= m[0]).sum())))
    return seed, res, info, time.time() - t0
if __name__ == "__main__":
    lid = np.array([(c[1], c[4]) for c in ctx()["Z"]["C"]]); print("frame 42957 lid against 50009, px", OFF.round(0), "| arc projected", proj(XA.reshape(-1, 3)).min(0).round(0), proj(XA.reshape(-1, 3)).max(0).round(0), flush=True)
    with Pool(2) as p: R = p.map(one, (501, 502, 503))
    info = R[0][2]; rr = [q for r in R for q in r[1]]; out = dict(offset=OFF.tolist(), seconds=[r[3] for r in R], share_of_arc_shadow_on_clean_eye={l: float(np.median([q[3] for r in R for q in r[2] if q[1] == l])) for l in ("N_near", "N_far")}, physical_peak_darkness_one_light={l: float(np.median([q[4] for q in info if q[1] == l])) for l in ("N_near", "N_far")}, levels={})
    for s in (0, .01, .02, .04, .08): q = [x for x in rr if x[3] == s]; out["levels"][str(s)] = dict(found=float(np.mean([x[6] <= 1 for x in q])), r=float(np.median([x[4] for x in q])), best_displaced=float(np.median([x[5] for x in q])), n=len(q))
    json.dump(out, open(OUT + "arcA_power.json", "w"), indent=1); print(json.dumps(out, indent=0))
