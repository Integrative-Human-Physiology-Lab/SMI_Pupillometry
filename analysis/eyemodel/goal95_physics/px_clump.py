"""3D clump -> shadow on the curved eye -> fine map (PREREG_clump_shadow.md). modes: power | openfit | real"""
import os, sys; os.environ["REG"] = "close"
import px_fine_test as T; from px_fine_test import *
from px_common import *
from px_partly import T as TGL, dirv, PHY
from scipy.spatial.transform import Rotation as Ro
Z0 = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/clump3d_idlock.npz"); TC = TGL[50009]; X0 = Z0["X"].astype(float); H0 = Z0["h"].astype(float); IMG = Z0["image50009"].astype(float); SK = np.linalg.norm(X0 - TC, axis=-1) - SCL_R - H0
USE = [2, 3, 5, 6, 9, 10]; REST = [0, 1, 4, 7]; PXMM = CAM.F / 71.5; HN, WITHREST = .3, True; DY = -82.4
def lift(img, h, sk): d = rays(img[..., 0], img[..., 1]); s = sph(np.broadcast_to(CAM.pos, d.shape), d, TC, SCL_R + sk + np.maximum(h, .1))[0]; return CAM.pos + s[..., None] * d
def lidrot(dx, dy):
    """rotation about the globe centre that moves the clump by (dx, dy) px in the picture"""
    P = X0[USE].reshape(-1, 3); q = proj(P).mean(0); r = np.zeros(3)
    for _ in range(6):
        f = lambda r: proj((P - TC) @ Ro.from_rotvec(r).as_matrix().T + TC).mean(0) - q - [dx, dy]; e = f(r); J = np.stack([(f(r + v) - e) / 1e-3 for v in (np.array([1e-3, 0, 0]), np.array([0, 1e-3, 0]))], 1); r[:2] -= np.linalg.solve(J, e)
    return Ro.from_rotvec(r).as_matrix()
def shadow(P, L, cells, w=.07, rl=.75, cam=2., wt=None):
    """P (n, 3) caster points with length weight wt; darkness at cells (m, 2), and its map-filtered version"""
    e = unit(P - L); s = sph(np.broadcast_to(L, P.shape), e, TC, SCL_R)[0]; ok = np.isfinite(s) & (s > np.linalg.norm(P - L, axis=1)); S = L + np.where(ok, s, 1.)[:, None] * e; dl = np.linalg.norm(P - L, axis=1); q = proj(S); ok &= ((S - TC) @ (CAM.pos - TC)) > 0; k = np.where(ok, s - dl, 0) / dl; sg2 = cam ** 2 + (rl / 2 * k * PXMM) ** 2 + (w * (1 + k) * PXMM) ** 2 / 12
    r2 = ((cells[:, None] - q[None]) ** 2).sum(-1); g = lambda v: np.exp(-r2 / 2 / v) / v; a = np.where(ok, (wt if wt is not None else 1.) * (1 + k) ** 2, 0); return g(sg2) @ a, (g(sg2 + 2.5 ** 2) - g(sg2 + 400.)) @ a
def seglen(P): l = np.linalg.norm(np.gradient(P, axis=1), axis=-1); return l
def make(img, h, c, R): X = lift(img, h + c, SK[:len(h)] if len(h) == 11 else SKU); return (X - TC) @ R.T + TC
def dense(X, n=40): t = np.linspace(0, X.shape[1] - 1, n); a = np.minimum(t.astype(int), X.shape[1] - 2); f = (t - a)[None, :, None]; Y = X[:, a] * (1 - f) + X[:, a + 1] * f; return Y.reshape(-1, 3), seglen(Y).ravel()
SKU = SK[USE]; AZ, EL, CH = np.arange(-85, 86, 5.), np.arange(-45, 86, 5.), np.arange(1, 10.); LG = [(a, e) for a in AZ for e in EL]; LP = np.array([dirv(a, e, 60.) for a, e in LG]); CF = [(c, a, e) for c in CH for a, e in LG]
def cells(ok): i, j = np.where(ok); rl = np.interp(GX[i], np.arange(363) * 4., np.load(DAT + "fine_prep_close.npz")["ref_lid"]); return i, j, np.stack([GX[i], GD[j] + rl + DY], 1)
def rdem(j, v):
    if np.ndim(v) == 1: return rdem(j, v[None])[0]
    n = np.maximum(np.bincount(j, minlength=NDD), 1); B = sp.csr_matrix((np.ones(len(j)), (j, np.arange(len(j)))), shape=(NDD, len(j))); return v - ((B @ v.T) / n[:, None]).T[..., j]
def dic(j_):
    """all predictions of one clump variant: (configurations, cells), rows demeaned, unit length"""
    tag, img, h, ok = j_; i, j, C = cells(ok); R = lidrot(0, DY); out = np.zeros((len(CF), len(i)), np.float32); mt = h[:, -1].mean(); n = 0; C = C.astype(np.float32)
    for c in CH:
        X = make(img, h, c - mt, R); P, wt = dense(X)
        for L in LP:
            e = unit(P - L); q = sph(np.broadcast_to(L, P.shape), e, TC, SCL_R)[0]; q = proj(L + np.nan_to_num(q)[:, None] * e)[np.isfinite(q)]
            if len(q) and ((q[:, 0] > 840) & (q[:, 0] < 1360) & (q[:, 1] > 560) & (q[:, 1] < 880)).sum() >= .1 * len(P): out[n] = shadow(P, L, C, wt=wt)[1]
            n += 1
    out = -rdem(j, np.nan_to_num(out)); nr = np.linalg.norm(out, axis=1); out[nr > 1e-9] /= nr[nr > 1e-9][:, None]; out[nr < .02 * nr.max()] = 0; return tag, out
def lobo(D, F, j):
    """F (3, cells) -> held-out score, chosen configurations"""
    F = rdem(j, F); s, k = [], []
    for b in range(3): f = F[[q for q in range(3) if q != b]].mean(0); r = D @ f.astype(np.float32); m = int(r.argmax()); k.append(m); s.append(float(D[m] @ F[b] / np.linalg.norm(F[b])))
    return float(np.mean(s)), k
def variants(ok):
    r = np.random.default_rng(11); I, H = IMG[USE], H0[USE]; V = [("true", I, H, ok), ("mirror", I, 2 * H.mean() - H, ok)]; seen = {tuple(range(6))}
    while len(seen) < 41:
        p = tuple(r.permutation(6))
        if p not in seen: seen.add(p); V.append((f"hshuf{len(seen) - 2}", I, H[list(p)], ok))
    for k in range(40): d = r.uniform(25, 120, 6) * r.choice([-1, 1], 6); V.append((f"disp{k}", I + np.stack([d, 0 * d], 1)[:, None], H, ok))
    return V
def dicts(ok):
    f = DAT + "clump_dict.npy"; V = variants(ok); n = int(ok.sum())
    if not os.path.exists(f):
        M = np.lib.format.open_memmap(f, "w+", np.float16, (len(V), len(CF), n)); t0 = time.time()
        with Pool(2) as p:
            for k, (tag, d) in enumerate(p.imap(dic, V)): M[k] = d; k % 10 or print("dict", k, tag, "%.0fs" % (time.time() - t0), flush=True)
        M.flush()
    return [v[0] for v in V], np.load(f, mmap_mode="r")
def zone(F): return np.isfinite(F).all(0) & np.outer((GX >= 870) & (GX < 1330), (GD >= 8) & (GD < 150))
def plant_job(j_):
    """wrong-lid pictures + a true 3D shadow that moves with the (wrong) lid; -> 3 block maps per strength"""
    s, seed = j_; c = ctx(); Z, G = c["Z"], c["G"]; r = np.random.default_rng(900 + seed); ch = chmap(Z, 500 + seed % 20); ml = r.uniform(3, 9); H = H0 + r.normal(0, 1, (11, 1)) * HN; H[REST] += r.normal(0, 1., (4, 1)); X = lift(IMG, H + ml - H[USE, -1].mean(), SK); X = X[USE + (REST if WITHREST else [])]; L = dirv(r.uniform(20, 60), r.uniform(-5, 45), 60.); P, wt = dense(X); V = Z["V"].astype(np.float32).copy(); D = {}; pk = []
    for k in range(len(V)):
        p = np.where(Z["M"][k])[0]; q = Z["XY"][k][p].astype(np.float32); C = Z["C"][ch[k]]; R = lidrot(C[1], C[4]); a, b = shadow((P - TC) @ R.T + TC, L, q, wt=wt); D[k] = (p, np.nan_to_num(b)); pk.append(a[a > .1 * a.max()] if a.max() > 0 else np.zeros(1))
    A = s / max(np.percentile(np.concatenate(pk), 95), 1e-9)
    for k, (p, b) in D.items(): V[k][p] -= A * b
    F = []
    for S in parts(c["blk"]): D_, y, t, M = system(Z, G, S, (0, -.3), ch, V); F.append(hp(*fit(D_, y, t)))
    return s, seed, (ml, float(np.degrees(np.arctan2(-L[0], -L[2]))), float(np.degrees(np.arcsin(L[1] / 60)))), np.array(F, np.float32)
def judge(tags, M, Fs, j):
    """Fs list of (3, cells). -> scores (variants, maps), configurations of the true clump"""
    S = np.zeros((len(tags), len(Fs))); K = []
    for v in range(len(tags)):
        D = M[v].astype(np.float32)
        for q, F in enumerate(Fs):
            S[v, q], k = lobo(D, F, j)
            if v == 0: K.append(k)
    return S, K
def power():
    c = np.load(DAT + "fine_halves_close.npz")["best_real"]; ok = zone(c); i, j, C = cells(ok); print("cells", ok.sum(), flush=True); tags, M = dicts(ok); J = [(s, k) for s in (.02, .04, .08) for k in range(40)]; R = []; t0 = time.time()
    with Pool(2) as p: R = list(p.imap(plant_job, J))
    print("plants %.0fs" % (time.time() - t0), flush=True); Fs = [np.nan_to_num(r[3][:, ok]) for r in R]; S, K = judge(tags, M, Fs, j); h = [q for q, t in enumerate(tags) if t[:4] == "hshu"]; d = [q for q, t in enumerate(tags) if t[:4] == "disp"]; out = {}
    for s in (.02, .04, .08):
        q = [n for n, r in enumerate(R) if r[0] == s]; a = (S[h][:, q] >= S[0, q]).sum(0) <= 1; b = S[0, q] > S[1, q]; e = (S[d][:, q] >= S[0, q]).sum(0) <= 1; er = np.array([[np.median([CF[k][0] for k in K[n]]) - R[n][2][0], np.degrees(np.arccos(np.clip(unit(dirv(*CF[int(np.median(K[n]))][1:], 60.)) @ unit(dirv(R[n][2][1], R[n][2][2], 60.)), -1, 1)))] for n in q]); out[str(s)] = dict(power=float((a & b & e).mean()), beats_height_shuffles=float(a.mean()), beats_mirror=float(b.mean()), beats_displaced=float(e.mean()), r=float(np.median(S[0, q])), r_shuffled=float(np.median(S[h][:, q])), r_displaced=float(np.median(S[d][:, q])), height_error_mm=float(np.median(np.abs(er[:, 0]))), light_error_deg=float(np.median(er[:, 1]))); print(s, json.dumps(out[str(s)]), flush=True)
    json.dump(out, open(OUT + "clump_power.json", "w"), indent=1)
if __name__ == "__main__": globals()[sys.argv[1]]()
