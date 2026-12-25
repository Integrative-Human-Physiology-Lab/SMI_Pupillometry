"""GATE for the joint closed + partly-closed height fit: how well could lash HEIGHTS be recovered? Synthetic copy at centreline level: 130 upper lashes with the image curves of our own closed fit and KNOWN
heights, projected with the real camera (geom of cl_tomo) at chosen lid poses. Observed per frame: sideways position at 5 stations of each lash (a line shows no motion along itself), the tip also along itself
(poorly), the lid margin. Unknown, fitted jointly: image curve (2 x 5), height profile (root / mid / tip), one 6-dof lid pose per frame, and per MOMENT a contact bend beyond the root third (2-vector per lash).
Everything is on the optimistic side: right correspondence, no missed / overlapping lashes, right bend shape, linear regime at the truth. Heights prior = the one of the closed fit (sd 0.2 / 1.5 / 2.0 mm).
Checked by a non-linear Monte-Carlo fit (synthetic noisy data, start at the prior mean). CPU. usage: cs_parallax.py"""
import os, sys, json; os.environ["CL_CPU"] = "1"; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/../../closure"); sys.path.insert(0, HERE + "/../../montecarlo_v2/t9fix")
import gpu_lock; from cl_tomo import *; import numpy as np; torch.set_default_dtype(torch.float64)
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; D = np.load(O + "CASTERS_f_phb.npz", allow_pickle=True); C0d = C0.double().cpu(); R0 = 13.36; rg = np.random.default_rng(0)
X = D["upper_pts_eye_mm"]; L = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1); a = D["upper_absorb"].max(1); t = np.diff(X, axis=1); t /= np.linalg.norm(t, axis=2, keepdims=True); turn = np.degrees(np.arccos(np.clip((t[:, 1:] * t[:, :-1]).sum(2), -1, 1)).sum(1))
ok = np.nonzero(D["upper_dark"] & (L > 2) & (L < 12) & (a > .1) & (turn < 150))[0]; ok = rg.choice(ok, min(130, len(ok)), replace=False); N = len(ok); ST = [0, 5, 10, 15, 20]; sv = np.array(ST) / 20

C, F_, U_, T_ = [np.asarray(q.cpu().numpy(), float) for q in (C0, FW, UP, RT)]; NM = 2.0
def pj(X): d = X - C; z = d @ F_; return np.stack([WP - 1 - WP / 2 - FPX * (d @ T_) / z, HP - HP / 2 - FPX * (d @ U_) / z], -1)
def lift(uv, h):
    sx, sy = WP - 1 - uv[..., 0], HP - uv[..., 1]; d = F_ + T_ * ((sx - WP / 2) / FPX)[..., None] + U_ * ((sy - HP / 2) / FPX)[..., None]; d /= np.linalg.norm(d, axis=-1, keepdims=True); b = d @ C; q = b * b - C @ C + (R0 + h) ** 2; return C + d * (-b - np.sqrt(np.maximum(q, 1e-3)))[..., None]
def rot(p): a, b, c = np.radians(p[..., 0]), np.radians(p[..., 1]), np.radians(p[..., 2]); ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c); return np.array([[cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa], [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa], [-sb, cb * sa, cb * ca]])
HI = np.stack([np.interp(sv, [0, .5, 1], e) for e in np.eye(3)], 1); SG = (np.maximum(sv - 1 / 3, 0) * 1.5) ** 2; UV = pj(X[ok][:, ST]); HP0 = np.array([.1, 1.5, 2.5]); HS = np.array([.2, 1.5, 2.0])
NX = 13; XB = np.exp(-.5 * ((UV[:, 0, :1] - np.linspace(0, WP, NX)) / 110.) ** 2); XB /= np.linalg.norm(XB, axis=1, keepdims=True); PR = np.stack([1 - sv, sv], 1); NG = 6 + 4 * NX     # smooth lid deformation per moment (as in the real fit: disp fields, ~110 px along the lid): x and y, at root and tip
FB = np.zeros((N, 5, 2, 4 * NX))
for i_ in range(2):
    for k_ in range(2): FB[:, :, k_, (2 * i_ + k_) * NX:(2 * i_ + k_ + 1) * NX] = PR[None, :, i_, None] * XB[:, None]
FSD = np.repeat([4.4, 4.4, 8.9, 8.9], NX) / np.sqrt(2)          # measured sd inside C1: root 4.4, tip 8.9 px (2-D)
def model(uv, h, p, b): return pj(lift(uv, h @ HI.T) @ rot(p).T + p[3:6]) + SG[:, None] * b[:, None] + FB @ p[6:]          # one moment: (N, 5, 2)
def jac(uv, h, p, b):
    f = model(uv, h, p, b); e = 1e-4; Ju = np.stack([(model(uv + e * np.eye(2)[k], h, p, b) - f) / e for k in (0, 1)], -1); Jh = np.stack([(model(uv, h + e * np.eye(3)[k], p, b) - f) / e for k in range(3)], -1); Jp = np.concatenate([np.stack([(model(uv, h, p + e * np.eye(NG)[k], b) - f) / e for k in range(6)], -1), FB], -1); return f, Ju, Jh, Jp
def weights(uv, h, p, b, sn, st):      # information matrix (N, 5, 2, 2): sideways sn, along the lash only at the tip (st) and at the root (margin, 2 px)
    f = model(uv, h, p, b); t = np.gradient(f, axis=1); t /= np.linalg.norm(t, axis=-1, keepdims=True); n = np.stack([-t[..., 1], t[..., 0]], -1); W = n[..., :, None] * n[..., None, :] / sn ** 2; W[:, -1] += t[:, -1, :, None] * t[:, -1, None, :] / st ** 2; W[:, 0] += t[:, 0, :, None] * t[:, 0, None, :] / 2.0 ** 2; return W
TU = np.gradient(UV, axis=1); TU /= np.linalg.norm(TU, axis=-1, keepdims=True)      # gauge: a station may not slide along its own curve (a slide along the 3D lash changes no image); its height is the height AT that image place of the reference pose
def solve(poses, bsd, uv, h, p, b, Y=None, sn=.5, st=3.0, hm=HP0, W0=None, lm=0.0):
    """normal equations of one Gauss-Newton step; returns step + posterior covariance of the heights. bsd (M,) prior sd of the bend per moment (moment 0 of each group free as well)"""
    M = len(poses); nl = 13 + 2 * M; H = np.zeros((N, nl, nl)); g = np.zeros((N, nl)); Hp = np.zeros((N, nl, NG * M)); P = np.zeros((NG * M, NG * M)); gp = np.zeros(NG * M)
    for m in range(M):
        f, Ju, Jh, Jp = jac(uv, h, p[m], b[:, m]); W = W0[m] if W0 is not None else weights(uv, h, p[m], b[:, m], sn, st); J = np.zeros((N, 5, 2, nl)); 
        for k in range(5): J[:, k, :, 2 * k:2 * k + 2] = Ju[:, k]
        J[..., 10:13] = Jh; J[:, :, 0, 13 + 2 * m] = SG; J[:, :, 1, 14 + 2 * m] = SG; WJ = np.einsum("nkab,nkbj->nkaj", W, J); WP_ = np.einsum("nkab,nkbj->nkaj", W, Jp); H += np.einsum("nkai,nkaj->nij", J, WJ); s = slice(NG * m, NG * m + NG); Hp[:, :, s] = np.einsum("nkai,nkaj->nij", J, WP_); P[s, s] += np.einsum("nkai,nkaj->ij", Jp, WP_)
        if Y is not None: r = Y[m] - f; g += np.einsum("nkaj,nka->nj", WJ, r); gp[s] += np.einsum("nkaj,nka->j", WP_, r)
    d = np.r_[np.zeros(10), 1 / HS ** 2, np.repeat(1 / np.maximum(bsd, 1e-3) ** 2, 2)]; 
    for k in range(5): Tk = TU[:, k, :, None] * TU[:, k, None, :] / (.05 if k < 4 else 3.0) ** 2; H[:, 2 * k:2 * k + 2, 2 * k:2 * k + 2] += Tk; g[:, 2 * k:2 * k + 2] -= np.einsum("nij,nj->ni", Tk, uv[:, k] - UV[:, k])
    H[:, np.arange(nl), np.arange(nl)] += d + 1e-9 + lm; g[:, 10:13] += (hm - h) / HS ** 2; g[:, 13:] -= b.reshape(N, -1) * d[13:]
    pp = np.tile(np.r_[[1 / 10.] * 3, [1 / 2.] * 3, 1 / (FSD * DEF + 1e-3)], M) ** 2; P[np.arange(NG * M), np.arange(NG * M)] += pp; gp -= pp * (p - poses).ravel(); P[range(NG), range(NG)] += 1e8      # moment 0 = reference pose
    Hi = np.linalg.inv(H); A = np.einsum("nij,njk->nik", Hi, Hp); Sinv = np.linalg.inv(P - np.einsum("nij,nik->jk", Hp, A)); dp = Sinv @ (gp - np.einsum("nij,ni->j", A, g)); dx = np.einsum("nij,nj->ni", Hi, g) - A @ dp; C_ = Hi[:, 10:13, 10:13] + np.einsum("nij,jk,nlk->nil", A[:, 10:13], Sinv, A[:, 10:13]); return dx, dp.reshape(M, NG), C_
def openeul(a):
    """Euler angles (rx, ry, rz of Rz Ry Rx) of the lid opened by a deg from the closed reference: a fraction of the inverse of C1_TCO (which maps OPEN -> CLOSED)"""
    from scipy.spatial.transform import Rotation as Ro; T = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/pose/C1_TCO.json"))["rot_deg"]; v = Ro.from_euler("xyz", [T["rx"], T["ry"], T["rz"]], degrees=True).inv().as_rotvec(); return Ro.from_rotvec(v / np.linalg.norm(v) * np.radians(a)).as_euler("xyz", degrees=True)
def poses_of(kind):
    r = np.random.default_rng(1); sway = np.c_[r.uniform(-2, 3, 8), r.uniform(-1.5, 1.5, 8), r.uniform(-.5, 1.5, 8), r.uniform(-.5, .5, 8), r.uniform(-.2, .8, 8), np.zeros(8)]; sway[0] = 0; op = lambda a: np.array([[*(openeul(x) - (openeul(a[0]) if False else 0)), 0, 0, 0] for x in a], float)
    return {"closed only (8 sway poses)": (sway, 0), "partly closed only (5 moments, 30-42 deg)": (np.r_[op([30, 33, 36, 39, 42])], 5), "closed + partly closed (30-42 deg)": (np.r_[sway, op([30, 33, 36, 39, 42])], 5), "IDEAL full sweep, 10 deg steps (not in the video)": (np.r_[sway, op([10, 20, 30, 40, 50])], 5)}[kind]
KIND = ["closed only (8 sway poses)", "partly closed only (5 moments, 30-42 deg)", "closed + partly closed (30-42 deg)", "IDEAL full sweep, 10 deg steps (not in the video)"]; tr = np.clip(HP0 + HS * rg.normal(size=(N, 3)), 0.05, None); tr[:, 1] = np.minimum(tr[:, 1], tr[:, 2] + 1); out = {}
print('lashes', N, 'image angle from vertical deg, median', np.median(np.degrees(np.arctan2(np.abs(TU[:, 2, 0]), np.abs(TU[:, 2, 1])))).round(1), 'image length px', np.median(np.linalg.norm(np.diff(UV, axis=1), axis=2).sum(1)).round(0)); 
for kd in KIND:
    ps, k = poses_of(kd); M = len(ps); ps = np.c_[ps, np.zeros((M, 4 * NX))]
    for bn, bc, bo, DEF, IND in (("bend 8, no smooth deformation", 8, 8, 0, 0), ("bend 8 + smooth lid deformation as measured", 8, 8, 1, 0), ("same, 3x between shut and open", 8, 25, 1, 0), ("same + 2 px wrong / merged centrelines", 8, 25, 1, 2.)):
        bs = np.full(M, float(bc)); 
        if k and "only" not in kd: bs[-k:] = bo
        elif bo != bc and not IND: continue
        for sn in ((2.,) if IND else (.5,)):
            _, _, Cv = solve(ps, bs, UV, tr, ps, np.zeros((N, M, 2)), sn=sn); q = np.sqrt(np.median(Cv[:, [1, 2], [1, 2]], 0)); rec = dict(mid_sd=float(q[0]), tip_sd=float(q[1]))
            if True:    # Monte-Carlo, non-linear
                bt = rg.normal(size=(N, M, 2)) * bs[None, :, None]; pt = ps.copy(); pt[1:, 6:] = rg.normal(size=(M - 1, 4 * NX)) * FSD * DEF; Y = []; W0 = []
                for m in range(M): y = model(UV, tr, pt[m], bt[:, m]); w = weights(UV, tr, pt[m], bt[:, m], sn, 3.0); t_ = np.gradient(y, axis=1); t_ /= np.linalg.norm(t_, axis=-1, keepdims=True); n_ = np.stack([-t_[..., 1], t_[..., 0]], -1); al = np.array([2.0, 0, 0, 0, 3.0])[None, :, None]; Y.append(y + sn * rg.normal(size=(N, 5, 1)) * n_ + al * rg.normal(size=(N, 5, 1)) * t_); W0.append(w)
                res = {}
                for sc in (.5, 1., 1.5):
                    uv, h, p, b = UV.copy(), np.tile(HP0 * sc, (N, 1)), ps.copy(), np.zeros((N, M, 2))
                    for q_ in range(40):
                        dx, dp, _c = solve(ps, bs, uv, h, p, b, Y, sn=sn, hm=HP0 * sc, W0=W0, lm=1.0 * .6 ** q_); st_ = 1.0; uv = uv + st_ * np.clip(dx[:, :10], -20, 20).reshape(N, 5, 2); h = np.clip(h + st_ * np.clip(dx[:, 10:13], -1, 1), -3, 15); b = b + st_ * dx[:, 13:].reshape(N, M, 2); p = p + st_ * dp
                    res[sc] = h
                e = res[1.][:, 2] - tr[:, 2]; rec.update(mc_mid_rmse=float(np.sqrt(np.mean((res[1.][:, 1] - tr[:, 1]) ** 2))), mc_tip_rmse=float(np.sqrt(np.mean(e ** 2))), prior_only_rmse=float(np.sqrt(np.mean((HP0[2] - tr[:, 2]) ** 2))), corr_with_truth=float(np.corrcoef(res[1.][:, 2], tr[:, 2])[0, 1]), median_tip_prior_x05_x1_x15=[float(np.median(res[c][:, 2])) for c in (.5, 1., 1.5)], true_median_tip=float(np.median(tr[:, 2])))
            out[f"{kd} | {bn} | noise {sn}"] = rec; print(f"{kd:52s} {bn:40s} noise {sn}", {a: (np.round(v, 2).tolist()) for a, v in rec.items()}, flush=True)
json.dump(dict(prior_sd=dict(mid=1.5, tip=2.0), rows=out), open(O + "parallax_gate.json", "w"), indent=1)
