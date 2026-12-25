"""TARGET FIGURES on held-out frames, x4: raw | model without that shadow | with it | the shadow alone | what is left over.
  band : dark band below the lid margin on iris / sclera at 3 held-out lid heights. Smooth 96 px gain per role is fitted on the frame itself for BOTH models (no
         shadow / lid shadow of the solved light), so what the physics has to explain is only what a smooth field cannot. Numbers: rms log error 4-70 px below.
  patch: nice shadow; strength alpha fitted on FIT lid openings only; casters / height / motion / light given on the command line.
Usage: px_targets.py band | patch <light> <scale index> <motion>"""
import os, sys; os.environ["PX_CPU"] = "1"
from px_module import *
import px_smap as SMP, json; import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
torch.set_num_threads(2); torch.set_grad_enabled(False)
enc = lambda l: 14 + 241 * np.clip(l, 1e-6, 1.3) ** .45; REVD = REV
def row(imgs, names, z=4): return np.concatenate([text(cv2.cvtColor(cv2.resize(u8(i), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR), n) for i, n in zip(imgs, names)], 1)
def spl(x, y, w, h, m):
    nx, ny = int(w / KNOT) + 2, int(h / KNOT) + 2; ix, fx = (np.clip((x / KNOT).astype(int), 0, nx - 2),) * 2; fx = x / KNOT - ix; iy = np.clip((y / KNOT).astype(int), 0, ny - 2); fy = y / KNOT - iy; fx, fy = [f * f * (3 - 2 * f) for f in (fx, fy)]; r = np.arange(len(x)); return [sp.csr_matrix((np.concatenate([(1 - fx) * (1 - fy) * q, fx * (1 - fy) * q, (1 - fx) * fy * q, fx * fy * q]), (np.tile(r, 4), np.concatenate([iy * nx + ix, iy * nx + ix + 1, (iy + 1) * nx + ix, (iy + 1) * nx + ix + 1]))), (len(r), nx * ny)) for q in m]
def pupmm(f, ps):
    """pupil circle in px -> centre, radius on the iris plane in mm, through the refracting cornea (lower half of the circle: the lid hides the top)"""
    t = np.linspace(.15, np.pi - .15, 40); X, _ = iris_hit(rays(f[0][0] + f[1] * np.cos(t), f[0][1] + f[1] * np.sin(t)), ps); X = X[np.isfinite(X).all(1)] - ps.ic; q = np.c_[X @ ps.eu, X @ ps.ev]; s = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0]; return s[:2], float(np.sqrt(s[2] + s[:2] @ s[:2]))
def band():
    import px_lidtrack as LT; mm, m = hour(); Q = np.load(DAT + "hour_pose.npz"); Z = np.load(DAT + "lidtrack.npz"); ok = (Q["src"] >= 0) & (Q["res"] < 2.5) & (Z["en"] > SMP.EN_MIN) & (np.abs(Q["P"][:, :2]) < 6).all(1); a = Z["pose"][:, 0]; blk = m["block"]; rg = np.random.default_rng(int(os.environ.get("SEED", 3))); rows, N_ = [], []; done = 0; fig_n = 0
    for lo, hi in ((-5, -1), (1, 4), (6, 10)):
        c = rg.permutation(np.where(ok & (blk % 2 == 1) & (a >= lo) & (a < hi))[0]); shown = 0; cnt = 0
        for i in c[:40]:
            if cnt >= 8: break
            ps = Pose(*Q["P"][i]); im = grey(mm, i); y = LT.curve(Z["pose"][i], ps); k = np.isfinite(y); f = LT.pupil(im, ps)[0]
            if f is None or k.sum() < 8: continue
            lay = PhysLayer(ps, LT.XS[k], y[k], pupmm(f, ps)); x0, w = 330, 520; yy = np.interp(np.arange(x0, x0 + w), LT.XS[k], y[k]); y0 = max(int(yy.min()) - 10, 0); h = min(330, lay.logE.shape[0] - y0); sl = np.s_[y0:y0 + h, x0:x0 + w]; I = cv2.GaussianBlur(im, (0, 0), 1.0)[sl]; L = np.log(np.maximum(SMP.lin(I), 1e-4)); gx_, gy_ = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float)); d = gy_ + y0 - yy[None]; r4 = np.stack([(lay.role[sl] == q).astype(float) for q in range(4)]); eye = cv2.erode((lay.role[sl] > 0).astype(np.uint8), np.ones((5, 5))) > 0; bh = cv2.morphologyEx(I.astype(np.float32), cv2.MORPH_BLACKHAT, np.ones((21, 21))); g = cv2.dilate(((I > 215) | (cv2.morphologyEx(I.astype(np.float32), cv2.MORPH_TOPHAT, np.ones((25, 25))) > 25)).astype(np.uint8), np.ones((7, 7))) > 0; pb = cv2.morphologyEx(lay.role[sl], cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8)) > 0; use = eye & ~g & (bh < 14) & ~pb & (d > 4); t = np.zeros_like(use); t[::2, ::2] = True; far = use & t; B = spl(gx_[far], gy_[far], w, h, [q[far] for q in r4[1:]]); A = sp.hstack(B).tocsr(); P_ = {}
            for nm, E in (("without", 0 * L), ("with", lay.logE[sl].astype(float))):
                tg = L[far] - E[far]; wt = np.ones(len(tg))
                for _ in range(3): s = lsqr(sp.vstack([sp.diags(wt) @ A, sp.identity(A.shape[1]) * 1.0]), np.r_[wt * tg, np.full(A.shape[1], np.median(tg))], iter_lim=200)[0]; e = tg - A @ s; wt = 1 / np.sqrt(np.maximum(1, np.abs(e) / .12))
                P_[nm] = (sp.hstack(spl(gx_.ravel(), gy_.ravel(), w, h, [q.ravel() for q in r4[1:]])) @ s).reshape(h, w) + E
            s_ = use & (d < 70); far2 = use & (d > 100) & (d < 250); N_.append([a[i]] + [float(np.sqrt(((L - P_[q])[s_] ** 2).mean())) for q in P_] + [float(np.sqrt(((L - P_[q])[far2] ** 2).mean())) for q in P_]); cnt += 1
            if shown == 0:
                shown = 1; cr = np.s_[0:150, 170:290]; v = [np.where(eye, enc(np.exp(P_[q])), I) for q in P_]; rows.append(row([I[cr], v[0][cr], v[1][cr], (enc(np.exp(lay.logE[sl]) * .5))[cr], (128 + 200 * (L - P_["with"]))[cr]], [f"RAW g{m['g'][i]} lid {a[i]:.0f}", "no lid shadow", "with lid shadow", "shadow alone", "left over (grey = 0)"]))
    N_ = np.array(N_); cv2.imwrite(REVD + "8a_band_targets.png", np.concatenate(rows)); print("held-out frames", len(N_)); [print("  opening %d..%d n %d | rms log 4-70 px below the margin: without %.3f with %.3f, better in %d | control 100-250 px: %.3f / %.3f" % (lo, hi, q.sum(), np.median(N_[q, 1]), np.median(N_[q, 2]), (N_[q, 2] < N_[q, 1]).sum(), np.median(N_[q, 3]), np.median(N_[q, 4]))) for lo, hi in ((-5, -1), (1, 4), (6, 10)) for q in [(N_[:, 0] >= lo) & (N_[:, 0] < hi)] if q.any()]; json.dump(N_.tolist(), open(OUT + "band_targets.json", "w"))
def patch(light, si, k):
    import px_height2 as H, px_ill_solve as IS, px_lidtrack as LT; from px_height2 import nblur, z as Z_, R, gx, gy, TT, P531
    L = H.LIGHTS[light] if light in H.LIGHTS else np.array(eval(light), float); u = np.array(H.SETS["all"], np.float32); il = np.load(DAT + "ill_light.npz", allow_pickle=True); w = il["w_lid"]; q = np.argsort(-w)[:150]; src, w = il["src"][q], w[q] / w[q].sum(); pose = np.load(DAT + "lidtrack.npz")["pose"]; HP = np.load(DAT + "hour_pose.npz")["P"]; d5 = rays(gx, gy); X5, _, _ = eye_hit(d5, P531)
    def parts(i):
        j = int(R[i, 0]); f = lambda a: cv2.remap(a.astype(np.float32), ((gx - Z_["x"][0, 0]) / 2).astype(np.float32), ((gy - Z_["y"][0, 0]) / 2).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan); W_, A = f(nblur(Z_["W"][j], 3) / Z_["gain"][j]), f(Z_["A"]); a_ = Z_["use"][j]; ps = Pose(*HP[a_]); B, Ae = IS.lid_line(pose[a_], ps); X = ((X5 - P531.T) @ P531.R) @ ps.R.T + ps.T; n = (X - ps.T) / 12; g = np.isfinite(X[..., 0]); E = np.full(gx.shape, np.nan)
        c, v, _ = IS.visib(IS.T(X[g]), IS.T(n[g]), torch.zeros(int(g.sum()), dtype=torch.bool), ps, B, Ae, IS.T(src)); E[g] = (((c * v) @ IS.T(w)) / (c @ IS.T(w)).clamp(min=1e-9)).numpy(); T_ = np.exp(-np.minimum((u[:, None] * H.taus(H.PTS[si], H.RADS[si], L, i, k, 4.0)).sum(0), 3)).reshape(gx.shape); return W_, A, E, T_
    D = {i: parts(i) for i in H.FITS + H.INS + H.EXT}; best = (9,)
    for al in np.arange(0, 1.01, .05):
        r = [np.nanmean((np.log(np.clip(a / A, .1, 3)) - np.log(np.clip(E, .1, 1) * (1 - al * (1 - T_))))[(E > .05)] ** 2) for a, A, E, T_ in (D[i] for i in H.FITS)]; best = min(best, (np.mean(r), al))
    al = best[1]; rm = lambda i, on: float(np.sqrt(np.nanmean((np.log(np.clip(D[i][0] / D[i][1], .1, 3)) - np.log(np.clip(D[i][2], .1, 1) * (1 - al * on * (1 - D[i][3]))))[D[i][2] > .05] ** 2))); hd = H.INS + H.EXT; e0, e1 = [np.array([rm(i, o) for i in hd]) for o in (0, 1)]; print("alpha", al, "| held-out rms log: without %.3f with %.3f, better in %d of %d" % (e0.mean(), e1.mean(), (e1 < e0).sum(), len(hd))); rows = []; o = np.argsort(R[hd, 1])
    for i in [hd[o[int(len(o) * f)]] for f in (.1, .5, .9)]: a, A, E, T_ = D[i]; sc = .5 / np.nanmedian(A); f = lambda v: cv2.resize(np.nan_to_num(enc(v * sc)).astype(np.float32), None, fx=2, fy=2); S = 1 - al * (1 - T_); rows.append(row([f(a), f(A * E), f(A * E * S), f(S / sc * .5), cv2.resize(np.nan_to_num(128 + 150 * np.log(np.clip(a / (A * E * S), .2, 5))).astype(np.float32), None, fx=2, fy=2)], [f"RAW lid {R[i,1]:.0f}", "no lash shadow", "with lash shadow", "lash shadow alone", "left over"], z=2))
    cv2.imwrite(REVD + "8b_nice_shadow_targets.png", np.concatenate(rows))
if __name__ == "__main__": band() if sys.argv[1] == "band" else patch(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
