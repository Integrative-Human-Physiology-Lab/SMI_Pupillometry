"""STEP 5 CHECK: with the physics layer behind them, are the 11 contour-huggers and 30 pupil / iris strands of ens2_s2 still wanted by the picture?
-log L(f531) = background + sum_s a_s t_s, a_s >= 0 the fitted opacity scale (1 = as the model has it), t_s the strand's optical depth.
Backgrounds, all with a 96 px log-gain (cannot hold a lash): plain (one smooth field); edges (own field per role, refracted pupil + contact line); physics
(edges + solved lid shadow). Reported: median a, share with a > 0.3, and the picture error a strand saves, for huggers / eye strands / the rest."""
import os; os.environ["PX_CPU"] = "1"
from px_module import *
import px_predtest as PT, px_shadow as PS, json
torch.set_num_threads(2); torch.set_grad_enabled(False)
J = json.load(open(DA.OUT + "REVIEW/prune_eval.json")) if os.path.exists(DA.OUT + "REVIEW/prune_eval.json") else json.load(open(DA.LM + "montecarlo_v2/REVIEW/prune_eval.json")); M = J["models"]["ens2_s2 (v2 best)"]; hug, eye = np.array(M["hugger_ids"]), np.array(M["eye_ids"])
P, w, rho = PT.lashes("ens2_s2"); N = len(P); print("strands", N, "(prune ids refer to", M["n"], ")"); lay = PhysLayer.f531(); Y1 = lay.logE.shape[0]
import px_smap as SMP; im, _ = DA.frame(48686); st = 3; x, y = np.meshgrid(np.arange(20, W - 20, st), np.arange(20, Y1 - 10, st)); obs = -np.log(np.maximum(SMP.lin(cv2.GaussianBlur(im, (0, 0), 1.2)), 1e-4))[y, x]
glint = cv2.dilate((im > 225).astype(np.uint8), np.ones((9, 9), np.uint8))[y, x] > 0; q = proj(P); d = np.linalg.norm(P - CAM.pos, axis=-1); g = torch.as_tensor(np.stack([x.ravel(), y.ravel()], 1), dtype=torch.float32); t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
tau = np.stack([-np.log(np.maximum(PS.curve_T(t(q[s:s + 1]), torch.ones(1, P.shape[1], dtype=torch.bool), t(w[s:s + 1] / 2 * CAM.F / d[s:s + 1]), torch.full((1, P.shape[1]), 1.9), t(rho[s:s + 1]), g).numpy(), .02)) for s in range(N)])
near = cv2.dilate((tau.sum(0).reshape(x.shape) > .02).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0; yc = np.interp(x[0], lay.xs, lay.ys)[None]; use = ~glint & (near | (np.abs(y - yc) < 250)); print("pixels", use.sum())
def hat(n, v): i = np.clip((v / KNOT).astype(int), 0, n - 2); f = v / KNOT - i; f = f * f * (3 - 2 * f); return i, f
def splines(role):
    nx, ny = int(W / KNOT) + 2, int(Y1 / KNOT) + 2; ix, fx = hat(nx, x[use].astype(float)); iy, fy = hat(ny, y[use].astype(float)); import scipy.sparse as sp; r = np.arange(use.sum()); B = []
    for m in role: B.append(sp.csr_matrix((np.concatenate([(1 - fx) * (1 - fy) * m, fx * (1 - fy) * m, (1 - fx) * fy * m, fx * fy * m]), (np.tile(r, 4), np.concatenate([iy * nx + ix, iy * nx + ix + 1, (iy + 1) * nx + ix, (iy + 1) * nx + ix + 1]))), (len(r), nx * ny)))
    return sp.hstack(B).tocsr()
import scipy.sparse as sp; from scipy.optimize import lsq_linear
k = cv2.getGaussianKernel(11, 1.6); role4 = [cv2.sepFilter2D((lay.role == i).astype(np.float32), -1, k, k)[y, x][use] for i in range(4)]; TS = sp.csr_matrix(tau[:, use.ravel()].T); out = {}; o = obs[use]
for name, B, off in (("plain", splines([np.ones(use.sum())]), 0), ("edges", splines(role4), 0), ("physics", splines(role4), -lay.logE[y, x][use])):
    nb = B.shape[1]; tgt = o - off; wt = np.ones(len(tgt)); reg = sp.hstack([sp.identity(nb) * .3, sp.csr_matrix((nb, N))]); b0 = float(np.median(tgt))
    for it in range(4):
        A = sp.vstack([sp.diags(wt) @ sp.hstack([B, TS]), reg]).tocsr(); r = lsq_linear(A, np.r_[wt * tgt, np.full(nb, .3 * b0)], bounds=(np.r_[np.full(nb, -np.inf), np.zeros(N)], np.r_[np.full(nb, np.inf), np.full(N, 2.0)]), max_iter=60, lsmr_tol="auto"); e = tgt - B @ r.x[:nb] - TS @ r.x[nb:]; wt = np.sqrt(1 / np.maximum(1, np.abs(e) / .15))
    a = r.x[nb:]; T2 = np.asarray(TS.power(2).sum(0)).ravel(); g1 = np.asarray(TS.T @ e).ravel(); save = (a * a * T2 + 2 * a * g1) / np.maximum(T2, 1e-6)           # squared log error a strand saves, per unit of its own footprint
    grp = dict(huggers=hug, eye=eye, rest=np.setdiff1d(np.arange(N), np.r_[hug, eye])); out[name] = dict(rms=float(np.sqrt((e ** 2).mean())), **{q_: dict(n=len(v), a_med=float(np.median(a[v])), wanted=float((a[v] > .3).mean()), saves=float(np.median(save[v]))) for q_, v in grp.items()}); print(name, "rms log %.4f" % out[name]["rms"], {q_: "a %.2f wanted %.0f%% saves %.3f" % (v["a_med"], 100 * v["wanted"], v["saves"]) for q_, v in out[name].items() if q_ != "rms"}, flush=True)
    np.save(DAT + f"hug_a_{name}.npy", a); res = np.full(x.shape, np.nan); res[use] = e; np.save(DAT + f"hug_res_{name}.npy", res)
json.dump(out, open(OUT + "hugger_test.json", "w"), indent=1)
