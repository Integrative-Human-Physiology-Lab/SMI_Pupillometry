"""Refine the ANCHOR lashes' marks on f531 before any sampling (repo .venv, GPU via the lock).
The 8-mark fit to the detector strands' bundle points (mc_geom.fit_anchor_marks) matches the VISIBLE part (2.7 px median) but its
hidden root -> visible-start stretch is extrapolated and can hook over the nasal lid. Here every anchor is improved by greedy local
moves (T -> 0: accept only if log-likelihood + log prior improve) on the f531 likelihood, with a TETHER keeping it on its detector
strand: the f531 projection of the strand's points must stay within the strand's own pixels (mean distance of the detector points to
the lash polyline, penalty (d / 3 px)^2 per point). Writes anchor_marks.npz 'marks_refined' + a render check.
usage: mc_anchor_refine.py [passes]"""
import sys, math, numpy as np, torch, cv2
import mc_geom as MG, mc_render as MR, mc_views as MV, mc_rjmcmc as RJ, mc_gpu
mc_gpu.acquire(); rng = np.random.default_rng(0)
A = MG.anchors(); RL = MG.RootLine(A); v = MV.load_view("f531"); VS = MR.ViewSet([v], sigma_n=4.74, ll_scale=0.0082)
z = dict(np.load(MG.OUT + "anchor_marks.npz")); ids = list(z["ids"]); M0 = z["marks"][:, :9].copy(); M0[:, 6] = 0.10; M0[:, 7] = 0.8
M0 = np.c_[M0, np.full(len(M0), 0.5), np.zeros(len(M0)), np.zeros(len(M0))]                      # fk, ka, type 0 (regular)
lo, hi = RJ.LO.copy(), np.array([RL.length + 0.5, 0.8, 12.0, 60.0, 40.0, 50.0, 0.18, 1.0, 40.0, 0.85, 90.0, 6.0]); M0[:, :11] = np.clip(M0[:, :11], lo[:11] + 1e-3, hi[:11] - 1e-3)
M0[:, 4] = np.maximum(M0[:, 4], -0.99); M0[:, 8] = np.maximum(M0[:, 8], -0.99); M0[:, 2] = np.maximum(M0[:, 2], 2.01)   # regular-type support
S = RJ.State(RL, VS, list(M0), [True] * len(M0), rng, T0=1.0)
cam = MG.Cam(MG.REF_T); TP = {i: cam.proj(MG.T64(A[i]["P"]))[0].cpu().numpy() for i in ids}            # detector points, f531 picture px
def tether(m, i):
    with torch.no_grad(): P, _ = MG.lash_curves(RL, MG.T64(m[None])); q = cam.proj(P)[0][0].cpu().numpy()
    t = TP[i]; d = np.min(np.linalg.norm(t[:, None] - q[None], axis=-1), 1); return float(np.sum((d / 2.0) ** 2))
order = {i: k for k, i in enumerate(ids)}                                      # State keeps lashes in list order; track by position
cur = {i: k for k, i in enumerate(ids)}
passes = int(sys.argv[1]) if len(sys.argv) > 1 else 3; steps = {0: [0.15, 0.15], 1: [8.0, 2.0, 2.0], 2: [8.0, 1.0], 3: [0.01, 0.08]}
ll0 = S.ll; print("start ll %.1f" % ll0, flush=True)
for ps in range(passes):
    nacc = 0
    for i in ids:
        for _ in range(25):
            k = cur[i]; m = S.M[k].copy(); gi = int(rng.integers(3)); cols = list(RJ.GROUPS[gi]); m[cols] += rng.normal(0, np.array(steps[gi]) / (1 + 0.5 * ps))
            # darkness held at 0.8 (an anchor is a detected, visible lash: it may not fade out); width bounded by the prior box
            lp = S.log_mark(m)
            if not np.isfinite(lp): continue
            lr = lp - S.log_mark(S.M[k]) - (tether(m, i) - tether(S.M[k], i))
            d, st = S.VS.delta(S.g([S.M[k]]), S.g([m]))
            if d + lr > 0:
                S.VS.commit(st); S.ll += d; S.M[k] = m; nacc += 1
    print("pass %d: ll %.1f (accepted %d)" % (ps, S.ll, nacc), flush=True)
Mr = np.array(S.M); z["marks_refined"] = Mr; np.savez(MG.OUT + "anchor_marks.npz", **z)
# render check: raw | detector strands (polylines) | parametric anchors before | after, residuals
def render(fn):
    VS.S.zero_()
    with torch.no_grad(): fn(); return VS.predict(0)
P, wv, rho, _ = MG.anchor_polylines(A)
imgs = [v["obs"], render(lambda: VS.rebuild_geom(VS.geom_poly(P, wv, rho))), render(lambda: VS.rebuild(RL, MG.T64(M0))), render(lambda: VS.rebuild(RL, MG.T64(Mr)))]
with torch.no_grad(): VS.rebuild(RL, MG.T64(Mr)); alpha = 1 - torch.exp(VS.S[0, MR.PAD:MR.PAD + MR.H2, MR.PAD:MR.PAD + MR.W2]).cpu().numpy()
y0, y1 = 40, 300; obs = v["obs"]
def u8(a): return np.clip(a, 0, 255).astype(np.uint8)
def lab(im, t): im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im; cv2.putText(im, t, (5, 18), 0, 0.5, (0, 255, 255), 1); return im
real = u8(obs[y0:y1]); comp = u8(255 * (1 - alpha[y0:y1])); pred = u8(imgs[3][y0:y1]); res = u8(128 + 3 * (imgs[3] - obs)[y0:y1])
# smooth lashes drawn over the raw frame (red), detector strands (cyan)
over = cv2.cvtColor(real, cv2.COLOR_GRAY2BGR)
with torch.no_grad():
    q, _, _ = VS.transform(MG.lash_curves(RL, MG.T64(Mr))[0]); q = q[:, 0, 0].cpu().numpy(); qd, _, _ = VS.transform(P); qd = qd[:, 0, 0].cpu().numpy()
for pp in qd: cv2.polylines(over, [np.round(pp - [0, y0]).astype(np.int32)], False, (255, 255, 0), 1)
for pp in q: cv2.polylines(over, [np.round(pp - [0, y0]).astype(np.int32)], False, (0, 0, 255), 1)
top = np.vstack([np.hstack([lab(real.copy(), "raw f531 (half res)"), lab(comp, "composite opacity of the smooth anchors")]),
                 np.hstack([lab(pred, "forward model: smooth anchors over the measured background"), lab(res, "residual x3 (model - raw)")]),
                 np.hstack([lab(over, "red: smooth lash model, cyan: detector strands"), lab(u8(imgs[2][y0:y1]), "OLD (8-mark, before) for reference")])])
def zoom(x0, x1, ya, yb, t):
    tiles = [cv2.resize(lab(a[ya - y0:yb - y0, x0:x1].copy(), ""), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST) for a in (cv2.cvtColor(real, cv2.COLOR_GRAY2BGR), over, cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR), cv2.cvtColor(res, cv2.COLOR_GRAY2BGR))]
    z = np.hstack(tiles); cv2.putText(z, t + ": raw | lash model (red) + detector (cyan) | forward model | residual x3", (5, 22), 0, 0.7, (0, 255, 255), 2); return z
zt = zoom(0, 160, 120, 230, "TEMPORAL third x3"); zn = zoom(470, 630, 80, 190, "NASAL third x3")
W = max(top.shape[1], zt.shape[1]); padw = lambda a: np.pad(a, ((0, 0), (0, W - a.shape[1]), (0, 0)))
cv2.imwrite(MG.OUT + "RENDER_CHECK_f531.png", np.vstack([padw(top), padw(zt), padw(zn)]))
from mc_pose import hp_corr
m = (v["mask"] > 0).astype(np.float32)
for nm, im in zip(["detector strands", "smooth anchors before refinement", "smooth anchors after refinement"], imgs[1:]):
    print("%s: hp corr %.3f, rmse %.2f" % (nm, hp_corr(im, obs, m), float(np.sqrt(np.mean(((im - obs) ** 2)[m > 0])))))
