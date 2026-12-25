"""THE TEST THAT COUNTS: the centreline job's nasal lashes (goal95/centreline/casters_nasal_20261225.npz, observed vertices, confidence >= 1; 16 depth
draws, identical in the f531 image) cast by each light onto the sclera at many lid openings. Selection (depth draw or a common depth shift, light softness)
on TRAIN blocks; score = correlation of -log T with -log S, high-passed at 24 px, in the patch window, on HELD-OUT blocks. The same selection for wrong
lights and for shuffled strands (each slid along the lid by its own 0.7-4 mm; 12 shuffles). Motion of the fringe: rotate / sheet."""
from px_source import *
import px_shadow as PS, px_mctest as MT, px_motion_lib as ML, torch, time
torch.set_num_threads(2); torch.set_grad_enabled(False); TT = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)
c = np.load(DA.LM + "goal95/centreline/casters_nasal_20261225.npz", allow_pickle=True); conf = c["confidence"]; keep = np.where((conf >= 1) & ~c["clump"] | (conf == 2))[0]; OBS = c["observed"][keep]; RAD = c["radius_mm"][keep]; ABS = np.clip(c["absorption"][keep], .05, .9); PS16 = c["pts_mm_samples"][keep]; print("strands", len(keep), "conf 2:", (conf[keep] == 2).sum())
z = MT.load("nasal"); rng = np.random.default_rng(0); gx, gy = np.meshgrid(np.arange(930, 1125, 4.), np.arange(300, 580, 4.)); grid = np.stack([gx.ravel(), gy.ravel()], 1)
def hp(v, m): f = lambda q: cv2.GaussianBlur(q.astype(np.float32), (0, 0), 6); w = m.astype(np.float32); q = np.where(m, v, 0); return np.where(m, q - f(q) / np.maximum(f(w), 1e-3), 0)
def obs(i):
    j = int(R[i, 0]); S_ = nblur(z["W"][j], 3) / z["gain"][j] / z["A"]; s = cv2.remap(S_.astype(np.float32), ((gx - z["x"][0, 0]) / 2).astype(np.float32), ((gy - z["y"][0, 0]) / 2).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan); m = np.isfinite(s) & (gy < R[i, 7] + 50) & (gy > R[i, 7] - 110); return hp(-np.log(np.clip(s, .1, 3)), m), m
def pick(t, n):
    out = []
    for lo in np.arange(-7, 13, 20 / n): k = np.where((tr == t) & (R[:, 1] >= lo) & (R[:, 1] < lo + 20 / n))[0]; out += list(rng.choice(k, min(1, len(k)), replace=False))
    return out
ITR, IHO = pick(True, 9), pick(False, 18); OB = {i: obs(i) for i in ITR + IHO}
def predict(P, L, i, k, rl):
    """strands P (N, K, 3) at the f531 pose -> high-passed -log T on the grid in sample i"""
    Y = ML.move(P.reshape(-1, 3), i, k).reshape(P.shape); d = unit(Y - L); s = sph(np.broadcast_to(L, Y.shape), d, TJ[i], SCL_R)[0]; S3 = L + s[..., None] * d; lp = np.linalg.norm(Y - L, axis=-1); q = proj(((S3 - TJ[i]) @ RJ[i]) @ P531.R.T + P531.T); ok = np.isfinite(q).all(-1) & (s > lp) & OBS & (((unit(S3 - TJ[i])) * -d).sum(-1) > .05); sc = CAM.F / 72.0; sig = np.sqrt((rl / 2 * np.nan_to_num(s - lp) / lp * sc) ** 2 + 2.0 ** 2)
    T = PS.curve_T(TT(np.nan_to_num(q)), torch.as_tensor(ok), TT(RAD * np.nan_to_num(s / lp) * sc), TT(sig), TT(ABS), TT(grid)).numpy().reshape(gx.shape); o, m = OB[i]; h = hp(-np.log(np.clip(T, .05, 1)), m); return float((h * o)[m].sum() / np.sqrt((h[m] ** 2).sum() * (o[m] ** 2).sum() + 1e-9)) if (h[m] ** 2).sum() > 1e-6 else 0.0
def shuffle(P, seed): r = np.random.default_rng(seed); ds = r.choice([-1, 1], len(P)) * r.uniform(.7, 4, len(P)) / 13; Q = P - P531.T; cs, sn = np.cos(ds)[:, None], np.sin(ds)[:, None]; return np.stack([Q[..., 0] * cs - Q[..., 2] * sn, Q[..., 1], Q[..., 0] * sn + Q[..., 2] * cs], -1) + P531.T
def select(L, k, seed=None):
    best = (-9,)
    for d in range(0, 16, 2):
        P = PS16[:, d] if seed is None else shuffle(PS16[:, d], seed)
        for rl in (.75, 4.0): v = np.mean([predict(P, L, i, k, rl) for i in ITR]); best = max(best, (v, d, rl))
    P = PS16[:, best[1]] if seed is None else shuffle(PS16[:, best[1]], seed); return best[0], float(np.mean([predict(P, L, i, k, best[2]) for i in IHO])), best[1:]
if __name__ == "__main__":
    A = dict(S); A.pop("LED_T"); A.update({"free az 70 el -10": 1e3 * np.array([-.925, -.174, -.337]), "free az -10 el 10": 1e3 * np.array([.171, .174, -.97]), "wrong az 20 el 40": 40 * np.array([-.26, .64, -.72]), "wrong az 70 el 50": 60 * np.array([-.6, .77, -.22])}); J = {}; t0 = time.time(); print("train samples", len(ITR), "held", len(IHO), flush=True)
    for k in (1.0, 0.0):
        for nm, L in A.items():
            a = select(L, k); nl = [select(L, k, s)[1] for s in range(12 if not nm.startswith("wrong") else 4)]; J[f"{nm}|{k}"] = dict(train=a[0], held=a[1], sel=a[2], null=nl); print("k %.0f %-20s train %.3f HELD %.3f (draw %d, source r %.2f) | shuffled held: median %.3f max %.3f -> beats %d of %d   %.0fs" % (k, nm, a[0], a[1], *a[2], np.median(nl), max(nl), sum(a[1] > v for v in nl), len(nl), time.time() - t0), flush=True)
    json.dump(J, open(OUT + "casters_test.json", "w"), indent=1, default=float)
