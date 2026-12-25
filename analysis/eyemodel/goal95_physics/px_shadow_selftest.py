"""px_shadow against brute force: a curved lash (0.09 mm, 7 mm) over the nasal sclera, near nasal LED as a disc r 0.75 mm (300 samples), exact
tube test per ray, then the camera blur. Also d(shadow)/d(depth) by autograd against finite differences."""
from px_common import *
import px_shadow as PS, torch
E = PS.Eye(CAM); root = eye_hit(rays(np.array([1090.]), np.array([360.])), P531)[0][0]; t = np.linspace(0, 1, 21)[:, None]; P = root + t * np.array([-0.5, 1.2, -6.0]) + t ** 2 * np.array([0.0, 1.8, 0.3]) + np.array([0, .3, -1.2]); L = LED["Nnear"]; w = 0.09
q, ok, mag, gap, sc, cor = PS.shadow_curve(torch.tensor(P[None], dtype=torch.float32), torch.tensor(L, dtype=torch.float32), E); print("shadow px root / tip", q[0, 0].numpy().round(1), q[0, -1].numpy().round(1), "gap mm", gap[0, ::5].numpy().round(2), "ok", ok[0].numpy().mean())
c = q[0][ok[0]].mean(0).numpy(); x, y = np.meshgrid(np.arange(c[0] - 45, c[0] + 45, 1.0), np.arange(c[1] - 45, c[1] + 45, 1.0)); S, n, _ = eye_hit(rays(x, y), P531); S = S.reshape(-1, 3)
rng = np.random.default_rng(0); d = unit(root - L); a = unit(np.cross(d, [0, 1, 0])); b = np.cross(d, a); r_ = 0.75 * np.sqrt(rng.random(300)); th = rng.random(300) * 2 * np.pi; vis = np.zeros(len(S))
for r, h in zip(r_, th):
    o = L + r * (np.cos(h) * a + np.sin(h) * b); u = S - o; hit = np.zeros(len(S), bool)
    for k in range(20):                                       # segment-segment distance, infinite-precision enough for thin tubes
        p0, v = P[k], P[k + 1] - P[k]; w0 = o - p0; A = (u * u).sum(1); B = u @ v; C = v @ v; D = u @ w0; F = v @ w0; de = A * C - B * B; sc_ = np.clip((B * F - C * D) / de, 0, 1); tc = np.clip((A * F - B * D) / de, 0, 1); hit |= np.linalg.norm(w0 + sc_[:, None] * u - tc[:, None] * v, axis=1) < w / 2
    vis += ~hit
T0 = cv2.GaussianBlur((vis / 300).reshape(x.shape).astype(np.float32), (0, 0), 2.0); Tm = PS.shadow_T(torch.tensor(P[None], dtype=torch.float32), torch.tensor([w]), torch.tensor([0.98]), torch.tensor(L, dtype=torch.float32), E, torch.tensor(np.stack([x.ravel(), y.ravel()], 1), dtype=torch.float32), rl=0.75)[0].numpy().reshape(x.shape)
m = np.s_[8:-8, 8:-8]; A, B = 1 - T0[m], 1 - Tm[m]; print("depth max brute %.3f model %.3f; corr %.4f; rms %.4f" % (A.max(), B.max(), np.corrcoef(A.ravel(), B.ravel())[0, 1], np.sqrt(((A - B) ** 2).mean())))
X = torch.tensor(P[None], dtype=torch.float64); E.__dict__.update({k: v.double() for k, v in E.__dict__.items() if torch.is_tensor(v)}); Ld = torch.tensor(L); f = lambda z: PS.shadow_curve(X + torch.tensor([0, 0, 1.0]) * z, Ld, E)[0][0, 10, 0]; z = torch.tensor(0.0, dtype=torch.float64, requires_grad=True); f(z).backward(); print("d shadow_x / d depth: autograd %.3f, finite %.3f px/mm" % (z.grad, (f(torch.tensor(1e-4)) - f(torch.tensor(-1e-4))).item() / 2e-4))
