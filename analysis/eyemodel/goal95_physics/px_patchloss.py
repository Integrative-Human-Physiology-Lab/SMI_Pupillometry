"""THE NICE SHADOW AS A CONSTRAINT ON THE STRANDS (switchable). Self-contained: needs only torch, px_shadow and data/patch_pairs.npz.
  loss = PatchShadowLoss(light="T_mirror", motion="slide", device=...); l = loss(P, w, rho)              # 1 - mean correlation over random FIT lid openings
  loss.heldout(P, w, rho) -> correlation per HELD-OUT sample (never optimise this)
P (N, K, 3) goggle mm at the f531 lid pose, w full width mm, rho opacity 0-1; gradient reaches all three. `python px_patchloss.py export` rebuilds the pairs."""
import os, sys, numpy as np, torch
OUTD = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/data/"; F, CAMP = None, None
class PatchShadowLoss(torch.nn.Module):
    def __init__(s, light="T_mirror", motion="slide", rl=4.0, n=3, device="cpu", file=OUTD + "patch_pairs.npz"):
        super().__init__(); z = np.load(file, allow_pickle=True); t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device); s.L = t(z["light_" + light] if isinstance(light, str) else light); s.rl, s.n = rl, n; M = z["M"] if motion == "tilt" else np.broadcast_to(np.eye(3), z["M"].shape)
        s.M, s.piv, s.off, s.T, s.R, s.C, s.o, s.m, s.g, s.R0, s.T0, s.K = t(M), t(z["pivot"]), t(z["root"]), t(z["T"]), t(z["R"]), t(z["cam_pos"]), t(z["obs"]), torch.as_tensor(z["mask"], device=device), t(z["grid"]), t(z["R0"]), t(z["T0"]), t(z["proj"]); s.fit = np.where(z["fit"])[0]; s.held = np.where(~z["fit"])[0]; s.f, s.sc, s.shape = float(z["F"]), float(z["F"]) / 72.0, tuple(z["shape"]); k = torch.arange(-20, 21, device=device, dtype=torch.float32); k = torch.exp(-k ** 2 / 72); s.k = k / k.sum(); s.rng = np.random.default_rng(0)
    def blur(s, v): v = v[None, None]; v = torch.nn.functional.conv2d(v, s.k[None, None, :, None], padding=(20, 0)); return torch.nn.functional.conv2d(v, s.k[None, None, None], padding=(0, 20))[0, 0]
    def hp(s, v, m): w = m.float(); v = v * w; return (v - s.blur(v) / s.blur(w).clamp(min=1e-3)) * w
    def shadow(s, P, w, rho, i):
        """transmission of the lash shadow on the patch grid (eye-registered to f531) in sample i"""
        import px_shadow as PS
        Y = s.off[i] + (P - s.piv) @ s.M[i].T + s.T[i]; lv = Y - s.L; lp = lv.norm(dim=-1); d = lv / lp[..., None]; oc = s.L - s.T[i]; b = (d * oc).sum(-1); q = b * b - (oc @ oc - 144.0); ok = q > 1e-3; ln = -b - torch.sqrt(q.clamp(min=1e-3)); X = s.L + ln[..., None] * d; n = (X - s.T[i]) / 12; ok = ok & (ln > lp) & ((n * -d).sum(-1) > .05); X = ((X - s.T[i]) @ s.R[i]) @ s.R0.T + s.T0; h = torch.cat([X, torch.ones_like(X[..., :1])], -1) @ s.K.T; uv = h[..., :2] / h[..., 2:]
        sig = torch.sqrt((s.rl / 2 * (ln - lp).clamp(min=0) / lp * s.sc) ** 2 + 4); return PS.curve_T(uv, ok.detach(), w / 2 * ln / lp * s.sc, sig, rho, s.g).reshape(s.shape)
    def corr(s, P, w, rho, i): v = s.hp(-torch.log(s.shadow(P, w, rho, i).clamp(.05, 1)), s.m[i]); o = s.o[i]; return (v * o).sum() / torch.sqrt((v * v).sum() * (o * o).sum() + 1e-6)
    def forward(s, P, w, rho): return 1 - torch.stack([s.corr(P, w, rho, int(i)) for i in s.rng.choice(s.fit, s.n, replace=False)]).mean()
    @torch.no_grad()
    def heldout(s, P, w, rho): return np.array([float(s.corr(P, w, rho, int(i))) for i in s.held])
def export():
    """pairs = lid openings at which the patch is measured; FIT even 5-minute blocks, HELD-OUT odd blocks"""
    from px_casters import R, tr, obs, ML, TJ, RJ, P531, CAM, proj, S, gx, gy, grid, XR; from scipy.spatial.transform import Rotation as Ro
    r = np.random.default_rng(5); I = []
    for t, n in ((True, 6), (False, 6)):
        for lo in np.arange(-7, 13, 2.5): k = np.where((tr == t) & (R[:, 1] >= lo) & (R[:, 1] < lo + 2.5))[0]; I += list(r.choice(k, min(n, len(k)), replace=False))
    o = [obs(i) for i in I]; X = np.random.default_rng(0).normal(size=(60, 3)) * 4 + P531.T - np.array([0, 0, 12]); uv = proj(X); H = np.concatenate([X, np.ones((60, 1))], 1); A = np.concatenate([np.concatenate([H, 0 * H, -uv[:, :1] * H], 1), np.concatenate([0 * H, H, -uv[:, 1:] * H], 1)]); K = np.linalg.svd(A)[2][-1].reshape(3, 4); e = H @ K.T; print("pinhole matrix error px", np.abs(e[:, :2] / e[:, 2:] - uv).max())
    np.savez(OUTD + "patch_pairs.npz", M=np.stack([Ro.from_rotvec(ML._rv[i]).as_matrix() for i in I]), pivot=XR, root=ML._root[I], T=TJ[I], R=RJ[I], R0=P531.R, T0=P531.T, cam_pos=CAM.pos, proj=K, F=CAM.F, obs=np.stack([a for a, _ in o]), mask=np.stack([b for _, b in o]), grid=grid, shape=gx.shape, fit=tr[I], opening=R[I, 1], darkness=R[I, 3], quality=R[I, 14], sample=R[I, 0], **{"light_" + k: v for k, v in S.items()}); print("pairs", len(I), "fit", int(tr[I].sum()))
if __name__ == "__main__": export()
