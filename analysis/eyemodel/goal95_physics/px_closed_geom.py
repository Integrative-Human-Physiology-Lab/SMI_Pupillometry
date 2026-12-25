"""CPU re-implementation of the closed model's strand placement (goal95/closed/cs_strands.py, read only; frozen copies data/snap_*.npz):
strands of tag -> per held-out frame px polylines (full picture px), 3D points (closed frame, mm), sigma width mm, absorbance, radiance."""
import os, sys; os.environ["CL_CPU"] = "1"; os.environ["DEV"] = os.environ.get("DEV", "1")
R0 = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/"; sys.path.insert(0, R0 + "goal95/closed"); sys.path.insert(0, R0 + "closure"); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code")
import numpy as np, torch
_a = sys.argv; import cs_core as CC; torch.set_grad_enabled(False); torch.set_num_threads(2)
from scipy.interpolate import BSpline
Fn = torch.nn.functional; NC, NS, R_SK = 7, 20, 13.36; SNAP = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/data/snap_"
_kn = np.r_[[0] * 4, np.linspace(0, 1, NC - 2)[1:-1], [1] * 4]; _u = np.linspace(0, 1, NS + 1); _u[-1] -= 1e-9; BM = CC.T32(np.stack([BSpline(_kn, np.eye(NC)[i], 3)(_u) for i in range(NC)], 1))
def samp_g(P, u, v):
    g = torch.stack([u / (CC.Ww - 1) * 2 - 1, (v - CC.Y0 + CC.PAD) / (CC.Hh + 2 * CC.PAD - 1) * 2 - 1], -1)[None]; return Fn.grid_sample(P[None], g, mode="bicubic", padding_mode="border", align_corners=True)[0]
class Model:
    def __init__(s, tag):
        z = np.load(SNAP + f"str_{tag}.npz"); s.z = {k: CC.T32(z[k]) for k in z.files if z[k].dtype.kind == "f"}; s.TR = [int(x) for x in z["TR"]]; s.HE = [int(x) for x in z["HE"]]; CC.TR = s.TR; CC.P0T = np.stack([CC.pose0(g) for g in s.TR]); s.pred = np.load(SNAP + f"str_{tag}_std_pred.npz")
    def frame(s, g):
        z = s.z; p = CC.init_pose(g, z["p"]); zz = CC.gp_lat(g, z["z"]); out = {}
        for nm, F_ in (("up", "PU"), ("lo", "PB")):
            Rm, tv = (CC.Rt(p), p[3:6]) if nm == "up" else (torch.eye(3), torch.zeros(3)); q = BM @ z[nm + "_c"]; h = Fn.interpolate(z[nm + "_h"][:, None], size=NS + 1, mode="linear", align_corners=True)[:, 0]; dr = CC.ray(q[..., 0], q[..., 1]); b = (dr * CC.C0).sum(-1); cc = (CC.C0 ** 2).sum() - (R_SK + h) ** 2
            X = (CC.C0 + dr * (-b - torch.sqrt(torch.clamp(b * b - cc, min=1e-4)))[..., None]) @ Rm.T + tv; u, v, dep = CC.proj(X); x = torch.stack([u, v], -1); D = samp_g((zz[:, None, None, None] * z[F_]).sum(0), q[..., 0], q[..., 1]).permute(1, 2, 0)
            sg = torch.relu(torch.linspace(0, 1, NS + 1) - 1 / 3) * 1.5; mt = (zz[:, None, None] * z[nm + "_m"]).sum(1)[:, 0]; x = x + D + (sg ** 2)[None, :, None] * mt[:, None]
            sx = CC.WP - 1 - x[..., 0]; sy = CC.HP - x[..., 1]; X2 = CC.C0 + dep[..., None] * (CC.FW + CC.RT * ((sx - CC.WP / 2) / CC.FPX)[..., None] + CC.UP * ((sy - CC.HP / 2) / CC.FPX)[..., None]); f = lambda a, n: Fn.interpolate(a[:, None], size=n, mode="linear", align_corners=True)[:, 0]
            out[nm] = dict(q=x, X=X2, z=dep, sw=torch.exp(f(z[nm + "_lw"], NS + 1)), a=torch.exp(f(z[nm + "_la"], NS + 1)), r=torch.exp(f(z[nm + "_lr"], NS + 1)))
        return out
if __name__ == "__main__":
    import cv2, px_shadow as PS
    for tag, box in (("crop_s2", (1200, 1440, 785, 1035)), ("f_s", (600, 1200, 760, 1060))):
        M = Model(tag); g = M.HE[len(M.HE) // 2]; F = M.frame(g); x0, x1, y0, y1 = box; X, Y = torch.meshgrid(torch.arange(x0, x1, 2.), torch.arange(y0, y1, 2.), indexing="xy"); G = torch.stack([X.ravel(), Y.ravel()], 1); D = 0
        for nm in ("up", "lo"): s = F[nm]; w = s["sw"]; sw = torch.sqrt(w ** 2 + 1.06 ** 2 + .5); dark = (s["r"] < 0.03).float(); D = D - torch.log(PS.curve_T(s["q"], torch.ones(s["q"].shape[:2], dtype=bool), sw * 0.3, sw, (1 - torch.exp(-s["a"] * w / sw)).clamp(max=.97) * dark * 3, G))
        D = D.reshape(X.shape).numpy(); P = M.pred[str(g)][y0 - CC.Y0:y1 - CC.Y0:2, x0:x1:2]; O = CC.IA[CC.ix[g]][y0 - CC.Y0:y1 - CC.Y0:2, x0:x1:2]; hp = lambda a: a - cv2.GaussianBlur(a.astype(np.float32), (0, 0), 8); A = -hp(np.log(np.clip(P - 14, 3, None))); B = hp(D.astype(np.float32)); best = max((np.corrcoef(A[20:-20, 20:-20].ravel(), np.roll(np.roll(B, dy, 0), dx, 1)[20:-20, 20:-20].ravel())[0, 1], 2 * dx, 2 * dy) for dy in range(-8, 9) for dx in range(-8, 9))
        print(tag, "frame", g, "strands", {k: len(F[k]["q"]) for k in F}, "my splat vs their render: r at 0 %.2f, best %.2f at shift (%d, %d) px" % (np.corrcoef(A.ravel(), B.ravel())[0, 1], *best)); out = [cv2.resize(np.clip(k, 0, 255).astype(np.uint8), None, fx=2.4, fy=2.4) for k in (O * 1.5, P * 1.5, 128 - 200 * B)]; cv2.imwrite(f"D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/REVIEW/c0_{tag}.png", np.hstack(out))
