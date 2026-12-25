"""All usable closed frames of C1 (CPU). Out of training: closed_held (51), creep_held (19), each +-2 frames (H.264 guard); frames whose margin mask is < 2000 px or pose non-finite.
Everything else is kept and WEIGHTED: w = 1/(1+(blur/3 px)^2) * 1/(1+(margin residual/3 px)^2); blur = image speed of the margin (smoothed pose) x 12 ms / 33.3 ms."""
import sys, os, json, numpy as np; os.environ["CL_CPU"] = "1"
sys.path.insert(0, r"D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code"); from c1data import *
from scipy.ndimage import median_filter, gaussian_filter1d
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; D = C1(); Y = D.YC0; f, P, r = D.cp["frames"], D.cp["pose"], D.cp["resid"]
ev = set(D.sets["closed_held"]) | set(D.sets["creep_held"]); guard = {g + k for g in ev for k in range(-2, 3)}
Ps = gaussian_filter1d(median_filter(P, (3, 1)), 1.0, axis=0); V = np.gradient(Ps, axis=0) * 12 / 33.3                    # pose change during the exposure
mr = D.cp["ref_margin"]; ok = np.isfinite(mr[:, 1]); X = C0 + ray(T32(mr[ok, 0]), T32(mr[ok, 1])) * 1.0
d = ray(T32(mr[ok, 0]), T32(mr[ok, 1])); b = (d * C0).sum(-1); X = C0 + d * (-b - torch.sqrt((b * b - (C0 * C0).sum() + 15.4 ** 2).clamp(min=1e-3)))[:, None]
def px(p): R = Rz(T32(p[1]) * D2R) @ Rx(T32(p[0]) * D2R); u, v, _ = proj(X @ R.T + T32([p[2], p[3], 0.0])); return np.stack([u.numpy(), v.numpy()], 1)
G, I, M, W, B, why = [], [], [], [], [], dict(evaluation=0, guard=0, pose=0, mask=0)
for i, g in enumerate(f):
    g = int(g)
    if g in ev: why["evaluation"] += 1; continue
    if g in guard: why["guard"] += 1; continue
    if not np.all(np.isfinite(P[i])) or r[i] > 12: why["pose"] += 1; continue
    im = D.frame(g); m = D.mask_closed(im)
    if m.sum() < 2000: why["mask"] += 1; continue
    bl = float(np.median(np.linalg.norm(px(Ps[i] + V[i] / 2) - px(Ps[i] - V[i] / 2), axis=1))); w = 1 / (1 + (bl / 3) ** 2) / (1 + (r[i] / 3) ** 2)
    G.append(g); I.append(np.round(im[Y:]).astype(np.uint8)); M.append(np.packbits(m)); W.append(w); B.append(V[i])
W = np.array(W); st = dict(available=len(f), used=len(G), effective=float(W.sum() / W.max()), downweighted_below_half_of_max=int((W < 0.5 * W.max()).sum()), excluded=why)
json.dump(dict(note=__doc__, **st), open(O + "frames_all.json", "w"), indent=1); np.savez(O + "frames_all.npz", g=np.array(G), I=np.array(I), M=np.array(M), w=W, dpose=np.array(B)); print(st)
