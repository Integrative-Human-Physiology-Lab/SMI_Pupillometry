# T9 copy of T7's dsm_gradtest.py, unchanged except: DSM = dsm_nvdr (authors' diffshadow + real nvdiffrast), scenes read from T7 dsm/data, outputs to T9 dsm/.
"""DSM light-position gradient check (DSM venv, GPU). Scene: dsm/data/<rid>.npz (validated fixed inputs). J = mean visibility over a
fixed receiver set near the lash shadows. Compares: DSM autograd dJ/d(az, el, log r) | finite differences of DSM J | finite
differences of the EXACT ray-traced J (64-sample 1.2 deg disc source through the lash cylinders). Writes dsm/gradtest.json + pictures."""
import sys, json, math, numpy as np, torch
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code"); import dsm_nvdr as DS, gpu_lock; gpu_lock.acquire('dsmnv_gradtest.py')
O = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/dsm"; OD = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T7_new_families/dsm"; rid = sys.argv[1] if len(sys.argv) > 1 else "R19"
Z = np.load(f"{OD}/data/{rid}.npz"); eyeT = Z["eyeT"]; dev = DS.DEV
def Lgoggle(a, e, lr): return torch.exp(lr) * DS.sdir(a, e)
a0, e0, r0 = math.radians(-1.0), math.radians(8.5), math.log(150.0)
res = {"reopening": rid, "light0": "az -1.0, el +8.5, r 150 mm (L Scratch BA)", "frames": []}
eT = torch.tensor(eyeT, dtype=torch.float32, device=dev)
best = None
import os
VAR = os.environ.get("VAR", "base"); DS.NMAP = int(os.environ.get("NMAP", DS.NMAP)); SF = os.environ.get("SF"); SF = None if SF is None else float(SF)
for fi in ([0] if os.environ.get("FI0") else range(len(Z["frames"]))):
    rec = Z["rec"][Z["fidx"] == fi]; lash = Z["lash"][fi]
    L0 = (Lgoggle(torch.tensor(a0), torch.tensor(e0), torch.tensor(r0)).to(dev) - eT)
    Pd, wd = DS.densify(lash, Z["strand"], Z["point"], Z["width_mm"], step=0.02)
    # segments for the exact reference (original strand sampling)
    A_, B_, Rr = [], [], []
    for s in np.unique(Z["strand"]):
        i = np.where(Z["strand"] == s)[0]; i = i[np.argsort(Z["point"][i])]
        if len(i) < 2 or np.linalg.norm(lash[i[-1]] - lash[i[0]]) > 15: continue
        A_.append(lash[i[:-1]]); B_.append(lash[i[1:]]); Rr.append(Z["width_mm"][i[:-1]] / 2)
    SA = torch.tensor(np.concatenate(A_), dtype=torch.float32, device=dev); SB = torch.tensor(np.concatenate(B_), dtype=torch.float32, device=dev); RAD = torch.tensor(np.concatenate(Rr), dtype=torch.float32, device=dev)
    sub = torch.tensor(rec[::3], dtype=torch.float32, device=dev)
    with torch.no_grad(): ve = DS.exact_visibility(sub, SA, SB, RAD, L0, nsamp=16)
    nsh = int((ve < 0.9).sum()); print(fi, Z["frames"][fi], "receivers", len(sub), "shadowed(exact,16 samp)", nsh, flush=True)
    if best is None or nsh > best[0]: best = (nsh, fi)
fi = best[1]; rec = Z["rec"][Z["fidx"] == fi]; lash = Z["lash"][fi]; pix = Z["pix"][Z["fidx"] == fi]
F = DS.Frame((lash, Z["strand"], Z["point"], Z["width_mm"]), None, rec, (Lgoggle(torch.tensor(a0), torch.tensor(e0), torch.tensor(r0)) - torch.tensor(eyeT, dtype=torch.float32)).numpy())
A_, B_, Rr = [], [], []
for s in np.unique(Z["strand"]):
    i = np.where(Z["strand"] == s)[0]; i = i[np.argsort(Z["point"][i])]
    if len(i) < 2 or np.linalg.norm(lash[i[-1]] - lash[i[0]]) > 15: continue
    A_.append(lash[i[:-1]]); B_.append(lash[i[1:]]); Rr.append(Z["width_mm"][i[:-1]] / 2)
SA = torch.tensor(np.concatenate(A_), dtype=torch.float32, device=dev); SB = torch.tensor(np.concatenate(B_), dtype=torch.float32, device=dev); RAD = torch.tensor(np.concatenate(Rr), dtype=torch.float32, device=dev)
recT = torch.tensor(rec, dtype=torch.float32, device=dev)
with torch.no_grad():
    L0 = Lgoggle(torch.tensor(a0, device=dev), torch.tensor(e0, device=dev), torch.tensor(r0, device=dev)) - eT
    vex = DS.exact_visibility(recT, SA, SB, RAD, L0, nsamp=64); vd = F.visibility(L0)
# fixed receiver set: within the (dilated) exact shadow at L0, plus a ring around it
from scipy.ndimage import binary_dilation
img = np.zeros((540, 726), bool); ij = (pix[:, 1] // 2).astype(int), (pix[:, 0] // 2).astype(int); img[ij] = vex.cpu().numpy() < 0.95
dil = binary_dilation(img, iterations=8); selm = torch.tensor(dil[ij], device=dev)
NLMIN = float(os.environ.get("NLMIN", "-2")); nl = ((L0[None] - recT) / (L0[None] - recT).norm(dim=1, keepdim=True) * recT / recT.norm(dim=1, keepdim=True)).sum(1); selm = selm & (nl > NLMIN); print("selected receivers", int(selm.sum()))
def J_dsm(p): L = Lgoggle(p[0], p[1], p[2]) - eT; return F.visibility(L, sigma_f=SF)[selm].mean()
def J_ex(p):
    with torch.no_grad(): L = Lgoggle(p[0], p[1], p[2]) - eT; return DS.exact_visibility(recT[selm], SA, SB, RAD[...], L, nsamp=256).mean()
p = torch.tensor([a0, e0, r0], device=dev, requires_grad=True); J = J_dsm(p); J.backward(); ad = p.grad.cpu().numpy().tolist()
out = {"frame": int(Z["frames"][fi]), "n_receivers": int(selm.sum()), "J_dsm": float(J), "J_exact": float(J_ex(p.detach())), "ad_dsm": ad}
for hname, h in (("1.0deg", math.radians(1.0)), ("0.5deg", math.radians(0.5)), ("0.25deg", math.radians(0.25))):
    fd_d, fd_e = [], []
    for k in range(3):
        hh = h if k < 2 else h * 2
        dp = torch.zeros(3, device=dev); dp[k] = hh
        with torch.no_grad(): fd_d.append(float((J_dsm(p.detach() + dp) - J_dsm(p.detach() - dp)) / (2 * hh)))
        fd_e.append(float((J_ex(p.detach() + dp) - J_ex(p.detach() - dp)) / (2 * hh)))
    out[f"fd_dsm_{hname}"] = fd_d; out[f"fd_exact_{hname}"] = fd_e
    print(hname, "AD", np.round(ad, 4), "FD dsm", np.round(fd_d, 4), "FD exact", np.round(fd_e, 4), flush=True)
out["units"] = "dJ per radian of az, el; per unit log r (k=2, FD step 2h)"
out["variant"] = dict(NLMIN=NLMIN, VAR=VAR, NMAP=DS.NMAP, sigma_f=SF); json.dump(out, open(f"{O}/gradtest_{rid}_{VAR}.json", "w"), indent=1)
if VAR != "base": sys.exit()
# picture: real | exact | DSM visibility, picture px
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
lin = Z["lin"][Z["fidx"] == fi]
def im(vals):
    a = np.full((540, 726), np.nan); a[ij] = vals; return a
from scipy.ndimage import gaussian_filter
real = im(lin); m = np.isfinite(real); bl = gaussian_filter(np.nan_to_num(real), 10) / np.maximum(gaussian_filter(m.astype(float), 10), 1e-3); rel = real / bl
ys, xs = np.where(m); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
fig, ax = plt.subplots(3, 1, figsize=(14, 12))
for a_, A, t in ((ax[0], rel, "real relative shading (linear light / 20 px blur)"), (ax[1], im(vex.cpu().numpy()), "EXACT ray-traced lash-shadow visibility, light (-1, +8.5)"), (ax[2], im(vd.cpu().numpy()), "DSM (VSM, filtered) visibility, same light")):
    a_.imshow(A[y0:y1, x0:x1], cmap="gray", vmin=0.6 if a_ is ax[0] else 0.0, vmax=1.2 if a_ is ax[0] else 1.0, extent=[2 * x0 + 235, 2 * x1 + 235, 2 * y1, 2 * y0]); a_.set_title(f"{rid} frame {int(Z['frames'][fi])}: {t}  (FULL-FRAME px)")
plt.tight_layout(); plt.savefig(f"{O}/gradtest_{rid}_views.png", dpi=80)


