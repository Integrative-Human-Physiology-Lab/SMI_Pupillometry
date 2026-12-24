# T9 copy of T7's dsm_fit.py, unchanged except: DSM = dsm_nvdr (authors' diffshadow + real nvdiffrast), scenes read from T7 dsm/data, outputs to T9 dsm/.
"""Fit the light (az, el; r fixed 150 mm, not identified by shadows - T4/fullrec) to the REAL reopening frames with DSM gradients
(DSM venv, GPU). Data term (as T4 Mitsuba): real relative shading (linear light / masked 20 px Gaussian) on the sclera receivers vs
the DSM lash-shadow visibility, high-passed the same way; per-frame contrast a_t >= 0 in closed form; loss = 1 - R2 pooled.
Receivers lit at grazing angles (n.l < 0.3 at the start light) are dropped (their DSM gradient is wrong, gradtest).
Train = fullrec lash3d's 8 train reopenings (every 2nd frame). Coarse forward grid + Adam from 4 starts. Writes dsm/fit.json, maps."""
import sys, json, math, time, numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code"); import dsm_nvdr as DS, gpu_lock; gpu_lock.acquire('dsmnv_fit.py')
O = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/dsm"; OD = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T7_new_families/dsm"; dev = DS.DEV; RR = 150.0
TRAIN = ["R19", "R20", "R45", "R47", "R16", "R17", "R18", "R30"]; STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 2
K1 = torch.exp(-torch.arange(-30, 31, device=dev, dtype=torch.float32) ** 2 / (2 * 10.0 ** 2)); K1 = K1 / K1.sum()
def blur(x):
    x = Fn.conv2d(x[None, None], K1[None, None, None, :], padding=(0, 30)); return Fn.conv2d(x, K1[None, None, :, None], padding=(30, 0))[0, 0]
L0g = RR * DS.sdir(torch.tensor(math.radians(-1.0)), torch.tensor(math.radians(8.5))).numpy()
FR = []
for rid in TRAIN:
    Z = np.load(f"{OD}/data/{rid}.npz"); eT = torch.tensor(Z["eyeT"], dtype=torch.float32, device=dev)
    for fi in range(0, len(Z["frames"]), STRIDE):
        m = Z["fidx"] == fi; rec = Z["rec"][m]; pix = Z["pix"][m]; lin = Z["lin"][m]
        F = DS.Frame((Z["lash"][fi], Z["strand"], Z["point"], Z["width_mm"]), None, rec, L0g - Z["eyeT"])
        iy = torch.tensor(pix[:, 1] // 2, dtype=torch.long, device=dev); ix = torch.tensor(pix[:, 0] // 2, dtype=torch.long, device=dev)
        M = torch.zeros(540, 726, device=dev); M[iy, ix] = 1; R = torch.zeros(540, 726, device=dev); R[iy, ix] = torch.tensor(lin, dtype=torch.float32, device=dev)
        bm = blur(M); rel = (R / torch.clamp(blur(R) / torch.clamp(bm, min=1e-3), min=1e-6))[iy, ix] - 1
        F.rid = rid; F.frame = int(Z["frames"][fi]); F.eT = eT; F.iy = iy; F.ix = ix; F.bm = bm; F.rel = rel; F.M = M
        recT = F.rec; F.nrm = recT / recT.norm(dim=1, keepdim=True); FR.append(F)
print("frames", len(FR), flush=True)
def frame_terms(F, Lg, keep):
    Le = Lg - F.eT; v = F.visibility(Le); V = torch.zeros(540, 726, device=dev).index_put((F.iy, F.ix), v)
    mrel = (v / torch.clamp(blur(V)[F.iy, F.ix] / torch.clamp(F.bm[F.iy, F.ix], min=1e-3), min=1e-6)) - 1
    r = F.rel[keep]; mm = mrel[keep]; a = torch.clamp((r * mm).sum() / torch.clamp((mm * mm).sum(), min=1e-9), min=0)
    return ((r - a * mm) ** 2).sum(), (r * r).sum(), a
def masks(Lg):
    out = []
    for F in FR:
        Le = Lg - F.eT; l = (Le[None] - F.rec); l = l / l.norm(dim=1, keepdim=True); out.append(((l * F.nrm).sum(1) > 0.3) & torch.isfinite(F.rel))
    return out
def loss(Lg, ks, per=False):
    num = 0; den = 0; pr = {}
    for F, k in zip(FR, ks):
        if k.sum() < 50: continue
        n, d, a = frame_terms(F, Lg, k); num = num + n; den = den + d
        if per: pr.setdefault(F.rid, [0.0, 0.0]); pr[F.rid][0] += float(n); pr[F.rid][1] += float(d)
    return (num / den, {k: 1 - v[0] / v[1] for k, v in pr.items()}) if per else num / den
out = {"train": TRAIN, "stride": STRIDE, "n_frames": len(FR), "r_mm": RR}
# coarse forward grid (each light with its own n.l mask)
t0 = time.time(); AZ = np.arange(-42, 43, 6.0); EL = np.arange(-18, 43, 6.0); GR = np.full((len(EL), len(AZ)), np.nan)
with torch.no_grad():
    for i, e in enumerate(EL):
        for j, a in enumerate(AZ):
            Lg = RR * DS.sdir(torch.tensor(math.radians(a), device=dev), torch.tensor(math.radians(e), device=dev)); GR[i, j] = 1 - float(loss(Lg, masks(Lg)))
        print("grid el", e, np.round(GR[i], 4), "%.0f s" % (time.time() - t0), flush=True)
out["grid"] = dict(az=AZ.tolist(), el=EL.tolist(), R2=GR.tolist()); ib = np.unravel_index(np.nanargmax(GR), GR.shape); out["grid_best"] = [float(AZ[ib[1]]), float(EL[ib[0]]), float(GR[ib])]
print("grid best", out["grid_best"], flush=True)
# gradient descent from 4 starts
runs = []
for st in [(-1.0, 8.5), (0.0, 0.0), (20.0, -10.0), (-30.0, 25.0), tuple(out["grid_best"][:2])]:
    p = torch.tensor([math.radians(st[0]), math.radians(st[1])], device=dev, requires_grad=True); opt = torch.optim.Adam([p], lr=math.radians(1.5)); hist = []
    ks = masks(RR * DS.sdir(p[0].detach(), p[1].detach()))
    for it in range(30):
        if it % 10 == 0 and it: ks = masks(RR * DS.sdir(p[0].detach(), p[1].detach()))   # refresh the lit-receiver mask
        opt.zero_grad(); den = float(sum(float((F.rel[k] ** 2).sum()) for F, k in zip(FR, ks) if k.sum() >= 50)); num = 0.0
        for F, k in zip(FR, ks):
            if k.sum() < 50: continue
            n_, _, _ = frame_terms(F, RR * DS.sdir(p[0], p[1]), k); (n_ / den).backward(); num += float(n_)
        J = torch.tensor(num / den); p.grad.nan_to_num_(0.0); g = p.grad.detach().cpu().numpy().copy(); opt.step()
        hist.append((math.degrees(float(p[0])), math.degrees(float(p[1])), 1 - float(J), float(np.degrees(np.abs(g).max()))))
    with torch.no_grad(): Lg = RR * DS.sdir(p[0], p[1]); J, per = loss(Lg, masks(Lg), per=True)
    runs.append(dict(start=st, end=[math.degrees(float(p[0])), math.degrees(float(p[1]))], R2=1 - float(J), per_reopening_R2=per, history=hist[::3]))
    print("start", st, "-> az %.1f el %.1f R2 %.4f" % (*runs[-1]["end"], runs[-1]["R2"]), "grad never 0:", all(h[3] > 0 for h in hist), "%.0f s" % (time.time() - t0), flush=True)
out["runs"] = runs; bi = int(np.argmax([r["R2"] for r in runs])); out["best"] = runs[bi]["end"] + [runs[bi]["R2"]]
for name, (a, e) in {"L Scratch BA (-1.0, +8.5)": (-1.0, 8.5), "fullrec lash3d (-8.4, +14.3)": (-8.4, 14.3), "camera (0, 0)": (0.0, 0.0)}.items():
    with torch.no_grad(): Lg = RR * DS.sdir(torch.tensor(math.radians(a), device=dev), torch.tensor(math.radians(e), device=dev)); out.setdefault("refs", {})[name] = 1 - float(loss(Lg, masks(Lg)))
json.dump(out, open(f"{O}/fit.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("grid_best", "best", "refs")}), flush=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.figure(figsize=(9, 6)); plt.imshow(100 * GR, origin="lower", extent=[AZ[0] - 3, AZ[-1] + 3, EL[0] - 3, EL[-1] + 3], cmap="viridis"); plt.colorbar(label="R2 % (train, pooled)")
for r in runs: h = np.array(r["history"]); plt.plot(h[:, 0], h[:, 1], "w.-", lw=1); plt.plot(*r["end"], "r*", ms=10)
plt.plot(-1, 8.5, "c+", ms=14); plt.plot(-8.4, 14.3, "mx", ms=10); plt.xlabel("az deg (+ nasal)"); plt.ylabel("el deg"); plt.title("DSM light fit on 8 train reopenings: grid R2 + Adam paths (white), ends (red *), cyan + = L Scratch BA, magenta x = lash3d")
plt.tight_layout(); plt.savefig(f"{O}/DSM_FIT_MAP.png", dpi=90)


