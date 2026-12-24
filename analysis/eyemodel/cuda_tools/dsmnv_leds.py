"""Direct physical test: the refit goggle LEDs as the ONLY lights, with real DSM (diffshadow + nvdiffrast). DSM venv, GPU.
Same scenes, frames (8 train reopenings, every 2nd frame), receivers, data term and high-pass as dsmnv_fit.py (= T7 dsm_fit):
real relative shading vs DSM lash-shadow visibility, both high-passed by the masked 20 px Gaussian. Two lights -> per-frame
non-negative weights (a_T, a_N) by 2-variable NNLS; R2 pooled. Lights (goggle frame, mm; each frame uses L - eyeT as T7):
  LED_T, LED_N  = LASH_MATCH/light_model/PROPOSED_RIG_LEDS.json (glint refit, 1.8 px held-out)
  LED_T28       = HOT_MIRROR/RESULTS.md row D = 28 mm (temporal LED 17.8 mm from its glint, consistent with the medium glint)
Then: the two LED POSITIONS freed (6 parameters, start at the refit) and optimised with DSM gradients (Adam, 30 iterations),
to see whether the pixel data pull them anywhere physical. Writes dsm/leds.json + dsm/LEDS_VIEWS.png."""
import sys, json, math, time, numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code"); import dsm_nvdr as DS, gpu_lock; gpu_lock.acquire("dsmnv_leds.py")
O = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/dsm"; OD = "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T7_new_families/dsm"; dev = DS.DEV
TRAIN = ["R19", "R20", "R45", "R47", "R16", "R17", "R18", "R30"]; STRIDE = 2
J = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/PROPOSED_RIG_LEDS.json"))
LIGHTS = {"LED_T": np.array(J["LED_temporal"]["pos_mm"]), "LED_N": np.array(J["LED_nasal"]["pos_mm"]), "LED_T28": np.array([19.8, -2.1, -21.4]),
          "BA (-1, +8.5, 150)": 150.0 * DS.sdir(torch.tensor(math.radians(-1.0)), torch.tensor(math.radians(8.5))).numpy()}
K1 = torch.exp(-torch.arange(-30, 31, device=dev, dtype=torch.float32) ** 2 / (2 * 10.0 ** 2)); K1 = K1 / K1.sum()
def blur(x):
    x = Fn.conv2d(x[None, None], K1[None, None, None, :], padding=(0, 30)); return Fn.conv2d(x, K1[None, None, :, None], padding=(30, 0))[0, 0]
FR = []
for rid in TRAIN:
    Z = np.load(f"{OD}/data/{rid}.npz"); eT = Z["eyeT"]
    for fi in range(0, len(Z["frames"]), STRIDE):
        m = Z["fidx"] == fi; rec = Z["rec"][m]; pix = Z["pix"][m]; lin = Z["lin"][m]
        fr = dict(rid=rid, frame=int(Z["frames"][fi]), eT=torch.tensor(eT, dtype=torch.float32, device=dev))
        fr["F"] = {n: DS.Frame((Z["lash"][fi], Z["strand"], Z["point"], Z["width_mm"]), None, rec, L - eT) for n, L in LIGHTS.items()}
        iy = torch.tensor(pix[:, 1] // 2, dtype=torch.long, device=dev); ix = torch.tensor(pix[:, 0] // 2, dtype=torch.long, device=dev)
        M = torch.zeros(540, 726, device=dev); M[iy, ix] = 1; R = torch.zeros(540, 726, device=dev); R[iy, ix] = torch.tensor(lin, dtype=torch.float32, device=dev)
        bm = blur(M); fr.update(iy=iy, ix=ix, bm=bm, rel=(R / torch.clamp(blur(R) / torch.clamp(bm, min=1e-3), min=1e-6))[iy, ix] - 1, pix=pix)
        rT = torch.tensor(rec, dtype=torch.float32, device=dev); fr["rec"] = rT; fr["nrm"] = rT / rT.norm(dim=1, keepdim=True); FR.append(fr)
print("frames", len(FR), flush=True)
def mrel(fr, name, Lg):
    F = fr["F"][name]; Le = Lg - fr["eT"]; v = F.visibility(Le); V = torch.zeros(540, 726, device=dev).index_put((fr["iy"], fr["ix"]), v)
    return (v / torch.clamp(blur(V)[fr["iy"], fr["ix"]] / torch.clamp(fr["bm"][fr["iy"], fr["ix"]], min=1e-3), min=1e-6)) - 1, v
def lit(fr, Lg):
    l = (Lg - fr["eT"])[None] - fr["rec"]; l = l / l.norm(dim=1, keepdim=True); return (l * fr["nrm"]).sum(1)
def nnls2(r, A):
    """min |r - A a|^2, a >= 0, A (n, k<=2)"""
    best = (float((r * r).sum()), torch.zeros(A.shape[1], device=dev))
    cands = [[0], [1], [0, 1]] if A.shape[1] == 2 else [[0]]
    for S in cands:
        As = A[:, S]; a = torch.linalg.lstsq(As, r[:, None]).solution[:, 0]
        if (a < 0).any(): continue
        e = float(((r - As @ a) ** 2).sum())
        if e < best[0]: aa = torch.zeros(A.shape[1], device=dev); aa[S] = a; best = (e, aa)
    return best
def score(names, Ls, per=False):
    num = den = 0.0; coeff = []; shadowed = {n: 0 for n in names}; nrec = 0
    for fr in FR:
        cols = []; keep = torch.isfinite(fr["rel"])
        for n, L in zip(names, Ls):
            mr, v = mrel(fr, n, L); cols.append(torch.where(lit(fr, L) > 0.3, mr, torch.zeros_like(mr))); shadowed[n] += int((v < 0.95).sum())
        A = torch.stack(cols, 1)[keep]; r = fr["rel"][keep]; e, a = nnls2(r, A); num += e; den += float((r * r).sum()); coeff.append(a.cpu().numpy().tolist()); nrec += int(keep.sum())
    return dict(R2=1 - num / den, coeff_median=np.median(np.array(coeff), 0).tolist(), shadowed_receiver_frac={n: shadowed[n] / nrec for n in names})
out = dict(note=__doc__, frames=len(FR))
with torch.no_grad():
    for combo in (["BA (-1, +8.5, 150)"], ["LED_T"], ["LED_N"], ["LED_T28"], ["LED_T", "LED_N"], ["LED_T28", "LED_N"]):
        Ls = [torch.tensor(LIGHTS[n], dtype=torch.float32, device=dev) for n in combo]; res = score(combo, Ls); out[" + ".join(combo)] = res
        print(" + ".join(combo), json.dumps(res), flush=True)
# free LED positions, DSM gradients
p = torch.tensor(np.r_[LIGHTS["LED_T"], LIGHTS["LED_N"]], dtype=torch.float32, device=dev, requires_grad=True); optim = torch.optim.Adam([p], lr=1.0); hist = []; t0 = time.time()
for it in range(30):
    optim.zero_grad(); den = sum(float((fr["rel"][torch.isfinite(fr["rel"])] ** 2).sum()) for fr in FR); num = 0.0
    for fr in FR:
        keep = torch.isfinite(fr["rel"]); r = fr["rel"][keep]; cols = []
        for k, n in enumerate(("LED_T", "LED_N")):
            mr, _ = mrel(fr, n, p[3 * k:3 * k + 3]); cols.append(torch.where(lit(fr, p[3 * k:3 * k + 3].detach()) > 0.3, mr, torch.zeros_like(mr)))
        A = torch.stack(cols, 1)[keep]
        with torch.no_grad(): _, a = nnls2(r, A)
        e = ((r - A @ a) ** 2).sum(); (e / den).backward(); num += float(e)
    g = p.grad.detach().cpu().numpy().copy(); p.grad.nan_to_num_(0.0); optim.step()
    hist.append(dict(it=it, R2=1 - num / den, pos=p.detach().cpu().numpy().round(2).tolist(), grad_norm=float(np.linalg.norm(g))))
    if it % 5 == 0 or it == 29: print(hist[-1], "%.0f s" % (time.time() - t0), flush=True)
out["free_led_fit"] = dict(start=np.r_[LIGHTS["LED_T"], LIGHTS["LED_N"]].tolist(), history=hist, end=hist[-1]["pos"])
with torch.no_grad():
    Ls = [p[:3].detach(), p[3:].detach()]
    # the Frames' light-space fov was set for the start lights; refresh if moved far
    out["free_led_fit"]["end_score"] = score(["LED_T", "LED_N"], Ls)
json.dump(out, open(f"{O}/leds.json", "w"), indent=1); print("end", json.dumps(out["free_led_fit"]["end_score"]), flush=True)
# picture: a well-covered frame, real relative shading vs DSM visibility for BA / LED_T / LED_N
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fr = max(FR, key=lambda f: len(f["rel"])); ij = (fr["pix"][:, 1] // 2).astype(int), (fr["pix"][:, 0] // 2).astype(int)
def im(vals): a = np.full((540, 726), np.nan); a[ij] = vals; return a
real = im((fr["rel"] + 1).cpu().numpy()); ys, xs = np.where(np.isfinite(real)); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
fig, ax = plt.subplots(4, 1, figsize=(14, 15))
with torch.no_grad():
    panels = [(real, f"{fr['rid']} frame {fr['frame']}: real relative shading (high-passed)", 0.6, 1.2)]
    for n in ("BA (-1, +8.5, 150)", "LED_T", "LED_N"):
        _, v = mrel(fr, n, torch.tensor(LIGHTS[n], dtype=torch.float32, device=dev)); panels.append((im(v.cpu().numpy()), f"DSM (nvdiffrast) lash-shadow visibility, light {n}", 0.0, 1.0))
for a_, (A, t, lo, hi) in zip(ax, panels):
    a_.imshow(A[y0:y1, x0:x1], cmap="gray", vmin=lo, vmax=hi, extent=[2 * x0 + 235, 2 * x1 + 235, 2 * y1, 2 * y0]); a_.set_title(t + "  (FULL-FRAME px)")
plt.tight_layout(); plt.savefig(f"{O}/LEDS_VIEWS.png", dpi=80)
