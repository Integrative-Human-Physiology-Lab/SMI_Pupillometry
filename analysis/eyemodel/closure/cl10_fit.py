"""Step 2/3: fit the lid-frame lash volume of closure C1 jointly to the CLOSED view and ONE transition (the opening, ending in
the open state). Held out: every other sharp closed frame (offset 4 of each 8), the closing creep 62630..62648, and f531.
usage: cl10_fit.py NAME K(=19 | 1) [ry0] [iters]
  K 19: shells d = 0..9 mm (0.5 mm); K 1: one shell at d 3 mm (the 'no depth' baseline, same data and fitting).
Poses: open frames = cl6 (relative to O); closed frames = cl7 (relative to the closed reference) composed with T_CO (cl9 init,
learnable rotation + translation); per-frame refinement (dphi, dy) with prior sd 0.5 deg / 0.2 mm."""
import sys, os, json, time, numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cl_tomo import *; import gpu_lock
from cl_margin import margin
name = sys.argv[1]; K = int(sys.argv[2]); ry0 = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "None" else None; NIT = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
torch.manual_seed(0); np.random.seed(0)
W = np.load(OUT + "windows/C1.npy", mmap_mode="r"); w0 = int(np.load(OUT + "windows/C1_frames.npy")[0])
frame = lambda g: clean(np.array(W[g - w0]), 1)
cp = np.load(OUT + "pose/C1_closedM.npz"); op = np.load(OUT + "pose/C1_open.npz"); TCO = json.load(open(OUT + "pose/C1_TCO.json"))["rot_deg"]
ORF = np.load(OUT + "O_ref.npz"); bo = ORF["border"]
# ---- frame sets
cf, cP, cR = cp["frames"], cp["pose"], cp["resid"]; dp = np.abs(np.diff(cP[:, 0])); sp = np.r_[np.inf, np.fmax(dp[:-1], dp[1:]), np.inf]
sharpc = (sp < 0.5) & (cR < 3) & np.all(np.isfinite(cP), 1)
closed_train = [int(g) for g, s in zip(cf, sharpc) if s and g >= 62650 and (g - 62650) % 8 == 0]
closed_held = [int(g) for g, s in zip(cf, sharpc) if s and g >= 62650 and (g - 62650) % 8 == 4]
creep_held = [int(g) for g in cf if 62630 <= g <= 62648]
of, oP, oR = op["frames"], op["pose"], op["resid"]
open_train = [int(g) for g, r in zip(of, oR) if 63452 <= g <= 63558 and r < 3 and (g - 63452) % 3 == 0]
sets = dict(closed_train=closed_train, closed_held=closed_held, creep_held=creep_held, open_train=open_train)
print({k: len(v) for k, v in sets.items()}, flush=True)
cidx = {int(g): i for i, g in enumerate(cf)}; oidx = {int(g): i for i, g in enumerate(of)}
# ---- boxes and masks
YC0 = int(np.nanmin(cp["ref_margin"][:, 1]) - 60); BOXC = (0, WP, YC0, HP); BOXO = (0, WP, 0, 640)
X = np.arange(WP)
def mask_open(g):
    yy = np.arange(640)[:, None]; m = (yy > bo[None] - 280) & (yy < bo[None] + 25); return m & ~glint_mask(g[:640])
def mask_closed(g):
    xs, y, _, _ = margin(g.astype(np.uint8)); yi = np.interp(X, xs, np.nan_to_num(y, nan=-1)); ok = np.interp(X, xs, np.isfinite(y).astype(float)) > 0.5
    yy = np.arange(YC0, HP)[:, None]; m = (yy > yi[None] - 25) & (yy < HP - 2) & ok[None]; return m & ~glint_mask(g[YC0:])
def load(gs, kind):
    out = {}
    for g in gs:
        im = frame(g); out[g] = (im, mask_closed(im) if kind == "c" else mask_open(im))
    return out
DC = load(closed_train, "c"); DO = load(open_train, "o")
# ---- backgrounds
Bc0 = dec(np.percentile(np.stack([DC[g][0][YC0:] for g in closed_train]), 85, axis=0))
O_img = ORF["O"]; Bo0 = lashfree(O_img[:640])
# ---- model
depths = list(np.arange(0, 9.01, 0.5)) if K > 1 else [3.0]
vol = Volume(depths, ybox=(0, 640)); vol.set_support(bo); bgc = FullBG(Bc0); bgo = CoarseBG(Bo0)
tco = torch.nn.Parameter(T32([TCO["rx"], TCO["ry"] if ry0 is None else ry0, TCO["rz"], 0, 0, 0]))
nC, nO = len(cf), len(of)
dc = torch.nn.Parameter(torch.zeros(nC, 2, device=dev)); do_ = torch.nn.Parameter(torch.zeros(nO, 2, device=dev))
biasC = torch.nn.Parameter(torch.zeros(nC, 3, 3, device=dev)); biasO = torch.nn.Parameter(torch.zeros(nO, 3, 3, device=dev))
cPt = T32(np.nan_to_num(cP)); oPt = T32(oP)
def pose_closed(g):
    i = cidx[g]; p = cPt[i]; r = dc[i]
    Rt = Rz(p[1] * D2R) @ Rx((p[0] + r[0]) * D2R); tt = torch.stack([p[2], p[3] + r[1], torch.zeros((), device=dev)])
    Rco = Rz(tco[2] * D2R) @ Ry(tco[1] * D2R) @ Rx(tco[0] * D2R)
    return Rt @ Rco, Rt @ tco[3:6] + tt, i
def pose_open(g):
    i = oidx[g]; p = oPt[i]; r = do_[i]
    Rt = Rz(p[1] * D2R) @ Rx((p[0] + r[0]) * D2R); tt = torch.stack([p[2], p[3] + r[1], p[4]]); return Rt, tt, i
opt = torch.optim.Adam([dict(params=[vol.theta], lr=0.05), dict(params=[vol.l_lash], lr=0.01), dict(params=list(bgc.parameters()) + list(bgo.parameters()), lr=0.01),
                        dict(params=[tco], lr=0.02), dict(params=[dc, do_], lr=0.01), dict(params=[biasC, biasO], lr=0.01)])
def charb(r): return (torch.sqrt(r * r + 4.0) - 2.0)
if dev.type == "cuda": gpu_lock.acquire("closure (LASH_MATCH/closure agent) cl10 " + name)
else: torch.set_num_threads(8)
log = []; t0 = time.time()
for it in range(NIT):
    opt.zero_grad(); tot = 0.0
    batch = [("c", g) for g in np.random.choice(closed_train, 2, replace=False)] + [("o", int(np.random.choice(open_train)))]
    for kind, g in batch:
        if kind == "c":
            Rm, tv, i = pose_closed(int(g)); im, m = DC[int(g)]; pred, _ = render(vol, Rm, tv, BOXC, bgc(), biasC[i]); obs = T32(im[YC0:]); mm = T32(m)
            pr = 4.0 * (dc[i, 0] ** 2 / 0.25 + dc[i, 1] ** 2 / 0.04)
        else:
            Rm, tv, i = pose_open(int(g)); im, m = DO[int(g)]; pred, _ = render(vol, Rm, tv, BOXO, bgo(), biasO[i]); obs = T32(im[:640]); mm = T32(m)
            pr = 4.0 * (do_[i, 0] ** 2 / 0.25 + do_[i, 1] ** 2 / 0.04)
        l = (charb(pred - obs) * mm).sum() / mm.sum() + 1e-3 * pr
        l.backward(); tot += float(l)
    reg = vol.priors(0.5, 0.5, 0.2) + 5.0 * bgc.prior() + 1.0 * bgo.prior(); reg.backward()
    opt.step(); log.append(tot)
    if it % 100 == 0 or it == NIT - 1:
        print(f"{it} loss {np.mean(log[-100:]):.3f} tco {tco.detach().cpu().numpy().round(2)} l {float(dec(1)*0+torch.exp(vol.l_lash)):.4f} mem {(torch.cuda.max_memory_allocated()/1e9 if dev.type == 'cuda' else 0):.2f} GB {time.time()-t0:.0f}s", flush=True)
os.makedirs(OUT + "tomo", exist_ok=True)
A = vol.alpha().detach().cpu().numpy()[0].astype(np.float16)
np.savez_compressed(OUT + f"tomo/{name}.npz", alpha=A, support=vol.support.cpu().numpy()[0, 0].astype(np.uint8), border_O=bo.astype(np.float32), depths=np.array(depths), ybox=np.array([0, 640]), l_lash=float(torch.exp(vol.l_lash)), tco=tco.detach().cpu().numpy(),
                    dc=dc.detach().cpu().numpy(), do=do_.detach().cpu().numpy(), biasC=biasC.detach().cpu().numpy(), biasO=biasO.detach().cpu().numpy(),
                    bgc=bgc().detach().cpu().numpy().astype(np.float32), bgo=bgo().detach().cpu().numpy().astype(np.float32), YC0=YC0, loss=np.array(log),
                    sets=json.dumps(sets))
print("saved", name)
