"""GATE, image version: plant KNOWN heights in the biologically possible set, render closed frames (real poses / deformations) + partly closed frames (lid opened 30-42 deg), add noise, then fit from WRONG heights.
Unlike cs_parallax.py nobody tells the fit which dark line is which lash. Optimistic: plain background (no iris, pupil, streaks), right image curves in the closed view, no lash missing.
Unknown: heights, small changes of the curves, per partly closed frame: 6-dof lid pose (start off by ~1 deg / 0.1 mm), smooth lid deformation, one contact bend per lash. Coarse to fine (blur 8 -> 0 px).
Read-out: do starts with common height x0.4 ... x2 end at the same, true heights, and does the lowest loss pick the true one? usage: ALL=1 PHYS=1 cs_synth.py TAG [ITS]"""
import cs_strands as CS; from cs_eval import *
TAG = sys.argv[1]; ITS = int(sys.argv[2]) if len(sys.argv) > 2 else 400; NX = 13; Y1 = 330; TS = float(os.environ.get('TSC', '1')); STARTS = ('truth', .4, 1., 2.) if TS == 1 else (.4, .6, .8, 1., 1.25, 1.6, 2.)      # TSC: planted common height relative to the prior
M = load_model(TAG); F = M.fields(); torch.manual_seed(0); N = len(M.up.c); gen = torch.Generator(device="cpu").manual_seed(5); rn = lambda *s: torch.randn(*s, generator=gen).to(dev)
sv = torch.linspace(0, 1, NS + 1, device=dev); SG = (torch.relu(sv - 1 / 3) * 1.5) ** 2; x0 = (BM @ M.up.c)[:, 0, 0]; XB = torch.exp(-.5 * ((x0[:, None] - torch.linspace(0, Ww, NX, device=dev)) / 110.) ** 2); XB = XB / XB.norm(dim=1, keepdim=True); PR = torch.stack([1 - sv, sv], 1)
h_true = torch.stack([torch.full((N,), .1, device=dev), (2.1 + .7 * rn(N)).clamp(.1, 4.5), torch.zeros(N, device=dev)], 1); h_true[:, 2] = (2.5 * (h_true[:, 1] / 2.1) + .7 * rn(N)).clamp(.1, 5.); h_true[:, 1] = (h_true[:, 0] + h_true[:, 2]) / 2 + .4 * torch.tanh(rn(N)); h_true[:, 1:] = (h_true[:, 1:] * TS).clamp(.05, 6.); up, lo = M.up, M.lo; c_true = up.c.detach().clone()
def openeul(a):
    """Euler angles (rx, ry, rz of Rz Ry Rx) of the lid opened by a deg from the closed reference: a fraction of the inverse of C1_TCO (which maps OPEN -> CLOSED)"""
    from scipy.spatial.transform import Rotation as Ro; T = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/closure/pose/C1_TCO.json"))["rot_deg"]; v = Ro.from_euler("xyz", [T["rx"], T["ry"], T["rz"]], degrees=True).inv().as_rotvec(); return Ro.from_rotvec(v / np.linalg.norm(v) * np.radians(a)).as_euler("xyz", degrees=True)
IC = [int(i) for i in np.linspace(0, len(TR) - 1, 10)]; OP = [30, 33, 35, 38, 40, 42]; pt = T32([[*openeul(a), 0, 0, 0] for a in OP]); nP = len(OP); SDF = torch.tensor([4.4, 8.9], device=dev)[:, None, None] / 2 ** .5
def rclosed(i): return M.render(Rt(M.p[i]), M.p[i, 3:6], M.z[i], M.b[i], F)
def rpart(p, f, b, blur=0.):
    w, a, r = up.attrs(); q, z = up.place(Rt(p), p[3:6], M.z[0] * 0, None, 0); q = q + torch.einsum("sp,ni,pik->nsk", PR, XB, f) + SG[None, :, None] * b[:, None]; q = torch.stack([q[..., 0], q[..., 1] + Y0 - Y1], -1); w2 = torch.sqrt(w ** 2 + blur ** 2)
    o = raster(*chain(q, w2, a * w / w2, z, r)); return enc(torch.tensor(.12, device=dev) * (1 - o[0].clamp(0, 1)) + o[1])
def gb(x, s): return x if s < .3 else gblur(x[None, None] if x.dim() == 2 else x, s)[0, 0]
def hpc(a, b, m): g = lambda x: x - gblur(x[None, None], 6.)[0, 0]; a, b = g(a)[m], g(b)[m]; a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm()))
out = {}
for nm, k, kb in (("deformation as inside C1", 1., 8.), ("3x deformation between shut and open", 3., 25.))[0 if TS == 1 else 1:]:
    ft = rn(nP, 2, NX, 2) * SDF * k; bt = rn(nP, N, 2) * kb / 2 ** .5
    with torch.no_grad(): up.c.data = c_true.clone(); up.h.data = h_true.clone(); OC = {i: rclosed(i) + 3. * rn(Hh, Ww) for i in IC}; OPn = [rpart(pt[j], ft[j], bt[j]) + 3. * rn(Hh, Ww) for j in range(nP)]; MP = [gblur((rpart(pt[j], ft[j], bt[j]) < enc(torch.tensor(.12, device=dev)) - 2).float()[None, None], 6.)[0, 0] > .05 for j in range(nP)]
    if nm[0] == "d": cv2.imwrite(OUT95 + "look_synth.png", np.vstack([np.clip(OC[IC[0]].cpu().numpy() * 1.5, 0, 255), np.clip(OPn[0].cpu().numpy() * 1.5, 0, 255), np.clip(OPn[5].cpu().numpy() * 1.5, 0, 255)]).astype(np.uint8))
    pe = rn(nP, 6) * T32([1, 1, .5, .1, .1, .1])
    for sc in STARTS:
        up.c.data = c_true.clone(); up.h.data = h_true.clone() if sc == 'truth' else torch.tensor([.1, 1.3, 2.5], device=dev)[None].repeat(N, 1) * sc; hm = up.h.detach().clone(); up.h.requires_grad_(True); up.c.requires_grad_(True); p = (pt + pe).clone().requires_grad_(True); f = torch.zeros(nP, 2, NX, 2, device=dev, requires_grad=True); b = torch.zeros(nP, N, 2, device=dev, requires_grad=True)
        op = torch.optim.Adam([dict(params=[up.h], lr=.03), dict(params=[up.c], lr=.05), dict(params=[p], lr=.02), dict(params=[f], lr=.3), dict(params=[b], lr=.4)]); acc = []
        for it in range(ITS):
            bl = 8. * max(0., 1 - it / (.6 * ITS)); op.zero_grad(); i = IC[it % len(IC)]; L = (charb(rclosed(i) - OC[i]) * mskT[TR[i]]).sum() / mskT[TR[i]].sum(); lp = 0
            for j in ((it) % nP, (it + 3) % nP): lp = lp + charb(rpart(p[j], f[j], b[j], bl) - gb(OPn[j], bl))[MP[j]].mean() / 2
            reg = 1e-3 * (((up.h - hm) / T32([.2, 1.5, 2.])) ** 2).mean() + 1e-3 * ((f / (SDF * k)) ** 2).mean() + 1e-3 * ((b / kb) ** 2).mean() * 2 + 2e-3 * ((up.c - c_true) ** 2).mean() + 1e-3 * (((p - pt - pe) / T32([1, 1, .5, .1, .1, .1])) ** 2).mean() + .1 * (torch.relu(-up.h) ** 2).mean()
            (L + lp + reg).backward(); op.step()
            with torch.no_grad(): up.h.clamp_(0, 6)
        with torch.no_grad(): lc = np.mean([float((charb(rclosed(i) - OC[i]) * mskT[TR[i]]).sum() / mskT[TR[i]].sum()) for i in IC]); lpp = np.mean([float(charb(rpart(p[j], f[j], b[j]) - OPn[j])[MP[j]].mean()) for j in range(nP)]); hr = np.mean([hpc(rpart(p[j], f[j], b[j]), OPn[j], MP[j]) for j in range(nP)]); h = up.h.detach()
        e = (h - h_true)[:, 2]; r = dict(start_tip=float(hm[:, 2].median()), end_median_tip=float(h[:, 2].median()), true_median_tip=float(h_true[:, 2].median()), tip_rmse=float((e ** 2).mean().sqrt()), corr_truth=float(np.corrcoef(h[:, 2].cpu(), h_true[:, 2].cpu())[0, 1]), loss_closed=lc, loss_partly=lpp, hp_r_partly=hr); out[f"{nm} | start x{sc}"] = r; print(nm, sc, {a: round(v, 3) for a, v in r.items()}, flush=True)
    with torch.no_grad(): print("   floor (truth) hp_r partly", np.mean([hpc(rpart(pt[j], ft[j], bt[j]), OPn[j], MP[j]) for j in range(nP)]) if False else "", "prior-only tip rmse", float(((2.5 - h_true[:, 2]) ** 2).mean().sqrt()))
json.dump(out, open(OUT95 + f"synth_gate_{TAG}_t{TS}.json", "w"), indent=1)
