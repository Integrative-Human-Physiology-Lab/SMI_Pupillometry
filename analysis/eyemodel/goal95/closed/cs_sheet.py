"""The dense clump as ONE curved mass: a smooth surface above the lid shell (height = 6 numbers over the picture) that carries the measured darkness (median of the training frames brought onto it).
Test on raw pixels of held-out frames: the 6 motion numbers of the held frame are fitted on half of a 24-px checkerboard, the score (fine-structure correlation, sigma 6 px, inside the lash band) is read on the other half.
Baselines: flat = the same stack with 6 affine numbers per frame; flat + 12 numbers per frame; the same 3D motion with constant height, on the skin, mirrored relief. usage: cs_sheet.py PASSAGE"""
from cs_passage import *
n = ARG[1]; SK_ = pickle.load(open(CEN + "pass_skin.pkl", "rb"))[n]; ZF = np.load(CEN + "pass_frames.npz"); FR0 = SK_["a"]; IM = ZF[n].astype(np.float32); NF = SK_["b"] - SK_["a"] + 1; ref = SK_["ref"] - FR0; OX, OY = 865, 60; IM = IM[:NF]
def msk(i):
    im = IM[i]; w = np.zeros(im.shape, np.uint8); cv2.fillPoly(w, [np.round(SK_["pol"][FR0 + i]).astype(np.int32)], 1); g = cv2.dilate((im > 215).astype(np.uint8), np.ones((9, 9), np.uint8)); return (w > 0) & (g == 0)
MK_ = np.stack([msk(i) for i in range(NF)]); ys, xs = np.nonzero(MK_[ref]); X0, X1, Y0_, Y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; print(n, "frames", NF, "ref", ref, "band", X1 - X0, "x", Y1 - Y0_, "px", int(MK_[ref].sum()), flush=True)
cy, cx = torch.meshgrid(torch.arange(Y0_, Y1, dtype=torch.float32), torch.arange(X0, X1, dtype=torch.float32), indexing="ij"); QX, QY = cx + OX, cy + OY; R_ = ray(QX.reshape(-1), QY.reshape(-1)); XN, YN = (QX - QX.mean()) / 100, (QY - QY.mean()) / 100; BS = torch.stack([torch.ones_like(XN), XN, YN, XN ** 2, XN * YN, YN ** 2], -1); MR = T32(MK_[ref][Y0_:Y1, X0:X1].astype(np.float32)); SDP = T32([20, 12, 12, 1, 1, 1])
yy, xx = np.mgrid[0:Y1 - Y0_, 0:X1 - X0]; TI = T32(((yy // 24 + xx // 24) % 2).astype(np.float32))
def pyr(s): return [T32(cv2.GaussianBlur(im, (0, 0), s) if s else im) for im in IM]
PY_ = {s: pyr(s) for s in (4, 2, 1, 0)}; MT = [T32(m.astype(np.float32)) for m in MK_]
def hgt(co): return (BS * co).sum(-1)
def coords(kind, p, co):
    if kind == "3d":
        r = 13.36 + hgt(co).reshape(-1); b = (R_ * C0).sum(-1); X = C0 + R_ * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + r * r, min=1e-3)))[:, None]; Y = X @ RmB(p[None])[0].T + p[3:6]; u, v, _ = proj(Y); return u.reshape(QX.shape) - OX, v.reshape(QX.shape) - OY
    B_ = BS[..., :3] if len(p) == 6 else BS; d = torch.einsum("yxb,bd->yxd", B_, p.reshape(-1, 2)); return cx + d[..., 0], cy + d[..., 1]
def smp(img, u, v): h, w = img.shape; return F.grid_sample(img[None, None], torch.stack([u / (w - 1) * 2 - 1, v / (h - 1) * 2 - 1], -1)[None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
def gb(x, s=6.): k = int(3 * s); t = torch.arange(-k, k + 1).float(); g = torch.exp(-t ** 2 / 2 / s ** 2); g = g / g.sum(); return F.conv2d(F.conv2d(F.pad(x[None, None], (k, k, k, k)), g[None, None, None]), g[None, None, :, None])[0, 0]
def hp_(x, m): return (x - gb(x * m) / gb(m).clamp(min=1e-2)) * m
def cor_(a, b, m): w = m.sum().clamp(min=1); a, b = a - (a * m).sum() / w, b - (b * m).sum() / w; return (a * b * m).sum() / torch.sqrt((a * a * m).sum() * (b * b * m).sum() + 1e-6)
def look(kind, i, p, co, s): u, v = coords(kind, p, co); return smp(PY_[s][i], u, v), (smp(MT[i], u, v) > .9).float() * MR
TK = loadn(n) ; SH = pose0f(TK[1], TK[2].float(), TK[4]); assert TK[0][0] == FR0
import cs_passage as c_; _s = {}
def start(kind, npar=6):
    """start = lid motion fitted to the tracked lines of the passage (all frames; START only, the same source for every model)"""
    k = (kind, npar)
    if k not in _s:
        c_.CEN0 = TK[1][:, TK[4]].reshape(-1, 2).mean(0); r = fit({6: "aff", 12: "quad"}[npar] if kind != "3d" else "3d", TK[1], TK[2].float(), TK[4], 2., 1., mode="one" if kind == "3d" else "free", its=500); p = r["ps"].clone()
        if kind != "3d":   # same polynomial, other centre
            q = p.reshape(NF, -1, 2); g = torch.stack([QX.reshape(-1)[::97], QY.reshape(-1)[::97]], 1); x, y = ((g - c_.CEN0) / 100).T; X = torch.stack([torch.ones_like(x), x, y] + ([x * x, x * y, y * y] if npar == 12 else []), -1); x, y = XN.reshape(-1)[::97], YN.reshape(-1)[::97]; N_ = torch.stack([torch.ones_like(x), x, y] + ([x * x, x * y, y * y] if npar == 12 else []), -1); p = torch.stack([torch.linalg.lstsq(N_, X @ q[i])[0].reshape(-1) for i in range(NF)])
        _s[k] = p; print("start", kind, npar, "px on tracks %.2f" % float(r["d"].median()), flush=True)
    return _s[k].clone()
def stack(kind, tr, ps, co, s): L = [look(kind, i, ps[i], co, s) for i in tr]; C = torch.stack([hp_(a, m) for a, m in L]); M = torch.stack([m for _, m in L]); C = torch.where(M > 0, C, torch.nan); return torch.nan_to_num(torch.nanmedian(C, 0)[0]), (M.sum(0) >= max(1, len(tr) // 2)).float()
def train(kind, tr, npar=6, free=False, h0=2., its=(60, 60, 60)):
    ps = start(kind, npar); co = T32([h0, 0, 0, 0, 0, 0]); 
    for s, n_ in zip((2, 1, 0), its):
        for _ in range(3):
            with torch.no_grad(): T, M = stack(kind, tr, ps, co, s)
            ps = ps.detach().requires_grad_(True); co = co.detach().requires_grad_(free); op = torch.optim.Adam([dict(params=[ps], lr=.015 if kind == "3d" else .25)] + ([dict(params=[co], lr=.05)] if free else []))
            for _ in range(n_ // 3):
                op.zero_grad(); l = 0
                for i in tr: a, m = look(kind, i, ps[i], co, s); l = l - cor_(hp_(a, m), T, m * M) / len(tr)
                if kind == "3d": l = l + 2e-4 * ((ps[tr] / SDP) ** 2).sum(1).mean()
                if free: l = l + 2e-3 * (co[1:] ** 2).sum() + 2e-3 * ((co[0] - 3) / 3) ** 2 + .02 * (torch.relu(-hgt(co)) ** 2).mean()
                l = l + 10 * (ps[ref] ** 2).mean() * (1 if kind == "3d" else .01); l.backward(); op.step()
    return ps.detach(), co.detach()
def score(kind, i, tr, ps, co):
    out = []; j = min(tr, key=lambda t: abs(t - i)); k2 = min([t for t in tr if t != j], key=lambda t: abs(t - i))
    for z in (0, 1):
        t = TI if z else 1 - TI; p = start(kind, ps.shape[1])[i].clone().requires_grad_(True)
        for s in (2, 1, 0):
            with torch.no_grad(): T, M = stack(kind, tr, ps, co, s)
            op = torch.optim.Adam([p], lr=.02 if kind == "3d" else .3)
            for _ in range(50): op.zero_grad(); a, m = look(kind, i, p, co, s); l = -cor_(hp_(a, m), T, m * M * t); l = l + (2e-4 * ((p / SDP) ** 2).sum() if kind == "3d" else 0); l.backward(); op.step()
        with torch.no_grad(): T, M = stack(kind, tr, ps, co, 0); a, m = look(kind, i, p, co, 0); out.append(float(cor_(hp_(a, m), T, m * M * (1 - t))))
    return float(np.mean(out))
if __name__ == "__main__":
    folds = [[i] for i in range(NF) if i != ref] if NF <= 7 else [list(range(z, NF, 4)) for z in range(4)]; folds = [[i for i in f if i != ref] for f in folds]; res = {}; cos = []
    for f in folds:
        tr = [i for i in range(NF) if i not in f]; t0 = time.time(); M_ = {}
        ps, co = train("3d", tr, free=True); M_["curved mass (surface, 6 numbers)"] = ("3d", ps, co); cos.append(co.numpy().round(2).tolist())
        mean = float((hgt(co) * MR).sum() / MR.sum()); cm = -co.clone(); cm[0] = 2 * mean - co[0]; M_["mirrored relief"] = ("3d", train("3d", tr, h0=2.)[0] if False else ps, cm)
        p2, c2 = train("3d", tr, h0=mean); M_["constant height"] = ("3d", p2, c2); p3, c3 = train("3d", tr, h0=.1); M_["on the skin"] = ("3d", p3, c3); p4, c4 = train("aff", tr); M_["flat + affine (6)"] = ("aff", p4, c4); p5, c5 = train("aff", tr, npar=12); M_["flat + quadratic (12)"] = ("aff", p5, c5)
        for i in f:
            for k, (kd, p, c_) in M_.items(): res.setdefault(k, {})[FR0 + i] = score(kd, i, tr, p, c_)
        print("held", [FR0 + i for i in f], {k: [round(v[FR0 + i], 3) for i in f] for k, v in res.items()}, "surface", cos[-1], "height range in band", [round(float(hgt(co)[MR > 0].quantile(q)), 1) for q in (.05, .5, .95)], f"{time.time()-t0:.0f}s", flush=True)
        json.dump(dict(per=res, surfaces=cos, median={k: float(np.median(list(v.values()))) for k, v in res.items()}), open(O + f"sheet_{n}.json", "w"), indent=1)
    print(n, "MEDIAN held-out frames", {k: round(float(np.median(list(v.values()))), 3) for k, v in res.items()})
