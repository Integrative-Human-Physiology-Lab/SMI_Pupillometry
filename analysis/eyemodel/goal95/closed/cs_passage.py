"""Curved 3D lashes fitted INSIDE one slow lid passage (no clip-3 link): one shape (4 control points: picture position + height above the lid shell) for all frames, one lid pose per frame.
Input: tracked centrelines of a530171f8cb3f799e (follow_<n>.pkl / passage_tracks.json). Baselines with the SAME number of motion numbers per frame: flat = one picture + affine per frame; and 3D with
one common height profile, mirrored heights, all on the skin. Held-out frames: shape from the other frames, pose of the held frame from half of the lashes, score on the other half (median across-line px).
usage: cs_passage.py N hold|boot|prof [slip]"""
import os, sys, time; os.environ["CL_CPU"] = "1"; os.environ["DROP8"] = "1"; ARG = sys.argv[:]; sys.argv = ["x", "none"]
from cs_wide import *; sys.argv = ARG; CEN = D_ + "../"; NQ, NC_ = 24, 20
tt = np.linspace(0, 1, NC_); BZ = T32(np.stack([(1 - tt) ** 3, 3 * tt * (1 - tt) ** 2, 3 * tt ** 2 * (1 - tt), tt ** 3], 1))
def rsm(p, n): s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; x = np.linspace(0, s[-1], n); return np.stack([np.interp(x, s, p[:, k]) for k in (0, 1)], 1)
def loadn(n):
    """-> frames, Q (L, F, NQ, 2) picture px, ok (L, F), names"""
    d = pickle.load(open(CEN + f"follow_{n}.pkl", "rb")); m = d["main"]; k = np.flatnonzero(m["survive"] & np.array([len(p) >= 25 for p in d["P"]])); fr = m["frames"]
    return fr, T32(np.array([[rsm(np.asarray(m["T"][f][0][i]) + [1100 - 235, 60], NQ) for f in fr] for i in k])), torch.tensor(m["ok"][k]), list(k), fr.index(d["ref"])
def RmB(p):
    a = p * D2R; cx, sx, cy, sy, cz, sz = torch.cos(a[:, 0]), torch.sin(a[:, 0]), torch.cos(a[:, 1]), torch.sin(a[:, 1]), torch.cos(a[:, 2]), torch.sin(a[:, 2]); o, i = torch.zeros_like(cx), torch.ones_like(cx); M_ = lambda *v: torch.stack(v, -1).reshape(-1, 3, 3); return M_(cz, -sz, o, sz, cz, o, o, o, i) @ M_(cy, o, sy, o, i, o, -sy, o, cy) @ M_(i, o, o, o, cx, -sx, o, sx, cx)
def lash3(uv, h):
    p = torch.einsum("nc,lcd->lnd", BZ, uv); H = torch.einsum("nc,lc->ln", BZ, h).reshape(-1); r = ray(p[..., 0].reshape(-1), p[..., 1].reshape(-1)); b = (r * C0).sum(-1); return (C0 + r * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (13.36 + H) ** 2, min=1e-3)))[:, None]).reshape(len(uv), NC_, 3)
def view(kind, uv, h, ps):
    """-> (L, F, NC_, 2)"""
    if kind == "3d": Y = torch.einsum("lni,fji->lfnj", lash3(uv, h), RmB(ps)) + ps[None, :, None, 3:6]; u, v, _ = proj(Y.reshape(-1, 3)); return torch.stack([u, v], 1).reshape(len(uv), len(ps), NC_, 2)
    p = (torch.einsum("nc,lcd->lnd", BZ, uv) - CEN0) / 100; x, y = p[..., 0], p[..., 1]; one = torch.ones_like(x); b = [one, x, y] + ([x * x, x * y, y * y] if kind == "quad" else []); return torch.einsum("lnb,fbd->lfnd", torch.stack(b, -1), ps.reshape(len(ps), -1, 2)) + p[:, None] * 100 + CEN0
def dist(P, Q):
    P_ = torch.cat([P[..., :1, :] + 10 * F.normalize(P[..., :1, :] - P[..., 2:3, :], dim=-1), P, P[..., -1:, :] + 10 * F.normalize(P[..., -1:, :] - P[..., -3:-2, :], dim=-1)], -2); a, b = P_[..., None, :-1, :], P_[..., None, 1:, :]; q = Q[..., None, :]
    t = (((q - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-4)).clamp(0, 1)[..., None]; return ((q - a - t * (b - a)) ** 2).sum(-1).add(1e-6).min(-1)[0].sqrt()
def pose0f(Q, W, ref):   # rough start: mean shift against the reference frame
    d = ((Q - Q[:, ref:ref + 1]).mean(2) * W[..., None]).sum(0) / W.sum(0).clamp(min=1)[:, None]; return d
def fit(kind, Q, W, ref, hs=3., slip=2., uv=None, h=None, fixed=False, mode="free", its=700, h_of=None):
    L, Fn_ = Q.shape[:2]; sh = pose0f(Q, W, ref); npar = {"3d": 6, "aff": 6, "quad": 12}[kind]; ps = torch.zeros(Fn_, npar)
    if kind == "3d": ps[:, 0] = -sh[:, 1] / 11.5; ps[:, 3] = sh[:, 0] / 48
    else: ps[:, :2] = sh
    ps.requires_grad_(True); q0 = T32(np.array([np.linalg.lstsq(BZ.numpy(), rsm(x, NC_), rcond=None)[0] for x in Q[:, ref].numpy()])) if uv is None else None; uv = q0.clone() if uv is None else uv.clone(); base = uv.clone()
    nh = 1 if mode == "one" else L; h = T32(np.tile([.33 * hs, .66 * hs, hs, hs], (nh, 1))) * (0 if mode == "skin" else 1) + (.1 if mode == "skin" else 0) if h is None else h.clone(); par = [dict(params=[ps], lr=.04 if kind == "3d" else .5)]
    if not fixed: uv.requires_grad_(True); par.append(dict(params=[uv], lr=.2)); (h.requires_grad_(True), par.append(dict(params=[h], lr=.04))) if kind == "3d" and mode != "skin" else None
    op = torch.optim.Adam(par); sd = T32([20, 12, 12, slip, slip, slip]); sc = torch.optim.lr_scheduler.LambdaLR(op, lambda i: 1 if i < .6 * its else .15); w = W / W.sum()
    for i in range(its):
        r = 25. * max(0, 1 - i / (.5 * its)) ** 2 + 3; op.zero_grad(); hh = h.expand(L, 4) if nh == 1 else h; d = dist(view(kind, uv, hh, ps), Q); l = ((d ** 2 / (1 + d ** 2 / r ** 2)).mean(-1) * w).sum()
        if kind == "3d": l = l + 1e-3 * ((ps / sd) ** 2).sum(1).mean() + (0 if fixed else 1e-3 * (((h - 3) / 3) ** 2).mean() + 3e-3 * ((h[:, 2:] - 2 * h[:, 1:-1] + h[:, :-2]) ** 2).mean() + .05 * (torch.relu(-h) ** 2).mean())
        if not fixed: l = l + 10. * (ps[ref] ** 2).mean() + 1e-4 * ((uv - base) ** 2).mean()
        l.backward(); op.step(); sc.step()
    h = h.detach().expand(L, 4).clone(); d = dist(view(kind, uv.detach(), h, ps.detach()), Q).detach(); return dict(uv=uv.detach(), h=h, ps=ps.detach(), d=d, loss=float(((d ** 2 / (1 + d ** 2 / 9)).mean(-1) * w).sum()))
MODELS = {"3D own heights": ("3d", "free"), "3D one common profile": ("3d", "one"), "3D mirrored heights": ("3d", "mir"), "3D all on the skin": ("3d", "skin"), "flat + affine": ("aff", "free"), "flat + quadratic (12 numbers)": ("quad", "free")}
def hold(Q, W, ref, held, slip, start=(1.5, 5.)):
    """score of the held frames, other half of the lashes"""
    L, Fn_ = Q.shape[:2]; tr = [i for i in range(Fn_) if i not in held]; rf = tr.index(ref) if ref in tr else int(np.argmin([abs(i - ref) for i in tr])); out = {}; own = None
    for nm, (k, m) in MODELS.items():
        if m == "mir": h = own["h"]; uv = own["uv"]; h = (h.mean() * 2 - h).clamp(0, 12)
        else: s = min([fit(k, Q[:, tr], W[:, tr], rf, hs, slip, mode=m) for hs in (start if (k, m) in (("3d", "free"), ("3d", "one")) else start[:1])], key=lambda r: r["loss"]); uv, h = s["uv"], s["h"]
        if (k, m) == ("3d", "free"): own = s
        R = []
        for z in (0, 1):
            a = torch.arange(L) % 2 == z; q = fit(k, Q[a][:, held], W[a][:, held], 0, slip=slip, uv=uv[a], h=h[a], fixed=True, its=500) if False else None
            Wh = W[:, held] * a[:, None]; f = fit2(k, Q[:, held], Wh, uv, h, slip, Q[:, tr[rf]]); R.append(torch.where((W[:, held] * (~a)[:, None] > 0)[..., None], f, torch.nan))
        out[nm] = torch.stack(R).nanmean(0)      # (L, held, NQ)
    return out, own
def fit2(kind, Q, W, uv, h, slip, Qr):
    """pose of new frames for a frozen shape"""
    n = Q.shape[1]; sh = ((Q - Qr[:, None]).mean(2) * W[..., None]).sum(0) / W.sum(0).clamp(min=1)[:, None]; ps = torch.zeros(n, {"3d": 6, "aff": 6, "quad": 12}[kind])
    if kind == "3d": ps[:, 0] = -sh[:, 1] / 11.5; ps[:, 3] = sh[:, 0] / 48
    else: ps[:, :2] = sh
    ps.requires_grad_(True); op = torch.optim.Adam([ps], lr=.04 if kind == "3d" else .5); sd = T32([20, 12, 12, slip, slip, slip]); w = W / W.sum(0).clamp(min=1); sc = torch.optim.lr_scheduler.LambdaLR(op, lambda i: 1 if i < 350 else .15)
    for i in range(500):
        r = 25. * max(0, 1 - i / 250) ** 2 + 3; op.zero_grad(); d = dist(view(kind, uv, h, ps), Q); l = ((d ** 2 / (1 + d ** 2 / r ** 2)).mean(-1) * w).sum() + (1e-3 * ((ps / sd) ** 2).sum() if kind == "3d" else 0); l.backward(); op.step(); sc.step()
    return dist(view(kind, uv, h, ps.detach()), Q).detach()
CEN0 = T32([600., 420.])
if __name__ == "__main__":
    n, MODE = ARG[1], ARG[2]; slip = float(ARG[3]) if len(ARG) > 3 else 2.; fr, Q, ok, nm, ref = loadn(n); W = ok.float(); CEN0 = Q[:, ref].reshape(-1, 2).mean(0); print("passage", n, "lashes", len(Q), "frames", fr, "ref", fr[ref], "shift over passage px", (pose0f(Q, W, ref)[-1] - pose0f(Q, W, ref)[0]).numpy().round(1), flush=True)
    med = lambda d: (round(float(np.nanmedian(d)), 2), round(float(np.nanpercentile(d, 90)), 2))
    if MODE == "hold":
        F_ = len(fr); T_ = {"every 3rd frame": list(range(1, F_ - 1, 3)), "the 3 lowest frames": list(range(F_ - 3, F_)) if F_ > 8 else [F_ - 1], "the 3 highest frames": [0, 1, 2] if F_ > 8 else [0]}; res = {}
        for tn, he in T_.items():
            t0 = time.time(); o, own = hold(Q, W, ref, he, slip); res[tn] = {k: med(v) for k, v in o.items()}; a, b = o["3D own heights"].nanmean((1, 2)), {k: v.nanmean((1, 2)) for k, v in o.items()}
            print(tn, [fr[i] for i in he], "slip", slip, {k: v for k, v in res[tn].items()}, "| lashes better than own-heights fit loses:", {k: f"{int((a < b[k]).sum())}/{int(torch.isfinite(a).sum())}" for k in b if k != "3D own heights"}, f"{time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(O + f"passage_{n}_hold_{slip}.json", "w"), indent=1)
