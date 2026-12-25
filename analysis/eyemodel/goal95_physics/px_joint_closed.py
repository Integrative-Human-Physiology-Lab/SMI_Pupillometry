"""JOINT closed-lid refit: strands + lash shadows + light, from the SAME warm start (goal95/closed snapshot) and the same iterations, one shadow
condition per run: none | leds (the two LEDs) | true (light solved from the open-eye hour, px_ill_run) | wrong (that light mirrored up-down and turned 90 deg in
azimuth) | shuffled (true light, but each caster displaced along the lid by its own 0.5-2 mm) | free (true light's directions, weights free).
The owner's code (goal95/closed/cs_strands.py) is imported, not edited; the shadow enters its slot M.phys (log light factor at frame pixels).
  shadow layer: receivers = the still lower-lid skin (shell r 13.36 mm; half resolution); casters = the model's own strands (upper: posed with
  the lid; lower: still), optical depth 1 - e^-a (<= 0.62) x width; per light a light-view optical-depth map (splat, Gaussian = source size),
  E = sum w c e^-tau / sum w c. Differentiable to strand shape, height, width, darkness.
usage: px_joint_closed.py COND ITS  (env DEV=1 CROP=... as the owner's runs) -> joint_closed_<COND>.json / .npz, held-out frames predicted"""
import os, sys, json; COND, ITS_ = sys.argv[1], int(sys.argv[2]); R0 = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/"
sys.path.insert(0, R0 + "closure"); sys.path.insert(0, R0 + "goal95/closed"); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code")
os.environ["DEV"] = "1"; CROPB = os.environ.setdefault("CROP", "1200,1440,80,330")
import cs_strands as CS; from cs_strands import *
OP = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/"; SNAP = OP + "data/snap_"; torch.manual_seed(0); np.random.seed(0)
z = np.load(SNAP + "str_crop_s2.npz"); il = np.load(OP + "data/ill_light.npz", allow_pickle=True); w = il["w"].copy(); src = il["src"]; _k = np.arange(26) + .5; _z = 1 - _k / 26; _p = np.pi * (1 + 5 ** .5) * _k; _r = np.sqrt(1 - _z ** 2); _C = _r[:, None] * np.cos(_p)[:, None] * RT.cpu().numpy() + _r[:, None] * np.sin(_p)[:, None] * UP.cpu().numpy() - _z[:, None] * FW.cpu().numpy()
_d = src / np.linalg.norm(src, axis=1, keepdims=True); _i = (_d @ _C.T).argmax(1); w = np.bincount(_i, weights=w, minlength=26); w = w / w.sum(); Ls = (_C * 400).astype(np.float32)      # the solved light is broad: pooled into 26 directions
if COND == "leds": Ls = np.array([[23.335, -2.377, -23.398], [-23.566, .622, -27.048]], np.float32); w = np.array([.45, .55])
if COND == "wrong": q = Ls.copy(); Ls = np.stack([-q[:, 0], -q[:, 1] - 0.6 * np.abs(q[:, 2]), q[:, 2]], 1); Ls *= np.linalg.norm(q, axis=1, keepdims=True) / np.linalg.norm(Ls, axis=1, keepdims=True)
Lt = T32(Ls); lw = torch.nn.Parameter(T32(np.log(w + 1e-3)))
class Shadow:
    N_, HALF_ = 256, 10.0
    def __init__(s, M):
        s.M = M; x0, x1, y0, y1 = [int(k) for k in CROPB.split(",")]; s.box = (max(0, x0 - 20), min(Ww, x1 + 20), max(0, y0 - 20), min(Hh, y1 + 20)); a, b, c, d = s.box; vv, uu = torch.meshgrid(torch.arange(c, d, 2.0, device=dev) + Y0, torch.arange(a, b, 2.0, device=dev), indexing="ij"); s.sh = uu.shape; dr = ray(uu, vv).reshape(-1, 3); bb = (dr * C0).sum(-1); cc = (C0 * C0).sum() - R_SK ** 2; q = bb * bb - cc; X = C0 + dr * (-bb - torch.sqrt(q.clamp(min=1e-4)))[:, None]
        v = C0 - X; v = v / v.norm(dim=-1, keepdim=True); n = X / X.norm(dim=-1, keepdim=True); ct = (n * v).sum(-1, keepdim=True); t = n - ct * v; t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6); th = torch.acos(ct.clamp(-1, 1)).clamp(max=math.radians(55)); n = torch.cos(th) * v + torch.sin(th) * t; s.maps = []; cen = X.mean(0)
        for L in Lt:
            ax = cen - L; D0 = ax.norm(); ax = ax / D0; e1 = torch.linalg.cross(ax, T32([0, 1, 0])); e1 = e1 / e1.norm(); e2 = torch.linalg.cross(ax, e1); dl = L - X; r = dl.norm(dim=-1); c_ = ((n * dl).sum(-1) / r).clamp(min=0) * (D0 / r) ** 2; pj = lambda Z, L=L, ax=ax, e1=e1, e2=e2, D0=D0: (lambda k: torch.stack([k @ e1, k @ e2], -1) * (D0 / (k @ ax))[..., None])(Z - L); s.maps.append((pj, pj(X), c_, L, D0))
        x = torch.arange(-12, 13, device=dev, dtype=torch.float32); g = torch.exp(-.5 * (x / (1.6 if COND == 'leds' else 4.0)) ** 2); s.k = g / g.sum(); s.tr = T32(np.random.default_rng(1).uniform(.5, 2, 2000) * np.random.default_rng(2).choice([-1, 1], 2000))
    def casters(s, Rm, tv):
        P, A = [], []
        for S in (s.M.up, s.M.lo):
            q = BM @ S.c; h = Fn.interpolate(S.h[:, None], size=NS + 1, mode="linear", align_corners=True)[:, 0]; dr = ray(q[..., 0], q[..., 1]); b = (dr * C0).sum(-1); cc = (C0 * C0).sum() - (R_SK + h.clamp(min=0.02)) ** 2; X = C0 + dr * (-b - torch.sqrt(torch.clamp(b * b - cc, min=1e-4)))[..., None]
            if S.upper: X = X @ Rm.T + tv
            if COND == "shuffled": X = X - RT * s.tr[:len(X), None, None]
            w_, a, r = S.attrs(); m = .5 * (X[:, 1:] + X[:, :-1]); ds = (X[:, 1:] - X[:, :-1]).norm(dim=-1); z_ = ((m - C0) * FW).sum(-1); tau = (1 - torch.exp(-a)).clamp(max=.62) * torch.sigmoid((.03 - r) / .005) * 2.5 * w_ * z_ / FPX * ds; P.append(m.reshape(-1, 3)); A.append(tau.reshape(-1))
        return torch.cat(P), torch.cat(A)
    def __call__(s, u, v, Rm, tv):
        P, A = s.casters(Rm, tv); ce = 2 * s.HALF_ / s.N_; num = 0; den = 0; W_ = torch.softmax(lw, 0) if COND == "free" else torch.softmax(lw.detach(), 0)
        for (pj, g, c_, L, D0), wt in zip(s.maps, W_):
            q = (pj(P) + s.HALF_) / ce; i0 = q.floor().detach(); f = q - i0; ok = ((i0 >= 1) & (i0 < s.N_ - 2)).all(1); i0 = i0.long(); Mx = torch.zeros(s.N_ ** 2, device=dev)
            for a in (0, 1):
                for b in (0, 1): Mx = Mx.index_add(0, ((i0[:, 1] + b) * s.N_ + i0[:, 0] + a).clamp(0, s.N_ ** 2 - 1), A * ok * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) / ce ** 2)
            K = Fn.conv2d(Fn.conv2d(Mx.view(1, 1, s.N_, s.N_), s.k.view(1, 1, 1, -1), padding=(0, 12)), s.k.view(1, 1, -1, 1), padding=(12, 0)); t = Fn.grid_sample(K, (g / s.HALF_)[None, None], align_corners=False)[0, 0, 0]; num = num + wt * c_ * torch.exp(-t); den = den + wt * c_
        E = torch.log((num / den.clamp(min=1e-6)).clamp(min=.05)).view(1, 1, *s.sh); a, b, c, d = s.box; E = Fn.interpolate(E, size=(d - c, b - a), mode="bilinear", align_corners=False)[0, 0]; s.last = E.detach(); out = torch.zeros(Hh, Ww, device=dev); return out + Fn.pad(E, (a, Ww - b, c, Hh - d))
def run():
    M = Model({k: z[k] for k in ("p", "z", "PU", "PB", "b", "TR")}, 4); M.bg.a.data = T32(z["bga"]); M.bg.m.data = T32(z["bgm"])
    for nm in ("up", "lo"):
        c = z[nm + "_c"]; S = Strands(c, np.ones(len(c)), np.ones(len(c)), 4, nm == "up"); S.lr0 = T32(z[nm + "_lr0"]); S.c0 = T32(z[nm + "_c0"])
        for k in ("c", "h", "lw", "la", "lr", "m"): getattr(S, k).data = T32(z[f"{nm}_{k}"])
        setattr(M, nm, S)
    M.phys = None if COND == "none" else Shadow(M); res = {}
    if COND != "none":
        with torch.no_grad(): M.render(Rt(M.p[0]), M.p[0, 3:6], M.z[0], M.b[0], M.fields()); print("shadow layer at the start: min log %.2f, mean %.3f" % (float(M.phys.last.min()), float(M.phys.last.mean())), flush=True)
    if COND == "free": orig = torch.optim.Adam; torch.optim.Adam = lambda P, **k: orig(P + [dict(params=[lw], lr=.02)] if isinstance(P, list) and len(P) > 4 and isinstance(P[0], dict) else P, **k)
    train(M, ITS_, tag=COND); CS.HE = HE[::2]; res["final"] = evaluate(M, "", save=False); pred = {}
    F = tuple(f.detach() for f in M.fields())
    for g in HE[:6:4]:
        p0, zz = INITF(M, g); fn = lambda dp, bb, zf: M.render(*compose(p0, dp), zz, bb, F); r, im = std_fit(fn, g, None); pred[f"{g}"] = im
        if M.phys is not None: pred[f"{g}_shadow"] = np.pad(M.phys.last.cpu().numpy(), ((M.phys.box[2], Hh - M.phys.box[3]), (M.phys.box[0], Ww - M.phys.box[1])))
    with torch.no_grad(): a = {nm: strength(S).cpu().numpy() for nm, S in (("up", M.up), ("lo", M.lo))}
    res["strands_strong"] = {k: int((v > .1).sum()) for k, v in a.items()}; res["light_w"] = torch.softmax(lw, 0).detach().cpu().numpy().tolist(); json.dump(dict(cond=COND, its=ITS_, res=res, lights=Ls.tolist()), open(OP + f"joint_closed_{COND}.json", "w"), indent=1); np.savez_compressed(OP + f"data/joint_closed_{COND}.npz", **pred, **{f"{nm}_{k}": getattr(S, k).detach().cpu().numpy() for nm, S in (("up", M.up), ("lo", M.lo)) for k in ("c", "h", "lw", "la", "lr", "m")}); print("DONE", COND, res["final"]["std"]["hp_r"], res["final"]["std"]["rmse"], res["strands_strong"], flush=True)
run()
