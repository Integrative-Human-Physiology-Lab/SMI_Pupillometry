s=open("cs_strands.py").read()
def R(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
R('def place(s, Rm, tv, zt, Fdef, K, strandmot=True):','def place(s, Rm, tv, zt, Fdef, K, strandmot=True, want3=False):')
R('            u, v, z = proj(X); x = torch.stack([u, v], -1)\n','            u, v, z = proj(X); x = torch.stack([u, v], -1); x0_ = x\n')
R('        return torch.stack([x[..., 0], x[..., 1] - Y0], -1), 0.5 * (z[:, 1:] + z[:, :-1])','''        r2 = (torch.stack([x[..., 0], x[..., 1] - Y0], -1), 0.5 * (z[:, 1:] + z[:, :-1]))
        return r2 + (X, x - x0_) if want3 else r2''')
R('class BG(torch.nn.Module):','''LED0 = [[23.08, -2.36, -23.14], [-62.21, 1.68, -61.80]]                              # refit goggle LEDs (light_model/PROPOSED_RIG_LEDS.json: temporal, nasal), eye frame mm
class Light(torch.nn.Module):
    """Shadow of the strands on the skin behind them: surface light x (1 - sum_l w_l (1 - T_l)). T_l = transmission of the same strands seen from light l: every 3D sample is projected along
    the light ray onto the receiver sphere (lower-lid skin, radius r), then into the camera; penumbra = half-angle x distance to the receiver. Point lights (mm). Differentiable in strands, light,
    weight, penumbra and receiver. SHADOW = led: start at the refit LEDs, directions free; fixed: LEDs not moved; null: wrong-side lights (same freedom); nullfixed. LIGHTS = npz with pos (L, 3) mm replaces the LEDs."""
    def __init__(s, mode):
        super().__init__(); P = torch.nn.Parameter; p = np.array(LED0, np.float32)
        if os.environ.get("LIGHTS"): p = np.load(os.environ["LIGHTS"])["pos"].astype(np.float32)
        if mode.startswith("null"): p = p * np.array([1, 1, 1], np.float32); n = np.linalg.norm(p, axis=1); p = np.stack([[0.0, 0.7, -0.7], [0.0, -0.7, -0.7]]).astype(np.float32)[np.arange(len(p)) % 2] * n[:, None]      # above / below instead of temporal / nasal
        s.p0 = T32(p); d = s.p0.norm(dim=1); s.dir = P(s.p0 / d[:, None]); s.d = d; s.w = P(torch.zeros(len(p) + 1, device=dev)); s.w.data[-1] = 1.5; s.pen = P(torch.full((len(p),), math.log(0.03), device=dev)); s.r = P(torch.tensor(R_SK, device=dev)); s.dir.requires_grad_(mode in ("led", "null"))
    def weights(s): return torch.softmax(s.w, 0)[:-1]
    def shadow(s, items):
        """items: (X (S,NS+1,3) mm, disp (S,NS+1,2) px, w px (S,NS), a (S,NS)) -> light factor (Hh, Ww)"""
        S = 1.0; W_ = s.weights()
        for l in range(len(s.d)):
            Lp = s.dir[l] / s.dir[l].norm() * s.d[l]; ch = []
            for X, dx, w, a in items:
                d = X - Lp; d = d / d.norm(dim=-1, keepdim=True); b = (X * d).sum(-1); c = (X * X).sum(-1) - s.r ** 2; disc = b * b - c; hit = (disc > 0.05) & (b < 0); t = (-b - torch.sqrt(disc.clamp(min=0.05))).clamp(min=0.0)
                Q = X + d * t[..., None]; u, v, z = proj(Q); q = torch.stack([u + dx[..., 0], v + dx[..., 1] - Y0], -1); tm = 0.5 * (t[:, 1:] + t[:, :-1]); zm = 0.5 * (z[:, 1:] + z[:, :-1]); h = (hit[:, 1:] & hit[:, :-1] & (tm < 12)).float()
                blur = torch.exp(s.pen[l]) * tm * FPX / zm; sw = torch.sqrt(w ** 2 + blur ** 2 + 0.3); ch.append(chain(q, sw, a * w / sw * h + 1e-5, zm, torch.ones_like(w)))
            o = raster(*[torch.cat(k) for k in zip(*ch)]); S = S - W_[l] * o[0].clamp(0, 1)
        return S.clamp(min=0.02)
    def prior(s): return 0.2 * (1 - (s.dir / s.dir.norm(dim=1, keepdim=True) * (s.p0 / s.d[:, None])).sum(1)).sum() + 0.05 * (s.r - R_SK) ** 2 + 0.01 * ((s.pen - math.log(0.03)) ** 2).sum()
class BG(torch.nn.Module):''')
R('M.phys = None; M.smot = True','M.phys = None; M.smot = True; M.light = None')
R('w, a, r = S.attrs(); q, zz = S.place(Rm, tv, z, Fx, M.K, M.smot); mb = None','w, a, r = S.attrs(); q, zz, X3, dx = S.place(Rm, tv, z, Fx, M.K, M.smot, True); mb = None; it3.append((X3, dx, w, a))')
R('B = M.bg(u, v, fast); ls = []','B = M.bg(u, v, fast); ls = []; it3 = []')
R('        if ls: o = raster(','        if M.light is not None and it3: L = L * M.light.shadow(it3)\n        if ls: o = raster(')
R('    for q in P: q["lr"] *= lr','''        if M.light is not None: P += [dict(params=[M.light.w, M.light.pen, M.light.r], lr=0.02), dict(params=[M.light.dir], lr=0.01)]
    for q in P: q["lr"] *= lr''')
R('        for S in (M.up, M.lo):\n            if S is None or texonly: continue','        if M.light is not None: reg = reg + M.light.prior()\n        for S in (M.up, M.lo):\n            if S is None or texonly: continue')
R('    if M.tex is not None: d["tex"]','''    if M.light is not None: d.update({"light_" + k: v.detach().cpu().numpy() for k, v in M.light.state_dict().items()}); d.update(light_d=M.light.d.cpu().numpy(), light_p0=M.light.p0.cpu().numpy(), light_weights=M.light.weights().detach().cpu().numpy()); print("   light: weights", d["light_weights"].round(3), "penumbra rad", np.exp(d["light_pen"]).round(3), "receiver r", d["light_r"].round(2), "dir", (d["light_dir"] / np.linalg.norm(d["light_dir"], axis=1, keepdims=True)).round(2).tolist(), flush=True)
    if M.tex is not None: d["tex"]''')
R('            setattr(M, nm, S)\n    md =','            setattr(M, nm, S)\n        if os.environ.get("SHADOW", "off") != "off": M.light = Light(os.environ["SHADOW"])\n    md =')
R('"HALF", "WARM")','"HALF", "WARM", "SHADOW", "LIGHTS")'); R('md = ("std", "std+z", "tile") if K else ("std", "tile")','md = ("std",) if os.environ.get("QUICK") == "1" else ("std", "std+z", "tile") if K else ("std", "tile")')
R('    n0 = len(M.up.c) + len(M.lo.c)\n','    if os.environ.get("QUICK") == "1" and not os.environ.get("PRUNE"): return\n    n0 = len(M.up.c) + len(M.lo.c)\n')
open("cs_strands.py","w").write(s)
p="cs_eval.py"; e=open(p).read(); e=e.replace('    if "tex" in z:','''    if "light_w" in z:
        M.light = Light("led"); M.light.d = T32(z["light_d"]); M.light.p0 = T32(z["light_p0"])
        for k in ("dir", "w", "pen", "r"): setattr(M.light, k, torch.nn.Parameter(T32(z["light_" + k]), requires_grad=False))
    if "tex" in z:'''); open(p,"w").write(e)
