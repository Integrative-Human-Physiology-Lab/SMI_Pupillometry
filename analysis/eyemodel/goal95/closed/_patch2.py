s=open("cs_strands.py").read()
def R(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
R('''        s.p0 = T32(p); d = s.p0.norm(dim=1);''','''        s.shuf = None; pen0 = 0.03
        if "dome" in mode:   # goal95/physics/illumination.json: ~99 % broad light. 7 directions (axis + 6 at 50 deg), each a soft patch; true: dome facing the lids (-z); wrong: the same dome from below (-y)
            a = np.radians(50.0); ph = np.arange(6) * np.pi / 3; D_ = np.r_[[[0, 0, -1.0]], np.c_[np.sin(a) * np.cos(ph), np.sin(a) * np.sin(ph), -np.cos(a) * np.ones(6)]]
            if mode == "domewrong": D_ = np.c_[D_[:, 0], D_[:, 2], -D_[:, 1]]
            p = (D_ * 1000.0).astype(np.float32); pen0 = 0.3; s.shuf = mode == "domeshuf"
        s.p0 = T32(p); d = s.p0.norm(dim=1);''')
R('torch.full((len(p),), math.log(0.03), device=dev))','torch.full((len(p),), math.log(pen0), device=dev)); s.lp0 = math.log(pen0)')
R('0.01 * ((s.pen - math.log(0.03)) ** 2).sum()','0.01 * ((s.pen - s.lp0) ** 2).sum()')
R('''        S = 1.0; W_ = s.weights()
''','''        S = 1.0; W_ = s.weights()
        if s.shuf:   # shuffled casters: every strand's shadow is cast by the strand moved 3-8 deg along the lid (same number, shapes, optical depths)
            it2 = []
            for X, dx, w, a in items:
                g_ = torch.Generator(device="cpu").manual_seed(len(X)); r_ = torch.rand(len(X), 2, generator=g_).to(dev); an = (3 + 5 * r_[:, 0]) * torch.sign(r_[:, 1] - 0.5) * D2R; c_, s_ = torch.cos(an)[:, None], torch.sin(an)[:, None]
                it2.append((torch.stack([c_ * X[..., 0] + s_ * X[..., 2], X[..., 1], -s_ * X[..., 0] + c_ * X[..., 2]], -1), dx, w, a))
            items = it2
''')
R('light_p0=M.light.p0.cpu().numpy(),','light_p0=M.light.p0.cpu().numpy(), light_mode=os.environ.get("SHADOW", ""),')
open("cs_strands.py","w").write(s)
p="cs_eval.py"; e=open(p).read(); a='M.light = Light("led");'; assert a in e; e=e.replace(a,'M.light = Light(str(z["light_mode"]) if "light_mode" in z else "led");'); open(p,"w").write(e)
