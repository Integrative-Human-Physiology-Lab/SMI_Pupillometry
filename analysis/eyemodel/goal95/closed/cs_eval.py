from cs_strands import *
def load_model(tag):
    z = np.load(OUT95 + f"str_{tag}.npz"); K = int(z["K"]); M = Model({k: z[k] for k in ("p", "z", "PU", "PB", "b", "TR")}, K); M.bg.a.data = T32(z["bga"]); M.bg.m.data = T32(z["bgm"])
    for nm in ("up", "lo"):
        if nm + "_c" in z: 
            S = Strands(z[nm + "_c"], np.ones(len(z[nm + "_c"])), np.ones(len(z[nm + "_c"])), K, nm == "up")
            for k in ("c", "h", "lw", "la", "lr", "m"): getattr(S, k).data = T32(z[f"{nm}_{k}"])
            setattr(M, nm, S)
    if "light_w" in z:
        M.light = Light(str(z["light_mode"]) if "light_mode" in z else "led"); M.light.d = T32(z["light_d"]); M.light.p0 = T32(z["light_p0"])
        for k in ("dir", "w", "pen", "r"): setattr(M.light, k, torch.nn.Parameter(T32(z["light_" + k]), requires_grad=False))
    if "tex" in z: M.tex = [t for t in T32(z["tex"])]
    for o in [M.bg, M.up, M.lo]:
        if o is not None: [q.requires_grad_(False) for q in o.parameters()]
    for q in (M.p, M.z, M.PU, M.PB, M.b): q.requires_grad_(False)
    return M
