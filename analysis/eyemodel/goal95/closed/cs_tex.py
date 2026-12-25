"""Last rung: a low-capacity residual texture (4-px nodes, one lid-moving + one camera-fixed layer) on top of a FROZEN strand model. Its gain is NOT a lash result. Controls: the same texture without any strands. usage: cs_tex.py TAG [ITS]"""
from cs_eval import *
TAG = sys.argv[1]; ITS = int(sys.argv[2]) if len(sys.argv) > 2 else 500; res = {}; N = 4; H2 = Hh + 2 * PAD
for nm in ("strands+tex", "tex_no_strands"):
    M = load_model(TAG); M.b.requires_grad_(True)
    if nm == "tex_no_strands": M.up = M.lo = None
    M.tex_p = [torch.zeros(1, 1, H2 // N + 1, Ww // N + 1, device=dev, requires_grad=True) for _ in (0, 1)]
    def settex(M=M): M.tex = [Fn.interpolate(t, (H2, Ww), mode="bicubic", align_corners=True)[0] for t in M.tex_p]
    M.settex = settex; settex(); train(M, ITS, texonly=True, tag=nm); settex(); M.tex = [t.detach() for t in M.tex]; res[nm] = evaluate(M, TAG + "_" + nm.replace("+", "_"), ("std",), save=nm != "tex_no_strands")["std"]
json.dump(res, open(OUT95 + f"tex_{TAG}.json", "w"), indent=1); print(json.dumps({k: v["hp_r"] for k, v in res.items()}))
