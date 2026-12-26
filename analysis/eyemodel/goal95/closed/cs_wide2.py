"""NEW wide-lid frames: frozen shapes (common tip height 1.5-8 mm, lid only rolls), pose = global search around the pose given by the skin edge alone, slip sd 0.2 mm, + edge tie. Decoys searched the same way:
depth mirrored, one profile for all lashes, flat on the skin; best affine. Score = oriented dark line at 1.6 px (reference frame itself ~1.2). usage: cs_wide2.py ST commons decoys(0/1)"""
from cs_roll import *
EDGE = {42622: [(1050, 300), (1165, 360), (1290, 440)], 42624: [(1050, 295), (1165, 355), (1290, 432)], 42964: [(1000, 275), (1150, 335), (1300, 410)], 42972: [(1000, 270), (1150, 335), (1300, 405)], 43002: [(1000, 280), (1150, 345), (1300, 430)], 42638: [(1000, 540), (1150, 560), (1300, 610)], 42648: [(1000, 540), (1150, 565), (1300, 610)]}
for f, m in EDGE.items(): MARG[str(f)] = m
SDW = T32([20, 12, 12, .2, .2, .2])
def edgepose(f):
    B = []
    for r0 in (0., 10.):
        p = torch.zeros(6); p[0] = r0; p.requires_grad_(True); op = torch.optim.Adam([p], lr=.1)
        for _ in range(500): op.zero_grad(); l = 4 * marg(p, str(f)) + .3 * ((p / T32([20, 6, 6, .2, .2, .2])) ** 2).sum(); l.backward(); op.step()
        B.append((float(l), p.detach()))
    return min(B, key=lambda b: b[0])[1]
def lockw(X, f, p0):
    p = p0.clone().requires_grad_(True)
    for s, n, lr in ((5., 60, .06), (3., 60, .04), (1.6, 100, .02)):
        op = torch.optim.Adam([dict(params=[p], lr=lr)])
        for _ in range(n): op.zero_grad(); l = -line(mv(X, p), f, s)[USE].mean() + .06 * marg(p, str(f)) + .01 * ((p / SDW) ** 2).sum(); l.backward(); op.step()
    return p.detach(), float(line(mv(X, p.detach()), f, 1.6)[USE].mean())
def search(X, f, pe, top=6):
    G_ = []
    for a in (-8, -6, -4, -2, 0, 2, 4):
        for b in (-6, -3, 0, 3, 6):
            for c in (-4, -2, 0, 2, 4): p = pe + T32([a, b, c, 0, 0, 0]); G_.append((float(line(mv(X, p), f, 5.)[USE].mean() + .5 * line(mv(X, p), f, 3.)[USE].mean() - .06 * marg(p, str(f))), p))
    G_.sort(key=lambda g: -g[0]); B = [lockw(X, f, p) for _, p in G_[:top]] + [lockw(X, f, pe)]; J = [s - .06 * float(marg(p, str(f))) - .01 * float(((p / SDW) ** 2).sum()) for p, s in B]; k = int(np.argmax(J)); return B[k][0], B[k][1], J[k], sorted([round(b[1], 2) for b in B], reverse=True)[:4]
if __name__ == "__main__":
    st = int(sys.argv[1]); out = {}; PE = {f: edgepose(f) for f in EDGE}; print("edge-only poses", {f: p.numpy().round(1).tolist() for f, p in PE.items()}); SHP = {}
    for cm in sys.argv[2].split(","): SHP["common " + cm] = torch.load(O + f"roll{st}_0.3_{cm}.pt")[0]
    if sys.argv[3] == "1": h = torch.load(O + f"roll{st}_0.3_3.0.pt")[0]; m = h[USE, -1].mean(); SHP.update({"DECOY mirrored": (2 * m * S_ - h).clamp(.05, 12), "DECOY one profile": h[USE].mean(0, keepdim=True).repeat(NM, 1), "DECOY flat on skin": h * 0 + .1})
    for nm, h in SHP.items():
        X = lift2(h); r = {}
        for f in EDGE: p, s, j, a = search(X, f, PE[f]); r[f] = dict(score=round(s, 3), J=round(j, 3), edge_px=round(float(marg(p, str(f))) ** .5 * 12, 1), pose=p.numpy().round(1).tolist(), others=a, lash=line(mv(X, p), f, 1.6).numpy().round(2).tolist()); torch.save(p, O + f"w2_{st}_{nm.replace(' ', '')}_{f}.pt")
        out[nm] = r; print(nm, "| score", {f: v["score"] for f, v in r.items()}, "mean %.3f" % np.mean([v["score"] for v in r.values()]), "| edge px", {f: v["edge_px"] for f, v in r.items()}, "rx", {f: v["pose"][0] for f, v in r.items()}, flush=True)
    json.dump(out, open(O + f"wide2_{st}_{sys.argv[2].replace(',', '_')}.json", "w"), indent=1)
