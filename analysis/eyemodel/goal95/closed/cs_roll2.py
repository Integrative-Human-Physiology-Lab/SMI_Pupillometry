"""boot N SEED: heights with NO height prior, lid rolls on the globe (slip sd 0.3 or 0.1 mm), repeated with realistic errors: skin edge per clip shifted sd 6 px + tilted, a shift shared by all (= error of the
reference edge), every lash line shifted sd 1 px per clip, lid radius +-0.25 mm, start 1.5-7 mm, clump turn on / off, one clip left out in half of the runs -> spread = uncertainty per lash.
chain SHAPES: frame-by-frame lock from a known frame into the wide-lid frames, rolling lid, frozen shape. usage: cs_roll2.py boot 12 0 | chain 3.0,4.5 | chain decoy"""
from cs_roll import *; import copy, cs_clump2 as M2, cs_clump4 as M4
if sys.argv[1] == "boot":
    n, sd0 = int(sys.argv[2]), int(sys.argv[3]); rg = np.random.default_rng(100 + sd0); M0 = copy.deepcopy(MARG); T0 = {g: T[g][1].copy() for g in T}; out = []
    for k in range(n):
        sh_all = rg.normal(0, 6) if k + sd0 else 0; e = (k + sd0) > 0; dR = rg.normal(0, .25) if e else 0
        for g in ("clip2", "clip3", "clip5"): dy, dt = rg.normal(0, 6) * e, rg.normal(0, 4) * e; MARG[g] = [(x, y + dy + sh_all + dt * (x - 1190) / 110) for x, y in M0[g]]
        for g in T:
            o = rg.normal(0, 1, (NM + 1, 2)) * e; T[g] = (T[g][0], T0[g] + o[ID[g]])
        a = 13.36 + dR; MXn = C0 + Rm_ * (-bm - torch.sqrt((bm ** 2 - (C0 * C0).sum() + a ** 2).clamp(min=0)))[:, None]; M2.MX = MXn[torch.isfinite(MXn).all(1)]; st = float(rg.integers(2)); sh = float(rg.choice([.1, .3])); FGk = ["clip1b", "clip2", "clip3", "clip5"]
        if e and rg.random() < .5: FGk.pop(int(rg.integers(4)))
        start = float(rg.uniform(1.5, 7))
        # free common height: same fit, started at `start`
        def go():
            r_ = np.random.default_rng(k); c = T32(np.c_[start * .6 + r_.normal(0, .5, NM), start * .4 + r_.normal(0, .5, NM)]); X = lift2(H4(c)); ps = []
            for g in FGk: p = init2(X, g); p[3:] *= sh; ps.append(p.requires_grad_(True))
            ts = torch.zeros(len(FGk), 3, requires_grad=True); c.requires_grad_(True); op = torch.optim.Adam([dict(params=[c], lr=.04), dict(params=ps, lr=.05), dict(params=[ts], lr=.03 * st)]); sd = T32([20, 12, 12, sh, sh, sh])
            for i in range(1400):
                r = 12. * max(0, 1 - i / 900) + 3; op.zero_grad(); h = H4(c); X = lift2(h); tip = h[:, -1]; d = sum(rob(dist(mv(stiff(X, t) if st else X, p), g), r) for p, g, t in zip(ps, FGk, ts)); mg = sum(marg(p, g) for p, g in zip(ps, FGk)); (d + .01 * (((tip - tip.mean()) / 2.) ** 2).mean() + .05 * (torch.relu(h - 12) ** 2).mean() + 5e-3 * sum(((p / sd) ** 2).sum() for p in ps) + .03 * mg + 5e-3 * ((ts / 2.) ** 2).sum()).backward(); op.step()
            return h.detach(), float(d), float(mg)
        h, d, mg = go(); r = dict(run=k + sd0, start=round(start, 1), slip=sh, turn=st, clips=FGk, dR=round(dR, 2), ref_edge=round(float(sh_all), 1), common=round(float(h[USE, -1].mean()), 2), tip=h[:, -1].numpy().round(2).tolist(), h=h.numpy().round(3).tolist(), data=round(d, 3), edge_px=round((mg / 3) ** .5 * 12, 1)); out.append(r); print({q: v for q, v in r.items() if q != "h"}, flush=True); json.dump(out, open(O + f"boot_{sd0}.json", "w"))
else:
    os.makedirs(O + "chain", exist_ok=True); H3 = torch.load(O + "roll0_0.3_3.0.pt"); SHP = {}
    if sys.argv[2] == "decoy": h = H3[0]; m = h[USE, -1].mean(); SHP = {"DECOY mirrored": (2 * m * S_ - h).clamp(.05, 12), "DECOY one profile": h[USE].mean(0, keepdim=True).repeat(NM, 1), "DECOY flat": h * 0 + .1}
    else: SHP = {"common " + c: torch.load(O + f"roll0_0.3_{c}.pt")[0] for c in sys.argv[2].split(",")}
    for nm, h in SHP.items():
        X = lift2(h); r = {}
        for g, fr in (("clip2", range(42616, 42625)), ("clip3", range(42955, 42967))):
            p = init2(X, g); p[3:] *= .3; p = p.requires_grad_(True); op = torch.optim.Adam([p], lr=.05); sd = T32([20, 12, 12, .3, .3, .3])
            for i in range(500): op.zero_grad(); (rob(dist(mv(X, p), g), 12. * (1 - i / 500) + 3) + 5e-3 * ((p / sd) ** 2).sum() + .03 * marg(p, g)).backward(); op.step()
            c = chain(lambda f, q: lock(X, f, q, sd=(5, 4, 3, .1, .1, .1)), p.detach(), list(fr), [T32([2, 0, 0, 0, 0, 0]), T32([4, 0, 0, 0, 0, 0])]); r.update(c)
        torch.save({f: v[0] for f, v in r.items()}, O + f"chain/{nm.replace(' ', '')}.pt"); s = {f: round(v[1], 2) for f, v in r.items()}; new = [v for f, v in s.items() if f in range(42621, 42625) or f > 42957]; print(nm, s, "NEW mean %.3f" % np.mean(new), "rx", {f: round(float(v[0][0]), 1) for f, v in r.items() if f in (42616, 42624, 42955, 42966)}, flush=True)
