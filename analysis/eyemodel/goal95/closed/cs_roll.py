"""ABSOLUTE height from known sizes: the lid can only ROLL on the globe (centre and radius from SHARED_PARAMS / the rig), roots on the skin edge; sideways slip of the globe-lid system sd SH mm.
(1) profile: fit to clips 1b, 2, 3, 5 with the common tip height held, for SH 0.1 / 0.3 / 1. (2) optional one stiff clump turn per clip about its root (sd 2 deg). usage: cs_roll.py [STIFF 0/1]"""
from cs_wide import *
ST_ = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] in ("0", "1") else 0; FG = ("clip1b", "clip2", "clip3", "clip5")
def stiff(X, t): Y = X.reshape(NM, NP, 3); rc = Y[USE, 0].mean(0); return (X - rc) @ Rm(t).T + rc
def fitR(cm, sh, seed=1, FG=FG, st=ST_, its=1000, mw=1.):
    rg = np.random.default_rng(seed); c = T32(np.c_[cm * .6 + rg.normal(0, .5, NM), cm * .4 + rg.normal(0, .5, NM)]); X = lift2(H4(c)); ps = []
    for g in FG: p = init2(X, g); p[3:] *= min(1, sh); ps.append(p.requires_grad_(True))
    ts = torch.zeros(len(FG), 3, requires_grad=True); c.requires_grad_(True); op = torch.optim.Adam([dict(params=[c], lr=.03), dict(params=ps, lr=.05), dict(params=[ts], lr=.03 if st else 0.)]); sd = T32([20, 12, 12, sh, sh, sh])
    for i in range(its):
        r = 12. * max(0, 1 - i / (.7 * its)) + 3; op.zero_grad(); h = H4(c); X = lift2(h); tip = h[:, -1]; d = sum(rob(dist(mv(stiff(X, t) if st else X, p), g), r) for p, g, t in zip(ps, FG, ts)); mg = sum(marg(p, g) for p, g in zip(ps, FG))
        pr = .01 * (((tip - tip.mean()) / 2.) ** 2).mean() + .05 * (torch.relu(h - 12) ** 2).mean() + 5e-3 * sum(((p / sd) ** 2).sum() for p in ps) + .03 * mw * mg + 5e-3 * ((ts / 2.) ** 2).sum() + (5 * (tip[USE].mean() - cm) ** 2 if cm else 0); (d + pr).backward(); op.step()
    return h.detach(), [p.detach() for p in ps], ts.detach(), dict(data=round(float(d), 4), prior=round(float(pr), 4), margin_px=round(float((mg / 3) ** .5 * 12), 1), med=[round(float(dist(mv(stiff(X, t) if st else X, p), g).median()), 2) for p, g, t in zip(ps, FG, ts)])
if __name__ == "__main__":
    out = {}
    for sh in (.1, .3, 1.):
        for cm in (1.5, 3., 4.5, 6., 8., 10.):
            h, ps, ts, l = fitR(cm, sh); out[f"{sh}_{cm}"] = dict(**l, tip=h[:, -1].numpy().round(1).tolist(), pose=[p.numpy().round(1).tolist() for p in ps]); torch.save((h, ps, ts), O + f"roll{int(ST_)}_{sh}_{cm}.pt"); print("shift sd", sh, "common", cm, l, "rx", [round(float(p[0]), 1) for p in ps], "ty", [round(float(p[4]), 2) for p in ps], flush=True)
    json.dump(out, open(O + f"roll_profile{int(ST_)}.json", "w"), indent=1)
