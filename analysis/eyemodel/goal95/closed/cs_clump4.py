"""Identity-locked version of cs_clump2 (whose nearest-line matching let members cross onto the wrong line): every traced point belongs to the member it is nearest to in MAP coordinates (< 9 px; the map gives identity
only), distance = across-line, to its own member (ends extended 15 px). Heights >= 0 (softplus). Same curved model, poses, skin-edge tie. usage: cs_clump4.py"""
from cs_clump2 import *; import torch.nn.functional as F
R0 = V - [PX, 0]; ID = {}
for g in GR:
    d = np.linalg.norm(T[g][0][:, None] - R0.reshape(-1, 2)[None], axis=2).reshape(len(T[g][0]), NM, NP).min(2); ID[g] = np.where(d.min(1) < 9, d.argmin(1), -1)
print("points with an own member", {g: (int((ID[g] >= 0).sum()), len(ID[g]), np.bincount(ID[g][ID[g] >= 0], minlength=NM).tolist()) for g in GR})
if os.environ.get("DROP8", "0") == "1": ID["clip5"] = np.where(ID["clip5"] == 8, -1, ID["clip5"])      # lash 8's traced points in clip 5 lie 7-8 px off the line predicted from clips 1 + 2 (cs_wide.py lash8)
def dist(P, g, k=None):      # P (NM, NP, 2) -> distance of each identified traced point to its own member
    e0 = P[:, :1] + 15 * F.normalize(P[:, :1] - P[:, 3:4], dim=-1); e1 = P[:, -1:] + 15 * F.normalize(P[:, -1:] - P[:, -4:-3], dim=-1); P = torch.cat([e0, P, e1], 1); i = np.nonzero(ID[g] >= 0)[0]; i = i if k is None else i[k[i]]; q = T32(T[g][1][i])[:, None]; m = P[ID[g][i]]; a, b = m[:, :-1], m[:, 1:]; t = (((q - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-4)).clamp(0, 1)[..., None]; return ((q - a - t * (b - a)) ** 2).sum(-1).add(1e-6).min(1)[0].sqrt()
rob = lambda d, r: (d ** 2 / (d ** 2 + r ** 2)).mean(); H4 = lambda c: .1 + F.softplus(4 * c[:, :1]) / 4 * S_ + F.softplus(4 * c[:, 1:2]) / 4 * S_ ** 2; mv = lambda X, p: move(X, p).reshape(NM, NP, 2)
def pose4(X, g, k=None, its=400):
    p = init2(X, g).requires_grad_(True); op = torch.optim.Adam([p], lr=.05)
    for i in range(its): op.zero_grad(); l = rob(dist(mv(X, p), g, k), 12. * (1 - i / its) + 3) + 2e-3 * ((p / SDP) ** 2).sum(); l.backward(); op.step()
    return p.detach()
def aff4(g, k=None, src=None):
    c, f = GR[g][1:]; A = MP[c][f]; q = fmap((A[0], A[1], A[2], None), R0.reshape(-1, 2)) + [PX, 0]; G_ = np.c_[(wV - cen) / sc, np.ones(len(wV))]; B = T32(np.linalg.lstsq(G_, q, rcond=None)[0]).requires_grad_(True); G_ = T32(G_); op = torch.optim.Adam([B], lr=.3)
    for i in range(400): op.zero_grad(); l = rob(dist((G_ @ B).reshape(NM, NP, 2), g, k), 12. * (1 - i / 400) + 3); l.backward(); op.step()
    return (G_ @ B).detach().reshape(NM, NP, 2)
def ho(f, g): t_ = tile(T[g][0]); d = np.concatenate([dist(f(g, t_ == k), g, t_ != k).numpy() for k in (0, 1)]); return dict(median=round(float(np.median(d)), 2), within2=round(float((d < 2).mean()), 3), within4=round(float((d < 4).mean()), 3), p90=round(float(np.percentile(d, 90)), 1))
def fit4(start, seed, FG, light=None, common=None, its=900):
    rg = np.random.default_rng(seed); c = T32(np.c_[start * .6 + rg.normal(0, .5, NM), start * .4 + rg.normal(0, .5, NM)]); X = lift2(H4(c)); ps = [init2(X, g).requires_grad_(True) for g in FG]; c.requires_grad_(True); op = torch.optim.Adam([dict(params=[c], lr=.03), dict(params=ps, lr=.04)]); L = None if light is None else T32(LI[light])
    for i in range(its):
        r = 12. * max(0, 1 - i / (.7 * its)) + 3; op.zero_grad(); h = H4(c); X = lift2(h); d = sum(rob(dist(mv(X, p), g), r) for p, g in zip(ps, FG)); tip = h[:, -1]
        pr = .01 * (((tip - tip.mean()) / 2.) ** 2).mean() + .005 * ((tip.mean() - 3) / 3.) ** 2 + .05 * (torch.relu(h - 9.5) ** 2).mean() + 2e-3 * sum(((p / SDP) ** 2).sum() for p in ps) + .03 * sum(marg(p, g) for p, g in zip(ps, FG)) + .02 * sum(((h[i_, a] - h[j_, b]) / .3) ** 2 / (1 + ((h[i_, a] - h[j_, b]) / .9) ** 2) for i_, j_, a, b in CON) / max(len(CON), 1)
        if common is not None: pr = pr + 5 * (tip.mean() - common) ** 2
        sh = 0. if L is None else .5 * sum(rob(shad(X, p, g, L), 3 * r) for g, p in [("clip1", torch.zeros(6))] + [(g, p) for g, p in zip(FG, ps) if g in STK])
        l = d + pr + sh; l.backward(); op.step()
    return h.detach(), [p.detach() for p in ps], dict(data=round(float(d), 4), prior=round(float(pr), 4), shadow=round(float(sh), 4), total=round(float(l), 4))
if __name__ == "__main__":
    A3 = ("clip1b", "clip2", "clip5"); out = {"affine": {g: ho(aff4, g) for g in ("clip1b", "clip2", "clip5", "clip3")}}; out["affine"]["chance clip3, shifted"] = float(np.mean([dist(aff4("clip3") + T32([s, 0]), "clip3").median() for s in (-22, -15, 15, 22)])); print("AFFINE", out["affine"], flush=True)
    best = None
    for nm, FG, light, st in (("all", A3, None, ((.5, 0), (2, 1), (4, 2), (6, 3), (9, 4))), ("without clip 2", ("clip1b", "clip5"), None, ((1, 0), (5, 2))), ("without clip 5", ("clip1b", "clip2"), None, ((1, 0), (5, 2))), ("shadow near N", A3, "LED_N_near", ((1, 0), (4, 2), (8, 3))), ("shadow WRONG side", A3, "WRONG side", ((1, 0), (5, 2)))):
        R = []
        for s, sd in st:
            h, ps, l = fit4(s, sd, FG, light); X = lift2(h); pr3 = ho(lambda g, k: mv(X, pose4(X, g, k)), "clip3"); r = dict(start=s, **l, tip=h[:, -1].numpy().round(1).tolist(), fit={g: round(float(dist(mv(X, p), g).median()), 2) for g, p in zip(FG, ps)}, clip3=pr3); R.append(r); print(nm, json.dumps(r), flush=True)
            if nm == "all" and (best is None or l["total"] < best[0]): best = (l["total"], h)
        t = np.array([r["tip"] for r in R]); tc = t - t.mean(1, keepdims=True); print("   common tip", t.mean(1).round(2), "| spread over starts, relative: %.2f mm; between members %.2f mm" % (np.sqrt(tc.var(0).mean()), tc.std(1).mean()), flush=True); out[nm] = R
    h = best[1]; out["controls"] = {}
    for nm, hh in (("curved 3D", h), ("mirrored in depth", (2 * h.mean() - h).clamp(0, 12)), ("on the skin", h * 0 + .1), ("same profile for all", h.mean(0, keepdim=True).repeat(NM, 1))): X = lift2(hh); out["controls"][nm] = ho(lambda g, k: mv(X, pose4(X, g, k)), "clip3"); print("CONTROL", nm, out["controls"][nm], flush=True)
    out["profile"] = []
    for cm in (.7, 1.5, 3, 5, 7, 9): _, _, l = fit4(cm, 1, A3, None, cm); out["profile"].append(dict(common=cm, **l)); print("PROFILE", cm, l, flush=True)
    out["member_profile"] = {}; X = lift2(h); np.savez(O + "clump3d_idlock.npz", X=X.numpy().reshape(NM, NP, 3), h=h.numpy(), image50009=V, note="common height follows prior/start unless clump3d_idlock.json profile says otherwise"); json.dump(out, open(O + "clump3d_idlock.json", "w"), indent=1); im = []; FZ = np.load(D_ + "../phone_map/full.npz")
    for nm, P in (("best affine", aff4("clip3")), ("curved 3D, identity locked", mv(X, pose4(X, "clip3")))):
        fr = FZ["42943"][42955 - 42943][:, 235:235 + WP]; c_ = T["clip3"][1].mean(0).astype(int); bx = (c_[0] - 200, c_[1] - 150); a = cv2.resize(fr[bx[1]:bx[1] + 280, bx[0]:bx[0] + 400], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC); a = cv2.cvtColor(np.clip(a * 1.4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); [cv2.circle(a, tuple(int(v) for v in (q - bx + .5) * 3), 1, (255, 255, 0), -1) for q in T["clip3"][1]]
        for i, q in enumerate(P.numpy()): q = (q - bx + .5) * 3; cv2.polylines(a, [q.astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA); cv2.putText(a, str(i), tuple(int(v) for v in q[0]), 0, .6, (0, 255, 255), 2)
        cv2.putText(a, nm + ": red; clip 3 traced: cyan", (10, 25), 0, .7, (255, 255, 255), 2); im.append(a)
    cv2.imwrite(O + "fig_clump3d_idlock.png", np.vstack(im))
