"""Rolling-lid 3D clump fit on the independently measured clump_lines.json (raw px, sd per point, ids that are null are not used). Same model as cs_roll: height a s + b s^2, a, b >= 0, one pose per clip.
Reference = clip1_before. Loss = robust across-line distance / sqrt(sd^2 + 0.5^2), equal weight per line and view. (1) common-height profile, slip sd 0.3 and 1 mm; (2) leave clip 3 / clip 5 out: shape frozen,
pose from half of the lines, scored on the other lines; same for the affine; decoys. Skin edges are still the eye readings at nearby frames. usage: cs_lines.py"""
from cs_clump2 import *; import torch.nn.functional as F, hashlib
FN = D_ + "../clump_lines.json"; J = json.load(open(FN)); VER = J["version"]; MD5 = hashlib.md5(open(FN, "rb").read()).hexdigest(); GV = {"clip1b": "clip1_after", "clip2": "clip2", "clip3": "clip3", "clip5": "clip5"}
LN = []
for l in J["lines"]:
    v = l["views"]; ok = lambda g: g in v and v[g].get("id") is not None and v[g].get("xy")
    if ok("clip1_before") and sum(bool(ok(g)) for g in GV.values()) >= 2: LN.append(l)
NL = len(LN); V0 = np.array([resamp(np.array(l["views"]["clip1_before"]["xy"], float) - [235, 0], NP) for l in LN]); s_ = []
for q in V0:
    t = q[0] - q[7]; t /= np.linalg.norm(t); st = np.arange(0, 160.); e = q[0] + st[:, None] * t; ab = e[:, 1] - np.interp(e[:, 0], mline[:, 0], mline[:, 1]); k = np.nonzero(ab <= 0)[0]; ext = st[k[0]] if len(k) else 60.; Lm = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); s_.append((ext + np.linspace(0, Lm, NP)) / (ext + Lm))
SL = T32(np.array(s_)); u = T32(V0.reshape(-1, 2)); RL = ray(u[:, 0], u[:, 1]); OB = {}
for g, n in GV.items():
    OB[g] = {}
    for i, l in enumerate(LN):
        w = l["views"].get(n)
        if w and w.get("id") is not None and w.get("xy"): a = np.array([[*p, (sd if sd is not None else np.nan)] for p, sd in zip(w["xy"], w["sd"])], float); a = a[np.isfinite(a).all(1)]; OB[g][i] = (T32(a[:, :2] - [235, 0]), T32(a[:, 2]))
print("version", VER, "md5", MD5, "| lines used", NL, [int(l["line"]) for l in LN], "| per view", {g: len(o) for g, o in OB.items()}, flush=True)
def lf3(h): h = h.reshape(-1); b = (RL * C0).sum(-1); return C0 + RL * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (13.36 + h) ** 2, min=1e-3)))[:, None]
hh = lambda c: .1 + F.softplus(4 * c[:, :1]) / 4 * SL + F.softplus(4 * c[:, 1:2]) / 4 * SL ** 2; mv3 = lambda X, p: move(X, p).reshape(NL, NP, 2)
def dl(P, g, i):      # across-line distance of observed points of line i to the model line (ends extended 15 px)
    q, sd = OB[g][i]; m = P[i]; m = torch.cat([m[:1] + 15 * F.normalize(m[:1] - m[3:4], dim=-1), m, m[-1:] + 15 * F.normalize(m[-1:] - m[-4:-3], dim=-1)]); a, b = m[:-1], m[1:]; t = (((q[:, None] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-4)).clamp(0, 1)[..., None]; return ((q[:, None] - a - t * (b - a)) ** 2).sum(-1).add(1e-6).min(1)[0].sqrt(), sd
def los(P, g, r, use=None): L_ = []; [L_.append((lambda d, sd: ((d ** 2 / (sd ** 2 + .25)) / (1 + d ** 2 / r ** 2)).mean())(*dl(P, g, i))) for i in OB[g] if use is None or i in use]; return torch.stack(L_).mean()
def px(P, g, use=None): return [float(dl(P, g, i)[0].median()) for i in OB[g] if use is None or i in use]
def p0of(g): p = torch.zeros(6); p[0] = {"clip1b": 2., "clip2": 6., "clip3": 7., "clip5": 2.}[g]; return p
def fitL(cm, sh, FG, its=1100, start=3.):
    c = T32(np.tile([(cm or start) * .6, (cm or start) * .4], (NL, 1))).requires_grad_(True); ps = [p0of(g).requires_grad_(True) for g in FG]; op = torch.optim.Adam([dict(params=[c], lr=.03), dict(params=ps, lr=.05)]); sd = T32([20, 12, 12, sh, sh, sh])
    for i in range(its):
        r = 60. * (1 - i / its) ** 2 + 5; op.zero_grad(); h = hh(c); X = lf3(h); tip = h[:, -1]; d = sum(los(mv3(X, p), g, r) for p, g in zip(ps, FG)); mg = sum(marg(p, g) for p, g in zip(ps, FG)); (d + .02 * (((tip - tip.mean()) / 2) ** 2).mean() + .02 * sum(((p / sd) ** 2).sum() for p in ps) + .3 * mg + .1 * (torch.relu(h - 12) ** 2).mean() + (20 * (tip.mean() - cm) ** 2 if cm else 0)).backward(); op.step()
    return h.detach(), [p.detach() for p in ps], float(d), round((float(mg) / max(1, sum(MARG[g] is not None for g in FG))) ** .5 * 12, 1)
def posefit(X, g, use, sh=.3):
    B = []
    for a in (0, 5):
        p = p0of(g); p[0] += a; p.requires_grad_(True); op = torch.optim.Adam([p], lr=.06); sd = T32([20, 12, 12, sh, sh, sh])
        for i in range(500): op.zero_grad(); l = los(mv3(X, p), g, 60. * (1 - i / 500) ** 2 + 5, use) + .02 * ((p / sd) ** 2).sum() + .3 * marg(p, g); l.backward(); op.step()
        B.append((float(l), p.detach()))
    return min(B, key=lambda b: b[0])[1]
def affl(g, use):
    G_ = T32(np.c_[(V0.reshape(-1, 2) - cen) / sc, np.ones(NL * NP)]); src = []; dst = []
    for i in use: q = OB[g][i][0].numpy(); a = resamp(q, 5); j = np.linspace(0, NP - 1, 5).astype(int); src.append(G_[i * NP + j].numpy()); dst.append(a)
    B = T32(np.linalg.lstsq(np.concatenate(src), np.concatenate(dst), rcond=None)[0]).requires_grad_(True); op = torch.optim.Adam([B], lr=.2)
    for i in range(500): op.zero_grad(); l = los((G_ @ B).reshape(NL, NP, 2), g, 60. * (1 - i / 500) ** 2 + 5, use); l.backward(); op.step()
    return (G_ @ B).detach().reshape(NL, NP, 2)
def heldout(f, g):
    k = sorted(OB[g], key=lambda i: V0[i, 0, 0]); r = []
    for z in (0, 1): tr, te = k[z::2], k[1 - z::2]; r += px(f(g, tr), g, te)
    return dict(median=round(float(np.median(r)), 2), worst=round(max(r), 1), lines=len(r))
if __name__ == "__main__":
    out = dict(version=VER, md5=MD5, status="TEST ONLY, input preliminary"); ALL = ("clip1b", "clip2", "clip3", "clip5")
    for sh in (.3, 1.):
        for cm in (1.5, 3., 4.5, 6., 8.): h, ps, d, mg = fitL(cm, sh, ALL); out[f"profile_{sh}_{cm}"] = dict(d=d, edge=mg); print("slip", sh, "common", cm, "loss %.3f" % d, "edge px", mg, "line px", {g: round(float(np.median(px(mv3(lf3(h), p), g))), 2) for g, p in zip(ALL, ps)}, "rx", [round(float(p[0]), 1) for p in ps], flush=True)
    for st in (1.5, 6.): h, ps, d, mg = fitL(None, .3, ALL, start=st); out[f"free_{st}"] = h[:, -1].tolist(); print("free height, start", st, "mean tip %.2f" % h[:, -1].mean(), "loss %.3f" % d, "edge", mg, {int(l["line"]): round(float(t), 1) for l, t in zip(LN, h[:, -1])}, flush=True)
    for g in ("clip3", "clip5"):
        h, ps, d, mg = fitL(None, .3, tuple(q for q in ALL if q != g)); X = lf3(h); m = h.mean(0, keepdim=True).repeat(NL, 1); r = {"curved 3D": heldout(lambda g_, u_: mv3(X, posefit(X, g_, u_)), g), "affine": heldout(affl, g)}
        for nm, q in (("DECOY mirrored", (2 * h[:, -1].mean() * SL - h).clamp(.05, 12)), ("DECOY one profile", m)): Y = lf3(q); r[nm] = heldout(lambda g_, u_: mv3(Y, posefit(Y, g_, u_)), g)
        out["left_out_" + g] = r; print("left out", g, r, flush=True)
    json.dump(out, open(O + "clump_lines_TEST_preliminary1.json", "w"), indent=1)
