"""ONE set of curved 3D lashes from low AND high lid: landmark lashes A, B, R (cs_marks.py, 12 frames, tips) + the clump lines of clump_lines.json (5 low-lid views, ids that are null left out, sd used).
Each lash = 4 control points (picture position + height above the lid shell, in the lid pose of frame 42957), smooth. One pose per frame: roll about the globe centre + slip (sd given). ROOT=1 (visible
start of A and B = root) is SUPERSEDED (Valentin 2026-12-25: lashes grow from neither the upper boundary nor the dark rim); default ROOT=0, no root assumption. usage: cs_joint.py fit | hold"""
import os, sys; MODE = sys.argv[1] if len(sys.argv) > 1 else ""; ARG_ = sys.argv[:]; sys.argv = ["x", "none"]
from cs_marks import *; import hashlib; sys.argv = ARG_
MK = pickle.load(open(O + "marks.pkl", "rb")); 
for f, b in ((42616, 42618), (42954, 42957)): p, c = snap(MK[b]["A"][0][::4], f, 14); MK[f] = {"A": (p, c)}; print("A carried to", f, "score", np.median(c).round(2))
JF = D_ + "../clump_lines.json"; J = json.load(open(JF)); print("clump_lines", J["version"], hashlib.md5(open(JF, "rb").read()).hexdigest()); TIP = float(os.environ.get("TIP", "1")); VW = {"clip1_before": 50006, "clip1_after": 50040, "clip2": 42616, "clip3": 42954, "clip5": 42716}
OBS = []      # (lash, frame, xy, sd, start?, tip?)
for f, d in MK.items():
    for m, (p, c) in d.items():
        if m == "R": p = p[p[:, 0] > 1290]
        if m == "B" and f == 42620: OBS.append((m, f, p, np.full(len(p), .8), 1, 0)); continue
        OBS.append((m, f, p, np.full(len(p), .8), int(m in "AB"), int(f not in (42620, 42621) or m != "A")))
for l in J["lines"]:
    ok = [n for n in VW if n in l["views"] and l["views"][n].get("id") is not None and l["views"][n].get("xy")]
    if int(l["line"]) == 12: ok = [n for n in ok if n not in ("clip2", "clip5")]
    if int(l["line"]) == 27 or len(ok) < 3: continue      # 27 = arc A, an independent trace kept as a check of A
    for n in ok:
        v = l["views"][n]; a = np.array([[*p, s if s is not None else np.nan] for p, s in zip(v["xy"], v["sd"])], float); a = a[np.isfinite(a).all(1)]
        if len(a) > 5: OBS.append((f"L{l['line']}", VW[n], a[:, :2] - [235, 0], a[:, 2], 0, 0))
CANDL = [J["lines"][int(os.environ["CANDK"])]] if os.environ.get("CANDK") else [l for l in J["lines"] if (l.get("identified_by_eye") or {}).get("lash") == 12]      # lash 8 (line 12) at high lid = line 38 (h74 at 42966), identified by Valentin by eye (56292-56295), not an automatic link; used only when CAND=1
def candxy(): v = CANDL[0]["views"]["clip3_high"]; a = np.array([[*p, s if s is not None else np.nan] for p, s in zip(v["xy"], v["sd"])], float); return a[np.isfinite(a).all(1)]
if os.environ.get("CAND") == "1": a = candxy(); OBS.append(("L12", 42966, a[:, :2] - [235, 0], a[:, 2], 0, 0)); print("lash 8 high lid = line", CANDL[0]["line"], "USED", a[0], a[-1])
assert sum(o[0] == "L12" and o[1] == 42966 for o in OBS) == int(os.environ.get("CAND") == "1") and not any(o[0] == "L38" for o in OBS)      # never counted twice, never without CAND=1
LS = sorted({o[0] for o in OBS}); FR = sorted({o[1] for o in OBS}); LI_ = {l: i for i, l in enumerate(LS)}; FI = {f: i for i, f in enumerate(FR)}; NQ = 30; NC_ = 20; print("lashes", LS, "frames", FR, "curves", len(OBS))
rs = lambda p, s: (resamp(p, NQ), np.interp(np.linspace(0, 1, NQ), np.linspace(0, 1, len(s)), s)); OQ = [rs(o[2], o[3]) for o in OBS]; Q = T32(np.array([q[0] for q in OQ])); QS = T32(np.array([q[1] for q in OQ])); oi = torch.tensor([LI_[o[0]] for o in OBS]); of = torch.tensor([FI[o[1]] for o in OBS]); ost, oti = torch.tensor([o[4] for o in OBS], dtype=torch.float32), torch.tensor([o[5] for o in OBS], dtype=torch.float32); LM = torch.tensor([l in "ABR" for l in LS])
tt = np.linspace(0, 1, NC_); BZ = T32(np.stack([(1 - tt) ** 3, 3 * tt * (1 - tt) ** 2, 3 * tt ** 2 * (1 - tt), tt ** 3], 1)); A57 = MK[42957]["A"][0]
SHIFT = {50006: (-10, -80), 50040: (-5, -55), 42616: (5, -15), 42954: (0, 3), 42716: (30, -45), 42959: (-43, 28), 42618: (7, -17)}      # rough start only
def ctrl0():
    C_ = np.zeros((len(LS), 4, 2))
    for l in LS:
        c = [(o[1], o[2]) for o in OBS if o[0] == l]; f, p = min(c, key=lambda x: [42957, 42954, 42616, 42959, 50040, 50006, 42716, 42618].index(x[0]) if x[0] in (42957, 42954, 42616, 42959, 50040, 50006, 42716, 42618) else 99); q = resamp(p, NC_) + SHIFT.get(f, (0, 0)); C_[LI_[l]] = np.linalg.lstsq(BZ.numpy(), q, rcond=None)[0]
    return C_
CT0 = ctrl0()
def RmB(p):
    a = p * D2R; cx, sx, cy, sy, cz, sz = torch.cos(a[:, 0]), torch.sin(a[:, 0]), torch.cos(a[:, 1]), torch.sin(a[:, 1]), torch.cos(a[:, 2]), torch.sin(a[:, 2]); o, i = torch.zeros_like(cx), torch.ones_like(cx); M_ = lambda *v: torch.stack(v, -1).reshape(-1, 3, 3); return M_(cz, -sz, o, sz, cz, o, o, o, i) @ M_(cy, o, sy, o, i, o, -sy, o, cy) @ M_(i, o, o, o, cx, -sx, o, sx, cx)
def lash3(uv, h):
    p = torch.einsum("nc,lcd->lnd", BZ, uv); hh_ = torch.einsum("nc,lc->ln", BZ, h).reshape(-1); r = ray(p[..., 0].reshape(-1), p[..., 1].reshape(-1)); b = (r * C0).sum(-1); return (C0 + r * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (13.36 + hh_) ** 2, min=1e-3)))[:, None]).reshape(len(LS), NC_, 3)
def project(X, ps): Y = X[oi] @ RmB(ps)[of].transpose(1, 2) + ps[of][:, None, 3:6]; u, v, _ = proj(Y.reshape(-1, 3)); return torch.stack([u, v], 1).reshape(len(oi), NC_, 2)
def cdist_(P):
    P_ = torch.cat([P[:, :1] + 10 * F.normalize(P[:, :1] - P[:, 2:3], dim=-1), P, P[:, -1:] + 10 * F.normalize(P[:, -1:] - P[:, -3:-2], dim=-1)], 1); a, b = P_[:, None, :-1], P_[:, None, 1:]; q = Q[:, :, None]; t = (((q - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp(min=1e-4)).clamp(0, 1)[..., None]; return ((q - a - t * (b - a)) ** 2).sum(-1).add(1e-6).min(2)[0].sqrt()
def terms(P, r, root):
    d = cdist_(P); e = ((d ** 2 / (QS ** 2 + .49)) / (1 + d ** 2 / r ** 2)).mean(1); s0 = ((P[:, 0] - Q[:, 0]) ** 2).sum(1); s1 = ((P[:, -1] - Q[:, -1]) ** 2).sum(1); g = lambda x, s: (x / s ** 2) / (1 + x / (4 * r) ** 2); return e + (.3 * ost * g(s0, 8.) if root else 0) + .3 * TIP * oti * g(s1, 10.), d
# LID POSE AS INPUT (replaceable, per frame): env POSE = json {"frames": {"42960": {"pose": [rx, ry, rz deg, tx, ty, tz mm], "sd": [6 numbers]}}}, lid motion relative to frame 42957, rotation Rz Ry Rx about the globe
# centre then shift (goggle frame, mm). Frames not in the file stay free (roll sd 20/12/12 deg, slip sd as given).
PC, PSD = torch.zeros(len(FR), 6), torch.zeros(len(FR), 6)
if os.environ.get("POSE"):
    for f, v in json.load(open(os.environ["POSE"]))["frames"].items():
        if int(f) in FI: PC[FI[int(f)]] = T32(v["pose"]); PSD[FI[int(f)]] = T32(v["sd"])
# SOFT TERMS, switchable: LINE = Valentin's lid line (each lash that crosses it has a root point s on it, at margin radius RM 12.8 +- 0.5 mm, +-0.3 between lashes; 6 px, one vote per lid position); SKIN = lid skin points
# (rigid with the lid, 2.5 px at the same lid position as 42957, 7 px across the jump)
VL = {int(k): np.array(v, float) - [235, 0] for k, v in json.load(open(D_ + "../lid_line/valentin_lid.json")).items() if k.isdigit() and int(k) not in (42958, 42959)}; SK = {f: T32(v + [665, 0]) for f, v in pickle.load(open(D_ + "lidskin.pkl", "rb")).items() if f in FI}
LL = {}
for f in VL:
    if f in FI: c = VL[f].mean(0); d = np.linalg.svd(VL[f] - c, full_matrices=False)[2][0]; d = d if d[0] > 0 else -d; LL[f] = (T32(c), T32([-d[1], d[0]]))
def crossing():
    m, s0 = [], []
    for i, l in enumerate(LS):
        ok = False; k = 0.
        for o in OBS:
            if o[0] == l and o[1] == 42954 and l not in "ABR":
                q = resamp(o[2], NC_); e = (q - LL[42954][0].numpy()) @ LL[42954][1].numpy(); j = np.nonzero(np.diff(np.sign(e)))[0]
                if len(j) or abs(e).min() < 12: ok = True; k = (j[0] if len(j) else abs(e).argmin()) / (NC_ - 1)
        m.append(ok); s0.append(np.clip(k, .02, .98))
    return torch.tensor(m), T32(np.array(s0))
CM, CS = crossing(); print("lashes that meet the lid line at 42954:", [l for l, m in zip(LS, CM.tolist()) if m]); rk = SK[42957]; rr_ = ray(rk[:, 0], rk[:, 1]); bs = (rr_ * C0).sum(-1); q_ = bs * bs - (C0 * C0).sum() + 13.36 ** 2; SKO = q_ > 0; XS = (C0 + rr_ * (-bs - torch.sqrt(q_.clamp(min=1e-3)))[:, None])[SKO]
def soft(X, ps, sl, rm, LINE, SKIN, skip=()):
    l1 = l2 = torch.zeros(()); RB = RmB(ps); pull = {}
    if LINE:
        x = sl.clamp(0, 1) * (NC_ - 1.001); i0 = x.long(); w = (x - i0)[:, None]; k = torch.arange(len(LS)); Y = (X[k, i0] * (1 - w) + X[k, i0 + 1] * w)[CM]; l1 = (((Y.norm(dim=1) - rm) / .3) ** 2).mean() + ((rm - 12.8) / .5) ** 2; g = {}
        for f, (c, n) in LL.items():
            if f in skip: continue
            u, v, _ = proj(Y @ RB[FI[f]].T + ps[FI[f], 3:]); e = (torch.stack([u, v], 1) - c) @ n; g.setdefault(f > 42958, []).append((e ** 2).mean() / 36)
        l1 = l1 + sum(torch.stack(v).mean() for v in g.values())
    if SKIN:
        for f, q in SK.items():
            if f == 42957: continue
            u, v, _ = proj(XS @ RB[FI[f]].T + ps[FI[f], 3:]); d2 = ((torch.stack([u, v], 1) - q[SKO]) ** 2).sum(1); l2 = l2 + d2.mean() / (2.5 if f < 42958 else 7.) ** 2 / 2
    return l1, l2
def fit(root=0, slip=.3, atip=None, hs=3., its=1500, use=None, uv=None, h=None, fixed=False, ps0=None, flat=None, LINE=0, SKIN=0, only_pose_soft=False):
    sl = CS.clone().requires_grad_(True); rm = torch.tensor(12.8).requires_grad_(True)
    w = torch.ones(len(oi)) if use is None else use.float(); uv = T32(CT0).clone() if uv is None else uv.clone(); h = T32(np.tile([.1, hs * .4, hs * .8, hs], (len(LS), 1))) if h is None else h.clone()
    if ps0 is None:
        ps = torch.zeros(len(FR), 6)
        for f, i in FI.items(): ay = [o for o in OBS if o[1] == f and o[0] == "A"]; dy = (A57[0, 1] - ay[0][2][0, 1]) if ay else {50006: -80, 50040: -55, 42716: -45}[f]; ps[i, 0] = dy / 11.5
        ps = torch.where(PSD > 0, PC, ps)
    else: ps = ps0.clone()
    ps.requires_grad_(True); par = [dict(params=[ps], lr=.05)]
    if not fixed: uv.requires_grad_(True); h.requires_grad_(True); par += [dict(params=[uv], lr=.4), dict(params=[h], lr=.03)]
    if LINE: par += [dict(params=[sl], lr=.01), dict(params=[rm], lr=.02)]
    op = torch.optim.Adam(par); sd = T32([20, 12, 12, slip, slip, slip]); iA = LI_["A"]
    for i in range(its):
        r = 60. * max(0, 1 - i / (.7 * its)) ** 2 + 6; op.zero_grad(); X = lash3(uv, h); e, d = terms(project(X, ps), r, root); l = (e * w).sum() + .02 * ((((ps - PC) / torch.where(PSD > 0, PSD, sd)) ** 2) * torch.where(PSD > 0, 50., 1.)).sum() + 5 * (ps[FI[42957]] ** 2).sum()
        if not fixed: l = l + .5 * (torch.relu(-h) ** 2).sum() + .02 * ((h[:, 0] - 2 * h[:, 1] + h[:, 2]) ** 2 + (h[:, 1] - 2 * h[:, 2] + h[:, 3]) ** 2).sum() + .01 * (((h[:, 3] - 3) / 3) ** 2).sum() + 1e-5 * ((uv - T32(CT0)) ** 2).sum() + ((20 * (h[LM, 0] - .1) ** 2)[:2].sum() if root else .02 * (h[:, 0] ** 2).sum()) + (20 * (h[iA, 3] - atip) ** 2 if atip else 0)
        if os.environ.get('TIE') == '1' and not fixed: l = l + 20 * ((h[iA] - h[LI_['L12']]) ** 2).mean()      # control: lash 8 forced to the height profile of arc A, everything refitted
        if LINE or SKIN: a1, a2 = soft(X, ps, sl, rm, LINE, SKIN); l = l + a1 + a2
        l.backward(); op.step()
    X = lash3(uv, h).detach(); e, d = terms(project(X, ps.detach()), 6., root); a1, a2 = soft(X, ps.detach(), sl.detach(), rm.detach(), 1, 1); return dict(line=float(a1), skin=float(a2), rm=float(rm), sl=sl.detach(), tot=float((e * w).sum()) + (float(a1) if LINE else 0) + (float(a2) if SKIN else 0), uv=uv.detach(), h=h.detach(), ps=ps.detach(), X=X, e=e.detach(), d=d.detach(), loss=float((e * w).sum()))
HI = lambda f: f >= 42959 and f < 43100 or 42621 <= f <= 42624
def med(d, sel): return round(float(d[sel].median()), 2)
HI = lambda f: 42959 <= f < 43100 or 42621 <= f <= 42624
def med(d, sel): return round(float(d[sel].median()), 2)
TOG = {"lashes": (0, 0), "+line": (1, 0), "+skin": (0, 1), "all": (1, 1)}
if __name__ == "__main__" and MODE == "fit":
    out = {}
    for nm in (sys.argv[2].split(",") if len(sys.argv) > 2 else TOG):
        L1, S1 = TOG[nm]
        for slip in (1., 3.):
            pr = {}
            for a in (1.5, 2.5, 3.5, 4.5, 6., 8.): r = fit(0, slip, atip=a, hs=a, LINE=L1, SKIN=S1); pr[a] = dict(total=round(r["tot"], 1), lashes=round(r["loss"], 1), line=round(r["line"], 1), skin=round(r["skin"], 1))
            fr_ = [fit(0, slip, hs=hs, LINE=L1, SKIN=S1) for hs in (1.5, 6.)]; r = min(fr_, key=lambda r: r["tot"]); torch.save(r, O + f"soft_{nm}_{slip}.pt"); hi = torch.tensor([HI(o[1]) for o in OBS]); out[f"{nm}_{slip}"] = dict(profile=pr, tipA=[float(q["h"][LI_["A"], 3]) for q in fr_])
            print(nm, "slip", slip, "PROFILE A tip", {a: v["total"] for a, v in pr.items()}, "| parts", {a: (v["lashes"], v["line"], v["skin"]) for a, v in pr.items()}, "\n   free: tip A by start", [round(float(q["h"][LI_["A"], 3]), 1) for q in fr_], "B", [round(float(q["h"][LI_["B"], 3]), 1) for q in fr_], "total", [round(q["tot"], 1) for q in fr_], "px low/high", med(r["d"], ~hi), med(r["d"], hi), "rm %.2f" % r["rm"], "pose 42960", r["ps"][FI[42960]].numpy().round(1).tolist(), "tips", dict(zip(LS, r["h"][:, 3].numpy().round(1).tolist())), flush=True)
    json.dump(out, open(O + f"soft_profile_{(sys.argv[2] if len(sys.argv) > 2 else 'x').replace(',', '_')}.json", "w"), indent=1)
def predict(shape, frs, tr, te, root, slip):      # shape frozen; pose of the held frames from curves tr (mask), scored on te
    B = []
    for off in (0, 3., -3.): p0 = shape["ps"].clone(); p0[[FI[f] for f in frs], 3:] = 0; p0[[FI[f] for f in frs], 0] = T32([float(PG[f]) for f in frs]) + off; r = fit(root, slip, uv=shape["uv"], h=shape["h"], fixed=True, use=tr, ps0=p0, its=600); B.append(r)
    r = min(B, key=lambda r: r["loss"]); return r["d"][te]
PG = {}
for f, i in FI.items(): ay = [o for o in OBS if o[1] == f and o[0] == "A"]; PG[f] = (A57[0, 1] - ay[0][2][0, 1]) / 11.5 if ay else {50006: -7., 50040: -5., 42716: -2.}[f]
def affpred(tf, frs, tr, te):      # flat template = curves of frame(s) tf; per held frame an affine (ridge to plain shift) fitted on tr
    D = []
    tm = {o[0]: T32(resamp(o[2], NC_)) for f in tf[::-1] for o in OBS if o[1] == f}
    for f in frs:
        a = [k for k in range(len(OBS)) if OBS[k][1] == f and bool(tr[k]) and OBS[k][0] in tm]; b = [k for k in range(len(OBS)) if OBS[k][1] == f and bool(te[k]) and OBS[k][0] in tm]
        if not a or not b: continue
        c = tm[OBS[a[0]][0]].mean(0); t0 = (Q[a[0]].mean(0) - c); M = torch.eye(2).requires_grad_(True); t = t0.clone().requires_grad_(True); op = torch.optim.Adam([dict(params=[M], lr=.01), dict(params=[t], lr=.5)])
        def dd(ks): P = torch.zeros(len(OBS), NC_, 2); P = P.index_put((torch.tensor(ks),), torch.stack([(tm[OBS[k][0]] - c) @ M.T + c + t for k in ks])); return P
        for i in range(500):
            op.zero_grad(); P = dd(a); d = cdist_(P)[a]; r = 40 * max(0, 1 - i / 350) + 6; e = (d ** 2 / 1.1 / (1 + d ** 2 / r ** 2)).mean(); tp = sum((((P[k, -1] - Q[k, -1]) ** 2).sum() / 100 * .3) * OBS[k][5] + (((P[k, 0] - Q[k, 0]) ** 2).sum() / 64 * .3) * OBS[k][4] for k in a) / len(a); l = e + tp + 1. * ((M - torch.eye(2)) ** 2).sum(); l.backward(); op.step()
        D.append(cdist_(dd(b)).detach()[b])
    return torch.cat(D)
def skinpose(shape, frs):      # pose of the held frames from the lid skin alone, no lash seen there
    ps = shape["ps"].clone(); 
    for f in frs:
        p = torch.zeros(6); p[0] = float(PG[f]); p.requires_grad_(True); op = torch.optim.Adam([p], lr=.05); sd = T32([20, 12, 12, 3, 3, 3])
        for i in range(700): op.zero_grad(); d = (move(XS, p) - SK[f][SKO]).norm(dim=1); l = (d ** 2).mean() / 4 + .1 * ((p / sd) ** 2).sum(); l.backward(); op.step()
        ps[FI[f]] = p.detach()
    return cdist_(project(shape["X"], ps))
if __name__ == "__main__" and MODE == "hold":
    S = lambda d: (round(float(d.median()), 1), round(float(d.flatten().quantile(.9)), 1)); out = {}; nm = [o[0] for o in OBS]; fr = [o[1] for o in OBS]; mk = lambda f: torch.tensor([bool(f(n, g)) for n, g in zip(nm, fr)])
    T_ = {"clip 2 high": ([42621, 42622, 42624], [42960, 42966], "AB"), "clip 3 high": ([42959, 42960, 42961, 42966], [42622, 42624], "AB"), "clip 3 low": ([42954], [42616, 50040], "L"), "clip 2 low": ([42616], [42954, 50040], "L")}
    for tn in (sys.argv[2].split(",") if len(sys.argv) > 2 else T_):
        frs, tf, kind = T_[tn]; use = mk(lambda n, g: g not in frs); sp = [(mk(lambda n, g: g in frs and n == a), mk(lambda n, g: g in frs and n == b)) for a, b in (("A", "B"), ("B", "A"))] if kind == "AB" else [(lambda ks: (mk(lambda n, g: g in frs and n in ks), mk(lambda n, g: g in frs and n not in ks)))([l for i, l in enumerate(LS) if i % 2 == z]) for z in (0, 1)]
        out[tn] = {"affine": S(torch.cat([affpred(tf, frs, a, b).flatten() for a, b in sp]))}; print(tn, "AFFINE flat template", out[tn], flush=True); SK0, LL0 = dict(SK), dict(LL)
        for tog in ("lashes", "all"):
            for f in frs: SK.pop(f, None); LL.pop(f, None)      # skin and line of the held frames are not used for the shape either
            b0 = min([fit(0, 3., hs=hs, use=use, LINE=TOG[tog][0], SKIN=TOG[tog][1]) for hs in (2., 5.)], key=lambda r: r["tot"]); SK.update(SK0); LL.update(LL0); h = b0["h"]; V_ = {"3D": h, "decoy mirrored": (h.mean(1).mean() * 2 - h).clamp(0, 12), "decoy one profile": h.mean(0, keepdim=True).repeat(len(LS), 1), "decoy on skin": h * 0 + .1}
            for k, hh_ in V_.items(): out[tn][f"{tog} {k}"] = S(torch.cat([predict(dict(b0, h=hh_), frs, a, b, 0, 1.).flatten() for a, b in sp])); print("  ", tn, "| shape from", tog, "|", k, "| other lash, median p90 px", out[tn][f"{tog} {k}"], "| tip A %.1f" % h[LI_["A"], 3], flush=True)
            if all(f in SK for f in frs):
                for k, hh_ in V_.items():
                    d = skinpose(dict(b0, X=lash3(b0["uv"], hh_)), frs); out[tn][f"{tog} {k} skin pose"] = {l: S(d[mk(lambda n, g: g in frs and n == l)]) for l in ("A", "B") if bool(mk(lambda n, g: g in frs and n == l).any())}; print("     pose from SKIN only:", k, out[tn][f"{tog} {k} skin pose"], flush=True)
    json.dump(out, open(O + f"soft_holdout_{(sys.argv[2] if len(sys.argv) > 2 else 'x').replace(',', '_').replace(' ', '')}.json", "w"), indent=1)
if __name__ == "__main__" and MODE == "boot":      # 20 repeats: each curve shifted sd 1 px + bent, whole frames resampled, lid radius via picture scale, start, slip, root assumption drawn at random
    rg = np.random.default_rng(5); R = []; Q0 = Q.clone()
    for k in range(20):
        t = torch.linspace(-1, 1, NQ)[None, :, None]; Q = Q0 + T32(rg.normal(0, 1, (len(OBS), 1, 2))) + t * T32(rg.normal(0, .7, (len(OBS), 1, 2))); keep = [f for f in FR if f == 42957 or rg.random() > .3]; root, slip = 0, float(rg.choice([1., 3.])); tg = list(TOG)[k % 4]; hs = float(rg.uniform(1.5, 7)); r = fit(root, slip, hs=hs, use=torch.tensor([o[1] in keep for o in OBS]), LINE=TOG[tg][0], SKIN=TOG[tg][1]); R.append(dict(terms=tg, root=root, slip=slip, start=hs, uv=r["uv"].numpy(), h=r["h"].numpy(), X=r["X"].numpy(), loss=r["loss"])); print("boot", k, tg, "slip", slip, "start %.1f" % hs, "tips", dict(zip(LS, r["h"][:, 3].numpy().round(1).tolist())), flush=True); pickle.dump(dict(names=LS, runs=R), open(O + f"joint_boot_tip{TIP:.0f}.pkl", "wb"))
