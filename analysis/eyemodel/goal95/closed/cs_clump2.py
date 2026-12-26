"""CURVED 3D CLUMP (Valentin: "the shape is not flat"): separate members (branches of the clip-1 centrelines), each a 3D curve rooted on the curved lid margin, leaving the lid towards the camera and curling
further out (height a s + b s^2, a > 0, b > 0 preferred), every member its own depth; members that touch in the picture share depth there (soft). Carried as one body by the lid: rotation about the globe
centre + small shift, one pose per clip, tied to the skin edge (roots) read in each raw frame (+-12 px). Fitted to clips 1 (after blink) + 2 + 5 in raw px; clip 3 only predicted. SHADOW=<light>: streaks Sa / Sc
(partly.json; raters did NOT confirm them as shadows) must lie on the cast shadow of the clump on the eye (r 12 mm). usage: cs_clump2.py"""
from cs_clump import *; from skimage.measure import label; from scipy.ndimage import convolve
MARG = {"clip1": [(1050, 500), (1120, 505), (1197, 517), (1303, 560), (1420, 600)], "clip1b": None, "clip2": [(1075, 427), (1179, 457), (1322, 543)], "clip3": [(1077, 410), (1127, 417), (1193, 447), (1317, 520)], "clip5": [(1049, 477), (1162, 490), (1289, 553)]}
def members():
    sk = SH["clip1 before blink"][2].copy(); nb = convolve(sk.astype(int), np.ones((3, 3)), mode="constant") - 1; J = sk & (nb >= 3); b = sk & ~(cv2.dilate(J.astype(np.uint8), np.ones((3, 3))) > 0); L = label(b, connectivity=2); out = []
    for k in range(1, L.max() + 1):
        y, x = np.nonzero(L == k); p = np.stack([x, y], 1) / Z
        if len(p) < 12 * Z * .8: continue
        c = p.mean(0)
        if not (ROI[0] < c[0] < ROI[1] and ROI[2] < c[1] < ROI[3]): continue
        d = np.linalg.svd(p - c, full_matrices=False)[2][0]; d = d if d[1] > 0 else -d; e = p[np.argmin((p - c) @ d)]; o = [int(np.argmin(np.linalg.norm(p - e, axis=1)))]; left = set(range(len(p))) - set(o)
        while left:
            l_ = list(left); q = np.linalg.norm(p[l_] - p[o[-1]], axis=1); i = int(np.argmin(q))
            if q[i] > 3: break
            o.append(l_[i]); left.remove(l_[i])
        out.append(p[o])
    ch = True
    while ch:      # join branches that continue each other
        ch = False
        for i in range(len(out)):
            for j in range(len(out)):
                if i == j: continue
                a, c = out[i], out[j]; g = np.linalg.norm(a[-1] - c[0]); m = min(20, len(a) - 1); n = min(20, len(c) - 1); u, v = a[-1] - a[-1 - m], c[n] - c[0]; co = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
                if g < 9 and co > .6: out[i] = np.r_[a, c]; out.pop(j); ch = True; break
            if ch: break
    return out
def resamp(p, n): s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; g = np.linspace(0, s[-1], n); return np.stack([np.interp(g, s, p[:, k]) for k in (0, 1)], 1)
ME = members(); NP = 24; V, S_, L0 = [], [], []; mline = np.array(MARG["clip1"], float)
for p in ME:
    p = cv2.GaussianBlur(p.astype(np.float32), (1, 31), 0, borderType=cv2.BORDER_REPLICATE) if len(p) > 31 else p; q = resamp(p, NP) + [x0 + PX, y0]; t = q[0] - q[min(7, NP - 1)]; t /= np.linalg.norm(t); st = np.arange(0, 160, 1.); e = q[0] + st[:, None] * t; ab = e[:, 1] - np.interp(e[:, 0], mline[:, 0], mline[:, 1]); k = np.nonzero(ab <= 0)[0]; ext = st[k[0]] if len(k) else 60.; Lm = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); V.append(q); S_.append((ext + np.linspace(0, Lm, NP)) / (ext + Lm)); L0.append((ext, Lm))
V = np.array(V); S_ = T32(np.array(S_)); NM = len(V); U = T32(V.reshape(-1, 2)); RAYS2 = ray(U[:, 0], U[:, 1]); print("members", NM, "hidden root px / visible px", np.round(L0).astype(int).tolist())
D2 = np.linalg.norm(V[:, None, :, None] - V[None, :, None, :], axis=-1); CON = [(i, j, *np.unravel_index(D2[i, j].argmin(), (NP, NP))) for i in range(NM) for j in range(i) if D2[i, j].min() < 6]; print("touching pairs", [(int(i), int(j)) for i, j, _, _ in CON])
wV = V.reshape(-1, 2); TP = tile(wV - [PX, 0]); MIN = T32(resamp(mline, 40)); Rm_ = ray(MIN[:, 0], MIN[:, 1]); bm = (Rm_ * C0).sum(-1); MX = C0 + Rm_ * (-bm - torch.sqrt(bm ** 2 - (C0 * C0).sum() + 13.36 ** 2))[:, None]; MX = MX[torch.isfinite(MX).all(1)]; bb_ = (RAYS2 * C0).sum(-1); print('margin points on the lid sphere', len(MX), 'of 40; lash points whose ray misses the skin sphere', int(((bb_ ** 2 - (C0 * C0).sum() + 13.46 ** 2) < 0).sum()), 'of', len(bb_))
def lift2(h): h = h.reshape(-1); b = (RAYS2 * C0).sum(-1); return C0 + RAYS2 * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (13.36 + h) ** 2, min=1e-3)))[:, None]
def height(c): return .1 + c[:, :1] * S_ + c[:, 1:2] * S_ ** 2
def marg(p, g):
    if MARG[g] is None: return torch.zeros(())
    m = np.array(MARG[g], float); q = move(MX, p); y = T32(np.interp(q[:, 0].detach().numpy(), m[:, 0], m[:, 1], left=np.nan, right=np.nan)); k = torch.isfinite(y); return (((q[:, 1] - y)[k] / 12) ** 2).mean() if k.any() else torch.zeros(())
PJ = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/physics/data/partly.json")); STK = {g: np.vstack([np.array(PJ[str(f)][k], float)[::3] for k in ("Sa", "Sc")]) for g, f in (("clip1", 50009), ("clip1b", 50041), ("clip2", 42616), ("clip3", 42955))}
LI = {"LED_N_near": [-23.57, .62, -27.05], "LED_N_far": [-63.91, 1.69, -63.15], "WRONG side": [23.57, .62, -27.05]}
def cast(X, p, L): Y = X @ Rm(p).T + p[3:6]; d = Y - L; d = d / d.norm(dim=1, keepdim=True); b = (d * Y).sum(1); q = b * b - (Y * Y).sum(1) + 144.; E = Y + d * (-b - torch.sqrt(q.clamp(min=1e-3)))[:, None]; u, v, _ = proj(E); return torch.stack([u, v], 1)[q > 0]
def shad(X, p, g, L): s = cast(X, p, L); return torch.full((1,), 200.) if len(s) < 5 else torch.cdist(T32(STK[g]), s).min(1)[0]
FITG = ("clip1b", "clip2", "clip5")
def fit(start, seed, light=None, common=None, its=900, contact=True):
    rg = np.random.default_rng(seed); c = T32(np.c_[start * .6 + rg.normal(0, .5, NM), start * .4 + rg.normal(0, .5, NM)]); mu0 = T32([1.8, 1.2]); X = lift2(height(c)); ps = [init2(X, g).requires_grad_(True) for g in FITG]; c.requires_grad_(True); op = torch.optim.Adam([dict(params=[c], lr=.03), dict(params=ps, lr=.04)]); L = None if light is None else T32(LI[light])
    for i in range(its):
        r = 12. * max(0, 1 - i / (.7 * its)) + 2.5; op.zero_grad(); h = height(c); X = lift2(h); d = sum(two(move(X, p), T32(T[g][1]), r) for p, g in zip(ps, FITG)); mg = sum(marg(p, g) for p, g in zip(ps, FITG)); m = c.mean(0)
        pr = .01 * ((c - m) ** 2 / T32([1.5, 1.5]) ** 2).mean() + .005 * (((m - mu0) / 3.) ** 2).sum() + .1 * (torch.relu(-c) ** 2).mean() + .05 * (torch.relu(h - 9.5) ** 2).mean() + 2e-3 * sum(((p / SDP) ** 2).sum() for p in ps) + .03 * mg
        if contact and CON: pr = pr + .02 * sum(((h[i_, a] - h[j_, b]) / .3) ** 2 / (1 + ((h[i_, a] - h[j_, b]) / .9) ** 2) for i_, j_, a, b in CON) / len(CON)
        if common is not None: pr = pr + 5. * (c.sum(1).mean() - common) ** 2
        sh = 0.
        if L is not None: sh = sum((lambda q: (q ** 2 / (q ** 2 + (3 * r) ** 2)).mean())(shad(X, p, g, L)) for g, p in [("clip1", torch.zeros(6)), ("clip1b", ps[0]), ("clip2", ps[1])]) * .5
        l = d + pr + sh; l.backward(); op.step()
    return c.detach(), [p.detach() for p in ps], dict(data=float(d), prior=float(pr), shadow=float(sh), margin=float(mg), total=float(l))
def init2(X, g):
    c, f = GR[g][1:]; A = MP[c][f]; q = T32(fmap((A[0], A[1], A[2], None), wV - [PX, 0]) + [PX, 0]); p = torch.zeros(6, requires_grad=True); op = torch.optim.Adam([p], lr=.1)
    for _ in range(300): op.zero_grad(); l = ((move(X, p) - q) ** 2).sum(1).add(1).sqrt().mean() + .05 * ((p / SDP) ** 2).sum() + .5 * marg(p, g); l.backward(); op.step()
    return p.detach()
def half2(X, g, aff=False):
    ab = []; tq = tile(T[g][0]); 
    for k in (0, 1):
        a, b = torch.as_tensor(TP == k), torch.as_tensor(tq == k); P = aff2(g, a, b) if aff else move(X, fitpose(X, g, init2(X, g), wp=a, wq=b)[0]).numpy(); ab.append(score(P, T[g][1], TP != k, tq != k))
    return summ(ab)
def aff2(g, a=None, b=None):
    c, f = GR[g][1:]; A = MP[c][f]; q = fmap((A[0], A[1], A[2], None), wV - [PX, 0]) + [PX, 0]; G_ = np.c_[(wV - cen) / sc, np.ones(len(wV))]; B = T32(np.linalg.lstsq(G_, q, rcond=None)[0]).requires_grad_(True); G_ = T32(G_); op = torch.optim.Adam([B], lr=.3); Q = T32(T[g][1])
    for i in range(400): op.zero_grad(); l = two(G_ @ B, Q, 12. * (1 - i / 400) + 2.5, a, b); l.backward(); op.step()
    return (G_ @ B).detach().numpy()
def margin_only(X, g):      # clip 3 without touching its lashes: pose from the skin edge alone
    p = torch.zeros(6, requires_grad=True); op = torch.optim.Adam([p], lr=.05)
    for _ in range(600): op.zero_grad(); l = marg(p, g) + .02 * ((p / SDP) ** 2).sum(); l.backward(); op.step()
    return p.detach()
if __name__ == "__main__":
    out = dict(members=NM); chk = {}
    FZ = np.load(D_ + "../phone_map/full.npz")
    for g, a in (("clip1", "49993"), ("clip2", "42609"), ("clip3", "42943"), ("clip5", "42700")):      # are the unwarped targets on dark lines of the RAW frame?
        im = cv2.GaussianBlur(FZ[a][GR[g][2] - int(a)][:, 235:235 + WP].astype(np.float32), (0, 0), 1.5); im = im - cv2.GaussianBlur(im, (0, 0), 9); q = T[g][1]; s = lambda d: float(np.mean(cv2.remap(im, (q[:, 0] + d[0]).astype(np.float32)[None], (q[:, 1] + d[1]).astype(np.float32)[None], 1))); v = {o: round(s((o * .8, -o * .6)), 2) for o in (-8, -5, -2, 0, 2, 5, 8)}; chk[g] = v
    out["target_on_dark_line_by_sideways_offset"] = chk; print("raw darkness at targets by offset", chk)
    out["affine_clip3"] = half2(None, "clip3", True); print("AFFINE baseline, same members, clip 3 halves:", out["affine_clip3"], flush=True); out["runs"] = {}
    for light in (None, "LED_N_near", "LED_N_far", "WRONG side"):
        R = []
        for start, seed in ((1., 0), (3., 1), (5., 2), (8., 3)) if light in (None, "LED_N_near") else ((3., 1), (6., 2)):
            c, ps, l = fit(start, seed, light); X = lift2(height(c)); r = dict(start=start, loss=l, tip=c.sum(1).numpy().round(2).tolist(), a=c[:, 0].numpy().round(2).tolist(), b=c[:, 1].numpy().round(2).tolist(), poses=[p.numpy().round(1).tolist() for p in ps], fit={g: summ([score(move(X, p).numpy(), T[g][1])]) for g, p in zip(FITG, ps)}, clip3=half2(X, "clip3")); pm = margin_only(X, "clip3"); r["clip3_margin_only"] = summ([score(move(X, pm).numpy(), T["clip3"][1])]); p3 = fitpose(X, "clip3", init2(X, "clip3"))[0]
            r["clip3_streak_px"] = {k: float(shad(X, p3, "clip3", T32(v)).median()) for k, v in LI.items()}; R.append(r); print(light, "start", start, {k: round(v, 3) for k, v in l.items()}, "mean tip %.2f" % np.mean(r["tip"]), "| clip3", r["clip3"], "margin-only", r["clip3_margin_only"]["median_px"], "streak px", {k: round(v, 1) for k, v in r["clip3_streak_px"].items()}, flush=True)
        H = np.array([r["tip"] for r in R]); out["runs"][str(light)] = R; Hc = H - H.mean(1, keepdims=True); print("   member tips, spread over starts: common sd %.2f mm; relative to the common %.2f mm; between members %.2f mm" % (H.mean(1).std(), np.sqrt((Hc.var(0)).mean()), Hc.std(1).mean()), H.round(1).tolist(), flush=True)
    out["profile"] = {}
    for light in (None, "LED_N_near"):      # what do the DATA say about the common tip height? held at a value, everything else refitted
        P = []
        for cm in (1., 2., 3., 4., 5., 6., 8.): c, ps, l = fit(cm, 1, light, common=cm); X = lift2(height(c)); P.append(dict(common=cm, **l, clip3=half2(X, "clip3")["median_px"])); print("common tip", cm, light, {k: round(v, 3) for k, v in P[-1].items()}, flush=True)
        out["profile"][str(light)] = P
    b = min(out["runs"]["None"], key=lambda r: r["loss"]["total"]); c = T32(np.c_[b["a"], b["b"]]); h = height(c); out["controls_clip3"] = {}
    for nm, hh in (("curved 3D", h), ("members mirrored in depth", (2 * h.mean() - h).clamp(0, 12)), ("all on the lid skin", h * 0 + .1), ("same mean profile for all", height(c.mean(0, keepdim=True).repeat(NM, 1)))): out["controls_clip3"][nm] = half2(lift2(hh), "clip3"); print("CONTROL", nm, out["controls_clip3"][nm], flush=True)
    json.dump(out, open(O + "clump3d_curved.json", "w"), indent=1); X = lift2(h); np.savez(O + "clump3d_curved.npz", X=X.numpy().reshape(NM, NP, 3), h=h.numpy(), image50009=V, note="heights: see clump3d_curved.json; the common height is weakly fixed")
    im = []
    for nm, P in (("best affine (flat clip-1 shape)", aff2("clip3")), ("curved 3D clump", move(X, fitpose(X, "clip3", init2(X, "clip3"))[0]).numpy())):
        fr = FZ["42943"][42955 - 42943][:, 235:235 + WP]; c_ = T["clip3"][1].mean(0).astype(int); bx = (c_[0] - 200, c_[1] - 150); a = cv2.resize(fr[bx[1]:bx[1] + 280, bx[0]:bx[0] + 400], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC); a = cv2.cvtColor(np.clip(a * 1.4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); [cv2.circle(a, tuple(int(v) for v in (q - bx + .5) * 3), 1, (255, 255, 0), -1) for q in T["clip3"][1]]
        [cv2.polylines(a, [((q - bx + .5) * 3).astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA) for q in P.reshape(NM, NP, 2)]; cv2.putText(a, nm + ": red; clip 3 centrelines: cyan", (10, 25), 0, .7, (255, 255, 255), 2); im.append(a)
    cv2.imwrite(O + "fig_clump3d_curved.png", np.vstack(im))
