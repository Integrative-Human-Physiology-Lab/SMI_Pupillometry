"""ONE 3D CLUMP SHAPE (Valentin: clump shapes, not single lashes) from clip 1 + clip 2 + clip 5, clip 3 predicted. Everything in RAW picture px (stack centrelines put back with the clip's own map).
Shape = clip-1 centrelines on one smooth height field (quadratic over the clump, mm above the lid-skin sphere r 13.36). One rigid pose per clip (rotation sd 12 deg, shift sd 1 mm about the globe centre).
Loss: robust two-way distance between projected and observed centrelines. Clip 3: the SHAPE is frozen; its 6-dof pose, and the 6-dof affine of the baseline, are fitted on one half of 40-px tiles and scored on
the other half (both ways). Controls: relief removed (constant height), relief mirrored. Reads only clump_stacks/clump_shape/maps_dev. CPU. usage: cs_clump.py"""
import os, sys, json, pickle, numpy as np, cv2; os.environ["CL_CPU"] = "1"; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_ + "/../../closure", H_ + "/../../montecarlo_v2/t9fix"]
import gpu_lock; from cl_tomo import *; torch.set_num_threads(4)
D_ = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/lash_track/"; O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"
SH = pickle.load(open(D_ + "clump_shape.pkl", "rb")); K_ = pickle.load(open(D_ + "clump_stacks.pkl", "rb")); x0, y0, Z = K_["x0"], K_["y0"], K_["Z"]; MP = pickle.load(open(D_ + "maps_dev_clips1235.pkl", "rb")); PX = 665.0      # map crop px + 900 - 235 = picture px
def at(R, p): m = (np.asarray(p) / 40).astype(np.float32); return np.stack([cv2.remap(R[..., k].astype(np.float32), m[:, 0][None], m[:, 1][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for k in (0, 1)], 1)
def fmap(q, p): A, c, c2, R = q; return (p - c) @ A.T + c2 + (0 if R is None else at(R, p))
GR = {"clip1": ("clip1 before blink", 0, 50009), "clip1b": ("clip1 after blink", 0, 50041), "clip2": ("clip2 lid higher", 1, 42616), "clip3": ("clip3 lid higher", 2, 42955), "clip5": ("clip5", 4, 42724)}
ROI = (45, 330, 50, 215)
def pts(g, frame=None, margin=0):
    n, c, f = GR[g]; f = frame or f; y, x = np.nonzero(SH[n][2]); p = np.stack([x, y], 1) / Z; k = (p[:, 0] > ROI[0] - margin) & (p[:, 0] < ROI[1] + margin) & (p[:, 1] > ROI[2] - margin) & (p[:, 1] < ROI[3] + margin); p = p[k][::2]; w = p + [x0, y0]; return w, fmap(MP[c][f], w) + [PX, 0]      # clip-1 coords, raw picture coords
W1, R1 = pts("clip1"); T = {g: pts(g) for g in GR}; u1 = T32(R1); cen = R1.mean(0); sc = 100.0; XY = T32((R1 - cen) / sc); N = len(R1); print("clump points", {g: len(T[g][0]) for g in T})
BAS = torch.stack([torch.ones(N), XY[:, 0], XY[:, 1], XY[:, 0] ** 2, XY[:, 0] * XY[:, 1], XY[:, 1] ** 2], 1); RAYS = ray(u1[:, 0], u1[:, 1])
def lift(h): b = (RAYS * C0).sum(-1); return C0 + RAYS * (-b - torch.sqrt(torch.clamp(b * b - (C0 * C0).sum() + (13.36 + h) ** 2, min=1e-3)))[:, None]
def Rm(p): return Rz(p[2] * D2R) @ Ry(p[1] * D2R) @ Rx(p[0] * D2R)
def move(X, p): u, v, _ = proj(X @ Rm(p).T + p[3:6]); return torch.stack([u, v], 1)
tile = lambda w: ((w[:, 0] // 40).astype(int) + (w[:, 1] // 40).astype(int)) % 2
def two(P, Q, r, wp=None, wq=None):      # robust two-way distance; wp / wq select points
    D = torch.cdist(P, Q); a, b = D.min(1)[0], D.min(0)[0]; f = lambda d: (d ** 2 / (d ** 2 + r ** 2)); a = f(a) if wp is None else f(a)[wp]; b = f(b) if wq is None else f(b)[wq]; return a.mean() + b.mean()
def score(P, Q, wp=None, wq=None):
    D = np.linalg.norm(P[:, None] - Q[None], axis=2); a, b = D.min(1), D.min(0); a = a if wp is None else a[wp]; b = b if wq is None else b[wq]; return a, b
def summ(ab): a = np.concatenate([q[0] for q in ab]); b = np.concatenate([q[1] for q in ab]); x = np.r_[a, b]; return dict(median_px=round(float(np.median(x)), 2), within2=round(float((x < 2).mean()), 3), within4=round(float((x < 4).mean()), 3), model_covered2=round(float((a < 2).mean()), 3), image_covered2=round(float((b < 2).mean()), 3))
SDP = T32([12, 12, 12, 1, 1, 1])
def fitpose(X, g, p0, its=400, wp=None, wq=None, prior=2e-3):
    p = p0.clone().requires_grad_(True); op = torch.optim.Adam([dict(params=[p], lr=.05)]); Q = T32(T[g][1])
    for i in range(its): r = 12.0 * (1 - i / its) + 2.5; op.zero_grad(); l = two(move(X, p), Q, r, wp, wq) + prior * ((p / SDP) ** 2).sum(); l.backward(); op.step()
    return p.detach(), float(l)
def init(X, g):      # start: pose that puts the clip-1 points where the map's AFFINE part does (no local bending used)
    c, f = GR[g][1:]; A = MP[c][f]; q = T32(fmap((A[0], A[1], A[2], None), W1) + [PX, 0]); p = torch.zeros(6, requires_grad=True); op = torch.optim.Adam([p], lr=.1)
    for _ in range(300): op.zero_grad(); l = ((move(X, p) - q) ** 2).sum(1).add(1).sqrt().mean() + .05 * ((p / SDP) ** 2).sum(); l.backward(); op.step()
    return p.detach()
def fitaff(g, wp=None, wq=None, its=400):
    c, f = GR[g][1:]; A = MP[c][f]; q = fmap((A[0], A[1], A[2], None), W1) + [PX, 0]; B = np.linalg.lstsq(np.c_[(R1 - cen) / sc, np.ones(N)], q, rcond=None)[0]; b = T32(B).clone().requires_grad_(True); op = torch.optim.Adam([b], lr=.3); G_ = torch.cat([XY, torch.ones(N, 1)], 1); Q = T32(T[g][1])
    for i in range(its): r = 12.0 * (1 - i / its) + 2.5; op.zero_grad(); l = two(G_ @ b, Q, r, wp, wq); l.backward(); op.step()
    return (G_ @ b).detach().numpy()
def half(P_of, g):      # fit on one half of the tiles, score on the other
    ab = []; tp, tq = tile(W1), tile(T[g][0])
    for k in (0, 1): P = P_of(torch.as_tensor(tp == k), torch.as_tensor(tq == k)); ab.append(score(P, T[g][1], tp != k, tq != k))
    return summ(ab)
def shape(start, seed, fit=("clip1b", "clip2", "clip5"), its=900):
    rg = np.random.default_rng(seed); c = torch.zeros(6); c[0] = start; c[1:3] = T32(rg.normal(0, .8, 2)); X = lift((BAS @ c).clamp(.0, 12)); ps = [init(X, g).clone().requires_grad_(True) for g in fit]; c.requires_grad_(True); op = torch.optim.Adam([dict(params=[c], lr=.03), dict(params=ps, lr=.05)]); csd = T32([4, 2, 2, 1, 1, 1])
    for i in range(its):
        r = 12.0 * max(0, 1 - i / (.7 * its)) + 2.5; op.zero_grad(); h = BAS @ c; X = lift(h); d = sum(two(move(X, p), T32(T[g][1]), r) for p, g in zip(ps, fit)); l = d + 2e-3 * sum(((p / SDP) ** 2).sum() for p in ps) + 2e-3 * (((c - T32([3., 0, 0, 0, 0, 0])) / csd) ** 2).sum() + .05 * (torch.relu(-h) ** 2 + torch.relu(h - 9.5) ** 2).mean(); l.backward(); op.step()
    return c.detach(), [p.detach() for p in ps], float(d), float(l)
def relief(h): A = np.c_[XY.numpy(), np.ones(N)]; return h - h.mean(), h - A @ np.linalg.lstsq(A, h, rcond=None)[0]
if __name__ == "__main__":
    out = {}; S0 = summ([score(R1, T["clip1b"][1])]); print("repeat floor: clip 1 before vs after the blink, own maps:", S0); a2, b2 = pts("clip3", 42952); out["map_choice_px_clip3"] = float(np.median(np.linalg.norm(T["clip3"][1] - T["clip3"][1].mean(0) - (b2 - b2.mean(0)), axis=1)))
    print("AFFINE baseline"); out["affine"] = {}
    for g in ("clip1b", "clip2", "clip5", "clip3"): out["affine"][g] = dict(all=summ([score(fitaff(g), T[g][1])]), halves=half(lambda a, b: fitaff(g, a, b), g)); print("  ", g, out["affine"][g], flush=True)
    ch = []; P = fitaff("clip3")
    for s in (-30, -22, -15, -9, 9, 15, 22, 30): ch.append(summ([score(P + [s, 0], T["clip3"][1])]))
    out["chance_clip3"] = {k: float(np.mean([c[k] for c in ch])) for k in ch[0]}; print("   chance (shifted copies)", out["chance_clip3"]); RUN = []
    for start in (.5, 2., 4., 6., 8.):
        for seed in (0, 1):
            c, ps, d, l = shape(start, seed); h = (BAS @ c); X = lift(h); r = dict(start=start, seed=seed, data=d, loss=l, coef=c.numpy().round(2).tolist(), h=h.numpy().tolist(), h_range=np.percentile(h, [5, 50, 95]).round(2).tolist(), poses=[p.numpy().round(1).tolist() for p in ps]); r["fit"] = {g: summ([score(move(X, p).numpy(), T[g][1])]) for g, p in zip(("clip1b", "clip2", "clip5"), ps)}; RUN.append(r)
            p0 = init(X, "clip3"); r["clip3_halves"] = half(lambda a, b: move(X, fitpose(X, "clip3", p0, wp=a, wq=b)[0]).numpy(), "clip3"); p3, _ = fitpose(X, "clip3", p0); r["clip3_all"] = summ([score(move(X, p3).numpy(), T["clip3"][1])])
            print(f"start {start} seed {seed}: data {d:.4f} loss {l:.4f} height 5/50/95 {r['h_range']} fit", {g: (v['median_px'], v['within2']) for g, v in r["fit"].items()}, "| CLIP 3 halves", r["clip3_halves"], flush=True)
    RUN.sort(key=lambda r: r["loss"]); B = RUN[0]; H = np.array([r["h"] for r in RUN]); out["starts"] = dict(common_height=np.median(H, 1).round(2).tolist(), loss=[round(r["loss"], 4) for r in RUN], tilt_removed_relief_rms_between=float(np.sqrt(np.mean([(relief(H[i])[1] - relief(H[0])[1]) ** 2 for i in range(1, len(H))]))), relief_rms_between=float(np.sqrt(np.mean([(relief(H[i])[0] - relief(H[0])[0]) ** 2 for i in range(1, len(H))]))), relief_rms_best=float(relief(H[0])[0].std()), relief_corr_with_best=[round(float(np.corrcoef(relief(H[i])[0], relief(H[0])[0])[0, 1]), 2) for i in range(1, len(H))])
    h = np.array(B["h"]); ctl = {"best 3D shape": h, "constant height (no relief)": np.full(N, np.median(h)), "relief mirrored": np.clip(2 * h.mean() - h, 0, 12)}; out["clip3_controls"] = {}
    for nm, hh in ctl.items(): X = lift(T32(hh)); p0 = init(X, "clip3"); out["clip3_controls"][nm] = half(lambda a, b: move(X, fitpose(X, "clip3", p0, wp=a, wq=b)[0]).numpy(), "clip3"); print(nm, out["clip3_controls"][nm], flush=True)
    out["runs"] = RUN; json.dump(out, open(O + "clump3d.json", "w"), indent=1); print(json.dumps(out["starts"]))
    X = lift(T32(h)); im = []
    for nm, P in (("best affine of the flat clip-1 shape", fitaff("clip3")), ("one 3D clump shape (clip 3 not used for the shape)", move(X, fitpose(X, "clip3", init(X, "clip3"))[0]).numpy())):
        fr = np.load(D_ + "../phone_map/full.npz")["42943"][42955 - 42943][:, 235:235 + WP]; c_ = T["clip3"][1].mean(0).astype(int); bx = (c_[0] - 200, c_[1] - 130); a = cv2.resize(fr[bx[1]:bx[1] + 260, bx[0]:bx[0] + 400], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC); a = cv2.cvtColor(np.clip(a * 1.4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for Q, col in ((T["clip3"][1], (255, 255, 0)), (P, (0, 0, 255))): [cv2.circle(a, tuple(int(v) for v in (q - bx + .5) * 3), 1, col, -1) for q in Q]
        cv2.putText(a, nm + ": red; traced in clip 3: cyan", (10, 25), 0, .6, (255, 255, 255), 2); im.append(a)
    cv2.imwrite(O + "fig_clump3d.png", np.vstack(im))
