"""finder t2 = t1 taught further with the REMEMBERED lashes (idea 177: what the memory knows teaches the finder). Labels on real frames: lashes the memory sees, and remembered lashes t1 missed where the OTHER finder does see one there. Everything else on the picture: t1's own answer (weight .3), so nothing is called 'no lash' just because nobody marked it. Half of every step stays made-up pictures with shadows (shadow must not become lash).
Only even-numbered openings teach; odd ones and clip 1 (22 known lashes, Valentin's shadows A B C) are the exam. usage: labels | train MIN | exam"""
import sys, os, time, math; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"); MODE = sys.argv[1]; _a = sys.argv; sys.argv = [_a[0]]
from memory_plant import *; from lash_memory5 import snake, runs
sys.argv = _a; W_ = "D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/"; LB = T + "t2_labels.pkl"
def lab(f):
    E = evid("d3", f); o = []; n = [0, 0, 0]
    for at in FM:
        if f not in at: continue
        xs, s = at[f]
        for x in xs:
            x = rs(np.asarray(x, float))
            if len(x) < 8: continue
            if s: o.append((x, 1.)); n[0] += 1; continue
            v = look(E, x, tang(x)).mean()      # unmoved on a line of the other finder: 56 % of the remembered places, 8 % of pushed ones (a flexible search said yes to 83 % of pushed ones)
            if v > .7: o.append((x, .7)); n[1] += 1
            else: n[2] += 1
    return f, o, n
def pics(fr, LAB):
    X, Y, M = [], [], []
    for f in fr:
        q = cv2.resize(np.load(T + f"p{f}.npy"), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)[:648, :576]; y = np.zeros((12, 648, 576), np.float32); m = np.zeros((648, 576), np.float32)
        for x, w in LAB[f]: y = draw(y, x, 1.); k = np.zeros((648, 576), np.uint8); cv2.polylines(k, [(((x + .5) * .6 - .5) * 16).round().astype(np.int32)], False, 1, 5, cv2.LINE_8, 4); m = np.maximum(m, k * w)
        X.append(q); Y.append((y * 255).astype(np.uint8)); M.append(m)
    return np.stack(X), np.stack(Y), np.stack(M).astype(np.float32)
if __name__ == "__main__":
    if MODE == "labels":
        FM = pickle.load(open(T + "memory5_final.pkl", "rb")); R = [lab(f) for f in good]; pickle.dump({f: o for f, o, _ in R}, open(LB, "wb")); print("seen %d | remembered, other finder sees it %d | remembered, nobody sees it (not used) %d" % tuple(np.sum([n for *_, n in R], 0))); sys.exit()
    sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2"); sys.path.insert(0, W_); import mc2_gpu; mc2_gpu.acquire("lash finder t2"); import torch, clipnet as c; import torch.nn.functional as F; LAB = pickle.load(open(LB, "rb")); ld = lambda p: (lambda n: (n.load_state_dict(torch.load(p, map_location="cuda", weights_only=True)), n.eval())[1])(c.ClipNet().cuda()); t1 = ld(W_ + "kaggle_clip_out/clip_t1.pt")
    if MODE == "train":
        fr = [f for f in good if EP[f] % 2 == 0]; X, Y, M = pics(fr, LAB); eps = [EP[f] for f in fr]; by = defaultdict(list); [by[e].append(i) for i, e in enumerate(eps)]; ks = list(by); X = torch.from_numpy(X); Y = torch.from_numpy(Y); M = torch.from_numpy(M); print("frames that teach", len(fr), "openings", len(ks), flush=True); net = ld(W_ + "kaggle_clip_out/clip_t1.pt").train(); ema = {k: v.clone() for k, v in net.state_dict().items()}; opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-3); sc = torch.amp.GradScaler(); mins = float(_a[2]); t0 = time.time(); i = 0; g = np.random.default_rng(0); S = 224; H = []
        ctr = {n: ((np.concatenate([x for x, _ in LAB[f]]) + .5) * .6 - .5) if LAB[f] else np.array([[288., 324.]]) for n, f in enumerate(fr)}
        while time.time() - t0 < mins * 60:
            fr_ = (time.time() - t0) / mins / 60
            for q in opt.param_groups: q["lr"] = 3e-4 * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * fr_)))
            a, b, m = [], [], []
            for _ in range(4):
                j = int(g.choice(by[ks[g.integers(len(ks))]])); p = ctr[j][g.integers(len(ctr[j]))]; x0 = int(np.clip(p[0] - g.uniform(20, S - 20), 0, 576 - S)); y0 = int(np.clip(p[1] - g.uniform(20, S - 20), 0, 648 - S)); s = np.s_[y0:y0 + S, x0:x0 + S]; u, v, w = X[j][s], Y[j][(slice(None),) + s], M[j][s]
                if g.random() < .5: u = u.flip(1); w = w.flip(1); v = v.flip(2)[[(12 - k) % 12 for k in range(12)]]
                a.append(u); b.append(v); m.append(w)
            a = torch.stack(a).cuda().float()[:, None] / 255; a = (a ** torch.empty(4, 1, 1, 1, device="cuda").uniform_(.8, 1.25) + torch.randn_like(a) * .008).clamp(0, 1); a = c.norm(a).expand(-1, 7, -1, -1); b = torch.stack(b).cuda().float() / 255; m = torch.stack(m).cuda()[:, None]
            with torch.no_grad(), torch.autocast("cuda", torch.float16): tq = t1(a)
            tq = tq.float().sigmoid(); xs, ys, sh = c.clip(4, S, "cuda"); xs = xs[:, 3:4].expand(-1, 7, -1, -1)
            with torch.autocast("cuda", torch.float16): p = net(torch.cat([a, xs]))
            p = p.float(); r = p[:4]; pos = F.binary_cross_entropy_with_logits(r[:, :12], b, reduction="none", pos_weight=torch.tensor(6., device="cuda")); lr_ = (pos * m).sum() / (m.sum() * 12 + 1); P_ = r[:, :12].sigmoid() * (m > 0); B_ = b * (m > 0); lr_ = lr_ + 1 - (2 * (P_ * B_).sum() + 1) / (P_.sum() + B_.sum() + 1); keep = (F.binary_cross_entropy_with_logits(r, tq, reduction="none") * (1 - (m > 0).float())).mean(); l = c.closs(p[4:], ys, sh) + lr_ + 3 * keep
            opt.zero_grad(); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); i += 1; H.append((l.item(), lr_.item()))
            with torch.no_grad():
                for k, v in net.state_dict().items(): ema[k].lerp_(v, .003 if i > 500 else .02)
            if i % 300 == 0: print("step %d, %.1f min, loss %.3f, real part %.3f, %.1f GB" % (i, (time.time() - t0) / 60, *np.mean(H[-300:], 0), torch.cuda.max_memory_allocated() / 2 ** 30), flush=True); torch.save(ema, W_ + "t2.pt")
        torch.save(ema, W_ + "t2.pt"); mc2_gpu.release(); print("END t2", i, flush=True)
    else:       # held-out openings: on the seen, on the remembered-and-seen-by-the-other, both against places 7-12 px beside (no lash known there); shares at the same false level
        from scipy.ndimage import map_coordinates as mc; t2 = ld(W_ + "t2.pt"); R = {}; K = [f for f in good if EP[f] % 2 == 1]
        for nm, n in (("t1", t1), ("t2", t2)):
            A = {1.: [], .7: [], 0: []}
            for f in K:
                q = cv2.resize(np.load(T + f"p{f}.npy"), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)[:648, :576]
                with torch.no_grad(), torch.autocast("cuda", torch.float16): p = n(c.norm(torch.from_numpy(q.copy()).cuda().float()[None, None] / 255).expand(1, 7, -1, -1))[0, :12]
                p = p.float().sigmoid().cpu().numpy(); al = cKDTree(np.concatenate([x for x, _ in LAB[f]])) if LAB[f] else None
                for x, w in LAB[f]:
                    A[w].append(look(p, x, tang(x)))
                    for s in (-12, -8, 8, 12):
                        z = x + s * nrm_(x); k = al.query(z)[0] > 6
                        if k.sum() > 4: A[0].append(look(p, z, tang(x))[k])
            z = {k: np.concatenate(v) for k, v in A.items() if v}; th = np.quantile(z[0], .95); print("%s held-out openings %d: at 5 %% false: lashes the memory saw %.3f | remembered, missed by t1 at the time, other finder sees them %.3f" % (nm, len({EP[f] for f in K}), (z[1.] > th).mean(), (z[.7] > th).mean() if .7 in z else np.nan), flush=True)
        mc2_gpu.release(); print("EXAMDONE")
