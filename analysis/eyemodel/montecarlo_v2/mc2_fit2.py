"""Step (ii-b) of montecarlo_v2: f531 with a SHARP LASH-FREE BACKGROUND FROM MOTION and BIRTHS that fill in the undetected lashes.
(Valentin 2026-12-24: "why is the model render so blurry"; temporal "a dense set"; nasal "still missing lashes, why?")
Starting set: the 88 detector v6.1 strands -> smooth 3D lashes (as step ii; NOT split: Valentin "I don't know if the shapes are the
problem now"; the split variant is a side test only, MC2_SPLIT=1).
Background (mc2_bgstack.py, built from 31 OTHER frames): B = gain(x) * B_motion(x) where resolved; gain = softplus of an 80 px-knot
field (illumination drift only: cannot form a lash); UNRESOLVED pixels (< 8 lash-free samples): the 20 px smooth field, as before.
Optics MEASURED (mc2_blur.py): focus 81.7 mm, aperture 0.5 mm, PSF 1.06 px. Width fixed 0.09 mm (Valentin's look), darkness free.
Births (2 rounds, decided on f531 ONLY; the held-out frames 48683 / 48689 are reported, never used to decide):
  proposals  the MISSED-LASH MAP: raw darker than the model (residual > 0), ridge filter (Hessian, sigma 1.5 px, most negative
             curvature), top 4 % of the band, components >= 18 px, > 4 px from every current lash; skeleton ordered into a polyline
  lifting    each proposal -> a smooth 3D lash: root s = the root-line point whose projection is nearest the proposal's end nearest the
             margin; take-off, curl (base / tip), yaw, length and the hidden root fraction f0 fitted to the 2D polyline (Cauchy 2 px),
             multi-start; BOTH curl-up starts and sagging (curl-down) starts; a lift with median error > 2.5 px is rejected ('lift')
  accept     net = data gain on f531 / 4 (composite-likelihood scale: ~4 px^2 correlation area) + log(lambda_third / (N_third + 1))
             (Poisson prior on the count per third) + shape log-prior (log 0.05 for a sagging, curl-down lash: rare but allowed)
             - 0 ; accepted if net > 0. Rejections are logged with the term that decided them ('data', 'prior', 'lift').
  lambda     expected visible upper lashes per third: v1's published density (Kerbiriou 2024) x the third's lash-line length:
             48.0 / 45.3 / 43.4 (temporal / central / nasal) -- the inventory (E) suggests the temporal tangle holds more; reported.
After each round all lashes are refitted jointly (gradient, 300 iterations).
Outputs: montecarlo_v2/step2b/<tag>/fit2.npz + fit2.json (+ births.json), read by mc2_figs.py step2b."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("step2b fit2")
import numpy as np, torch, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06
TAG = os.environ.get("MC2_TAG", "main"); SPLIT = os.environ.get("MC2_SPLIT") == "1"
OUT = DA.OUT + f"step2b/{TAG}/"; os.makedirs(OUT, exist_ok=True)
dev = RD.dev; torch.manual_seed(0); SIG_N = 4.0; CL_SCALE = 0.25; LAMBDA = [48.0, 45.3, 43.4]; W_FIX = 0.09
def log(*a): print(time.strftime("%X"), *a, flush=True)
def huber(r): return torch.sqrt(1 + r * r) - 1

class MotionBG(torch.nn.Module):
    """B = resolved * softplus(gain field, 80 px knots) * B_motion + unresolved * smooth field (20 px knots)"""
    def __init__(s, Bm_lin, resolved, h, w, init_obs_lin, mask):
        super().__init__(); s.Bm = Bm_lin; s.res = resolved
        gh, gw = int(h / 80) + 4, int(w / 80) + 4; s.gain = torch.nn.Parameter(torch.full((1, 1, gh, gw), math.log(math.e - 1), device=dev)); s.h, s.w = h, w
        s.sm = BG.Background(h, w, 1, 0.3, dev); s.sm.init_from(init_obs_lin, torch.ones(1, h, w, device=dev), mask)
    def gfield(s):
        f = torch.nn.functional.interpolate(s.gain, size=(int((s.gain.shape[2] - 1) * 80), int((s.gain.shape[3] - 1) * 80)), mode="bicubic", align_corners=True)
        return torch.nn.functional.softplus(f[0, 0, 120:120 + s.h, 120:120 + s.w])
    def forward(s, _=None): return s.res * s.gfield() * s.Bm + (1 - s.res) * s.sm.field()[0]
    def penalty(s):
        g = s.gain[0, 0]; return 50 * (((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum()) + s.sm.penalty()

def main():
    scene = SC.Scene(); R = RD.Renderer(scene); tiles = DA.tiles(); band = DA.band_mask()
    views = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
    bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B"]; unres = bz["unresolved"]
    full = {}
    def frame(g):
        im, bad = DA.frame(g); sp = DA.sparkle(im, bad); obs, mask = [], []
        for (nm, x0, y0, w, h, (c0, c1)) in tiles:
            obs.append(torch.as_tensor(im[y0:y0 + h, x0:x0 + w], device=dev)); cols = np.arange(x0, x0 + w)
            m = band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None]; mask.append(torch.as_tensor(m, device=dev, dtype=torch.float32))
        return dict(g=g, obs=obs, mask=mask, im=im)
    F = frame(DA.F531); HO = [frame(g) for g in DA.HELD]
    BmT = [RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev) for (nm, x0, y0, w, h, _) in tiles]
    resT = [torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32) for (nm, x0, y0, w, h, _) in tiles]
    def new_bgs(fr, init=None):
        out = []
        for k, v in enumerate(views):
            b = MotionBG(BmT[k], resT[k], v.h, v.w, RD.dec(fr["obs"][k]).to(dev), fr["mask"][k])
            if init is not None: b.load_state_dict(init[k].state_dict())
            out.append(b)
        return out
    def pred(Ts, bgs, l): return [RD.enc(bgs[k]() * Ts[k] + l * (1 - Ts[k])) for k in range(3)]
    def dloss(ps, fr): return sum((huber((ps[k] - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k in range(3))
    def dloss_k(ps, fr): return [float((huber((ps[k] - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum()) for k in range(3)]
    def rms(ps, fr): return [float(torch.sqrt((((ps[k] - fr["obs"][k]) ** 2) * fr["mask"][k]).sum() / fr["mask"][k].sum())) for k in range(3)]
    def fit_bg(Ts, fr, l, iters=120, init=None):
        bgs = new_bgs(fr, init); opt = torch.optim.Adam([p for b in bgs for p in b.parameters()], lr=0.03); Ts = [t.detach() for t in Ts]; lt = torch.as_tensor(l, device=dev)
        for it in range(iters):
            opt.zero_grad(); L = dloss(pred(Ts, bgs, lt), fr) + 0.5 * sum(b.penalty() for b in bgs); L.backward(); opt.step()
        with torch.no_grad(): p = pred(Ts, bgs, lt)
        return bgs, p
    ones = [torch.ones(v.h, v.w, device=dev) for v in views]
    l_lash = float(RD.dec(8.0))
    results = {}; HOP = {}
    def score(name, Ts, bg_init=None, iters=200):
        b, p = fit_bg(Ts, F, l_lash, iters, bg_init); ho = [fit_bg(Ts, h, l_lash, 150, b) for h in HO]
        results[name] = dict(train=rms(p, F), held=[rms(x[1], h) for x, h in zip(ho, HO)]); HOP[name] = (p, [x[1] for x in ho]); log(name, results[name]); return b, p, ho
    bg_none, p_none, _ = score("none", ones, None, 300); mc2_gpu.guard("none")

    A = MG.anchors(); RL = MG.RootLine(A); z = np.load(MG.OUT + "anchor_marks.npz"); ids = [str(i) for i in z["ids"]]
    M0 = torch.as_tensor(z["marks"], dtype=torch.float32, device=dev)
    Pdet, Wdet, _, _ = MG.anchor_polylines(A, ids)
    with torch.no_grad(): Tdb = [R.lash_layers(v, Pdet, torch.full_like(Wdet, 0.06), torch.full((len(ids),), 0.3, device=dev))[0] for v in views]
    score("det_best", Tdb, bg_none); mc2_gpu.guard("det")     # the step (ii) best shared look at the measured optics: 0.12 mm, 0.30

    # ---------------------------------------------------------------- lash state: marks (N, 13), darkness logit, origin tags
    geo = [0, 1, 2, 3, 4, 5, 8, 12]; tether = torch.tensor([0.4, 0.5, 4.0, 20.0, 15.0, 20.0, 15.0, 0.6], device=dev)
    st = dict(M0=M0.clone(), dM=torch.zeros(len(ids), len(geo), device=dev), lr=torch.full((len(ids),), math.log(0.4 / 0.6), device=dev), origin=["detector"] * len(ids), ids=list(ids))
    def marks(): D = torch.zeros_like(st["M0"]); D[:, geo] = st["dM"]; M = st["M0"] + D; return torch.cat([M[:, :2], M[:, 2:3].clamp(min=0.8), M[:, 3:]], 1)
    def geom(M=None):
        M = marks() if M is None else M; P, wv = MG.lash_curves(RL, M); wv = wv / M[:, 6:7] * W_FIX; return P, wv / 2, torch.sigmoid(st["lr"])
    bgs = new_bgs(F, bg_none)
    def refit(iters):
        st["dM"].requires_grad_(True); st["lr"].requires_grad_(True)
        opt = torch.optim.Adam([{"params": [st["dM"]], "lr": 0.01}, {"params": [st["lr"]], "lr": 0.01}, {"params": [p for b in bgs for p in b.parameters()], "lr": 0.02}])
        tr = []
        for it in range(iters + 1):
            opt.zero_grad(); Ld = 0.0
            for k in range(3):
                P, Rad, rho = geom(); Tk = R.lash_layers(views[k], P, Rad, rho)[0]; pk = RD.enc(bgs[k]() * Tk + l_lash * (1 - Tk))
                Lk = (huber((pk - F["obs"][k]) / SIG_N) * F["mask"][k]).sum()
                if it < iters: Lk.backward()
                Ld += float(Lk); del Tk, pk, Lk
            M = marks(); prior = (((st["dM"] / tether) ** 2).sum() * 0.5 + (((M[:, 4] - M[:, 8]) / 10.0) ** 2).sum() * 0.5 + (((torch.sigmoid(st["lr"]) - 0.4) / 0.12) ** 2).sum() * 0.5)
            reg = prior + 0.5 * sum(b.penalty() for b in bgs)
            if it % 50 == 0: tr.append(dict(it=it, data=Ld)); mc2_gpu.guard("refit")
            if it == iters: break
            reg.backward(); opt.step()
        st["dM"] = st["dM"].detach(); st["lr"] = st["lr"].detach(); return tr
    def render_all(M=None, rho=None):
        with torch.no_grad():
            P, Rad, r = geom(M); r = r if rho is None else rho; return [R.lash_layers(v, P, Rad, r)[0] for v in views]
    def canvas(lst, fill=np.nan):
        c = np.full((tiles[0][4], DA.W), fill, np.float32)
        for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles):
            a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
        return c
    proj = lambda PP: views[0].proj(PP.reshape(-1, 3))[0].reshape(PP.shape[0], PP.shape[1], 2).cpu().numpy()
    third_of_lash = lambda Mm: DA.third_of_col(proj(MG.lash_curves(RL, Mm)[0][:, :1])[:, 0, 0])

    trace = [dict(stage="start", **dict(zip(("T", "C", "N"), rms(pred(render_all(), bgs, l_lash), F))))]
    trace += [dict(stage="refit0", **x) for x in refit(300)]
    births_log = []
    # ---------------------------------------------------------------- births
    for rnd in range(2):
        with torch.no_grad(): Ts = render_all(); p = pred(Ts, bgs, l_lash)
        resid = canvas([p[k] - F["obs"][k] for k in range(3)], 0) * canvas(F["mask"], 0)
        g = cv2.GaussianBlur(resid.astype(np.float32), (0, 0), 1.5); dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1)
        lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2); m = canvas(F["mask"], 0) > 0
        ridge = (-lam > np.percentile(-lam[m], 96)) & (g > 2.0) & m
        with torch.no_grad(): Pc = proj(geom()[0])
        occ = np.zeros_like(ridge, np.uint8)
        for q in Pc: cv2.polylines(occ, [np.round(q).astype(np.int32)], False, 1, 9)
        ridge &= occ == 0
        sk = cv2.ximgproc.thinning(ridge.astype(np.uint8) * 255) > 0 if hasattr(cv2, "ximgproc") else ridge
        n, lab, stt, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), 8); props = []
        for k in range(1, n):
            ys, xs = np.nonzero(lab == k)
            if len(xs) < 18: continue
            P2 = np.stack([xs, ys], 1).astype(np.float64); c = P2.mean(0); u, s_, vt = np.linalg.svd(P2 - c, full_matrices=False); t = (P2 - c) @ vt[0]
            o = np.argsort(t); P2 = P2[o]; idx = np.linspace(0, len(P2) - 1, 16).round().astype(int); props.append(P2[idx])
        log(f"round {rnd}: {len(props)} birth proposals from the missed-lash map")
        if not props: break
        # lifting: batch fit of smooth marks to each 2D polyline (multi-start, both curl signs)
        rl_s = torch.linspace(0, RL.length, 600, device=dev); rl_px = views[0].proj(RL.torch_xyz(rl_s)[0])[0].cpu().numpy()
        cand = []
        for P2 in props:
            dA = np.linalg.norm(rl_px - P2[0], axis=1).min(); dB = np.linalg.norm(rl_px - P2[-1], axis=1).min()
            if dB < dA: P2 = P2[::-1]
            s0 = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - P2[0], axis=1)))])
            cand.append((P2, s0))
        G = np.array(np.meshgrid(np.arange(-70, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T
        Gt = torch.as_tensor(G, dtype=torch.float32, device=dev); newM, lifted = [], []
        for P2, s0 in cand:
            tgt = torch.as_tensor(P2, dtype=torch.float32, device=dev)
            Mg = torch.zeros(len(G), 13, device=dev); Mg[:, 0] = s0; Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = W_FIX; Mg[:, 7] = 0.4
            with torch.no_grad():
                q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, 16, device=dev)[None]; Pq = MG.curve_at(RL, Mg, q); e = (views[0].proj(Pq.reshape(-1, 3))[0].reshape(len(G), 16, 2) - tgt[None]).norm(dim=-1)
                L = torch.log1p((e / 2.0) ** 2).mean(1); j = int(torch.argmin(L))
            raw = Mg[j:j + 1].clone().requires_grad_(True); f0 = torch.tensor([float(Gt[j, 4])], device=dev).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05)
            for it in range(150):
                opt.zero_grad(); Mx = raw.clone(); Mx[:, 2] = Mx[:, 2].clamp(min=1.0); ff = f0.clamp(0, 0.9)
                q = ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, 16, device=dev)[None]; Pq = MG.curve_at(RL, Mx, q)
                e = (views[0].proj(Pq.reshape(-1, 3))[0].reshape(1, 16, 2) - tgt[None]).norm(dim=-1); loss = torch.log1p((e / 2.0) ** 2).mean() + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum()
                loss.backward(); opt.step()
            with torch.no_grad():
                Mx = raw.detach().clone(); Mx[:, 2] = Mx[:, 2].clamp(min=1.0); err = float(e.detach().median())
            newM.append(Mx[0]); lifted.append(err)
        # evaluate each proposal alone against the current state (f531 only)
        base = dloss_k(pred(render_all(), bgs, l_lash), F); Mcur = marks(); Ncur = np.bincount(third_of_lash(Mcur), minlength=3)
        acc = []
        for i, (Mi, err) in enumerate(zip(newM, lifted)):
            third = int(DA.third_of_col(cand[i][0][len(cand[i][0]) // 2][0])); sag = bool(float(Mi[4]) < -1 or float(Mi[8]) < -1)
            rec = dict(round=rnd, third=DA.THIRD_NAMES[third], lift_err_px=round(err, 2), sagging=sag, polyline=np.round(cand[i][0], 1).tolist())
            if err > 2.5: rec.update(decision="reject", reason="lift (median 2D error %.1f px > 2.5)" % err); births_log.append(rec); continue
            Mall = torch.cat([Mcur, Mi[None]]); rho = torch.cat([torch.sigmoid(st["lr"]), torch.tensor([0.4], device=dev)])
            Ts = render_all(Mall, rho); new = dloss_k(pred(Ts, bgs, l_lash), F)
            gain = (sum(base) - sum(new)) * CL_SCALE; prior = math.log(LAMBDA[third] / (Ncur[third] + 1)); shp = math.log(0.05) if sag else 0.0
            net = gain + prior + shp
            rec.update(data_gain=round(gain, 2), count_prior=round(prior, 2), shape_prior=round(shp, 2), net=round(net, 2))
            if net > 0: rec.update(decision="accept"); acc.append((net, i))
            else: rec.update(decision="reject", reason="data" if gain <= 0 else ("prior" if gain + shp > 0 else "shape prior"))
            births_log.append(rec)
            if i % 10 == 9: mc2_gpu.guard("births")
        acc = sorted(acc, reverse=True)
        if acc:
            add = torch.stack([newM[i] for _, i in acc]); nA = len(acc)
            st["M0"] = torch.cat([marks(), add]); st["dM"] = torch.zeros(len(st["M0"]), len(geo), device=dev); st["lr"] = torch.cat([st["lr"], torch.full((nA,), math.log(0.4 / 0.6), device=dev)])
            st["origin"] += [f"birth r{rnd}"] * nA; st["ids"] += [f"B{rnd}_{i:03d}" for _, i in acc]
        log(f"round {rnd}: accepted {len(acc)} / {len(props)}; per third", {t: sum(1 for b in births_log if b['round'] == rnd and b['third'] == t and b['decision'] == 'accept') for t in DA.THIRD_NAMES})
        trace += [dict(stage=f"refit{rnd + 1}", **x) for x in refit(300)]
    # ---------------------------------------------------------------- final scores, evidence, save
    Tm = render_all(); bg_m, p_m, ho_m = score("model", Tm, bgs, 200)
    N = len(st["origin"]); ev_tr, ev_ho = np.zeros(N), np.zeros(N)
    base_tr = sum(dloss_k(p_m, F)); base_ho = [sum(dloss_k(x[1], h)) for x, h in zip(ho_m, HO)]
    M = marks(); rho = torch.sigmoid(st["lr"])
    for i in range(N):
        kk = torch.ones(N, dtype=torch.bool, device=dev); kk[i] = False; Ti = render_all(M[kk], rho[kk])
        with torch.no_grad():
            ev_tr[i] = sum(dloss_k(pred(Ti, bg_m, l_lash), F)) - base_tr
            ev_ho[i] = np.mean([sum(dloss_k(pred(Ti, x[0], l_lash), h)) - b for x, h, b in zip(ho_m, HO, base_ho)])
        if i % 20 == 19: mc2_gpu.guard("evidence")
    born = np.array([o.startswith("birth") for o in st["origin"]])
    log("evidence: births with held-out support > 0: %d / %d; detector lashes %d / %d" % ((ev_ho[born] > 0).sum(), born.sum(), (ev_ho[~born] > 0).sum(), (~born).sum()))
    with torch.no_grad():
        P, Rad, r = geom(); Tdb_c = canvas(Tdb)
        sav = dict(ids=np.array(st["ids"]), origin=np.array(st["origin"]), obs=canvas(F["obs"]), obs_ho=np.stack([canvas(h["obs"]) for h in HO]), mask=canvas(F["mask"], 0),
                   p_none=canvas(HOP["none"][0]), p_db=canvas(HOP["det_best"][0]), p_m=canvas(p_m), T_m=canvas(Tm), T_db=Tdb_c, B_m=canvas([bg_m[k]() for k in range(3)]),
                   ho_none=np.stack([canvas(x) for x in HOP["none"][1]]), ho_det_best=np.stack([canvas(x) for x in HOP["det_best"][1]]), ho_model=np.stack([canvas(x) for x in HOP["model"][1]]),
                   l_m=l_lash, px_model=proj(P), marks=M.cpu().numpy(), rho=r.cpu().numpy(), w=np.full(N, W_FIX), ev_tr=ev_tr, ev_ho=ev_ho, unresolved=unres[:tiles[0][4]],
                   zmap=canvas([R.lash_layers(v, P, Rad, r)[1] for v in views], 0))
    np.savez_compressed(OUT + "fit2.npz", **sav)
    nb = {t: dict(proposed=sum(1 for b in births_log if b["third"] == t), accepted=sum(1 for b in births_log if b["third"] == t and b["decision"] == "accept"),
                  rejected_by={r_: sum(1 for b in births_log if b["third"] == t and b.get("reason", "").startswith(r_)) for r_ in ("data", "prior", "shape prior", "lift")}) for t in DA.THIRD_NAMES}
    json.dump(dict(results=results, trace=trace, births_summary=nb, n_lashes=dict(total=N, births=int(born.sum()), per_third=np.bincount(third_of_lash(M), minlength=3).tolist()),
                   lambda_prior=LAMBDA, held=list(DA.HELD), tiles=[t[:5] + (list(t[5]),) for t in tiles], optics=dict(focus=RD.FOCUS, aperture=RD.APER, psf=RD.SIG0), sigma_n=SIG_N, knot_px=BG.KNOT,
                   births_held_out_supported=int((ev_ho[born] > 0).sum())), open(OUT + "fit2.json", "w"), indent=1)
    json.dump(births_log, open(OUT + "births.json", "w"), indent=0); log("saved", OUT, nb)

if __name__ == "__main__": main()
