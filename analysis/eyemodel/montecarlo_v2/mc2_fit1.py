"""Step (ii) of montecarlo_v2: the SINGLE-VIEW appearance check on f531 (raw 48686), in the 3D Unity-rig renderer at full resolution.

Starting set (stated in every figure): the 88 detector v6.1 strands on f531 (LASH_MATCH/detector/BN_f531_lashes.json, class 'lash',
curated edits excluded), with their bundle 3D depths (fullrec motionlash_model.npz), and the smooth lash model fitted to each of them
(v1 mc_geom.fit_anchor_marks: robust fit, 1.5 px median; montecarlo/anchor_marks.npz 'marks').
Models compared on the same pixels, each with its own jointly fitted background (mc2_background):
  none          no lashes (background only)
  det_default   the detector strands as found, as tubes, v1's default look (width 0.10 mm, darkness 0.85, hair grey 22)
  det_best      the detector strands as found, with the best SHARED look (width, darkness, hair grey fitted)
  model         the smooth 3D lashes, geometry + per-lash width / darkness fitted on f531 (weakly tied to their start; priors: curl
                up, smooth, root on the margin), shared hair grey
Held-out: raw 48683 and 48689 (same lid pose, independent sensor noise): lashes frozen, background refitted -> scores lashes that
explain real structure, not noise.
Outputs: montecarlo_v2/step2/fit1.npz (+ fit1.json), read by mc2_figs.py."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("step2 fit1")
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG
RD.APER = float(os.environ.get("MC2_APER", RD.APER))                     # aperture test (GLINT_SHAPE: aperture not established)
RD.FOCUS = float(os.environ.get("MC2_FOCUS", RD.FOCUS)); RD.SIG0 = float(os.environ.get("MC2_PSF", RD.SIG0))   # measured optics (mc2_blur.py)
OUT = DA.OUT + (f"step2/{os.environ['MC2_TAG']}/" if os.environ.get("MC2_TAG") else f"step2/aper_{RD.APER:.1f}/"); os.makedirs(OUT, exist_ok=True)
dev = RD.dev; torch.manual_seed(0)
SIG_N = 4.0
def log(*a): print(time.strftime("%X"), *a, flush=True)

def huber(r): return torch.sqrt(1 + r * r) - 1

class Frame:
    def __init__(s, g, tiles, band):
        full, bad = DA.frame(g); sp = DA.sparkle(full, bad); s.g = g; s.full = full; s.sp = sp
        s.obs, s.mask = [], []
        for (nm, x0, y0, w, h, (c0, c1)) in tiles:
            o = torch.as_tensor(full[y0:y0 + h, x0:x0 + w], device=dev)
            m = band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w]; cols = np.arange(x0, x0 + w); m = m & ((cols >= c0) & (cols < c1))[None]
            s.obs.append(o); s.mask.append(torch.as_tensor(m, device=dev, dtype=torch.float32))

def main():
    scene = SC.Scene(); R = RD.Renderer(scene); log(scene.summary().splitlines()[0])
    tiles = DA.tiles(); band = DA.band_mask()
    views = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
    # region weights per tile (SKIN vs EYE) from the occluder G-buffer
    skin_roles = [R.occ_roles.index(r) for r in ("head", "margin") if r in R.occ_roles]
    regw, shadow0 = [], []
    for v in views:
        gb = R.gbuffer(v); role = gb["role"]; sk = torch.zeros_like(role, dtype=torch.float32)
        for i in skin_roles: sk = sk + (role == i).float()
        sk = sk + (role < 0).float(); sk = RD.box(sk, v.ss); regw.append(torch.stack([sk, 1 - sk])); del gb
    mc2_gpu.guard("gbuffer")
    F = Frame(DA.F531, tiles, band); HO = [Frame(g, tiles, band) for g in DA.HELD]
    log("frames loaded; band px per third", [int(m.sum()) for m in F.mask])

    A = MG.anchors(); RL = MG.RootLine(A); z = np.load(MG.OUT + "anchor_marks.npz"); ids = [str(i) for i in z["ids"]]
    M0 = torch.as_tensor(z["marks"], dtype=torch.float32, device=dev)
    Pdet, Wdet, _, _ = MG.anchor_polylines(A, ids)
    log("start set:", len(ids), "detector strands; root line %.1f mm" % RL.length)

    def render_T(P, Rad, rho):
        return [R.lash_layers(v, P, Rad, rho)[0] for v in views]
    USE_SHADOW = False   # step (ii): the LED shadow ratio is NOT yet validated (it darkened the whole band smoothly, median 0.83, with
                         # map artefacts, and destabilised the fit at every recompute): Sh = 1 here; fixed + checked vs real shadows in step (iv)
    def shadow(P, Rad, rho):
        if not USE_SHADOW: return [torch.ones(v.h, v.w, device=dev) for v in views]
        out = []
        with torch.no_grad():
            for v in views:
                gb = R.gbuffer(v); out.append(R.shadow_ratio(v, gb, P, Rad, rho)); del gb
        return out
    def pred(Ts, Shs, bgs, l_lash):
        return [RD.enc(bgs[k](regw[k]) * Ts[k] * Shs[k] + l_lash * (1 - Ts[k])) for k in range(3)]
    def data_loss(preds, fr):
        return sum((huber((preds[k] - fr.obs[k]) / SIG_N) * fr.mask[k]).sum() for k in range(3))
    def rms(preds, fr):
        return [float(torch.sqrt((((preds[k] - fr.obs[k]) ** 2) * fr.mask[k]).sum() / fr.mask[k].sum())) for k in range(3)]
    def new_bgs(fr, init=None):
        bgs = []
        for k in range(3):
            b = BG.Background(views[k].h, views[k].w, 2, 0.3, dev)
            if init is None: b.init_from(RD.dec(fr.obs[k]).to(dev), regw[k], fr.mask[k])
            else: b.load_state_dict(init[k].state_dict())
            bgs.append(b)
        return bgs
    def fit_bg(Ts, Shs, fr, l_lash, iters=150, init=None, lam=0.5):
        bgs = new_bgs(fr, init); opt = torch.optim.Adam([p for b in bgs for p in b.parameters()], lr=0.05)
        Ts = [t.detach() for t in Ts]; Shs = [s.detach() for s in Shs]; l = torch.as_tensor(float(l_lash), device=dev)
        for it in range(iters):
            opt.zero_grad(); loss = data_loss(pred(Ts, Shs, bgs, l), fr) + lam * sum(b.penalty() for b in bgs); loss.backward(); opt.step()
        with torch.no_grad(): p = pred(Ts, Shs, bgs, l)
        return bgs, p
    ones = [torch.ones(v.h, v.w, device=dev) for v in views]
    results = {}; HOP = {}
    def held(name, Ts, Shs, l, init):
        fits = [fit_bg(Ts, Shs, h, l, 200, init)[1] for h in HO]; HOP[name] = fits; return [rms(p, h) for p, h in zip(fits, HO)]

    # ---------------------------------------------------------------- none
    bg_none, p_none = fit_bg(ones, ones, F, 0.0, iters=300)
    results["none"] = dict(train=rms(p_none, F), held=held("none", ones, ones, 0.0, bg_none))
    log("none", results["none"]); mc2_gpu.guard("none")

    # ---------------------------------------------------------------- detector strands, default look
    with torch.no_grad():
        Td = render_T(Pdet, torch.full_like(Wdet, 0.05), torch.full((len(ids),), 0.85, device=dev)); Shd = shadow(Pdet, torch.full_like(Wdet, 0.05), torch.full((len(ids),), 0.85, device=dev))
    ld = float(RD.dec(22.0)); bg_dd, p_dd = fit_bg(Td, Shd, F, ld, iters=300)
    results["det_default"] = dict(train=rms(p_dd, F), held=held("det_default", Td, Shd, ld, bg_dd))
    log("det_default", results["det_default"]); mc2_gpu.guard("det_default")

    # ---------------------------------------------------------------- detector strands, best shared look (grid as v1 step a, then refine)
    best = None
    for w in (0.06, 0.09, 0.12):
        for rho in (0.3, 0.4, 0.55, 0.7, 0.85):
            for lg in (8.0, 16.0):
                with torch.no_grad(): Tt = render_T(Pdet, torch.full_like(Wdet, w / 2), torch.full((len(ids),), rho, device=dev))
                b, p = fit_bg(Tt, ones, F, float(RD.dec(lg)), iters=80, init=bg_none)
                L = float(data_loss(p, F))
                if best is None or L < best[0]: best = (L, w, rho, lg)
        mc2_gpu.guard("grid")
    _, wb, rb, lb = best; log("det_best look: width %.2f mm, darkness %.2f, hair grey %.0f" % (wb, rb, lb))
    with torch.no_grad():
        Tb = render_T(Pdet, torch.full_like(Wdet, wb / 2), torch.full((len(ids),), rb, device=dev)); Shb = shadow(Pdet, torch.full_like(Wdet, wb / 2), torch.full((len(ids),), rb, device=dev))
    bg_db, p_db = fit_bg(Tb, Shb, F, float(RD.dec(lb)), iters=300, init=bg_none)
    results["det_best"] = dict(train=rms(p_db, F), held=held("det_best", Tb, Shb, float(RD.dec(lb)), bg_db), look=dict(w=wb, rho=rb, l_grey=lb))
    log("det_best", results["det_best"]); mc2_gpu.guard("det_best")

    # ---------------------------------------------------------------- the smooth 3D lashes, fitted
    N = M0.shape[0]; geo_cols = [0, 1, 2, 3, 4, 5, 8, 12]
    dM = torch.zeros(N, len(geo_cols), device=dev, requires_grad=True)
    lw = torch.full((N,), math.log(0.09), device=dev, requires_grad=True)
    lr_ = torch.full((N,), math.log(0.4 / 0.6), device=dev, requires_grad=True)
    ll = torch.tensor(float(RD.dec(lb)), device=dev).log().clone()          # hair grey FIXED at the detector's best shared look
    tether_sd = torch.tensor([0.4, 0.5, 4.0, 20.0, 15.0, 20.0, 15.0, 0.6], device=dev)     # s, dr, L, th, k0, psi, k1, dv: WEAK ties to each lash's own start, no population prior on length (Valentin)
    def marks():
        D = torch.zeros_like(M0); D[:, geo_cols] = dM; M = M0 + D
        return torch.cat([M[:, :2], M[:, 2:3].clamp(min=0.8), M[:, 3:]], 1)
    def geom():
        M = marks(); P, wv = MG.lash_curves(RL, M); wv = wv / M[:, 6:7] * torch.exp(lw)[:, None]
        return M, P, wv / 2, torch.sigmoid(lr_)
    bgs = new_bgs(F, None)
    for k in range(3): bgs[k].load_state_dict(bg_db[k].state_dict())
    FIXW = os.environ.get("MC2_FIXW")                                       # width held at Valentin's approved look (0.09 mm), darkness free
    if FIXW: lw.requires_grad_(False); lw.fill_(math.log(float(FIXW)))
    opt = torch.optim.Adam([{"params": [dM], "lr": 0.01}, {"params": [lr_] if FIXW else [lw, lr_], "lr": 0.01}, {"params": [p for b in bgs for p in b.parameters()], "lr": 0.02}])
    with torch.no_grad(): M_, P_, R_, rho_ = geom(); Shm = shadow(P_, R_, rho_)
    trace = []; snaps = {0: (marks().detach().cpu().numpy(), torch.exp(lw).detach().cpu().numpy(), torch.sigmoid(lr_).detach().cpu().numpy())}
    ITERS = 600
    for it in range(ITERS + 1):
        opt.zero_grad(); Ld = 0.0; p, Ts = [], []
        for k in range(3):                                          # one graph per tile (VRAM cap)
            M, P, Rad, rho = geom(); Tk = R.lash_layers(views[k], P, Rad, rho)[0]
            pk = RD.enc(bgs[k](regw[k]) * Tk * Shm[k] + torch.exp(ll) * (1 - Tk)); Lk = (huber((pk - F.obs[k]) / SIG_N) * F.mask[k]).sum()
            if it < ITERS: Lk.backward()
            Ld += float(Lk); p.append(pk.detach()); Ts.append(Tk.detach()); del Tk, pk, Lk
        M = marks()
        prior = (((dM / tether_sd) ** 2).sum() * 0.5 + 10 * (torch.relu(-1 - M[:, 4]) ** 2 + torch.relu(-1 - M[:, 8]) ** 2).sum()
                 + (((M[:, 4] - M[:, 8]) / 10.0) ** 2).sum() * 0.5 + (((lw - math.log(0.09)) / 0.15) ** 2).sum() * 0.5 + (((torch.sigmoid(lr_) - 0.4) / 0.12) ** 2).sum() * 0.5)   # Valentin: keep the fitted look (0.09 mm, 0.4)
        reg = prior + 0.5 * sum(b.penalty() for b in bgs)
        if it % 20 == 0:
            tr = rms(p, F)
            ho = [rms(fit_bg(Ts, Shm, h, float(torch.exp(ll)), 40, bgs)[1], h) for h in HO]
            trace.append(dict(it=it, loss=Ld, prior=float(prior), train=tr, held=ho)); log("it", it, "data %.0f prior %.0f" % (Ld, float(prior)), "train", np.round(tr, 3), "held", [np.round(h, 3).tolist() for h in ho])
            snaps[it] = (marks().detach().cpu().numpy(), torch.exp(lw).detach().cpu().numpy(), torch.sigmoid(lr_).detach().cpu().numpy())
            mc2_gpu.guard("fit")
        if it == ITERS: break
        reg.backward(); opt.step(); del Ts, p
        if it % 100 == 99:
            with torch.no_grad(): M_, P_, R_, rho_ = geom(); Shm = shadow(P_, R_, rho_)
    with torch.no_grad():
        M, P, Rad, rho = geom(); P, Rad, rho = P.detach(), Rad.detach(), rho.detach(); Tm = render_T(P, Rad, rho); Shm = shadow(P, Rad, rho)
    l_m = float(torch.exp(ll)); bg_m, p_m = fit_bg(Tm, Shm, F, l_m, iters=200, init=bgs)
    ho_fits = [fit_bg(Tm, Shm, h, l_m, 200, bg_m) for h in HO]
    results["model"] = dict(train=rms(p_m, F), held=[rms(x[1], h) for x, h in zip(ho_fits, HO)], look=dict(l_grey=float(RD.enc(torch.tensor(l_m))),
                            w_med=float(torch.exp(lw).median()), rho_med=float(torch.sigmoid(lr_).median())))
    log("model", results["model"]); mc2_gpu.guard("model")

    # ---------------------------------------------------------------- per-lash evidence (remove one lash; backgrounds fixed)
    def frame_ll(Ts, Shs, bgs_, fr, l):
        with torch.no_grad(): pp = pred(Ts, Shs, bgs_, torch.as_tensor(l, device=dev)); return [float((huber((pp[k] - fr.obs[k]) / SIG_N) * fr.mask[k]).sum()) for k in range(3)]
    base_tr = sum(frame_ll(Tm, Shm, bg_m, F, l_m)); base_ho = [sum(frame_ll(Tm, Shm, x[0], h, l_m)) for x, h in zip(ho_fits, HO)]
    ev_tr, ev_ho = np.zeros(N), np.zeros(N); len_sens = np.zeros((N, 2))
    keep = torch.ones(N, dtype=torch.bool, device=dev)
    for i in range(N):
        kk = keep.clone(); kk[i] = False
        with torch.no_grad(): Ti = render_T(P[kk], Rad[kk], rho[kk])
        ev_tr[i] = sum(frame_ll(Ti, Shm, bg_m, F, l_m)) - base_tr                       # > 0: removing it makes the fit WORSE = support
        ev_ho[i] = np.mean([sum(frame_ll(Ti, Shm, x[0], h, l_m)) - b for x, h, b in zip(ho_fits, HO, base_ho)])
        # length decided by the data or by the prior? data-loss change (f531 + held-out) when this lash is 1 mm shorter / longer
        for j, dl in enumerate((-1.0, 1.0)):
            Mi = M.clone(); Mi[i, 2] = (Mi[i, 2] + dl).clamp(min=0.8); Pi, wvi = MG.lash_curves(RL, Mi); Ri = Rad.clone(); Ri[i] = (wvi[i] / Mi[i, 6] * torch.exp(lw[i]) / 2).detach()
            with torch.no_grad(): Tl = render_T(Pi.detach(), Ri, rho)
            len_sens[i, j] = sum(frame_ll(Tl, Shm, bg_m, F, l_m)) - base_tr + np.mean([sum(frame_ll(Tl, Shm, x[0], h, l_m)) - b for x, h, b in zip(ho_fits, HO, base_ho)])
        if i % 20 == 19: mc2_gpu.guard("evidence")
    log("evidence: train support > 0 for %d / %d, held-out support > 0 for %d / %d" % ((ev_tr > 0).sum(), N, (ev_ho > 0).sum(), N))

    # ---------------------------------------------------------------- save everything the figures need
    def canvas(lst, fill=np.nan):
        c = np.full((tiles[0][4], DA.W), fill, np.float32)
        for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles):
            a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
        return c
    proj = lambda PP: torch.stack([views[0].proj(PP.reshape(-1, 3))[0]]).reshape(PP.shape[0], PP.shape[1], 2).cpu().numpy()
    with torch.no_grad():
        P0, wv0 = MG.lash_curves(RL, M0)
        ho_p = [canvas(x[1]) for x in ho_fits]; HOP["model"] = [x[1] for x in ho_fits]
        hop = {f"ho_{k}": np.stack([canvas(x) for x in v]) for k, v in HOP.items()}
        sav = dict(ids=np.array(ids), obs=canvas(F.obs), obs_ho=np.stack([canvas(h.obs) for h in HO]), mask=canvas(F.mask, 0), sparkle=F.sp[:tiles[0][4]],
                   p_none=canvas(p_none), p_dd=canvas(p_dd), p_db=canvas(p_db), p_m=canvas(p_m), p_m_ho=np.stack(ho_p),
                   T_m=canvas(Tm), T_db=canvas(Tb), Sh_m=canvas(Shm), B_m=canvas([bg_m[k](regw[k]) for k in range(3)]), skin=canvas([regw[k][0] for k in range(3)]),
                   l_m=l_m, l_db=float(RD.dec(lb)), px_model=proj(P), px_start=proj(P0), px_det=proj(Pdet), marks=M.cpu().numpy(), marks0=M0.cpu().numpy(),
                   w=torch.exp(lw).cpu().numpy(), rho=torch.sigmoid(lr_).cpu().numpy(), ev_tr=ev_tr, ev_ho=ev_ho, len_sens=len_sens,
                   zmap=canvas([R.lash_layers(v, P, Rad, rho)[1] for v in views], 0),
                   snap_its=np.array(sorted(snaps)), snap_marks=np.stack([snaps[k][0] for k in sorted(snaps)]),
                   snap_px=np.stack([proj(MG.lash_curves(RL, torch.as_tensor(snaps[k][0], device=dev))[0]) for k in sorted(snaps)]))
    sav.update(hop); np.savez_compressed(OUT + "fit1.npz", **sav)
    json.dump(dict(results=results, trace=trace, tiles=[t[:5] + (list(t[5]),) for t in tiles], sigma_n=SIG_N, held=list(DA.HELD), train=DA.F531,
                   optics=dict(focus=RD.FOCUS, aperture=RD.APER, psf=RD.SIG0), knot_px=BG.KNOT, iters=ITERS), open(OUT + "fit1.json", "w"), indent=1)
    log("saved", OUT)

if __name__ == "__main__": main()
