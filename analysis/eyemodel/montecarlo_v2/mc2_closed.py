"""Valentin's directive (2026-12-24): "it's not possible to tell where the roots are from this view, and most of the lashes point toward
the screen ... use the long blink and the 3D understanding of what is happening to reconstruct this view and adjust as necessary."
So: lash ROOTS and 3D shapes are reconstructed where the lashes are seen SIDE-ON, in the long closure C1 (closed lid, the lashes hanging
over it), then carried RIGIDLY with the lid pose to f531 (where they point at the camera and are foreshortened), and refined on f531 and
the closed frames JOINTLY (the many-views fit). His f531 strokes are used only as 2D direction hints (not roots, not truth).
Data / poses REUSED from the closure agent through T9's c1data.py (closed frames, cl7 poses o the cl10-refined T_CO of tomo V19, masks;
nothing refitted here), cameras = geom_bn = the Unity rig camera; f531 as in mc2_clump (motion background, f531 occluders).
Lashes live in the f531 LID FRAME (v1 smooth marks on the f531 root line): closed frame g sees X_eye = R_g (X_f531 Rm) + t_g, with
X_O = X_f531 Rm (Rm = Rx(rx0), lash3d_to_O.py) and (R_g, t_g) = pose_closed(g).
Stages:
  A  CLOSED-SIDE fit: start = the closure agent's 16 closed-stack lashes (closed_lashes_C1.json; Valentin: "the only anchors I can trust a
     little", frames like 63443) lifted to 3D in the reference closed view 63000, + clump births from the closed residual (field tracing on
     the closed frames); photometric loss over closed_train frames (sharp, residual < 3 px), measured optics (defocus: the nasal fringe is
     out of focus there), background = the 85th percentile of the closed_train frames (closure cl10 / T9 convention) x a coarse gain
  B  CARRY to f531 rigidly: render, score vs the no-lash control (no f531 refit)
  C  JOINT refit on f531 + closed_train (+ f531 births from the orientation field, Valentin's strokes as direction hints only)
Held out: closed_held, creep_held (C1) and 48683 / 48689 (f531 pose) here; the T9 protocol (reopenings too) afterwards via mc2_to_t9.py.
Outputs: montecarlo_v2/step3/<tag>/closed.npz + closed.json."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("step3 closed->f531")
import numpy as np, torch, cv2, torch.nn.functional as Fn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cuda_tools"))
import mc_geom as MG
import mc2_scene as SC, mc2_render as RD, mc2_data as DA, mc2_background as BG
# the closure agent's cl_tomo takes ITS OWN GPU lock on import; we already hold the shared lock (mc2_gpu): mark its lock module held,
# so it does not wait for itself (deadlock 2026-12-24 11:47); its release() only removes a lock file carrying ITS pid, so ours stays
import importlib.util as _iu
_spec = _iu.spec_from_file_location("gpu_lock", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "closure", "gpu_lock.py"))
_gl = _iu.module_from_spec(_spec); _spec.loader.exec_module(_gl); _gl._held = True; sys.modules["gpu_lock"] = _gl
from c1data import C1
RD.FOCUS, RD.APER, RD.SIG0 = 81.7, 0.5, 1.06
TAG = os.environ.get("MC2_TAG", "main"); OUT = DA.OUT + f"step3/{TAG}/"; os.makedirs(OUT, exist_ok=True)
dev = RD.dev; torch.manual_seed(0); SIG_N = 4.0; CL = 0.25; W_FIX = 0.09; NMAX = 20
def log(*a): print(time.strftime("%X"), *a, flush=True)
def huber(r): return torch.sqrt(1 + r * r) - 1

class GainBG(torch.nn.Module):
    """B = softplus(gain field, 80 px knots) x B0 (a fixed lash-free estimate) -- cannot form a lash"""
    def __init__(s, B0, h, w):
        super().__init__(); s.B0 = B0; gh, gw = int(h / 80) + 4, int(w / 80) + 4; s.h, s.w = h, w
        s.gain = torch.nn.Parameter(torch.full((1, 1, gh, gw), math.log(math.e - 1), device=dev))
    def forward(s):
        f = Fn.interpolate(s.gain, size=(int((s.gain.shape[2] - 1) * 80), int((s.gain.shape[3] - 1) * 80)), mode="bicubic", align_corners=True)
        return Fn.softplus(f[0, 0, 120:120 + s.h, 120:120 + s.w]) * s.B0
    def penalty(s):
        g = s.gain[0, 0]; return 50 * (((g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]) ** 2).sum() + ((g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum())

def main():
    scene = SC.Scene(); Rf = RD.Renderer(scene); Rc = RD.Renderer(scene, occluder_roles=())          # closed frames: no f531 occluders
    D = C1(tco_from="V19"); A = MG.anchors(); RL = MG.RootLine(A)
    M = np.load(DA.LM + "closure/O_ref.npz")["M_f531_to_O"]; rx0 = math.radians(+float(M[1, 2]) / 15.5)   # SIGN FIXED 2026-12-24: +4.01 deg (the f531 root line lands on the O border at the same offset as on the f531 border only with +; with - it was 107 px off)
    Rm = torch.tensor([[1, 0, 0], [0, math.cos(rx0), -math.sin(rx0)], [0, math.sin(rx0), math.cos(rx0)]], dtype=torch.float32, device=dev)
    def pose(g):
        R, t = D.pose_closed(g); return R.to(dev).float(), t.to(dev).float()
    def to_closed(P, g):
        R, t = pose(g); return (P @ Rm) @ R.T + t
    # ---------------------------------------------------------------- closed views (3 x-tiles each, rows YC0..1080)
    YC0 = D.YC0; HC = SC.H - YC0; xt = [(0, 520), (480, 1000), (960, 1451)]
    vc = [RD.View(scene.cam, a, YC0, b - a, HC, ss=2) for a, b in xt]
    tr = D.sets["closed_train"]; ho = D.sets["closed_held"][::3] + D.sets["creep_held"][::3]
    def cframe(g):
        im = D.frame(g).astype(np.float32); m = D.mask_closed(im)
        return dict(g=g, obs=[torch.as_tensor(im[YC0:, a:b], device=dev) for a, b in xt], mask=[torch.as_tensor(m[:, a:b], device=dev, dtype=torch.float32) for a, b in xt])
    CT = [cframe(g) for g in tr]; CH = [cframe(g) for g in ho]; log(f"closed train {len(CT)}, held {len(CH)} frames; YC0 {YC0}")
    # closed-side background: the closure agent's background fitted JOINTLY with its lash volume (tomo V19 'bgc', linear light), so the
    # hanging lashes are in the volume, not in the background. (The 85th percentile of the closed frames CONTAINED the lashes: they sway
    # only ~5 deg; REVIEW/R_closed_background_check.png; the anchors then scored worse than no lashes and births starved, 2026-12-24.)
    zv = np.load(DA.LM + "closure/tomo/V19.npz", allow_pickle=True); Bc = zv["bgc"].astype(np.float32); assert int(zv["YC0"]) == YC0 and Bc.shape == (HC, SC.W)
    BcT = [torch.as_tensor(Bc[:, a:b], device=dev).clamp(min=1e-4) for a, b in xt]
    cbg = {fr["g"]: [GainBG(BcT[k], HC, b - a) for k, (a, b) in enumerate(xt)] for fr in CT + CH}
    l_lash = float(RD.dec(8.0))
    def closed_pred(fr, P, Rr, r, k):
        Tk = Rc.lash_layers(vc[k], to_closed(P, fr["g"]), Rr, r)[0]; return RD.enc(cbg[fr["g"]][k]() * Tk + l_lash * (1 - Tk)), Tk
    def closed_loss(frs, P, Rr, r, grad=False):
        tot = 0.0
        for fr in frs:
            for k in range(3):
                if grad: p, _ = closed_pred(fr, P, Rr, r, k)
                else:
                    with torch.no_grad(): p, _ = closed_pred(fr, P, Rr, r, k)
                L = (huber((p - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum()
                if grad: L.backward(retain_graph=True)
                tot += float(L)
        return tot
    def closed_rms(frs, P, Rr, r):
        se = n = 0.0
        with torch.no_grad():
            for fr in frs:
                for k in range(3):
                    p, _ = closed_pred(fr, P, Rr, r, k); se += float((((p - fr["obs"][k]) ** 2) * fr["mask"][k]).sum()); n += float(fr["mask"][k].sum())
        return math.sqrt(se / max(n, 1))
    def fit_cbg(frs, P, Rr, r, iters=60):
        for fr in frs:
            ps = [p_ for b in cbg[fr["g"]] for p_ in b.parameters()]; opt = torch.optim.Adam(ps, lr=0.03)
            with torch.no_grad(): Ts = [Rc.lash_layers(vc[k], to_closed(P, fr["g"]), Rr, r)[0] for k in range(3)]
            for it in range(iters):
                opt.zero_grad(); L = sum((huber((RD.enc(cbg[fr["g"]][k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k in range(3)) + sum(b.penalty() for b in cbg[fr["g"]]); L.backward(); opt.step()
    # ---------------------------------------------------------------- f531 views (as mc2_clump: motion background trusted where lashes moved)
    tiles = DA.tiles(); band = DA.band_mask(); vf = [RD.View(scene.cam, x0, y0, w, h, ss=3) for (nm, x0, y0, w, h, _) in tiles]
    bz = np.load(DA.OUT + "bg/bg_motion.npz"); Bm = bz["B_stack"]; unres = bz["unresolved_motion"] | ~(bz["spread"] > 8.0)
    def fframe(g):
        im, bad = DA.frame(g); sp = DA.sparkle(im, bad); obs, mask = [], []
        for (nm, x0, y0, w, h, (c0, c1)) in tiles:
            obs.append(torch.as_tensor(im[y0:y0 + h, x0:x0 + w], device=dev)); cols = np.arange(x0, x0 + w)
            mask.append(torch.as_tensor(band[y0:y0 + h, x0:x0 + w] & ~sp[y0:y0 + h, x0:x0 + w] & ((cols >= c0) & (cols < c1))[None], device=dev, dtype=torch.float32))
        return dict(g=g, obs=obs, mask=mask)
    F = fframe(DA.F531); FH = [fframe(g) for g in DA.HELD]
    class MBG(torch.nn.Module):
        def __init__(s, k, fr):
            super().__init__(); x0, y0, w, h = tiles[k][1:5]; s.res = torch.as_tensor(~unres[y0:y0 + h, x0:x0 + w], device=dev, dtype=torch.float32)
            s.g = GainBG(RD.dec(torch.as_tensor(Bm[y0:y0 + h, x0:x0 + w], device=dev)).to(dev), h, w); s.sm = BG.Background(h, w, 1, 0.3, dev)
            s.sm.init_from(RD.dec(fr["obs"][k]).to(dev), torch.ones(1, h, w, device=dev), fr["mask"][k])
        def forward(s): return s.res * s.g() + (1 - s.res) * s.sm.field()[0]
        def penalty(s): return s.g.penalty() + s.sm.penalty()
    fbg = {fr["g"]: [MBG(k, fr) for k in range(3)] for fr in [F] + FH}
    def f_pred(fr, P, Rr, r, k): Tk = Rf.lash_layers(vf[k], P, Rr, r)[0]; return RD.enc(fbg[fr["g"]][k]() * Tk + l_lash * (1 - Tk))
    def f_rms(fr, P, Rr, r):
        with torch.no_grad(): return [float(torch.sqrt((((f_pred(fr, P, Rr, r, k) - fr["obs"][k]) ** 2) * fr["mask"][k]).sum() / fr["mask"][k].sum())) for k in range(3)]
    def fit_fbg(fr, P, Rr, r, iters=150):
        ps = [p_ for b in fbg[fr["g"]] for p_ in b.parameters()]; opt = torch.optim.Adam(ps, lr=0.03)
        with torch.no_grad(): Ts = [Rf.lash_layers(vf[k], P, Rr, r)[0] for k in range(3)]
        for it in range(iters):
            opt.zero_grad(); L = sum((huber((RD.enc(fbg[fr["g"]][k]() * Ts[k] + l_lash * (1 - Ts[k])) - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() for k in range(3)) + 0.5 * sum(b.penalty() for b in fbg[fr["g"]]); L.backward(); opt.step()
    # ---------------------------------------------------------------- lash state: clumps only (a single lash = a clump of N 1)
    C = []
    def clump_strands(c):
        N = c["N"]; Mg = torch.cat([c["Mg"][:2], c["Mg"][2:3].clamp(min=0.8), c["Mg"][3:]]); ss, sa, sL = torch.exp(c["p"][0]), torch.exp(c["p"][1]), torch.exp(c["p"][2]); cl = torch.sigmoid(c["p"][3])
        nz = c["noise"][:N]; Mx = Mg[None].repeat(N, 1)
        Mx = torch.stack([Mx[:, 0] + ss * nz[:, 0], Mx[:, 1] + 0.3 * ss * nz[:, 5], (Mx[:, 2] * torch.exp(sL * nz[:, 2])).clamp(min=0.8), Mx[:, 3] + sa * nz[:, 1], Mx[:, 4] + 0.5 * sa * nz[:, 4],
                          Mx[:, 5] + sa * nz[:, 3], Mx[:, 6], Mx[:, 7], Mx[:, 8] + 0.5 * sa * nz[:, 4], Mx[:, 9], Mx[:, 10], Mx[:, 11], Mx[:, 12]], 1)
        P, _ = MG.lash_curves(RL, Mx); Pg, _ = MG.lash_curves(RL, Mg[None]); t = torch.linspace(0, 1, P.shape[1], device=dev)[None, :, None]
        return P + cl * t ** 2 * (Pg - P), torch.full(P.shape[:2], W_FIX / 2, device=dev) * torch.linspace(1, 0.35, P.shape[1], device=dev)[None], torch.sigmoid(c["p"][4]).expand(N)
    def strands(skip=None, extra=None):
        Ps, Rs, rs = [], [], []
        for j, c in enumerate(C + ([extra] if extra else [])):
            if j == skip: continue
            a, b, r = clump_strands(c); Ps.append(a); Rs.append(b); rs.append(r)
        if not Ps: return torch.zeros(0, MG.NSEG + 1, 3, device=dev), torch.zeros(0, MG.NSEG + 1, device=dev), torch.zeros(0, device=dev)
        return torch.cat(Ps), torch.cat(Rs), torch.cat(rs)
    def new_clump(Mx, N, src):
        c = dict(Mg=Mx.clone(), M0g=Mx.clone(), p=torch.tensor([math.log(0.3), math.log(6.0), math.log(0.15), 0.0, math.log(0.4 / 0.6)], device=dev), N=int(N),
                 noise=torch.randn(NMAX, 6, device=dev), src=src); c["noise"][0] = 0; return c
    rl_s = torch.linspace(0, RL.length, 600, device=dev)
    def lift(P2, N, src, tf, view):
        """2D polyline in a view -> guide marks: roots searched along the root curve near either end (+-3 mm), visible fraction free"""
        rl_px = view.proj(tf(RL.torch_xyz(rl_s)[0][None])[0])[0].cpu().numpy(); best = None
        G = np.array(np.meshgrid(np.arange(-80, 41, 15), [-12.0, 0.0, 8.0, 16.0], [5.0, 8.0, 11.0], np.arange(-30, 31, 15), [0.0, 0.3, 0.6], indexing="ij")).reshape(5, -1).T; Gt = torch.as_tensor(G, dtype=torch.float32, device=dev)
        for PP in (P2, P2[::-1].copy()):
            s_near = float(rl_s[int(np.argmin(np.linalg.norm(rl_px - PP[0], axis=1)))])
            for ds in (-3.0, -1.5, 0.0, 1.5, 3.0):
                s0 = min(max(s_near + ds, 0.0), float(RL.length)); tgt = torch.as_tensor(PP, dtype=torch.float32, device=dev)
                Mg = torch.zeros(len(G), 13, device=dev); Mg[:, 0] = s0; Mg[:, 3] = Gt[:, 0]; Mg[:, 4] = Gt[:, 1]; Mg[:, 8] = Gt[:, 1]; Mg[:, 2] = Gt[:, 2]; Mg[:, 5] = Gt[:, 3]; Mg[:, 6] = W_FIX; Mg[:, 7] = 0.4
                with torch.no_grad():
                    q = Gt[:, 4:5] + (1 - Gt[:, 4:5]) * torch.linspace(0, 1, len(PP), device=dev)[None]; Pq = MG.curve_at(RL, Mg, q)
                    e = (view.proj(tf(Pq).reshape(-1, 3))[0].reshape(len(G), len(PP), 2) - tgt[None]).norm(dim=-1); L = torch.log1p((e / 2) ** 2).mean(1); j = int(torch.argmin(L))
                if best is None or float(L[j]) < best[0]: best = (float(L[j]), Mg[j].clone(), float(Gt[j, 4]), tgt)
        _, M0, f0v, tgt = best; raw = M0[None].clone().requires_grad_(True); f0 = torch.tensor([f0v], device=dev).requires_grad_(True); opt = torch.optim.Adam([raw, f0], lr=0.05)
        for it in range(150):
            opt.zero_grad(); Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1); ff = f0.clamp(0, 0.9); Q = tgt.shape[0]
            e = (view.proj(tf(MG.curve_at(RL, Mx, ff[:, None] + (1 - ff[:, None]) * torch.linspace(0, 1, Q, device=dev)[None])).reshape(-1, 3))[0].reshape(1, Q, 2) - tgt[None]).norm(dim=-1)
            (torch.log1p((e / 2) ** 2).mean() + 0.01 * (Mx[:, 1] ** 2 + Mx[:, 12] ** 2).sum()).backward(); opt.step()
        Mx = torch.cat([raw[:, :2], raw[:, 2:3].clamp(min=1.0), raw[:, 3:]], 1).detach()[0]; return new_clump(Mx, N, src), float(e.detach().median())
    geo = [0, 1, 2, 3, 4, 5, 8, 12]; tether = torch.tensor([0.4, 0.5, 4.0, 20.0, 15.0, 20.0, 15.0, 0.6], device=dev)
    def refit(iters, use_f531, use_closed=True, ncl=2):
        params = [c["Mg"] for c in C] + [c["p"] for c in C]
        for p_ in params: p_.requires_grad_(True)
        bp = ([p_ for fr in CT for b in cbg[fr["g"]] for p_ in b.parameters()] if use_closed else []) + ([p_ for b in fbg[F["g"]] for p_ in b.parameters()] if use_f531 else [])
        opt = torch.optim.Adam([{"params": [c["Mg"] for c in C], "lr": 0.01}, {"params": [c["p"] for c in C], "lr": 0.02}, {"params": bp, "lr": 0.02}])
        for it in range(iters):
            opt.zero_grad()
            if use_closed:
                for fr in [CT[i] for i in np.random.choice(len(CT), ncl, replace=False)]:
                    for k in range(3):
                        P, Rr, r = strands(); p, _ = closed_pred(fr, P, Rr, r, k); ((huber((p - fr["obs"][k]) / SIG_N) * fr["mask"][k]).sum() * (len(CT) / ncl) * 0.25).backward()
            if use_f531:
                for k in range(3):
                    P, Rr, r = strands(); p = f_pred(F, P, Rr, r, k); (huber((p - F["obs"][k]) / SIG_N) * F["mask"][k]).sum().backward()
            prior = sum((((c["Mg"][geo] - c["M0g"][geo]) / tether) ** 2).sum() * 0.5 + ((c["p"][0] - math.log(0.3)) / 0.7) ** 2 * 0.5 + ((c["p"][1] - math.log(6.0)) / 0.7) ** 2 * 0.5
                        + ((c["p"][2] - math.log(0.15)) / 0.7) ** 2 * 0.5 + ((torch.sigmoid(c["p"][4]) - 0.4) / 0.12) ** 2 * 0.5 for c in C)
            reg = prior + sum(b.penalty() for fr in CT for b in cbg[fr["g"]]) * float(use_closed) + 0.5 * sum(b.penalty() for b in fbg[F["g"]]) * float(use_f531)
            reg.backward(); opt.step()
            if it % 50 == 0: mc2_gpu.guard("refit")
        for p_ in params: p_.requires_grad_(False)
    def residual_ridges(img_obs, img_pred, mask, occ_px):
        r = np.nan_to_num(img_pred - img_obs) * mask; g = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 1.5)
        dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1); lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)
        rid = (-lam > np.percentile(-lam[mask > 0], 95)) & (g > 2.0) & (mask > 0); occ = np.zeros_like(rid, np.uint8)
        for q in occ_px: cv2.polylines(occ, [np.round(q).astype(np.int32)], False, 1, 7)
        rid &= occ == 0; n, lab, st, cen = cv2.connectedComponentsWithStats(rid.astype(np.uint8), 8); out = []
        for k in range(1, n):
            ys, xs = np.nonzero(lab == k)
            if len(xs) < 15: continue
            P2 = np.stack([xs, ys], 1).astype(float); cc = P2.mean(0); _, _, vt = np.linalg.svd(P2 - cc, full_matrices=False); P2 = P2[np.argsort((P2 - cc) @ vt[0])]
            out.append(P2[np.linspace(0, len(P2) - 1, 14).round().astype(int)])
        return out
    moves = []; stage_scores = {}
    # ---------------------------------------------------------------- A: closed-side reconstruction
    ref = min(tr, key=lambda g: abs(g - 63000)); tfr = lambda P, g=ref: to_closed(P, g)
    J0 = json.load(open(DA.LM + "closure/closed_lashes_C1.json"))
    for L_ in J0["lashes"]:
        P2 = np.array(json.loads(L_["points_picture_px"]) if isinstance(L_["points_picture_px"], str) else L_["points_picture_px"], float)
        if len(P2) < 3: continue
        P2 = P2[np.linspace(0, len(P2) - 1, min(14, len(P2))).round().astype(int)]; P2[:, 1] -= YC0
        k = int(np.clip(np.searchsorted([a for a, b in xt[1:]], P2[:, 0].mean()), 0, 2)); P2[:, 0] -= xt[k][0]
        P2[:, 0] += vc[k].x0; P2[:, 1] += YC0
        c, err = lift(P2, 1, f"closed anchor {L_['id']}", tfr, vc[0]); moves.append(dict(stage="A", decision="anchor", id=L_["id"], lift_err_px=round(err, 2)))
        if err < 4.0: C.append(c)
    log(f"A: {len(C)} closed-stack anchors lifted")
    P, Rr, r = strands(); fit_cbg(CT + CH, P, Rr, r); stage_scores["A_start"] = dict(closed_train=closed_rms(CT, P, Rr, r), closed_held=closed_rms(CH, P, Rr, r))
    Pn = torch.zeros(0, MG.NSEG + 1, 3, device=dev); fit_cbg(CT + CH, Pn, Pn[..., 0], Pn[:, 0, 0]); stage_scores["no_lashes_closed"] = dict(closed_train=closed_rms(CT, Pn, Pn[..., 0], Pn[:, 0, 0]), closed_held=closed_rms(CH, Pn, Pn[..., 0], Pn[:, 0, 0]))
    log("closed: no lashes", stage_scores["no_lashes_closed"], "anchors", stage_scores["A_start"])
    refit(200, use_f531=False)
    for rnd in range(2):                                                       # births on the closed side (residual of the reference frame)
        P, Rr, r = strands(); fr = next(f for f in CT if f["g"] == ref)
        with torch.no_grad(): pr = torch.cat([closed_pred(fr, P, Rr, r, k)[0][:, (xt[k][0] - xt[0][0]) if k == 0 else (40 if k else 0):] for k in range(1)], 1)
        full_obs = np.zeros((HC, SC.W), np.float32); full_pred = np.zeros_like(full_obs); full_m = np.zeros_like(full_obs)
        with torch.no_grad():
            for k, (a, b) in enumerate(xt):
                p_, _ = closed_pred(fr, P, Rr, r, k); full_obs[:, a:b] = fr["obs"][k].cpu().numpy(); full_pred[:, a:b] = p_.cpu().numpy(); full_m[:, a:b] = np.maximum(full_m[:, a:b], fr["mask"][k].cpu().numpy())
        occ_px = vc[0].proj(to_closed(P, ref).reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy() - [0, YC0] if len(P) else []
        props = residual_ridges(full_obs, full_pred, full_m, occ_px); base = closed_loss(CT[::4], *strands()); acc = 0
        log(f"A round {rnd}: {len(props)} closed-side proposals")
        for P2 in props[:120]:
            P2f = P2.copy(); P2f[:, 1] += YC0; c, err = lift(P2f, 3, "closed residual", tfr, vc[0])
            rec = dict(stage="A", round=rnd, N=3, lift_err_px=round(err, 2))
            if err > 3.0: rec.update(decision="reject", reason="lift"); moves.append(rec); continue
            new = closed_loss(CT[::4], *strands(extra=c)); gain = (base - new) * CL; net = gain + math.log(0.5); rec.update(data_gain=round(gain, 2), net=round(net, 2))
            if net > 0: C.append(c); base = new; acc += 1; rec.update(decision="accept")
            else: rec.update(decision="reject", reason="data")
            moves.append(rec)
        log(f"A round {rnd}: accepted {acc}"); refit(200, use_f531=False); mc2_gpu.guard("A")
    P, Rr, r = strands(); fit_cbg(CT + CH, P, Rr, r); stage_scores["A_closed_fit"] = dict(closed_train=closed_rms(CT, P, Rr, r), closed_held=closed_rms(CH, P, Rr, r)); log("A done", stage_scores["A_closed_fit"])
    PA = P.detach().clone()
    # ---------------------------------------------------------------- B: carry rigidly to f531 (no f531 refit)
    def f_scores(P, Rr, r, tag):
        fit_fbg(F, P, Rr, r); [fit_fbg(h, P, Rr, r) for h in FH]
        stage_scores[tag] = dict(f531=f_rms(F, P, Rr, r), held=[f_rms(h, P, Rr, r) for h in FH]); log(tag, stage_scores[tag])
    f_scores(Pn, Pn[..., 0], Pn[:, 0, 0], "no_lashes_f531"); f_scores(P, Rr, r, "B_carried_to_f531")
    with torch.no_grad(): TB = [Rf.lash_layers(v, P, Rr, r)[0] for v in vf]; pB = [f_pred(F, P, Rr, r, k) for k in range(3)]
    # ---------------------------------------------------------------- C: joint refit (f531 + closed) + f531 births along the flow
    refit(250, use_f531=True)
    P, Rr, r = strands()
    for rnd in range(1):
        with torch.no_grad(): pp = [f_pred(F, P, Rr, r, k) for k in range(3)]
        full_obs = np.zeros((tiles[0][4], SC.W), np.float32); full_pred = np.zeros_like(full_obs); full_m = np.zeros_like(full_obs)
        for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles):
            full_obs[:, c0:c1] = F["obs"][k][:, c0 - x0:c1 - x0].cpu().numpy(); full_pred[:, c0:c1] = pp[k][:, c0 - x0:c1 - x0].cpu().numpy(); full_m[:, c0:c1] = F["mask"][k][:, c0 - x0:c1 - x0].cpu().numpy()
        occ_px = vf[0].proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy()
        # CUE REVIEW (CUE_REVIEW.md): f531 births from the LASH_SYNTH clump strokes (synthetic-trained alpha traced along its own field)
        # and the LOG-RIDGE centre lines (Afshar's log front end; lashes keep contrast in the shadowed band), not the raw residual
        # (which also marked the lid edge and sparkle rims)
        props = []
        js = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/real/BN_070622_L/init_strokes_g48686.json"
        if os.path.exists(js):
            for st in json.load(open(js)).get("strokes", []):
                q = np.array(st["points"], float)
                if len(q) >= 3 and st.get("mean_alpha", 1) > 0.3: props.append(np.stack([np.interp(np.linspace(0, 1, 14), np.linspace(0, 1, len(q)), q[:, k]) for k in range(2)], 1))
        Lg = -np.log(cv2.GaussianBlur(full_obs.astype(np.float32), (0, 0), 1.0) + 12.0)                   # lashes = bright ridges of -log I
        dxx = cv2.Sobel(Lg, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(Lg, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(Lg, cv2.CV_32F, 1, 1)
        lmin = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)
        im8, bad8 = DA.frame(DA.F531); spk = DA.sparkle(im8, bad8)[:full_obs.shape[0]]
        rid = (-lmin > np.percentile(-lmin[full_m > 0], 92)) & (full_m > 0) & ~spk
        occ = np.zeros_like(rid, np.uint8)
        for q in occ_px: cv2.polylines(occ, [np.round(q).astype(np.int32)], False, 1, 7)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats((rid & (occ == 0)).astype(np.uint8), 8)
        for k in range(1, n_):
            ys, xs = np.nonzero(lab_ == k)
            if len(xs) < 18: continue
            P2 = np.stack([xs, ys], 1).astype(float); cc = P2.mean(0); _, _, vt = np.linalg.svd(P2 - cc, full_matrices=False); P2 = P2[np.argsort((P2 - cc) @ vt[0])]
            props.append(P2[np.linspace(0, len(P2) - 1, 14).round().astype(int)])
        log(f"C: {len(props)} proposals from LASH_SYNTH strokes + log-ridges")
        sp_ = DA.OUT + "guide_strokes.json"                        # Valentin's strokes: 2D DIRECTION hints only (roots searched, data decide)
        if os.path.exists(sp_):
            st_ = [np.array(x["points"], float) for x in json.load(open(sp_)).get("strokes", []) if len(x.get("points", [])) >= 2]
            st_ = [np.stack([np.interp(np.linspace(0, 1, 14), np.linspace(0, 1, len(q)), q[:, k]) for k in range(2)], 1) for q in st_]
            props = st_ + props; log(f"C: {len(st_)} Valentin strokes added as direction-hint proposals")
        def f_loss(P_, R_, r_):
            with torch.no_grad(): return sum(float((huber((f_pred(F, P_, R_, r_, k) - F["obs"][k]) / SIG_N) * F["mask"][k]).sum()) for k in range(3))
        base = f_loss(*strands()) + closed_loss(CT[::6], *strands()); acc = 0; log(f"C: {len(props)} f531 proposals")
        for P2 in props[:220]:
            c, err = lift(P2, 5, "f531 residual (joint)", lambda X: X, vf[0]); rec = dict(stage="C", N=5, lift_err_px=round(err, 2))
            if err > 3.0: rec.update(decision="reject", reason="lift"); moves.append(rec); continue
            Pe, Re, re_ = strands(extra=c); new = f_loss(Pe, Re, re_) + closed_loss(CT[::6], Pe, Re, re_)      # judged on f531 AND the closed views
            gain = (base - new) * CL; net = gain + math.log(0.5); rec.update(data_gain=round(gain, 2), net=round(net, 2))
            if net > 0: C.append(c); base = new; acc += 1; rec.update(decision="accept")
            else: rec.update(decision="reject", reason="data")
            moves.append(rec)
        log(f"C: accepted {acc}"); refit(250, use_f531=True)
    P, Rr, r = strands(); fit_cbg(CT + CH, P, Rr, r)
    stage_scores["C_joint_closed"] = dict(closed_train=closed_rms(CT, P, Rr, r), closed_held=closed_rms(CH, P, Rr, r)); f_scores(P, Rr, r, "C_joint_f531")
    # ---------------------------------------------------------------- save (+ the closed side view of the final lashes on the reference frame)
    fr = next(f for f in CT if f["g"] == ref)
    def full_c(lst): return np.concatenate([lst[0][:, :500], lst[1][:, 20:500], lst[2][:, 20:]], 1)
    with torch.no_grad():
        cobs = full_c([o.cpu().numpy() for o in fr["obs"]]); cA = full_c([closed_pred(fr, PA, *strands()[1:], k)[0].cpu().numpy() if False else closed_pred(fr, P, Rr, r, k)[0].cpu().numpy() for k in range(3)])
        cT = full_c([Rc.lash_layers(vc[k], to_closed(P, ref), Rr, r)[0].cpu().numpy() for k in range(3)])
        TC = [Rf.lash_layers(v, P, Rr, r)[0] for v in vf]; pC = [f_pred(F, P, Rr, r, k) for k in range(3)]
    def canvas(lst):
        c_ = np.full((tiles[0][4], SC.W), np.nan, np.float32)
        for k, (nm, x0, y0, w, h, (c0, c1)) in enumerate(tiles): a = lst[k].detach().cpu().numpy() if torch.is_tensor(lst[k]) else lst[k]; c_[y0:y0 + h, c0:c1] = a[:, c0 - x0:c1 - x0]
        return c_
    np.savez_compressed(OUT + "closed.npz", ref=ref, YC0=YC0, closed_obs=cobs, closed_pred=cA, closed_T=cT, f531_obs=canvas(F["obs"]), f531_T_carried=canvas(TB), f531_pred_carried=canvas(pB),
                        f531_T=canvas(TC), f531_pred=canvas(pC), mask=canvas(F["mask"]), P3=P.cpu().numpy(), P3_closedfit=PA.cpu().numpy(), rho=r.cpu().numpy(),
                        src=np.array(sum([[c["src"]] * c["N"] for c in C], [])), px_f531=vf[0].proj(P.reshape(-1, 3))[0].reshape(P.shape[0], P.shape[1], 2).cpu().numpy(), l_m=l_lash)
    json.dump(dict(stage_scores=stage_scores, n_clumps=len(C), n_strands=int(P.shape[0]), moves_summary={s_: dict(proposed=sum(1 for m in moves if m.get("stage") == s_ and m["decision"] in ("accept", "reject")),
               accepted=sum(1 for m in moves if m.get("stage") == s_ and m["decision"] == "accept")) for s_ in ("A", "C")}, anchors=sum(1 for m in moves if m["decision"] == "anchor"),
               closed_train=len(CT), closed_held=len(CH), ref=int(ref), tco_src=D.tco_src, optics=dict(focus=RD.FOCUS, aperture=RD.APER, psf=RD.SIG0)), open(OUT + "closed.json", "w"), indent=1)
    json.dump(moves, open(OUT + "moves.json", "w"), indent=0); log("saved", OUT)

if __name__ == "__main__": main()
