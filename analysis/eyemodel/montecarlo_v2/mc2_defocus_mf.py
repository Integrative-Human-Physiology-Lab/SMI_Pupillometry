"""DEFOCUS-AWARE PROPOSER as a forward-model MATCHED FILTER (coordinator 2026-12-25; Valentin: "We have the camera model, we know the focus,
we can simulate blur, what's the problem?"). Replaces the heuristic ridge bank of mc2_streaks.streaks as the wide / blurred-lash generator.

Templates (the exact camera model of the renderer and the scorer):
  depth bins Z_BINS (in focus 75 mm .. the nearest lashes 40 mm, 10 bins) x 16 orientations; a short straight lash segment (LEN_PX px) of the
  measured width 0.09 mm (projected W(z) = 0.09 F / z px, F 4764.1), box coverage (the scorer's erf box profile) blurred by the total Gaussian
  sigma(z) = sqrt(defocus(z)^2 + PSF^2) (thin lens focus 81.7 mm, aperture 0.5 mm, PSF 1.06 px: mc2_blur, measured), in LINEAR light
  (relative transmission change -rho cov; the tone curve grey = 14 + 241 L^0.45 is inverted on the data, so the template shape is exact
  for any darkness / hair radiance: composite B T + l (1 - T) = B (1 - rho cov (1 - l / B))).
Correlation: x = dec(frame) / background - 1 (background = lash-free estimate: given, e.g. the motion background, or a grey closing of 41 px
  + Gaussian 6 px of the linear frame), masked (sparkle / outside the band = 0); NORMALISED cross-correlation with each zero-mean unit-norm
  template over its window (local std from box filters); per pixel the best (depth, orientation) and score.
Proposals: non-maximum suppression across the best orientation, pixels with score > THR, 8-connected chains with consistent orientation
  (+-25 deg to the chain's principal axis), >= 25 px long, elongated; 14-point centre line; depth prior = median best depth along the chain,
  sd = max(1.48 MAD, 4 mm (z < 55) / 8 mm): the lash width (0.06-0.12 mm) confounds depth where defocus is weak (mc2_streaks self-test).
Validation (__main__, GPU via the shared registry): synthetic f531-like scenes, lashes at KNOWN depths 40-72 mm (width 0.07-0.11 mm,
  darkness 0.3-0.6, gentle curl + depth tilt) rendered by the INDEPENDENT nvdiffrast tube renderer (mc2_render: supersampled tubes,
  piecewise blur levels) over a real lash-free background (step2c/calib A0 B_fit), sensor noise 0.75 grey (A) and lash-scale clutter 4.4
  grey (B); reports recall, false proposals and the depth error by depth bin, against the sigma-1 log-ridge proposer's recall.
CPU for the filter (OpenCV DFT filter2D)."""
import os, sys, math, json, time, numpy as np, cv2
F_PX, FOCUS, APER, PSF, W_MM = 4764.1, 81.7, 0.5, 1.06, 0.09
Z_BINS = (40.0, 44.0, 48.0, 52.0, 56.0, 60.0, 64.0, 67.0, 70.0, 75.0); N_ORI = 16; LEN_PX = 31; THR = float(os.environ.get("MC2_MF_THR", "0.20"))
BLACK, SPAN, GAM = 14.0, 241.0, 0.45
def dec(g): return np.clip((np.asarray(g, np.float32) - BLACK) / SPAN, 1e-4, None) ** (1.0 / GAM)
def sigma_of_z(z): z = np.asarray(z, float); return np.sqrt((APER * F_PX * np.abs(z - FOCUS) / (z * FOCUS) / 4.0) ** 2 + PSF ** 2)

def template(z, th, len_px=LEN_PX):
    """ONE window for every depth bin of an orientation (the support of the most defocused bin): with per-depth windows the NCC favoured
    the small sharp windows (validation v1: depth biased +4..+12 mm too far)"""
    from scipy.special import erf
    zw = min(Z_BINS); sgw = float(sigma_of_z(zw)); Ww = W_MM * F_PX / zw
    sg = float(sigma_of_z(z)); W = W_MM * F_PX / z; half = int(math.ceil(len_px / 2 + Ww / 2 + 3.5 * sgw)); y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    u = x * math.cos(th) + y * math.sin(th); v = -x * math.sin(th) + y * math.cos(th)
    across = 0.5 * (erf((W / 2 - v) / (math.sqrt(2) * sg)) + erf((W / 2 + v) / (math.sqrt(2) * sg)))
    along = 0.5 * (erf((len_px / 2 - u) / (math.sqrt(2) * sg)) + erf((len_px / 2 + u) / (math.sqrt(2) * sg)))
    t = -(across * along); win = (np.abs(u) <= len_px / 2 + 2 * sgw) & (np.abs(v) <= Ww / 2 + 3.5 * sgw)
    t = np.where(win, t, 0.0); t[win] -= t[win].mean(); t /= np.linalg.norm(t) + 1e-12
    return t.astype(np.float32), win.astype(np.float32)

_TPL = None
def templates():
    global _TPL
    if _TPL is None: _TPL = [[template(z, math.pi * k / N_ORI) for k in range(N_ORI)] for z in Z_BINS]
    return _TPL

def background(lin):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)); return cv2.GaussianBlur(cv2.morphologyEx(lin, cv2.MORPH_CLOSE, k), (0, 0), 6.0)

def response(grey, mask, B_lin=None):
    """-> score (H, W) best NCC, zi (best depth index), oi (best orientation index)"""
    lin = dec(grey); B = background(lin) if B_lin is None else np.asarray(B_lin, np.float32)
    x = np.where(mask > 0, lin / np.clip(B, 1e-4, None) - 1.0, 0.0).astype(np.float32); m = (mask > 0).astype(np.float32)
    best = np.full(x.shape, -1.0, np.float32); zi = np.zeros(x.shape, np.int16); oi = np.zeros(x.shape, np.int16)
    for a, row in enumerate(templates()):
        for b, (t, w) in enumerate(row):
            n = float(w.sum()); s1 = cv2.filter2D(x, -1, w, borderType=cv2.BORDER_CONSTANT); s2 = cv2.filter2D(x * x, -1, w, borderType=cv2.BORDER_CONSTANT)
            cnt = cv2.filter2D(m, -1, w, borderType=cv2.BORDER_CONSTANT); sd = np.sqrt(np.clip(s2 - s1 * s1 / n, 1e-12, None))
            r = cv2.filter2D(x, -1, t, borderType=cv2.BORDER_CONSTANT) / sd; r[cnt < 0.7 * n] = -1.0          # template mostly inside the mask
            up = r > best; best[up] = r[up]; zi[up] = a; oi[up] = b
    return best, zi, oi

def proposals(score, zi, oi, thr=THR, min_len=25):
    """NMS across the best orientation, chains of consistent orientation -> [(centre line (14, 2), dict(z, sd, score, n))]"""
    H, W = score.shape; th = np.pi * oi.astype(np.float32) / N_ORI; nx, ny = -np.sin(th), np.cos(th)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); keep = score > thr
    for sgn in (1, -1):
        nb = cv2.remap(score, xx + sgn * nx, yy + sgn * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        keep &= score >= nb
    n, lab = cv2.connectedComponents(cv2.dilate(keep.astype(np.uint8), np.ones((2, 2), np.uint8)) & keep.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < min_len: continue
        P2 = np.stack([xs, ys], 1).astype(float); c = P2.mean(0); _, sv, vt = np.linalg.svd(P2 - c, full_matrices=False)
        if sv[0] < 3.0 * max(sv[1], 1e-6): continue
        ax = math.atan2(vt[0][1], vt[0][0]); d = np.abs(((th[ys, xs] - ax + np.pi / 2) % np.pi) - np.pi / 2); ok = d < math.radians(25)
        if ok.mean() < 0.6: continue
        P2, ys, xs = P2[ok], ys[ok], xs[ok]; t = (P2 - c) @ vt[0]; o = np.argsort(t); t = t[o]; P2 = P2[o]
        if t[-1] - t[0] < min_len: continue
        q = np.linspace(t[0], t[-1], 14); line = np.stack([np.interp(q, t, P2[:, 0]), np.interp(q, t, P2[:, 1])], 1)
        zs = np.array(Z_BINS)[zi[ys, xs]]; zm = float(np.median(zs)); mad = float(np.median(np.abs(zs - zm))) * 1.48
        out.append((line, dict(z=zm, sd=max(mad, 4.0 if zm < 55 else 8.0), score=float(np.median(score[ys, xs])), n=int(len(xs)))))
    return out

# ------------------------------------------------------------------------------------------------ validation on synthetic scenes
def _validate():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mc2_gpu; mc2_gpu.acquire("defocus matched-filter validation")
    import torch, mc2_scene as SC, mc2_render as RD, mc2_data as DA
    RD.FOCUS, RD.APER, RD.SIG0 = FOCUS, APER, PSF
    OUTD = DA.OUT + "step4/defocus_mf/"; os.makedirs(OUTD, exist_ok=True)
    zc = np.load(DA.OUT + "step2c/calib/calib_A0.npz"); Bg = zc["B_fit"].astype(np.float32); mask = zc["mask"]; Hh, Ww = Bg.shape
    scene = SC.Scene(); R = RD.Renderer(scene, occluder_roles=()); cam = scene.cam; dev = RD.dev
    C = np.asarray(cam.pos, float); fw = np.asarray(cam.fwd, float); up = np.asarray(cam.up, float); up = up - (up @ fw) * fw; up /= np.linalg.norm(up); rt = np.cross(up, fw)
    def ray(x, y, z):
        sx, sy = SC.W - 1 - x, SC.H - y; d = fw + ((sx - SC.W / 2) / cam.F) * rt + ((sy - SC.H / 2) / cam.F) * up; return C + z * d / (d @ fw)
    rng = np.random.default_rng(7); ys, xs = np.nonzero(mask); res = {}
    for cond, noise_fn in (("A_sensor", lambda: rng.normal(0, 0.75, (Hh, Ww))), ("B_clutter", lambda: (lambda g: g / g.std() * 4.4)(cv2.GaussianBlur(rng.normal(0, 1, (Hh, Ww)).astype(np.float32), (0, 0), 1.5)))):
        truth = []
        for i in range(70):
            j = rng.integers(len(xs)); x0, y0 = float(xs[j]), float(ys[j]); z0 = float(rng.uniform(40, 72)); th = rng.uniform(0, np.pi); L = rng.uniform(3, 6)
            a0 = ray(x0, y0, z0); a1 = ray(x0 + 10 * math.cos(th), y0 + 10 * math.sin(th), z0); d = (a1 - a0) / np.linalg.norm(a1 - a0)
            dz = rng.uniform(-0.3, 0.3); curl = rng.uniform(-0.08, 0.08); pts = [a0]; dd = d.copy()
            for k in range(20):
                dd = dd + curl * np.cross(fw, dd); dd = dd / np.linalg.norm(dd); pts.append(pts[-1] + (L / 20) * (dd + dz * fw) / np.linalg.norm(dd + dz * fw))
            truth.append(dict(P=np.array(pts), w=float(rng.uniform(0.07, 0.11)), rho=float(rng.uniform(0.3, 0.6))))
        P = torch.tensor(np.array([t["P"] for t in truth]), dtype=torch.float32, device=dev); Rr = torch.tensor([[t["w"] / 2] * 21 for t in truth], dtype=torch.float32, device=dev)
        rho = torch.tensor([t["rho"] for t in truth], dtype=torch.float32, device=dev); Tm = np.ones((Hh, Ww), np.float32)
        with torch.no_grad():
            for (nm, x0, y0, w, h, (c0, c1)) in DA.tiles():
                v = RD.View(cam, x0, y0, w, h, ss=3); Tt = R.lash_layers(v, P, Rr, rho)[0].cpu().numpy(); Tm[y0:y0 + h, c0:c1] = Tt[:, c0 - x0:c1 - x0]
            qpx, qz = RD.View(cam, 0, 0, Ww, Hh).proj(P.reshape(-1, 3)); qpx = qpx.reshape(len(truth), 21, 2).cpu().numpy(); qz = qz.reshape(len(truth), 21).cpu().numpy()
        Bl = dec(Bg); l_l = float(dec(8.0)); grey = BLACK + SPAN * np.clip(Bl * Tm + l_l * (1 - Tm), 1e-6, None) ** GAM + noise_fn()
        t0 = time.time(); S, zi, oi = response(grey, mask, Bl); props = proposals(S, zi, oi); tmf = time.time() - t0
        # sigma-1 log-ridge proposer (as mc2_fit3 stage C) for comparison
        Lg = -np.log(cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 1.0) + 12.0); dxx = cv2.Sobel(Lg, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(Lg, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(Lg, cv2.CV_32F, 1, 1)
        lmin = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2); rid = (-lmin > np.percentile(-lmin[mask], 92)) & mask
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(rid.astype(np.uint8), 8); lr = []
        for k in range(1, n_):
            yk, xk = np.nonzero(lab_ == k)
            if len(xk) >= 18: lr.append(np.stack([xk, yk], 1).astype(float))
        def hit(line_pts, q):                                             # proposal covers >= 50 % of its length within 4 px of truth q
            dmin = np.min(np.linalg.norm(line_pts[:, None] - q[None], axis=-1), 1); return (dmin < 4).mean() >= 0.5
        qd = [np.concatenate([np.linspace(q[k], q[k + 1], 6) for k in range(20)]) for q in qpx]
        vis = [bool(mask[np.clip(q[:, 1].astype(int), 0, Hh - 1), np.clip(q[:, 0].astype(int), 0, Ww - 1)].mean() > 0.5) for q in qpx]
        rec = []; used = set()
        for i, q in enumerate(qd):
            if not vis[i]: continue
            m = [j for j, (ln, info) in enumerate(props) if hit(np.concatenate([np.linspace(ln[k], ln[k + 1], 6) for k in range(13)]), q)]
            used |= set(m); zt = float(np.median(qz[i]))
            rec.append(dict(z_true=zt, found=bool(m), z_hat=(props[m[0]][1]["z"] if m else None), sd=(props[m[0]][1]["sd"] if m else None),
                            ridge_found=any(hit(r_, q) for r_ in lr)))
        zt = np.array([r["z_true"] for r in rec]); fd = np.array([r["found"] for r in rec]); rf = np.array([r["ridge_found"] for r in rec])
        err = np.array([r["z_hat"] - r["z_true"] for r in rec if r["found"]]); bins = [(40, 52), (52, 62), (62, 73)]
        res[cond] = dict(n_visible=int(len(rec)), n_proposals=len(props), false_proposals=int(len(props) - len(used)), seconds=round(tmf, 1),
                         recall_mf=round(float(fd.mean()), 2), recall_logridge=round(float(rf.mean()), 2),
                         by_depth={f"{a}-{b} mm": dict(n=int(((zt >= a) & (zt < b)).sum()), recall_mf=round(float(fd[(zt >= a) & (zt < b)].mean()), 2) if ((zt >= a) & (zt < b)).any() else None,
                                                     recall_logridge=round(float(rf[(zt >= a) & (zt < b)].mean()), 2) if ((zt >= a) & (zt < b)).any() else None,
                                                     depth_err_median_mm=round(float(np.median(np.array([r["z_hat"] - r["z_true"] for r in rec if r["found"] and a <= r["z_true"] < b]))), 1) if any(r["found"] and a <= r["z_true"] < b for r in rec) else None,
                                                     depth_abs_err_p50_mm=round(float(np.median(np.abs(np.array([r["z_hat"] - r["z_true"] for r in rec if r["found"] and a <= r["z_true"] < b])))), 1) if any(r["found"] and a <= r["z_true"] < b for r in rec) else None)
                                   for a, b in bins},
                         depth_abs_err_median_mm=round(float(np.median(np.abs(err))), 1) if len(err) else None, depth_abs_err_p90_mm=round(float(np.percentile(np.abs(err), 90)), 1) if len(err) else None,
                         within_1sd=round(float(np.mean([abs(r["z_hat"] - r["z_true"]) <= r["sd"] for r in rec if r["found"]])), 2) if len(err) else None)
        print(cond, json.dumps(res[cond]), flush=True)
        vis_img = cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); raw = vis_img.copy()
        for q in qpx: cv2.polylines(vis_img, [np.round(q).astype(np.int32)], False, (0, 255, 0), 1)
        for ln, info in props: cv2.polylines(vis_img, [np.round(ln).astype(np.int32)], False, (0, 0, 255), 1); cv2.putText(vis_img, f"{info['z']:.0f}", tuple(np.round(ln[0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
        cv2.imwrite(DA.OUT + f"REVIEW/AA_defocus_mf_synthetic_{cond}.png", np.vstack([raw, vis_img]))
    json.dump(dict(res=res, z_bins=Z_BINS, n_ori=N_ORI, len_px=LEN_PX, thr=THR, optics=dict(focus=FOCUS, aperture=APER, psf=PSF, width_mm=W_MM),
                   note="synthetic scenes: nvdiffrast tube renderer (independent of the analytic templates), known depths 40-72 mm, width 0.07-0.11 mm"),
              open(OUTD + "validation.json", "w"), indent=1)

if __name__ == "__main__": _validate()
