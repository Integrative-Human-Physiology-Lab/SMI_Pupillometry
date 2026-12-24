"""camera_design/cd_tasks.py -- the simulation tasks on the SYNTHETIC population eye (no study data).

task1_lashes(cfg, density)  : blink re-opening; ridge-based strand detection -> recall vs density, localisation precision,
                              identity-safe tracking fraction, depth (parallax) resolvability of crossing temporal lashes.
task2_shape(cfg, ...)       : gaze jitter +-1 deg (+ optional goggle slip, microsaccade smear) with known pupil-shape changes
                              (k = 2 ellipticity, sector pull); limbus(/glint/stereo) gaze correction -> residual sd, recovered change,
                              d', leakage coefficients for task 3.
A cfg is a plain dict (see make_cfg)."""
import math, json, subprocess, io, numpy as np, torch
import cd_model as M, cd_measure as Q

REF_PXMM = 50.0                    # "px-equivalent" reference scale (current-rig class): 0.2 px = 4 um, 0.5 px = 10 um
A2_MM = 0.2 / REF_PXMM             # k = 2 amplitude (radius, mm)
PULL_MM, PULL_C, PULL_W = 0.5 / REF_PXMM, 225.0, 15.0   # sector pull: amplitude mm, centre deg (eye frame), width (sd, deg)

def make_cfg(name, sensor="IMX273", f=16.0, N=4.0, pxmm=100.0, el=0.0, az=0.0, focus_dz=0.0, t_exp=4e-3, fps=120, bits=10,
             codec="none", leds="wide2", stereo_deg=0.0, pupil_r0=2.0, roi=None, aim_y=0.0):
    """aim_y: the camera aimed (translated) this many mm above the pupil centre (= a sensor/lens shift that frames the lashes)"""
    return dict(name=name, sensor=sensor, f=f, N=N, pxmm=pxmm, el=el, az=az, focus_dz=focus_dz, t_exp=t_exp, fps=fps, bits=bits,
                codec=codec, leds=leds, stereo_deg=stereo_deg, pupil_r0=pupil_r0, roi=roi, aim_y=aim_y)

def cameras(cfg, dev):
    tg = (0.0, cfg.get("aim_y", 0.0), 10.4)
    if cfg["stereo_deg"] > 0:
        b = cfg["stereo_deg"] / 2
        return [M.Camera(cfg["sensor"], cfg["f"], cfg["N"], pxmm=cfg["pxmm"], el=cfg["el"], az=cfg["az"] + s * b, focus_dz=cfg["focus_dz"], target=tg, dev=dev) for s in (-1, 1)]
    return [M.Camera(cfg["sensor"], cfg["f"], cfg["N"], pxmm=cfg["pxmm"], el=cfg["el"], az=cfg["az"], focus_dz=cfg["focus_dz"], target=tg, dev=dev)]

# ----------------------------------------------------------------------------------------------------------------------- codec
def codec_roundtrip(frames, fps, mode):
    """frames list of uint8 (h, w) -> through ffmpeg libx264 (gray in yuv420p) and back. mode: none | crfNN | cbrNM (NN Mbit/s)"""
    if mode == "none": return frames
    h, w = frames[0].shape; H2, W2 = h + h % 2, w + w % 2
    raw = b"".join(np.pad(f, ((0, H2 - h), (0, W2 - w)), mode="edge").tobytes() for f in frames)
    if mode.startswith("crf"): rc = ["-crf", mode[3:]]
    else: br = mode[3:]; rc = ["-b:v", br, "-maxrate", br, "-bufsize", br]
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, "v.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W2}x{H2}", "-r", str(fps), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", *rc, "-pix_fmt", "yuv420p", fn], input=raw, capture_output=True, check=True)
        nbytes = os.path.getsize(fn)
        dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", fn, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
    a = np.frombuffer(dec, np.uint8).reshape(-1, H2, W2)[:, :h, :w]
    assert len(a) == len(frames), (len(a), len(frames))                 # one decoded frame per input frame, same order
    return [a[i].copy() for i in range(len(frames))], nbytes * 8 / (len(frames) / fps) / 1e6

def to_codes(L, cam, cfg, gen, leds):
    img, info = M.sensor(L, cam, cfg["t_exp"], gen, bits=(8 if cfg["codec"] != "none" else cfg["bits"]), gain_ref=M.skin_ref_radiance(leds))
    return img, info

def png_bytes(a8):
    import cv2
    ok, b = cv2.imencode(".png", a8); return b.tobytes()

# ======================================================================================================================= TASK 2
def _templates():
    T2c = lambda th: np.cos(2 * th); T2s = lambda th: np.sin(2 * th)
    def Tp(th):
        d = np.remainder(-th - math.radians(PULL_C) + np.pi, 2 * np.pi) - np.pi; return np.exp(-0.5 * (d / math.radians(PULL_W)) ** 2)
    return [T2c, T2s, Tp]

def ridge_robust(X, y, lam=1.0, it=5, c=2.5):
    """ridge (on standardised non-constant columns) + Huber IRLS: the gaze-correction regression"""
    mu = X.mean(0); sd = X.std(0); const = sd < 1e-12; sd[const] = 1.0; mu[const] = 0.0
    Z = (X - mu) / sd; Z[:, const] = 1.0; w = np.ones(len(y)); P = np.diag(np.where(const, 0.0, lam))
    for _ in range(it):
        A = Z.T @ (Z * w[:, None]) + P; b = np.linalg.solve(A, Z.T @ (w * y)); r = y - Z @ b
        s = 1.4826 * np.median(np.abs(r)) + 1e-12; w = np.minimum(1, c * s / np.maximum(np.abs(r), 1e-12))
    # back to raw columns: Z b = X (b/sd) - mu.b/sd (absorbed in the constant column)
    beta = b / sd; ci = np.where(const)[0]
    if len(ci): beta[ci[0]] = b[ci[0]] - np.sum(mu[~const] * b[~const] / sd[~const])
    return beta

def _quad(X):
    X = np.asarray(X); cols = [np.ones(len(X))] + [X[:, i] for i in range(X.shape[1])]
    for i in range(X.shape[1]):
        for j in range(i, X.shape[1]): cols.append(X[:, i] * X[:, j])
    return np.stack(cols, 1)

def task2_shape(cfg, n_cal=150, n_test=180, slip_mm=0.0, gaze_deg=1.0, seed=0, dev=None, keep_png=True, ms_rate=1.5, breath_slip_mm=0.0,
                ss=2, margin_mm=1.0):
    dev = dev or M.dev_default(); g = np.random.default_rng(seed); gen = torch.Generator(device=dev).manual_seed(seed)
    cams = cameras(cfg, dev); leds = M.led_layout(cfg["leds"], cams[0]); sc = M.Scene(leds, M.lash_set(seed), dev=dev)
    r0 = cfg["pupil_r0"]; full = 2 ** (8 if cfg["codec"] != "none" else cfg["bits"]) - 1; sat = 0.98 * full
    # crops: around the apparent iris (limbus x 1.12 corneal magnification + 1 mm)
    crops = []
    for c in cams:
        u, v, _ = c.project(np.array([0, 0, M.EYE["apex"] - 3.0])); hw = (M.EYE["limbus"] * 1.12 + margin_mm) * c.pxmm
        x0, y0 = int(max(0, u - hw)), int(max(0, v - hw)); x1, y1 = int(min(c.W, u + hw)), int(min(c.H, v + hw)); crops.append((x0, y0, x1 - x0, y1 - y0))
    # frames
    N = n_cal + n_test; kinds = ["none"] * n_cal + [["none", "k2", "pull"][i % 3] for i in range(n_test)]
    nuis = []; frames = [[] for _ in cams]; pngs = {}
    p_ms = ms_rate * (0.025 + cfg["t_exp"])
    t_frames = np.arange(N) / cfg["fps"]
    for i in range(N):
        yaw, pitch = g.uniform(-gaze_deg, gaze_deg, 2); tr = g.uniform(-slip_mm, slip_mm, 3) if slip_mm > 0 else np.zeros(3)
        if breath_slip_mm > 0: tr = tr + np.array([0, breath_slip_mm * math.sin(2 * math.pi * 0.2 * t_frames[i]), 0])
        ms = g.random() < p_ms
        v = 20.0 if ms else 0.5; ang = g.uniform(0, 2 * np.pi); dur = min(cfg["t_exp"], 0.025) if ms else cfg["t_exp"]
        S = 5 if ms else 1
        pup = dict(r0=r0)
        if kinds[i] == "k2": pup["a2"] = A2_MM
        if kinds[i] == "pull": pup["pulls"] = [(PULL_C, PULL_MM, PULL_W)]
        sts = []
        for s_ in range(S):
            f = (s_ + 0.5) / S - 0.5 if S > 1 else 0.0
            sts.append(dict(gaze=(yaw + f * v * dur * math.cos(ang), pitch + f * v * dur * math.sin(ang)), trans=tuple(tr), pupil=pup, psi=0.0))
        nuis.append([yaw, pitch, tr[0], tr[1], tr[2], float(ms)])
        for k, (c, cr) in enumerate(zip(cams, crops)):
            r = M.render(sc, c, sts, cr, ss=ss, chunk=4_000_000)
            img, info = to_codes(r["L"], c, cfg, gen, leds)
            frames[k].append(img.cpu().numpy().astype(np.uint16 if full > 255 else np.uint8))
    rate = None
    if cfg["codec"] != "none":
        out = []
        for k in range(len(cams)):
            fr, rate = codec_roundtrip(frames[k], cfg["fps"], cfg["codec"]); out.append(fr)
        frames = out
    if keep_png:
        a = frames[0][0].astype(np.float32); pngs["task2_frame0"] = png_bytes(np.clip(a * 255.0 / full, 0, 255).astype(np.uint8))
    # measurements
    tmpl = _templates(); meas = []
    for k, (c, cr) in enumerate(zip(cams, crops)):
        u, v, _ = c.project(np.array([0, 0, M.EYE["apex"] - M.EYE["iris_depth"]])); cx0, cy0 = u - cr[0], v - cr[1]
        rg = r0 * c.pxmm * 1.12; Rl = M.EYE["limbus"] * c.pxmm * 1.12
        mk = []
        for i in range(N):
            im = torch.as_tensor(frames[k][i].astype(np.float32), device=dev)
            P = Q.pupil_measure(im, (cx0, cy0), rg, sat, tmpl, polarity=(-1 if cfg["leds"] == "coax" else +1))
            Lm = Q.limbus_measure(im, P["cx"], P["cy"], Rl, sat)
            G = Q.glints(im, sat); gx = np.mean([q[0] for q in G[:4]]) if G else np.nan; gy = np.mean([q[1] for q in G[:4]]) if G else np.nan
            mk.append([P["r0"], *P["beta"], P["valid"], P["sres"], Lm["ax"], Lm["ay"], Lm["aw"], gx, gy, P["cx"], P["cy"], Lm["ady"]])
        meas.append(np.array(mk))
    nuis = np.array(nuis); cal = np.arange(n_cal); test = np.arange(n_cal, N); kinds = np.array(kinds)
    # scale: px per mm at the pupil from the calibration frames (mean measured r0 / true r0)
    scale = [float(np.median(m[cal, 0]) / r0) for m in meas]
    y = {"k2": np.mean([m[:, 1] / s for m, s in zip(meas, scale)], 0) * 1000, "pull": np.mean([m[:, 3] / s for m, s in zip(meas, scale)], 0) * 1000}
    truth = {"k2": A2_MM * 1000, "pull": PULL_MM * 1000}
    feats = {}
    L1 = np.concatenate([m[:, [6, 7, 8, 13]] for m in meas], 1)                     # limbus arc centroid x, y, arc separation, tilt (all cams)
    feats["none"] = np.ones((N, 1))
    feats["limbus"] = _quad(L1 - L1[cal].mean(0))
    if all(np.isfinite(m[:, 9]).all() for m in meas):
        G1 = np.concatenate([m[:, 9:11] for m in meas], 1)
        Lc = L1 - L1[cal].mean(0); Gc = G1 - G1[cal].mean(0)
        feats["limbus+glint"] = np.concatenate([_quad(Lc), Gc, Gc ** 2], 1)        # quadratic limbus + linear/square glint terms
    # outlier frames: pupil fit residual far above typical (smear) -> dropped
    sres = np.max([m[:, 5] for m in meas], 0); keep = sres < 3 * np.median(sres[cal])
    valid = float(np.mean([m[:, 4] for m in meas]))
    res = dict(cfg=cfg, scale_px_per_mm=scale, valid_angle_frac=valid, drop_frac=float(1 - keep.mean()), codec_mbps=rate,
               ms_frac=float(nuis[:, 5].mean()), methods={})
    for mname, X in feats.items():
        out = {}
        for key in ("k2", "pull"):
            yy = y[key]; cm = cal[keep[cal]]
            beta = ridge_robust(X[cm], yy[cm]); yc = yy - X @ beta
            t0 = test[(kinds[test] == "none") & keep[test]]; t1 = test[(kinds[test] == key) & keep[test]]
            sd0 = float(np.std(yc[t0], ddof=1)); est = float(np.mean(yc[t1]) - np.mean(yc[t0]))
            # leakage of the corrected residual on the true nuisances (task 3 input)
            Z = np.stack([np.ones(len(t0)), nuis[t0, 0], nuis[t0, 1], nuis[t0, 0] ** 2, nuis[t0, 1] ** 2, nuis[t0, 2], nuis[t0, 3]], 1)
            lk, *_ = np.linalg.lstsq(Z, yc[t0], rcond=None); white = float(np.sqrt(np.sum((yc[t0] - Z @ lk) ** 2) / max(len(t0) - Z.shape[1], 1)))
            # uncorrected-on-gaze sensitivity of the raw value (um per deg) for reference
            out[key] = dict(sd_um=sd0, est_um=est, truth_um=truth[key], dprime=truth[key] / sd0, white_um=white,
                            leak=dict(zip(["c", "yaw", "pitch", "yaw2", "pitch2", "tx", "ty"], lk.round(4).tolist())))
        res["methods"][mname] = out
    return res, pngs

# ======================================================================================================================= TASK 1
def _dense(P2, step=0.3):
    """polyline (K, 2) -> dense samples every `step` px"""
    seg = np.diff(P2, axis=0); L = np.hypot(seg[:, 0], seg[:, 1]); out = [P2[:1]]
    for a, s, l in zip(P2[:-1], seg, L):
        n = max(1, int(math.ceil(l / step))); t = (np.arange(1, n + 1) / n)[:, None]; out.append(a + t * s)
    return np.concatenate(out)

def _crossings(Pa, Pb, za, zb):
    """image-plane crossings of two polylines; depth difference at each (mm)"""
    out = []
    for i in range(len(Pa) - 1):
        for j in range(len(Pb) - 1):
            p, r = Pa[i], Pa[i + 1] - Pa[i]; q, s = Pb[j], Pb[j + 1] - Pb[j]; rxs = r[0] * s[1] - r[1] * s[0]
            if abs(rxs) < 1e-9: continue
            t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / rxs; u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / rxs
            if 0 <= t <= 1 and 0 <= u <= 1: out.append(abs((za[i] + t * (za[i + 1] - za[i])) - (zb[j] + u * (zb[j + 1] - zb[j]))))
    return out

def task1_lashes(cfg, density=1.0, seed=0, dev=None, T_total=0.26, keep_png=True, max_frames=70,
                 render_t=(0.0, 0.04, 0.08, 0.12, 0.16, 0.24)):
    """render_t: only the frames nearest these times are RENDERED (recall, localisation); identity-safe tracking uses the ground-truth
    lash positions at every frame of the real frame rate plus the rendered localisation error (local CPU budget)."""
    dev = dev or M.dev_default(); gen = torch.Generator(device=dev).manual_seed(seed + 7)
    cam = cameras(cfg, dev)[0]; leds = M.led_layout(cfg["leds"], cam)
    lashes = M.lash_set(seed, temporal_density=density); sc = M.Scene(leds, lashes, dev=dev)
    temporal = np.where(lashes["third"] == 2)[0]
    full = 2 ** (8 if cfg["codec"] != "none" else cfg["bits"]) - 1
    # frame times: exposure windows [t_k, t_k + t_exp]
    nF = min(max_frames, int(T_total * cfg["fps"]) + 1); tk = np.arange(nF) / cfg["fps"]
    # crop: temporal lashes over the whole opening, in the sensor
    allq = []
    for psi in M.lid_opening(np.linspace(0, T_total, 9)):
        P = M.lid_pose(lashes["P"][temporal], psi); u, v, _ = cam.project(P); allq.append(np.stack([u, v], -1).reshape(-1, 2))
    allq = np.concatenate(allq); inside = (allq[:, 0] >= 0) & (allq[:, 0] < cam.W) & (allq[:, 1] >= 0) & (allq[:, 1] < cam.H)
    fov_cover = float(inside.mean())
    x0, y0 = int(max(0, allq[:, 0].min() - 10)), int(max(0, allq[:, 1].min() - 10))
    x1, y1 = int(min(cam.W, allq[:, 0].max() + 10)), int(min(cam.H, allq[:, 1].max() + 10))
    if (x1 - x0) * (y1 - y0) > 6.0e6:                                   # cap the crop (keeps every config comparable in cost)
        sx = math.sqrt(6.0e6 / ((x1 - x0) * (y1 - y0))); cxm, cym = (x0 + x1) / 2, (y0 + y1) / 2
        x0, x1 = int(cxm - (x1 - x0) * sx / 2), int(cxm + (x1 - x0) * sx / 2); y0, y1 = int(cym - (y1 - y0) * sx / 2), int(cym + (y1 - y0) * sx / 2)
    crop = (x0, y0, x1 - x0, y1 - y0)
    rset = sorted({int(np.argmin(np.abs(tk - x))) for x in render_t})
    frames, gts, smear, dfs = {}, [], [], []
    for kk, t in enumerate(tk):
        # background sub-steps (<= 1.5 px apart, max 16); lashes use the analytic motion covariance of the same sub-steps
        pa, pb = M.lid_opening([t, t + cfg["t_exp"]]); ua = cam.project(M.lid_pose(lashes["P"][temporal], pa)); ub = cam.project(M.lid_pose(lashes["P"][temporal], pb))
        disp = float(np.max(np.hypot(ua[0] - ub[0], ua[1] - ub[1]))); smear.append(disp)
        if kk in rset:
            S = int(np.clip(math.ceil(disp / 1.5), 1, 10)); ts = t + (np.arange(S) + 0.5) / S * cfg["t_exp"]
            sts = [dict(gaze=(0.0, 0.0), pupil=dict(r0=cfg["pupil_r0"]), psi=float(p)) for p in M.lid_opening(ts)]
            r = M.render(sc, cam, sts, crop, ss=1, chunk=4_000_000)
            img, _ = to_codes(r["L"], cam, cfg, gen, leds); frames[kk] = img.cpu().numpy().astype(np.uint16 if full > 255 else np.uint8)
        Pm = M.lid_pose(lashes["P"], float(M.lid_opening(t + cfg["t_exp"] / 2)))
        u, v, z = cam.project(Pm); gts.append((np.stack([u - x0, v - y0], -1), z))
        dfs.append(float(np.median(cam.defocus_sigma(z[temporal]))))
    rate = None
    if cfg["codec"] != "none":                                           # the rendered subset as one sequence (sparser than real video)
        fl, rate = codec_roundtrip([frames[k] for k in rset], cfg["fps"], cfg["codec"]); frames = dict(zip(rset, fl))
    pngs = {}
    if keep_png:
        for name, i in (("task1_mid", rset[len(rset) // 2]), ("task1_open", rset[-1])):
            pngs[name] = png_bytes(np.clip(frames[i].astype(np.float32) * 255.0 / full, 0, 255).astype(np.uint8))
    wpx = float(np.median(lashes["w"][temporal]) * cam.pxmm)
    per = []
    for k in rset:
        q, z = gts[k]; sig_l = math.sqrt(dfs[k] ** 2 + cam.sigma0 ** 2 + smear[k] ** 2 / 12)
        sh = max(1.0, math.sqrt((wpx / math.sqrt(12)) ** 2 + sig_l ** 2) * 0.8)
        im = torch.as_tensor(frames[k].astype(np.float32), device=dev)
        pts, S_, nrm, noise = Q.ridges(im, sh)
        xy, lab = [], []
        for i in range(len(lashes["P"])):
            d = _dense(q[i]); m = (d[:, 0] >= 0) & (d[:, 0] < crop[2]) & (d[:, 1] >= 0) & (d[:, 1] < crop[3])
            xy.append(d[m]); lab.append(np.full(m.sum(), i))
        xy = np.concatenate(xy); lab = np.concatenate(lab)
        tol = max(1.5, sh)
        sc_all = Q.score_ridges(pts, xy, lab, tol)
        rec_t = [sc_all["cover"].get(int(i), 0.0) >= 0.5 for i in temporal if np.sum(lab == i) * 0.3 >= 20]
        per.append(dict(t=float(tk[k]), recall_temporal=float(np.mean(rec_t)) if rec_t else float("nan"), perp_px=sc_all["perp_rms"],
                        precision=sc_all["precision"], smear_px=smear[k], defocus_px=dfs[k], scale_px=sh, n_ridge=int(len(pts))))
    # identity-safe tracking (constant-velocity prediction residual vs distance to the nearest other lash)
    fr = np.linspace(0.3, 1.0, 5); idsafe = []
    perp = np.nanmedian([p["perp_px"] for p in per]); sl = perp if np.isfinite(perp) else 1.0
    from scipy.spatial import cKDTree
    for k in range(2, nF):
        qk = gts[k][0]; dl = [_dense(qk[j], 0.5) for j in temporal]
        allp = np.concatenate(dl); alll = np.concatenate([np.full(len(d), j) for j, d in zip(temporal, dl)]); tree = cKDTree(allp)
        for i in temporal:
            P3 = [gts[k - j][0][i] for j in (0, 1, 2)]
            for f in fr:
                idx = f * (len(P3[0]) - 1); i0 = int(min(math.floor(idx), len(P3[0]) - 2)); w_ = idx - i0
                pt = [p[i0] * (1 - w_) + p[i0 + 1] * w_ for p in P3]
                res_ = np.hypot(*(pt[0] - (2 * pt[1] - pt[2]))); res_ = math.sqrt(res_ ** 2 + 6 * sl ** 2)
                kq = 128; sep = 1e9
                while True:                                             # widen until a sample of ANOTHER lash is found
                    dd, ii = tree.query(pt[0], k=min(kq, len(allp))); oth = dd[alll[ii] != i]
                    if len(oth): sep = float(oth[0]); break
                    if kq >= len(allp): break
                    kq *= 4
                idsafe.append(res_ < 0.5 * sep)
    # parallax / depth resolvability of crossing temporal lashes (at the open frame)
    q, z = gts[-1]; cr = []
    for a in range(len(temporal)):
        for b in range(a + 1, len(temporal)):
            cr += _crossings(q[temporal[a]], q[temporal[b]], z[temporal[a]], z[temporal[b]])
    cr = np.array(cr)
    zt = float(np.median(gts[-1][1][temporal])); pxmm_lash = cam.Fpx / zt
    sig_loc_mm = sl / pxmm_lash
    dpsi = math.radians(M.LID["closed_psi"]) * (float(np.mean(idsafe)) if idsafe else 0.0)
    sz_mono = math.sqrt(2) * sig_loc_mm / max(dpsi, 1e-6)
    out = dict(cfg=cfg, density=density, n_temporal=int(len(temporal)), fov_cover=fov_cover, crop=crop, codec_mbps=rate, rendered_t=[float(tk[k]) for k in rset],
               recall_opening=float(np.nanmean([p["recall_temporal"] for p in per if p["t"] < 0.2])),
               recall_open=float(np.nanmean([p["recall_temporal"] for p in per if p["t"] >= 0.2])) if any(p["t"] >= 0.2 for p in per) else float("nan"),
               perp_px=float(perp), sig_loc_um=sig_loc_mm * 1000, idsafe=float(np.mean(idsafe)) if idsafe else float("nan"),
               max_smear_px=float(np.max(smear)), defocus_px=float(np.median(dfs)), pxmm_lash=pxmm_lash,
               n_cross=int(len(cr)), cross_dz_med_mm=float(np.median(cr)) if len(cr) else float("nan"),
               sz_mono_um=sz_mono * 1000, resolvable_mono=float(np.mean(cr > 3 * sz_mono)) if len(cr) else float("nan"),
               per_frame=per)
    if cfg["stereo_deg"] > 0:
        sz_st = math.sqrt(2) * sig_loc_mm / math.sin(math.radians(cfg["stereo_deg"])); out["sz_stereo_um"] = sz_st * 1000
        out["resolvable_stereo"] = float(np.mean(cr > 3 * sz_st)) if len(cr) else float("nan")
    return out, pngs
