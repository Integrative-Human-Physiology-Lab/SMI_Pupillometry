"""camera_design/cd_calib.py -- TASK 4: which calibration targets pin which camera parameters, simulated (synthetic only; local CPU).

(a) dot grid (photomask / printed, 1 mm pitch, 0.4 mm dots) at the eye position, 12 tilted poses -> OpenCV calibrateCamera:
    focal length, pixel aspect fy/fx, principal point, radial distortion k1, k2. Rendered through the thin-lens chain with distortion,
    per-pixel defocus (tilted target = depth range), lens PSF and shot/read noise.
(b) a point source (pinhole LED or a glint off a 3 mm steel ball) on a stage at 7 known relative positions (-6..+6 mm about the eye
    position): PSF second moments vs position -> focus distance, f-number (given the nominal focal length) and the lens PSF floor.
(c) a fast-moving high-contrast edge (radial bar on a disc at ~1 rev/s, r = 8 mm) filmed for a few frames: per-row edge position and
    ramp width -> exposure time (ramp = v t_exp, v from frame-to-frame displacement at the known frame rate) and rolling-shutter line
    time (edge skew per row).
Monte Carlo over noise and pose draws; reports the accuracy of each recovered parameter."""
import sys, os, math, json, numpy as np, cv2
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cd_model as M

def blur_var(img, sig):
    levels = [0.0] + list(0.4 * 1.5 ** np.arange(14)); levels = [l for l in levels if l <= max(sig.max() * 1.3, 0.5)] + [sig.max() * 1.5 + 0.5]
    st = np.stack([img if l == 0 else gaussian_filter(img, l, mode="nearest") for l in levels]); lv = np.array(levels)
    i = np.clip(np.searchsorted(lv, sig), 1, len(lv) - 1); f = np.clip((sig - lv[i - 1]) / (lv[i] - lv[i - 1]), 0, 1)
    a = np.take_along_axis(st, (i - 1)[None], 0)[0]; b = np.take_along_axis(st, i[None], 0)[0]; return a * (1 - f) + b * f

# ------------------------------------------------------------------------------------------------------------------- (a) dot grid
def render_grid(cam, K, dist, R, t, pitch=1.0, rdot=0.2, nx=13, ny=9, ss=2, e_white=6000.0, rng=None):
    """target plane X = t + R [u, v, 0] (camera frame, mm); camera K (fx, fy, cx, cy), dist (k1, k2)"""
    W, H = cam.W, cam.H; fx, fy, cx, cy = K
    o = (np.arange(ss) + 0.5) / ss
    xs = (np.arange(W)[:, None] + o[None]).ravel(); ys = (np.arange(H)[:, None] + o[None]).ravel()
    X, Y = np.meshgrid(xs, ys); xd = (X - cx) / fx; yd = (Y - cy) / fy; xu, yu = xd.copy(), yd.copy()
    for _ in range(6):
        r2 = xu * xu + yu * yu; f = 1 + dist[0] * r2 + dist[1] * r2 * r2; xu, yu = xd / f, yd / f
    d = np.stack([xu, yu, np.ones_like(xu)], -1); n = R[:, 2]; s = (t @ n) / (d @ n); P = d * s[..., None]
    uv = (P - t) @ R; u, v = uv[..., 0] + (nx - 1) / 2 * pitch, uv[..., 1] + (ny - 1) / 2 * pitch
    iu, iv = np.round(u / pitch), np.round(v / pitch); du, dv = u - iu * pitch, v - iv * pitch
    inside = (iu >= 0) & (iu < nx) & (iv >= 0) & (iv < ny)
    dot = inside & (du * du + dv * dv < rdot * rdot)
    alb = np.where(dot, 0.05, 0.8)
    img = alb.reshape(H, ss, W, ss).mean((1, 3)); z = P[..., 2].reshape(H, ss, W, ss).mean((1, 3))
    sig = np.sqrt(cam.defocus_sigma(z) ** 2 + cam.sigma0 ** 2)
    img = blur_var(img, sig)
    e = img * e_white / 0.8; e = e + np.sqrt(e) * rng.standard_normal(e.shape) + cam.sn["rn"] * rng.standard_normal(e.shape)
    return np.clip(e, 0, None), sig

def detect_dots(img, K, dist, R, t, pitch, nx, ny):
    """dark dots -> intensity-weighted centroids, ordered by the nearest predicted position"""
    inv = img.max() - img; thr = 0.5 * inv.max(); m = (inv > thr).astype(np.uint8)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(m, 8)
    pts = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 20: continue
        ya, yb, xa, xb = max(0, y - 3), min(inv.shape[0], y + h + 3), max(0, x - 3), min(inv.shape[1], x + w + 3)
        win = inv[ya:yb, xa:xb].astype(np.float64); win = np.clip(win - thr * 0.5, 0, None)
        yy, xx = np.mgrid[ya:yb, xa:xb]; s = win.sum()
        pts.append(((win * xx).sum() / s + 0.5, (win * yy).sum() / s + 0.5))
    pts = np.array(pts)
    obj = np.array([[(i - (nx - 1) / 2) * pitch, (j - (ny - 1) / 2) * pitch, 0] for j in range(ny) for i in range(nx)])
    pr, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]]), np.array([dist[0], dist[1], 0, 0, 0]))
    pr = pr[:, 0]; img_pts, obj_pts = [], []
    for k, p in enumerate(pr):
        if len(pts) == 0: break
        d = np.hypot(*(pts - p).T); j = np.argmin(d)
        if d[j] < 0.4 * pitch * K[0] / t[2]: img_pts.append(pts[j]); obj_pts.append(obj[k])
    return np.array(obj_pts, np.float32), np.array(img_pts, np.float32)

def sim_grid(cfg_cam, aspect=1.004, k1=-0.15, k2=0.10, nviews=12, tilt=15.0, mc=6, seed=0):
    rng = np.random.default_rng(seed); cam = M.Camera(**cfg_cam)
    K = (cam.Fpx, cam.Fpx * aspect, cam.W / 2 + 7.3, cam.H / 2 - 4.1); out = []
    for r_ in range(mc):
        O, I = [], []
        for v in range(nviews):
            ax, ay = rng.uniform(-tilt, tilt, 2); R = M.rotx(ax) @ M.roty(ay)
            t = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), cam.D + rng.uniform(-1, 1)])
            img, _ = render_grid(cam, K, (k1, k2), R, t, rng=rng)
            o, i = detect_dots(img, K, (k1, k2), R, t, 1.0, 13, 9)
            if len(o) >= 20: O.append(o); I.append(i)
        Kin = np.array([[cam.Fpx * 0.95, 0, cam.W / 2], [0, cam.Fpx * 0.95, cam.H / 2], [0, 0, 1]])
        flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
        rms, Km, dm, rv, tv = cv2.calibrateCamera(O, I, (cam.W, cam.H), Kin, np.zeros(5), flags=flags); dm = np.asarray(dm).reshape(1, -1)
        # distortion error as displacement at the sensor corner
        rc = math.hypot(cam.W / 2, cam.H / 2) / cam.Fpx
        disp_true = (k1 * rc ** 2 + k2 * rc ** 4) * rc * cam.Fpx; disp_est = (dm[0, 0] * rc ** 2 + dm[0, 1] * rc ** 4) * rc * Km[0, 0]
        out.append(dict(rms_px=rms, fx_err_pct=100 * (Km[0, 0] / K[0] - 1), aspect_err=float(Km[1, 1] / Km[0, 0] - aspect),
                        cx_err=float(Km[0, 2] - K[2]), cy_err=float(Km[1, 2] - K[3]), corner_dist_err_px=float(disp_est - disp_true), nviews=len(O)))
    agg = {k: (float(np.mean([o[k] for o in out])), float(np.std([o[k] for o in out]))) for k in out[0]}
    return dict(pxmm=cam.pxmm, D=cam.D, N=cam.N, runs=out, mean_sd=agg)

# ------------------------------------------------------------------------------------------------------------- (b) point source
def sim_point(cfg_cam, dz=(-6, -4, -2, 0, 2, 4, 6), mc=200, peak_e=4000.0, seed=1, stage_sd_mm=0.01):
    rng = np.random.default_rng(seed); cam = M.Camera(**cfg_cam); W = 96; res = []
    yy, xx = np.mgrid[0:W, 0:W] + 0.5 - W / 2
    for _ in range(mc):
        sig_m = []
        for d in dz:
            z = cam.D + d + rng.normal(0, stage_sd_mm); c = (cam.f / cam.N) * cam.f * abs(z - cam.s_focus) / (z * (cam.s_focus - cam.f)) / cam.sn["pitch"]
            ss = 4; o = (np.arange(ss) + 0.5) / ss - 0.5
            disc = np.zeros((W, W))
            for a in o:
                for b in o: disc += (np.hypot(xx + a, yy + b) <= max(c / 2, 0.35)).astype(float)
            img = gaussian_filter(disc / disc.sum(), cam.sigma0); img = img / img.max() * peak_e * min(1.0, 1.0)
            e = img + np.sqrt(img) * rng.standard_normal(img.shape) + cam.sn["rn"] * rng.standard_normal(img.shape)
            b = np.median(np.r_[e[:6].ravel(), e[-6:].ravel()]); w = np.clip(e - b, 0, None); w[w < 3 * cam.sn["rn"]] = 0
            s = w.sum(); mx, my = (w * xx).sum() / s, (w * yy).sum() / s
            sig_m.append(math.sqrt(0.5 * ((w * ((xx - mx) ** 2 + (yy - my) ** 2)).sum() / s)))
        sig_m = np.array(sig_m); zz = cam.D + np.array(dz)
        def model(p):
            s_, N_, s0 = p; c = (cam.f / N_) * cam.f * np.abs(zz - s_) / (zz * (s_ - cam.f)) / cam.sn["pitch"]
            return np.sqrt((c / 4) ** 2 + s0 ** 2 + 1.0 / 12)    # uniform disc: per-axis variance (c/4)^2; + pixel box 1/12
        r = least_squares(lambda p: model(p) - sig_m, [cam.D + 1.0, cam.N * 1.2, 1.0], bounds=([cam.D - 10, 0.5, 0.1], [cam.D + 10, 32, 10]))
        res.append(dict(focus_err_mm=float(r.x[0] - cam.s_focus), N_err=float(r.x[1] - cam.N), sig0_err_px=float(r.x[2] - cam.sigma0)))
    return dict(pxmm=cam.pxmm, N=cam.N, mean_sd={k: (float(np.mean([o[k] for o in res])), float(np.std([o[k] for o in res]))) for k in res[0]})

# ------------------------------------------------------------------------------------------------------------- (c) moving edge
def sim_edge(cfg_cam, t_exp=4e-3, t_row=0.0, fps=120, v_mm_s=50.0, rows=200, mc=100, e_white=6000.0, seed=2):
    """vertical edge moving in +x at v. Rows read t_row apart (rolling shutter) -> skew. Box exposure (x) PSF -> ramp of width v t_exp."""
    rng = np.random.default_rng(seed); cam = M.Camera(**cfg_cam); vpx = v_mm_s * cam.pxmm; res = []
    W = int(vpx * t_exp + 12 * cam.sigma0 + 80 + vpx * t_row * rows); x = np.arange(W) + 0.5
    from scipy.special import erf
    def prof(x, x0, L, s):                                                # box(L) (x) Gaussian(s) of a step: mean of erf ramps
        if L < 1e-3: return 0.5 * (1 + erf((x - x0) / (math.sqrt(2) * s)))
        u = np.linspace(-0.5, 0.5, 33) * L; return np.mean([0.5 * (1 + erf((x - x0 - a) / (math.sqrt(2) * s))) for a in u], 0)
    for _ in range(mc):
        cen, wid = [], []
        x00 = 40.0
        frames_c = []
        for fidx in range(2):                                             # two frames -> v from displacement at the known fps
            img = np.stack([prof(x, x00 + vpx * (fidx / fps + r * t_row + t_exp / 2), vpx * t_exp, cam.sigma0) for r in range(rows)])
            e = img * e_white + np.sqrt(img * e_white) * rng.standard_normal(img.shape) + cam.sn["rn"] * rng.standard_normal(img.shape)
            cs, ws = [], []
            for r in range(rows):
                y = e[r] / e_white
                f = least_squares(lambda p: prof(x, p[0], abs(p[1]), cam.sigma0) - y, [x00 + vpx * (fidx / fps + r * t_row) + 0.5 * vpx * t_exp, vpx * t_exp * 0.8 + 1])
                cs.append(f.x[0]); ws.append(abs(f.x[1]))
            frames_c.append((np.array(cs), np.array(ws)))
        (c0, w0), (c1, w1) = frames_c
        v_est = np.mean(c1 - c0) * fps                                     # px/s
        t_exp_est = np.mean(np.r_[w0, w1]) / v_est
        slope = np.polyfit(np.arange(rows), c0, 1)[0]; t_row_est = slope / v_est
        res.append(dict(t_exp_err_us=1e6 * (t_exp_est - t_exp), t_row_err_us=1e6 * (t_row_est - t_row)))
    return dict(pxmm=cam.pxmm, t_exp=t_exp, t_row=t_row, v_px_s=vpx, mean_sd={k: (float(np.mean([o[k] for o in res])), float(np.std([o[k] for o in res]))) for k in res[0]})

if __name__ == "__main__":
    out = sys.argv[1]; R = {}
    cams = {"B_mono_IMX547_100": dict(sensor="IMX547", f=16.0, N=4.0, pxmm=100.0),
            "C_IMX273_100": dict(sensor="IMX273", f=16.0, N=4.0, pxmm=100.0),
            "A_ref_CCTV_50": dict(sensor="CCTV", f=8.0, N=2.8, pxmm=50.0)}
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    for name, cc in cams.items():
        r = {}
        if which in ("all", "grid"): r["grid"] = sim_grid(cc, mc=4 if "547" in cc["sensor"] else 6)
        if which in ("all", "point"): r["point"] = sim_point(cc)
        if which in ("all", "edge"):
            r["edge_gs"] = sim_edge(cc, t_row=0.0, mc=40)
            r["edge_rs"] = sim_edge(cc, t_row=15e-6, mc=40)
        R[name] = r; print(name, json.dumps({k: v.get("mean_sd") for k, v in r.items()}), flush=True)
        json.dump(R, open(out, "w"), indent=1)
