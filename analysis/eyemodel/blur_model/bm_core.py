"""Known-motion multi-frame BLUR forward model of the lash band (BN_070622 LEFT, fullrec reopenings). Repo .venv, PyTorch.

Image formation (one frame t, all in the reopening's STEADY-frame lid coordinates = the "lid frame"):

  latent: K opacity layers alpha_k(u) on a 2x supersampled grid of the steady frame's picture px; layer k is the surface
          lam_k(u) = lam_skin(u) - d_k along the steady camera ray of u (d_k mm in front of the lid skin sphere, r 12 + 1.36 mm);
          background B(u) (linear light) = the lid skin, a coarse learnable field (8 video px nodes), moving with the skin layer.
  motion: 3D point P -> rot_x(P, a_t(x) + da_t) + (0, dy_t, dz_t)  (fullrec lid pose: rotation about the globe's horizontal axis
          with the a + b u + c u^2 angle profile of fr_classify, plus a small learnable per-frame angle offset and slide);
          project with the reopening's camera (geom_bn, eye translation T).
  exposure: the pose at frame t is the mid-exposure pose (tracks follow blur centroids); sub-steps tau in t + e (j + 0.5)/S - e/2,
          pose linearly interpolated between frames.  e = exposure fraction (estimated from the data).
  per sub-step: alpha_k warped (backward map by fixed-point inversion of the forward displacement field), blurred by the thin-lens
          defocus of its depth (c = D f_px |z - s| / (z s), sigma_def = c / 4; s 70 mm, D 4.49 mm), composited back to front
          L = L (1 - a_k) + l_lash a_k over B; the frame = mean over sub-steps (Shape-from-Blur eq. 4 / DeFMO eq. 3 with a layered
          appearance, Koehler 2014 eq. 1: y = gamma_m (D B M x) + gamma_a).
  camera: gain m_t, Gaussian sigma0 1.7 px, 2x2 box downsample, tone curve grey = 14 + 241 Y^gamma (gamma 0.45; black 14).
Loss in CAMERA units (grey), Charbonnier; priors L1 sparsity + anisotropic TV on alpha (Koehler's BTV family), smooth background.
FULL-FRAME px = picture px + 235 (x); everything internal is picture px."""
import sys, json, math, numpy as np, torch, torch.nn.functional as Fn, cv2
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code")
import geom_bn as G
FR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"; OFF = 235; WPIC, HPIC = 1451, 1080
# physical values from D:/Komisaruk_Lab/Iris Study/SHARED_PARAMS.json (2026-12-24, DIAMONDS.md); this model keeps its own 2026-12-21
# calibration by PINNING the named variants (identical numbers); a decision there is a one-line change here
import sys as _sys, importlib.util as _iu   # SHARED_PARAMS.json via shared_params.py, loaded by PATH (no sys.path change, nothing shadowed)
SP = _sys.modules.get("shared_params") or _iu.module_from_spec(_iu.spec_from_file_location("shared_params", "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/shared_params.py"))
if "shared_params" not in _sys.modules: SP.__spec__.loader.exec_module(SP); _sys.modules["shared_params"] = SP
FOCUS = SP.value("camera.focus_mm", variant="legacy_70")            # 70.0 (GLINT_SHAPE suggests 73: CONFLICT)
APER = SP.value("camera.aperture_mm", variant="legacy_4486")        # 4.486 (GLINT_SHAPE suggests 3.2: CONFLICT)
SIG0 = SP.value("camera.psf_sigma_px", variant="legacy_1p7")        # 1.7 (glint edge spread measures 1.1)
F_PX = float(G.F)
BLACK = SP.value("camera.tone_black_grey", variant="blur_14"); SPAN = SP.value("camera.tone_span_grey")   # 14, 241
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import os, torch.utils.checkpoint
CHECKPOINT = os.environ.get("BM_CHECKPOINT", "0") == "1"     # gradient checkpointing per sub-step (joint fits; numerically identical)
T64 = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=torch.float32, device=dev)

def enc(Y, gam): return BLACK + SPAN * torch.clamp(Y, 1e-6, None) ** gam
def dec(g, gam): return np.clip((np.asarray(g, np.float32) - BLACK) / SPAN, 1e-4, None) ** (1.0 / gam)

# ------------------------------------------------------------------------------------------------------------------ data
class Reo:
    """one fullrec reopening: frames, lid pose per frame, steady border, camera, ROI"""
    def __init__(s, rid, roi_up=180, roi_dn=10, x_temporal=250):
        z = np.load(f"{FR}/classified/{rid}.npz", allow_pickle=True); s.rid = rid
        s.W = np.load(f"{FR}/windows/{rid}.npy", mmap_mode="r"); s.T = s.W.shape[0]; s.il = s.T - 1
        s.coef = z["lid_coef"].astype(np.float64); s.frames = z["frames"]; s.border = z["border_steady"].astype(np.float64)
        s.pupil_full = z["pupil_full"].astype(np.float64); s.eyeT = z["eyeT"].astype(np.float64)
        fin = np.all(np.isfinite(s.coef), 1); run = [s.il]                       # contiguous valid run ending at the steady frame
        while run[0] - 1 >= 0 and fin[run[0] - 1]: run.insert(0, run[0] - 1)
        s.run = np.array(run); s.C = G.C_REF - s.eyeT
        cx = s.pupil_full[0] - OFF; s.xmax = int(cx - x_temporal)
        X = np.arange(WPIC); yy = np.arange(HPIC)[:, None]
        s.roi = ((yy > s.border[None] - roi_up) & (yy < s.border[None] + roi_dn) & (X[None] >= 6) & (X[None] <= s.xmax)).astype(np.uint8)
        ys = np.where(s.roi.any(1))[0]
        s.lat_box = (0, int(min(WPIC, s.xmax + 60)), int(max(0, ys[0] - 110)), int(min(HPIC, ys[-1] + 40)))   # x0, x1, y0, y1 (pic px)
        s.speed = np.full(s.T, np.nan); a = s.coef[:, 0]
        for t in s.run:
            nb = [abs(a[t] - a[u]) for u in (t - 1, t + 1) if 0 <= u < s.T and np.isfinite(a[u])]; s.speed[t] = max(nb) if nb else 0
    def frame(s, t): return np.array(s.W[t])

def glint_mask(g):
    """bright specular / hot pixels (white top-hat > 18 grey or > 230), dilated: excluded from every loss and score"""
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = ((th > 18) | (g > 230)).astype(np.uint8); return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0

# -------------------------------------------------------------------------------------------------------------- geometry
class Cam:
    def __init__(s, C):
        s.C = T64(C); s.Fw = T64(G.Fw); s.Up = T64(G.Up); s.Rt = T64(G.Rt); s.F = F_PX
    def ray(s, px, py):
        sx, sy = WPIC - 1 - px, HPIC - py
        d = s.Fw + s.Rt * ((sx - WPIC / 2) / s.F)[..., None] + s.Up * ((sy - HPIC / 2) / s.F)[..., None]
        return d / d.norm(dim=-1, keepdim=True)
    def proj(s, P):
        v = P - s.C; z = (v * s.Fw).sum(-1); sx = WPIC / 2 + s.F * (v * s.Rt).sum(-1) / z; sy = HPIC / 2 + s.F * (v * s.Up).sum(-1) / z
        return torch.stack([WPIC - 1 - sx, HPIC - sy], -1), z
def rot_x(P, deg):
    a = deg * (math.pi / 180); y, z = P[..., 1], P[..., 2]; u, v = -z, y
    u2, v2 = u * torch.cos(a) - v * torch.sin(a), u * torch.sin(a) + v * torch.cos(a)
    return torch.stack([P[..., 0], v2, -u2], -1)
def sphere_hit(C, d, R):
    b = (d * C).sum(-1); cc = (C * C).sum() - R * R; disc = b * b - cc; return -b - torch.sqrt(torch.clamp(disc, min=1e-6))

def gauss1d(sig, maxr=40):
    r = int(min(maxr, max(1, math.ceil(3 * sig)))); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(sig, 1e-3)) ** 2); return k / k.sum()
def gblur(img, sig):
    """img (B, C, H, W), separable Gaussian, replicate padding"""
    if sig < 0.3: return img
    k = gauss1d(sig); r = (len(k) - 1) // 2; C = img.shape[1]
    x = Fn.conv2d(Fn.pad(img, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return Fn.conv2d(Fn.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)

# ---------------------------------------------------------------------------------------------------------------- model
class BlurModel(torch.nn.Module):
    """depths_mm: layer offsets in front of the skin sphere (e.g. [0, 2, 4, 6]); bg_mode 'coarse' (learnable) or 'steady' (fixed:
    the steady frame itself, no lash layer: baselines a / b0); blur False = no exposure integration (baseline a)"""
    def __init__(s, R, depths_mm, frames_all, e=0.32, gam=0.45, bg_mode="coarse", use_alpha=True, blur=True, skin_r=13.36, node=8, learn_e=False, bg_node=8, rs=None):
        super().__init__()
        s.R, s.gam, s.bg_mode, s.use_alpha, s.blur = R, gam, bg_mode, use_alpha, blur
        s.loge = torch.nn.Parameter(torch.tensor(math.log(e), device=dev), requires_grad=learn_e)   # exposure fraction (learnable on training frames)
        s.use_rs = rs is not None                                                    # rolling-shutter readout fraction (learnable when given)
        s.rs = torch.nn.Parameter(torch.tensor(0.0 if rs in (None, "learn") else float(rs), device=dev), requires_grad=(rs == "learn"))   # None: global shutter
        s.cam = Cam(R.C); s.d = list(depths_mm); s.K = len(s.d)
        x0, x1, y0, y1 = R.lat_box; s.box = R.lat_box
        s.HL, s.WL = 2 * (y1 - y0), 2 * (x1 - x0)                               # latent 2x grid, sample i at pic x0 - 0.25 + i / 2
        s.lx = lambda i: x0 - 0.25 + i / 2.0; s.ly = lambda j: y0 - 0.25 + j / 2.0
        # coarse node grid for the displacement fields (every `node` latent px)
        nx = np.arange(0, s.WL + node, node); ny = np.arange(0, s.HL + node, node); s.nx, s.ny = nx, ny
        NX, NY = np.meshgrid(s.lx(nx), s.ly(ny)); s.node_xy = T64(np.stack([NX, NY], -1))              # (Hn, Wn, 2) pic px
        d = s.cam.ray(s.node_xy[..., 0], s.node_xy[..., 1]); lam = sphere_hit(s.cam.C, d, skin_r)
        s.P = torch.stack([s.cam.C + d * (lam - dk)[..., None] for dk in s.d])                          # (K, Hn, Wn, 3)
        s.xs_full = s.node_xy[..., 0] + OFF
        zc = ((s.P - s.cam.C) * s.cam.Fw).sum(-1)
        s.sig_def = [float((APER * F_PX * (zc[k] - FOCUS).abs() / (zc[k] * FOCUS)).median() / 4.0) for k in range(s.K)]   # video px
        # latent parameters
        if use_alpha: s.theta = torch.nn.Parameter(torch.full((1, s.K, s.HL, s.WL), -4.0, device=dev))
        s.l_lash = torch.nn.Parameter(torch.tensor(float(np.log(dec(40.0, gam) + 1e-6)), device=dev))
        st = R.frame(R.il).astype(np.float32); s.steady_lin = dec(st, gam)
        if bg_mode == "coarse":
            # init: lashes removed by a grey 75th-percentile-like filter (dilation then median), linear light, node grid 4 video px
            g = cv2.medianBlur(cv2.dilate(st.astype(np.uint8), np.ones((9, 9), np.uint8)), 21).astype(np.float32)
            g = cv2.GaussianBlur(g, (0, 0), 6); gb = g[y0:y1, x0:x1]; bn = cv2.resize(gb, ((x1 - x0) // bg_node + 1, (y1 - y0) // bg_node + 1), interpolation=cv2.INTER_AREA)
            s.bg = torch.nn.Parameter(torch.log(T64(dec(bn, gam)))[None, None])
        elif bg_mode == "smooth":                       # structure-free control (s0): the steady frame blurred sigma 15 px (linear light)
            s.bg_fixed = T64(cv2.GaussianBlur(s.steady_lin, (0, 0), 15)[y0:y1, x0:x1])[None, None]
        else:
            s.bg_fixed = T64(s.steady_lin[y0:y1, x0:x1])[None, None]
        nf = R.T; s.dpose = torch.nn.Parameter(torch.zeros(nf, 3, device=dev))         # da (deg), dy, dz (mm) per frame
        s.bias = torch.nn.Parameter(torch.zeros(nf, 1, 3, 3, device=dev))               # per-frame smooth log bias field (Koehler gamma_m), 3x3 nodes over the frame box
        s.coef = T64(np.nan_to_num(R.coef))
        s.fin = np.all(np.isfinite(R.coef), 1)
    # ---- pose at continuous time tau (frame units)
    @property
    def e(s): return torch.exp(s.loge)
    def pose(s, tau):
        T = s.R.T; f = math.floor(float(tau)); w = tau - f
        def at(i):
            i = int(min(max(i, s.R.run[0]), s.R.il)); return i
        if f < s.R.run[0]: f = s.R.run[0]; w = tau - f                          # extrapolate before the first valid frame
        if f >= s.R.il: f = s.R.il - 1; w = tau - f                             # ... and after the steady frame
        i0, i1 = at(f), at(f + 1)
        c = s.coef[i0] * (1 - w) + s.coef[i1] * w; dp = s.dpose[i0] * (1 - w) + s.dpose[i1] * w
        return c, dp
    def fwd_disp(s, tau):
        """forward displacement field of every layer at time tau: (K, Hn, Wn, 2) pic px (steady pic px -> frame pic px)"""
        c, dp = s.pose(tau); u = (s.xs_full - s.R.pupil_full[0]) / 400.0
        a = c[0] + c[1] * u + c[2] * u * u + dp[0]
        Q = rot_x(s.P, a[None]) + torch.stack([torch.zeros((), device=dev), dp[1], dp[2]])
        p, _ = s.cam.proj(Q); return p - s.node_xy[None]
    def _norm_lat(s, xy):
        x0, x1, y0, y1 = s.box
        gx = (xy[..., 0] - s.lx(0)) / (s.lx(s.WL - 1) - s.lx(0)) * 2 - 1; gy = (xy[..., 1] - s.ly(0)) / (s.ly(s.HL - 1) - s.ly(0)) * 2 - 1
        return torch.stack([gx, gy], -1)
    def _norm_node(s, xy):
        gx = (xy[..., 0] - s.lx(s.nx[0])) / (s.lx(s.nx[-1]) - s.lx(s.nx[0])) * 2 - 1; gy = (xy[..., 1] - s.ly(s.ny[0])) / (s.ly(s.ny[-1]) - s.ly(s.ny[0])) * 2 - 1
        return torch.stack([gx, gy], -1)
    def back_map(s, D, q, n_it=6, V=None):
        """D (K, Hn, Wn, 2) forward field; q (H2, W2, 2) frame pic px -> source s (K, H2, W2, 2) with s + D(s) = q.
        Rolling shutter (V = dD/dtau, s.rs = readout fraction of a frame top -> bottom): row y is exposed rs (y - 540) / 1080 frames
        later, so s + D(s) + rs (q_y - 540) / 1080 V(s) = q"""
        Dt = D.permute(0, 3, 1, 2); src = q[None].expand(s.K, -1, -1, -1).clone()
        if V is not None: Vt = V.permute(0, 3, 1, 2); dt = (s.rs * (q[..., 1] - HPIC / 2) / HPIC)[None, ..., None]
        for _ in range(n_it):
            g = s._norm_node(src); Ds = Fn.grid_sample(Dt, g, mode="bilinear", padding_mode="border", align_corners=True).permute(0, 2, 3, 1)
            if V is not None: Ds = Ds + dt * Fn.grid_sample(Vt, g, mode="bilinear", padding_mode="border", align_corners=True).permute(0, 2, 3, 1)
            src = q[None] - Ds
        return src
    def alpha(s): return torch.sigmoid(s.theta) if not hasattr(s, "Amap") else s.ref[0].alpha()
    def share_latent(s, ref, A_init):
        """JOINT fit: use ref's latent (ref = the reference reopening's model). A_init (2x3): this reopening's steady pic px -> the
        reference steady pic px; learnable, plus a per-layer shift (K, 2) for the parallax between the two steady lid poses"""
        s.ref = [ref]; del s.theta
        s.Amap = torch.nn.Parameter(T64(A_init)); s.lshift = torch.nn.Parameter(torch.zeros(s.K, 2, device=dev)); s.use_alpha = True
    def _lat_grid(s, k, srck):
        if not hasattr(s, "Amap"): return s._norm_lat(srck)
        r = srck @ s.Amap[:, :2].T + s.Amap[:, 2] + s.lshift[k]; return s.ref[0]._norm_lat(r)
    def render(s, t, box, e=None, nsub=None):
        """predicted frame t over the video-px box (X0, X1, Y0, Y1) -> grey (H, W), skin-layer source (H, W, 2) at mid exposure"""
        X0, X1, Y0, Y1 = box; e = s.e if e is None else e
        qx = torch.arange(2 * (X1 - X0), device=dev) / 2.0 + X0 - 0.25; qy = torch.arange(2 * (Y1 - Y0), device=dev) / 2.0 + Y0 - 0.25
        q = torch.stack(torch.meshgrid(qy, qx, indexing="ij")[::-1], -1)
        if not s.blur: taus = [float(t)]
        else:
            if nsub is None:
                with torch.no_grad(): D0, D1 = s.fwd_disp(t - e / 2), s.fwd_disp(t + e / 2); ln = float((D1 - D0).norm(dim=-1).max()); nsub = int(min(16, max(3, math.ceil(ln / 1.5))))
            taus = [t + e * (j + 0.5) / nsub - e / 2 for j in range(nsub)]
        lash = torch.exp(s.l_lash); acc = 0; A = s.alpha() if s.use_alpha else None
        def sub(tau, A, lash):                      # one exposure sub-step; checkpointed when training (recomputed in backward: low memory)
            D = s.fwd_disp(tau)
            V = (s.fwd_disp(tau + 0.05) - s.fwd_disp(tau - 0.05)) / 0.1 if s.use_rs else None
            src = s.back_map(D, q, V=V)
            if s.bg_mode == "coarse":
                x0, x1, y0, y1 = s.box; gx = (src[0, ..., 0] - x0) / (x1 - x0) * 2 - 1; gy = (src[0, ..., 1] - y0) / (y1 - y0) * 2 - 1
                B = torch.exp(Fn.grid_sample(s.bg, torch.stack([gx, gy], -1)[None], mode="bicubic", padding_mode="border", align_corners=True))[0, 0]
            else:
                B = Fn.grid_sample(s.bg_fixed, s._norm_bgfix(src[0])[None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            L = B
            if A is not None:
                for k in range(s.K):
                    a = Fn.grid_sample(A[:, k:k + 1], s._lat_grid(k, src[k])[None], mode="bilinear", padding_mode="zeros", align_corners=True)
                    a = gblur(a, 2 * s.sig_def[k])[0, 0]
                    L = L * (1 - a) + lash * a
            return L
        for tau in taus:
            if torch.is_grad_enabled() and CHECKPOINT:
                tt = tau if torch.is_tensor(tau) else torch.tensor(float(tau), device=dev)
                acc = acc + torch.utils.checkpoint.checkpoint(sub, tt, A, lash, use_reentrant=False)
            else: acc = acc + sub(tau, A, lash)
        L = acc / len(taus) * torch.exp(Fn.interpolate(s.bias[t:t + 1], size=acc.shape, mode="bilinear", align_corners=True)[0, 0])
        L = gblur(L[None, None], 2 * SIG0)
        L = Fn.avg_pool2d(L, 2)[0, 0]
        with torch.no_grad(): src_m = s.back_map(s.fwd_disp(float(t)), q)[0]
        return enc(L, s.gam), src_m[::2, ::2] * 0.5 + src_m[1::2, 1::2] * 0.5
    def _norm_bgfix(s, xy):
        x0, x1, y0, y1 = s.box; gx = (xy[..., 0] - x0) / (x1 - 1 - x0) * 2 - 1; gy = (xy[..., 1] - y0) / (y1 - 1 - y0) * 2 - 1
        return torch.stack([gx, gy], -1)
    def priors(s, lam_s, lam_tv, lam_bg, lam_pose):
        r = lam_pose * (s.dpose[:, 0] ** 2 / 1.0 ** 2 + s.dpose[:, 1] ** 2 / 0.3 ** 2 + s.dpose[:, 2] ** 2 / 0.3 ** 2).sum()
        if s.use_alpha and not hasattr(s, "Amap"):
            A = s.alpha(); r = r + lam_s * A.mean() + lam_tv * ((A[..., 1:, :] - A[..., :-1, :]).abs().mean() + (A[..., :, 1:] - A[..., :, :-1]).abs().mean())
        if s.bg_mode == "coarse":
            b = s.bg; r = r + lam_bg * (((b[..., 1:, :] - b[..., :-1, :]) ** 2).mean() + ((b[..., :, 1:] - b[..., :, :-1]) ** 2).mean())
        return r

# ------------------------------------------------------------------------------------------------------- frame boxes, masks
def frame_box(M, t, margin=40):
    """video-px box containing the ROI moved to frame t (skin layer, whole exposure)"""
    R = M.R; ys, xs = np.where(R.roi > 0); sel = np.random.default_rng(0).choice(len(xs), min(4000, len(xs)), replace=False)
    pts = T64(np.c_[xs[sel], ys[sel]]); out = []
    with torch.no_grad():
        for tau in (t - 0.5, t, t + 0.5):                      # independent of e: every predictor is scored on the same pixels
            D = M.fwd_disp(tau)[0].permute(2, 0, 1)[None]
            d = Fn.grid_sample(D, M._norm_node(pts)[None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T
            out.append((pts + d).cpu().numpy())
    P = np.concatenate(out)
    X0 = int(max(0, P[:, 0].min() - margin)); X1 = int(min(WPIC, P[:, 0].max() + margin)); Y0 = int(max(0, P[:, 1].min() - margin)); Y1 = int(min(HPIC, P[:, 1].max() + margin))
    return X0, X1, Y0, Y1

def eval_mask(R, src_mid, obs):
    """pixels of the frame whose skin-layer source (mid exposure) lies in the steady ROI (eroded 4 px), not glint / hot pixel"""
    roi = cv2.erode(R.roi, np.ones((9, 9), np.uint8)); s = src_mid.detach().cpu().numpy(); xi = np.round(s[..., 0]).astype(int); yi = np.round(s[..., 1]).astype(int)
    ok = (xi >= 0) & (xi < WPIC) & (yi >= 0) & (yi < HPIC); m = np.zeros(xi.shape, bool); m[ok] = roi[yi[ok], xi[ok]] > 0
    return m & ~glint_mask(obs)
