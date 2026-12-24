"""camera_design/cd_measure.py -- measurements on SYNTHETIC frames (no study data): radial pupil / limbus edges, template fits,
glint centroids, a Hessian ridge detector for lashes and its scoring against the renderer's ground truth."""
import math, numpy as np, torch
import torch.nn.functional as Fn

def _blur(img, s):
    if s <= 0.05: return img
    r = int(math.ceil(3 * s)); x = torch.arange(-r, r + 1, dtype=img.dtype, device=img.device); k = torch.exp(-0.5 * (x / s) ** 2); k /= k.sum()
    im = Fn.conv2d(Fn.pad(img[None, None], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return Fn.conv2d(Fn.pad(im, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))[0, 0]

def sample(img, x, y):
    """bilinear samples of img (h, w) at pixel-centre coordinates x, y (any shape; pixel i covers [i, i+1))"""
    h, w = img.shape; gx = (x / w) * 2 - 1; gy = (y / h) * 2 - 1
    g = torch.stack([gx, gy], -1).reshape(1, -1, 1, 2).to(img.dtype)
    return Fn.grid_sample(img[None, None], g, mode="bilinear", padding_mode="border", align_corners=False).reshape(x.shape)

def radial_edges(img, cx, cy, r_lo, r_hi, th, sat, polarity=+1, step=0.25, smooth=0.7):
    """edge radius along rays from (cx, cy) at image angles th (rad; image y down): the extremum of polarity * d(img)/dr,
    sub-pixel by a parabola; invalid where a saturated sample (>= sat) lies within 4 px of the edge (glints)."""
    im = _blur(img, smooth); dev = img.device
    r = torch.arange(r_lo, r_hi, step, device=dev, dtype=img.dtype); TH = torch.as_tensor(th, dtype=img.dtype, device=dev)
    X = cx + r[None] * torch.cos(TH)[:, None]; Y = cy + r[None] * torch.sin(TH)[:, None]
    prof = sample(im, X, Y); raw = sample(img, X, Y)
    g = (prof[:, 2:] - prof[:, :-2]) / (2 * step) * polarity
    i = g.argmax(1).clamp(1, g.shape[1] - 2); gi = g.gather(1, i[:, None])[:, 0]
    gm, gp = g.gather(1, (i - 1)[:, None])[:, 0], g.gather(1, (i + 1)[:, None])[:, 0]
    den = gm - 2 * gi + gp; off = torch.where(den.abs() > 1e-9, 0.5 * (gm - gp) / den, torch.zeros_like(den)).clamp(-1, 1)
    re = r_lo + (i.float() + 1 + off) * step
    near = ((r[None] - re[:, None]).abs() < 4.0) & (raw >= sat)
    ok = ~near.any(1) & (gi > 0)
    return re.cpu().numpy(), ok.cpu().numpy(), gi.cpu().numpy()

def robust_lsq(A, y, w0=None, it=4, c=2.5):
    w = np.ones(len(y)) if w0 is None else w0.astype(float)
    for _ in range(it):
        sw = np.sqrt(w); beta, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        res = y - A @ beta; s = 1.4826 * np.median(np.abs(res[w > 0])) + 1e-9
        w = (w0 if w0 is not None else 1.0) * np.minimum(1, c * s / np.maximum(np.abs(res), 1e-12))
    return beta, res, s

def pupil_measure(img, c0, r_guess, sat, templates, polarity=+1, nang=360, iters=2):
    """radial pupil edge -> joint robust fit r(th) = c0 + a1 cos + b1 sin + sum_j beta_j T_j(th) + Fourier k=2..4 (if not templates).
    templates: list of callables T(th_img) (unit amplitude). Returns dict(cx, cy, r0, beta (list, px), valid fraction, r, th, ok)."""
    th = np.linspace(0, 2 * np.pi, nang, endpoint=False); cx, cy = c0
    # stage 1: dark (or bright) pupil AREA inside 1.45 r_guess -> initial centre and radius (robust at low SNR)
    h, w = img.shape; sm = _blur(img, 2.0); yy, xx = torch.meshgrid(torch.arange(h, dtype=img.dtype), torch.arange(w, dtype=img.dtype), indexing="ij")
    disk = ((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) < (1.45 * r_guess) ** 2
    vals = sm[disk]; lo, med = torch.quantile(vals, 0.02), torch.median(vals)
    m = disk & ((sm < 0.5 * (lo + med)) if polarity > 0 else (sm > 0.5 * (torch.quantile(vals, 0.98) + med)))
    if int(m.sum()) > 50:
        cx, cy = float(xx[m].mean() + 0.5), float(yy[m].mean() + 0.5); r_guess = math.sqrt(float(m.sum()) / math.pi)
    # stage 2: radial gradient edges in a +-15 % window, iterated on the fitted centre / radius
    for k in range(iters + 1):
        re, ok, _ = radial_edges(img, cx, cy, 0.85 * r_guess, 1.15 * r_guess, th, sat, polarity, smooth=1.0)
        A = np.stack([np.ones_like(th), np.cos(th), np.sin(th)], 1)
        beta, res, s = robust_lsq(A[ok], re[ok])
        if k < iters: cx, cy, r_guess = cx + beta[1], cy + beta[2], beta[0]
    cols = [np.ones_like(th), np.cos(th), np.sin(th)] + [Tj(th) for Tj in templates]
    A = np.stack(cols, 1); beta, res, s = robust_lsq(A[ok], re[ok])
    return dict(cx=cx + beta[1], cy=cy + beta[2], r0=beta[0], beta=beta[3:].tolist(), valid=float(ok.mean()), sres=float(s), r=re, th=th, ok=ok)

def limbus_measure(img, cx, cy, R_guess, sat, half_width_deg=45, nang=120):
    """limbus edge on the nasal and temporal arcs only (+-45 deg about horizontal; the lids cover the rest): circle fit (centre, radius)"""
    a = np.radians(np.linspace(-half_width_deg, half_width_deg, nang // 2))
    th = np.concatenate([a, np.pi + a])
    def circle(x, y):
        A = np.stack([x, y, np.ones_like(x)], 1); b = x * x + y * y; w = np.ones(len(x))
        for _ in range(4):                                              # robust Kasa circle fit
            sw = np.sqrt(w); p, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
            xc, yc = p[0] / 2, p[1] / 2; R = math.sqrt(max(p[2] + xc * xc + yc * yc, 1e-9))
            res = np.hypot(x - xc, y - yc) - R; s = 1.4826 * np.median(np.abs(res)) + 1e-9; w = np.minimum(1, 2.5 * s / np.maximum(np.abs(res), 1e-12))
        return xc, yc, R, s
    re, ok, _ = radial_edges(img, cx, cy, 0.8 * R_guess, 1.2 * R_guess, th, sat, +1, step=0.33, smooth=2.0)
    xc, yc, R, s = circle((cx + re * np.cos(th))[ok], (cy + re * np.sin(th))[ok])
    # second pass: rays from the fitted limbus centre, a +-6 % window around the fitted radius
    re, ok, _ = radial_edges(img, xc, yc, 0.94 * R, 1.06 * R, th, sat, +1, step=0.25, smooth=2.0)
    px, py = xc + re * np.cos(th), yc + re * np.sin(th)
    xc2, yc2, R2, s = circle(px[ok], py[ok])
    # arc centroids (robust medians): the well-determined gaze features (the side arcs fix y poorly through a circle fit)
    n2 = len(th) // 2; okR, okL = ok[:n2], ok[n2:]
    xr, yr = (np.median(px[:n2][okR]), np.median(py[:n2][okR])) if okR.any() else (np.nan, np.nan)
    xl, yl = (np.median(px[n2:][okL]), np.median(py[n2:][okL])) if okL.any() else (np.nan, np.nan)
    return dict(x=xc2, y=yc2, R=R2, sres=float(s), valid=float(ok.mean()), ax=0.5 * (xr + xl), ay=0.5 * (yr + yl), aw=xr - xl, ady=yr - yl)

def glints(img, sat, min_area=2):
    import cv2
    m = (img.cpu().numpy() >= sat).astype(np.uint8); n, lab, stats, cen = cv2.connectedComponentsWithStats(m, 8)
    out = [(cen[i][0], cen[i][1], stats[i][4]) for i in range(1, n) if stats[i][4] >= min_area]
    return sorted(out, key=lambda g: -g[2])

# ------------------------------------------------------------------------------------------------------------------- lash ridges
def ridges(img, sigma, k_thr=6.0):
    """dark-line ridge points: Hessian at scale sigma, strength = sigma^2 * largest eigenvalue (positive across a dark line),
    non-maximum suppression across the line, sub-pixel offset. Returns (n, 2) points (pixel-centre coords), strength, normals."""
    im = _blur(img, sigma)
    dxx = im[1:-1, 2:] - 2 * im[1:-1, 1:-1] + im[1:-1, :-2]; dyy = im[2:, 1:-1] - 2 * im[1:-1, 1:-1] + im[:-2, 1:-1]
    dxy = 0.25 * (im[2:, 2:] - im[2:, :-2] - im[:-2, 2:] + im[:-2, :-2])
    dx = 0.5 * (im[1:-1, 2:] - im[1:-1, :-2]); dy = 0.5 * (im[2:, 1:-1] - im[:-2, 1:-1])
    tr = dxx + dyy; det = dxx * dyy - dxy * dxy; disc = torch.sqrt(((dxx - dyy) / 2) ** 2 + dxy * dxy)
    l1 = tr / 2 + disc                                                   # largest eigenvalue
    nx = dxy; ny = l1 - dxx; nn = torch.sqrt(nx * nx + ny * ny); alt = nn < 1e-9
    nx = torch.where(alt, torch.ones_like(nx), nx / nn.clamp(min=1e-12)); ny = torch.where(alt, torch.zeros_like(ny), ny / nn.clamp(min=1e-12))
    S = sigma * sigma * l1
    noise = 1.4826 * torch.median((S - torch.median(S)).abs()) + 1e-9
    h, w = S.shape; yy, xx = torch.meshgrid(torch.arange(h, device=img.device), torch.arange(w, device=img.device), indexing="ij")
    Sp = sample(S, (xx + nx + 0.5), (yy + ny + 0.5)); Sm = sample(S, (xx - nx + 0.5), (yy - ny + 0.5))
    keep = (S > k_thr * noise) & (S >= Sp) & (S >= Sm)
    # sub-pixel offset along n: t = -(g.n) / (n^T H n)
    gn = dx * nx + dy * ny; t = (-gn / l1.clamp(min=1e-9)).clamp(-0.5, 0.5)
    px = (xx + 1 + t * nx + 0.5)[keep]; py = (yy + 1 + t * ny + 0.5)[keep]
    return torch.stack([px, py], -1).cpu().numpy(), S[keep].cpu().numpy(), torch.stack([nx[keep], ny[keep]], -1).cpu().numpy(), float(noise)

def score_ridges(pts, gt_xy, gt_lab, tol, min_len_px=20.0, cover_frac=0.5, amb=0.5):
    """assign ridge points to ground-truth lash centre-line samples (gt_xy (m, 2), labels (m)): a point goes to the nearest lash if within
    tol and the nearest OTHER lash is > amb px farther (unambiguous). Lash recalled if >= cover_frac of its samples have an assigned
    point of the same lash within tol. Returns recall over lashes with visible length >= min_len_px, perpendicular error rms (px),
    ridge precision (fraction of ridge points within tol of any lash), and the per-lash covered fraction."""
    from scipy.spatial import cKDTree
    labs = np.unique(gt_lab); tree = cKDTree(gt_xy)
    if len(pts) == 0: return dict(recall=0.0, n_lashes=int(len(labs)), perp_rms=float("nan"), precision=float("nan"), cover={})
    d, idx = tree.query(pts, k=min(24, len(gt_xy)))
    l = gt_lab[idx]; l1 = l[:, 0]; d1 = d[:, 0]
    other = np.where(l != l1[:, None], d, np.inf).min(1)
    assigned = (d1 < tol) & (other - d1 > amb)
    precision = float((d1 < tol).mean())
    # coverage: GT samples with an assigned point of the same label within tol
    cover = {}; seglen = {}
    ptree = cKDTree(pts[assigned]) if assigned.any() else None; plab = l1[assigned]
    for lb in labs:
        m = gt_lab == lb; xy = gt_xy[m]
        L = float(np.sum(np.hypot(*np.diff(xy, axis=0).T))) if len(xy) > 1 else 0.0; seglen[lb] = L
        if ptree is None: cover[lb] = 0.0; continue
        nb = ptree.query_ball_point(xy, tol)
        cover[lb] = float(np.mean([any(plab[j] == lb for j in q) for q in nb]))
    elig = [lb for lb in labs if seglen[lb] >= min_len_px]
    recall = float(np.mean([cover[lb] >= cover_frac for lb in elig])) if elig else float("nan")
    # perpendicular error: distance from assigned points to their lash's polyline (dense samples => nearest-sample distance)
    perp = d1[assigned]
    return dict(recall=recall, n_lashes=len(elig), perp_rms=float(np.sqrt(np.mean(perp ** 2))) if len(perp) else float("nan"),
                precision=precision, cover={int(k): v for k, v in cover.items()})
