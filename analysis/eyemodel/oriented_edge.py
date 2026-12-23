"""Oriented (tangent-steered) pupil-edge boundary, 2026-12-23.

Why: lashes and lash shadows cross the upper pupil edge obliquely or radially. A purely radial edge search
(grad_edge_boundary in iris_inspect_qt.py: one 1-D derivative per ray) takes any dark->bright step it meets on
the ray, so a lash crossing the edge pulls single rays in or out. The pupil margin is a long, smooth curve; a lash
is a thin line at a steep angle to it. An edge filter that is ELONGATED ALONG THE BOUNDARY TANGENT and
differentiates ACROSS it (normal direction) integrates the margin over its length but meets a crossing lash only over
the lash's width, so the lash's contribution is diluted by ~(lash width)/(filter length).

How: the image is resampled in ellipse-normal coordinates (theta, d) around the locator ellipse: a point at angle
theta, offset d from the ellipse radius rho(theta), sits at centre + (rho(theta) + d) * (cos theta, sin theta). In
these coordinates the pupil boundary is a near-horizontal line (d ~ const), so the filter steered to the local
tangent is SEPARABLE:
    across (d):      odd kernel: derivative-of-Gaussian (sigma_n)  [kernel='dog', the steerable odd filter
                     of Freeman & Adelson 1991]   or an odd-phase Gabor (kernel='gabor', carrier 4*sigma_n)
    along  (theta):  Gaussian with sigma_t px of ARC LENGTH (converted to angle per ray from rho(theta)),
                     weighted (normalised convolution) so glint / out-of-frame samples carry no weight.
Kernels are scaled so a unit-slope ramp gives response 1 (grey levels per px), i.e. the response is in the same
units as grad_edge_boundary's min_grad. Per output angle the edge is the maximum positive (dark pupil -> bright
iris) response within +-win px of the ellipse, refined to sub-sample by a parabola, exactly as the radial method.

Optional k-frame stacking (stack_on_pupil): neighbouring video frames are aligned to the current frame's pupil by
phase correlation on a pupil-centred crop, then averaged. Lashes ride on the lid, not the globe, so when the eye moves
relative to the lid they decorrelate under the pupil alignment and are blurred out; sensor/codec noise drops ~1/sqrt(k).

Interface = grad_edge_boundary's: returns (pts (nang x 2, full-frame px), weak (nang bool)) so it drops into the
GUI's analyze() pipeline (glare / stuck pixel / lid / spike masks are applied downstream, unchanged). With
return_info=True also a dict: resp (edge response per angle, grey/px), support (fraction of the tangent kernel's
weight that was usable), d (offset from the locator ellipse, px).

This module does NOT touch the GUI; the benchmark (BENCHMARK/pupil_edge) injects it into analyze().
"""
import numpy as np
import cv2
from scipy.ndimage import correlate1d

LOG_OFS = 12.0          # same as iris_inspect_qt.LOG_OFS


def _odd_kernel(sigma_s, kernel="dog"):
    """Odd (antisymmetric) 1-D kernel in SAMPLE units, scaled so a unit-slope ramp (1 per sample) -> 1."""
    h = int(np.ceil(4 * sigma_s)); u = np.arange(-h, h + 1, dtype=np.float64)
    G = np.exp(-0.5 * (u / sigma_s) ** 2)
    if kernel == "gabor":
        w = np.sin(2 * np.pi * u / (4.0 * sigma_s)) * G
    else:
        w = u * G
    return w / np.sum(w * u)


def oriented_edge_boundary(img, cx, cy, A, B, phi, glint_th=200, win=28, min_grad=1.5, nang=360, log=False,
                           sigma_n=1.5, sigma_t=6.0, kernel="dog", oversample=4, dr=0.5, bad=None,
                           min_support=0.5, return_info=False):
    """img: 2-D uint8/float frame (or an aligned stack mean). (cx, cy, A, B, phi): locator ellipse (semi-axes, rad).
    bad: optional bool mask of unusable pixels (e.g. glints across a stack); pixels > glint_th are always unusable.
    Returns (pts, weak) [, info] like grad_edge_boundary; angles at half-bin offsets (theta_i = (i + 0.5) * 360/nang)."""
    H, W = img.shape
    f = img.astype(np.float32)
    if log:
        f = np.log(f + LOG_OFS) * 100.0
    nf = nang * oversample
    angs_out = np.linspace(0, 2 * np.pi, nang, endpoint=False) + np.pi / nang
    angs = np.linspace(0, 2 * np.pi, nf, endpoint=False) + np.pi / nang      # every oversample-th == output angle
    rho = 1.0 / np.sqrt((np.cos(angs - phi) / A) ** 2 + (np.sin(angs - phi) / B) ** 2)
    sn = sigma_n / dr
    kn = _odd_kernel(sn, kernel)
    m = len(kn) // 2 + 2
    d = np.arange(-win - m * dr, win + m * dr + dr / 2, dr)                  # offsets from the ellipse (px)
    R = rho[:, None] + d[None, :]
    X = (cx + R * np.cos(angs)[:, None]).astype(np.float32); Y = (cy + R * np.sin(angs)[:, None]).astype(np.float32)
    P = cv2.remap(f, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # usable samples: in frame, not glint (raw value), not in the bad mask; glint pixels dilated 1 px
    gl = (img > glint_th) if img.dtype == np.uint8 else (img > glint_th)
    if bad is not None: gl = gl | bad
    gl = cv2.dilate(gl.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    inb = (X >= 1) & (X < W - 2) & (Y >= 1) & (Y < H - 2)
    Xi = np.clip(np.round(X).astype(int), 0, W - 1); Yi = np.clip(np.round(Y).astype(int), 0, H - 1)
    ok = inb & ~gl[Yi, Xi]
    # across-edge odd filter (sample units -> divide by dr for grey/px); valid only if its whole support is usable
    D = correlate1d(P, kn, axis=1, mode="nearest") / dr
    okD = correlate1d((~ok).astype(np.float32), np.ones(len(kn), np.float32), axis=1, mode="constant") == 0
    # along-tangent Gaussian, sigma_t px of arc -> per-ray angular sigma; rho varies little round an ellipse, so use
    # the mean arc step for the kernel (ellipse axial ratio of our pupils < 1.2 -> < 10 % change in arc sigma)
    dth = 2 * np.pi / nf; st = sigma_t / (np.mean(rho) * dth)
    if sigma_t > 0:
        h = int(np.ceil(3 * st)); u = np.arange(-h, h + 1); gt = np.exp(-0.5 * (u / st) ** 2); gt /= gt.sum()
        wD = okD.astype(np.float32)
        num = correlate1d(D * wD, gt, axis=0, mode="wrap"); den = correlate1d(wD, gt, axis=0, mode="wrap")
        Dt = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0); sup = den
    else:
        Dt = np.where(okD, D, 0.0); sup = okD.astype(np.float32)
    # search band |d| <= win, output angles only
    rows = np.arange(0, nf, oversample)
    band = (d >= -win) & (d <= win); jb = np.where(band)[0]
    Db = Dt[rows][:, jb]; Sb = sup[rows][:, jb]
    Db = np.where(Sb >= min_support, Db, -np.inf)
    K = np.argmax(Db, 1); r_ = np.arange(nang); gk = Db[r_, K]
    weak = ~(gk >= min_grad)
    inner = (K > 0) & (K < len(jb) - 1)
    Km = np.clip(K - 1, 0, len(jb) - 1); Kp = np.clip(K + 1, 0, len(jb) - 1)
    a0 = np.where(np.isfinite(Db[r_, Km]), Db[r_, Km], gk); a2 = np.where(np.isfinite(Db[r_, Kp]), Db[r_, Kp], gk)
    den2 = a0 - 2 * gk + a2; big = np.abs(den2) > 1e-9
    sub = np.where(big & inner & ~weak, 0.5 * (a0 - a2) / np.where(big, den2, 1.0), 0.0)
    sub = np.clip(np.nan_to_num(sub), -0.5, 0.5)
    dstar = d[jb][K] + sub * dr
    rstar = rho[rows] + dstar
    pts = np.stack([cx + rstar * np.cos(angs_out), cy + rstar * np.sin(angs_out)], 1).astype(float)
    if not return_info:
        return pts, weak
    return pts, weak, dict(resp=np.where(np.isfinite(gk), gk, 0.0), support=Sb[r_, K], d=dstar)


def stack_on_pupil(frames, ref, cx, cy, Rr, max_shift=12.0, min_resp=0.1):
    """Average frames aligned to frames[ref] on the pupil. Shift per frame by phase correlation on a crop of
    side ~2.6 Rr centred on (cx, cy) (pupil + inner iris; the lid enters only at the top). Frames whose shift exceeds
    max_shift or whose correlation peak is < min_resp are LEFT OUT (reported in info). Returns (mean float32 image,
    union glint mask of the aligned frames (bool), info dict(shifts, used))."""
    g0 = frames[ref].astype(np.float32); H, W = g0.shape
    h = int(min(1.3 * Rr + 20, cx, cy, W - cx - 1, H - cy - 1))
    if h < 32 or len(frames) == 1:
        return g0, frames[ref] > 200, dict(shifts=[(0.0, 0.0)], used=[ref], resp=[1.0])
    x0, y0 = int(cx) - h, int(cy) - h
    win = cv2.createHanningWindow((2 * h, 2 * h), cv2.CV_32F)
    c0 = g0[y0:y0 + 2 * h, x0:x0 + 2 * h]
    acc = g0.copy(); cnt = 1; used = [ref]; shifts = [(0.0, 0.0)]; resps = [1.0]; glm = frames[ref] > 200
    for i, g in enumerate(frames):
        if i == ref: continue
        gi = g.astype(np.float32); c1 = gi[y0:y0 + 2 * h, x0:x0 + 2 * h]
        (sx, sy), resp = cv2.phaseCorrelate(c0, c1, win)          # c1 is c0 shifted by (sx, sy)
        if not (np.hypot(sx, sy) <= max_shift and resp >= min_resp):
            shifts.append((float(sx), float(sy))); resps.append(float(resp)); continue
        M = np.float32([[1, 0, -sx], [0, 1, -sy]])
        al = cv2.warpAffine(gi, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        acc += al; cnt += 1; used.append(i); shifts.append((float(sx), float(sy))); resps.append(float(resp))
        glm |= cv2.warpAffine((g > 200).astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    return acc / cnt, glm, dict(shifts=shifts, used=used, resp=resps)
