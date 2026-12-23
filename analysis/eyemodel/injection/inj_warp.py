"""INJECTION: the warp operator. Moves the pupil boundary of a REAL frame by a known amount, in the camera's own pixel
domain (the H.264 luma plane Y, before the pipeline's gray conversion), and leaves glints, lids and bright lashes over
the pupil as they were.

Geometry (per frame): pupil centre c and a smooth boundary radius Rh(theta) (Fourier k <= 4 fit of the record's own
gradient profile at that frame, interpolated in time between analysis frames). Angles follow the record's r(theta)
convention: theta in image coordinates, x = cx + r cos(theta), y = cy + r sin(theta) (y down; 90 deg = image-down,
180 deg = image-left, 270 deg = image-up).

Displacement field u(p) (backward map: out(p) = in(p - u(p))):
  shape modes  u = delta(theta_p) * w(r_p) * (cos theta_p, sin theta_p)      radial, delta(theta) in px at the boundary
  translation  u = A (cos phi, sin phi) * w(r_p)                              a rigid shift of pupil + inner iris
  w(r) = 1 on a flat band Rh(theta) - BIN .. Rh(theta) + BOUT (so a boundary point at Rh moves EXACTLY delta), then a
  raised-cosine taper to 0 over TIN px inward (inside the pupil) and TOUT px outward (inner iris). The field is 0 from
  Rh + BOUT + TOUT on, which is well inside the limbus for every subject (iris band >= ~150 px).
Restored to the original pixels after warping (never warped):
  * glints: Y > GLINT_Y in the original OR the warped frame, dilated by 4 px
  * the upper lid: y < border(x) + LIDPAD, border = the record's corrected two-line lid border (LID_COVARIATE/s90border)
  * bright lashes over the pupil: inside the pupil (r < Rh - 25 px, clear of the blurred edge, 11-22 px wide), Y > pupil median + LASH_DY
Interpolation: Lanczos-4 (cv2.remap), only on the ROI around the pupil; with zero displacement the frame is untouched
bit for bit."""
import numpy as np, cv2

BIN, BOUT, TIN, TOUT = 15.0, 15.0, 40.0, 40.0
GLINT_Y, LIDPAD, LASH_DY = 175, 2.0, 15

def bump(theta_deg, centre_deg, half_width_deg):
    """raised-cosine sector bump: 1 at centre, 0 at +-half_width (FWHM = half_width)"""
    d = (np.asarray(theta_deg) - centre_deg + 180.0) % 360.0 - 180.0
    return np.where(np.abs(d) < half_width_deg, np.cos(np.pi * d / (2 * half_width_deg)) ** 2, 0.0)

def delta_profile(mode, A, Rh=None):
    """delta(theta) at 360 integer angles (px) for a shape mode; None for translation modes"""
    th = np.arange(360.0)
    if mode == "zero": return np.zeros(360)
    if mode == "scale":   # pure size: r -> r (1 + A / mean Rh): every boundary point moves proportionally, mean move = A
        return A * Rh / np.mean(Rh)
    if mode == "const": return np.full(360, float(A))
    if mode == "cos1": return A * np.cos(np.radians(th))
    if mode == "cos2": return A * np.cos(2 * np.radians(th))
    if mode.startswith("sec"):   # sec<angle>[w<halfwidth>]
        s = mode[3:]; hw = 45.0
        if "w" in s: s, hw = s.split("w"); hw = float(hw)
        return A * bump(th, float(s), hw)
    if mode.startswith("trans"): return None
    raise ValueError(mode)

def _taper(z):  # 1 at z<=0, 0 at z>=1, raised cosine
    z = np.clip(z, 0, 1); return np.float32(0.5) * (1 + np.cos(np.float32(np.pi) * z))

def warp_Y(Y, cx, cy, Rh, mode, A, border=None):
    """Y: uint8 luma (H, W). Rh: 360 boundary radii (record convention). Returns (warped Y, info dict)."""
    if A == 0 or mode == "zero": return Y, dict(changed=0)
    H, W = Y.shape; Rmax = float(np.max(Rh)) + BOUT + TOUT + 4 + abs(A)
    x0, x1 = int(max(0, np.floor(cx - Rmax))), int(min(W, np.ceil(cx + Rmax) + 1))
    y0, y1 = int(max(0, np.floor(cy - Rmax))), int(min(H, np.ceil(cy + Rmax) + 1))
    xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    dx, dy = xs - np.float32(cx), ys - np.float32(cy); r, th = cv2.cartToPolar(dx, dy, angleInDegrees=True); th = th % np.float32(360.0)
    Rh = np.asarray(Rh, np.float32)
    # Rh at each pixel's angle (linear interpolation, periodic)
    i0 = np.floor(th).astype(int) % 360; f = th - np.floor(th); i1 = (i0 + 1) % 360
    Rp = Rh[i0] * (1 - f) + Rh[i1] * f
    z = np.maximum((Rp - BIN - r) / np.float32(TIN), (r - Rp - BOUT) / np.float32(TOUT))   # <=0 on the flat band
    w = _taper(z).astype(np.float32)
    if mode.startswith("trans"):
        phi = np.radians(float(mode[5:]) if len(mode) > 5 else 0.0)
        ux, uy = A * np.cos(phi) * w, A * np.sin(phi) * w
    else:
        d = delta_profile(mode, A, Rh); dp = d[i0] * (1 - f) + d[i1] * f
        cth, sth = np.where(r > 0, dx / np.maximum(r, 1e-9), 0), np.where(r > 0, dy / np.maximum(r, 1e-9), 0)
        ux, uy = dp * w * cth, dp * w * sth
    mx = (xs - ux).astype(np.float32); my = (ys - uy).astype(np.float32)
    roi = Y[y0:y1, x0:x1]
    # remap in full-frame coordinates so that sampling near the ROI edge uses real neighbours
    out_roi = cv2.remap(Y, mx, my, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    keep = np.zeros(roi.shape, bool)
    gl = (roi > GLINT_Y) | (out_roi > GLINT_Y)
    if gl.any(): keep |= cv2.dilate(gl.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if border is not None and np.all(np.isfinite(border)):
        keep |= ys < np.polyval(border, xs) + LIDPAD
    inner = r < Rp - 25
    if inner.sum() > 50:
        pm = np.median(roi[inner]); keep |= inner & (roi > pm + LASH_DY)
    keep |= (np.abs(ux) < 1e-4) & (np.abs(uy) < 1e-4)
    new = np.where(keep, roi, out_roi)
    Yo = Y.copy(); Yo[y0:y1, x0:x1] = new
    return Yo, dict(changed=int((new != roi).sum()), roi=(x0, y0, x1, y1), kept_glint=int(gl.sum()))
