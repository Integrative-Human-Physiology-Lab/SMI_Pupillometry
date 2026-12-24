"""PUPIL_LASHAWARE render layer: lash strands -> camera transmission at arbitrary pixel positions (CPU).

This is a numpy port of the camera-ray part of the fast shader renderer (analysis/eyemodel/shader_render/sr_kernels.cu,
cov2d + k_raster2d): analytic coverage of a tapered segment's box profile (full projected width w) convolved with a Gaussian
(sigma^2 = defocus^2 + PSF^2 + 1/12 pixel footprint), capsule distance to the segment, per-lash union = max over its segments,
lashes compose by transmission products. The GPU kernel is not used here (CPU first; the GPU was held by the Unity window).
port check: la_render.selftest() compares this port with a brute-force supersampled box-blur of the same capsule.

Strand dict (crop pixel coordinates):
  P   (K, 2) centre-line polyline (x right, y down)
  w   (K,) full box width in px (model lashes: w_mm F / z) -- or None for an empirical Gaussian line (data-driven strands)
  s   (K,) blur sigma across, px (defocus + PSF; or the measured line sigma)
  rho opacity (model lashes) -- or Tc, the measured centre transmission in linear light (data-driven)
  kappa0, kappa_sd   prior mean / SD of the additive radiance term in grey (a bright lash highlight over the dark pupil)
  p   prior probability that the strand is there (motion evidence for data-driven strands; placement prior for model lashes)
  dpos  positional uncertainty (px) along the normal: hypotheses at -dpos, 0, +dpos
  kind  'model' | 'data'"""
import numpy as np
from scipy.special import erf

GAM = 0.45

def _seg_dist(px, py, ax, ay, bx, by):
    ex, ey = bx - ax, by - ay; L2 = max(ex * ex + ey * ey, 1e-12)
    h = np.clip(((px - ax) * ex + (py - ay) * ey) / L2, 0.0, 1.0)
    dx = px - ax - h * ex; dy = py - ay - h * ey
    return np.sqrt(dx * dx + dy * dy), h

def coverage(st, X, Y, shift=0.0):
    """per-pixel coverage in [0, 1] of one strand at points (X, Y) (any shape); shift moves the strand along its normal (px).
    Model strands: the shader renderer's analytic blurred-box coverage (unnormalised; opacity applied by the caller).
    Data strands: a Gaussian line normalised to 1 at the centre (its measured sigma), the measured darkness applied by the caller."""
    P = np.asarray(st['P'], float)
    if shift != 0.0:
        P = P + shift * normals(P)
    m = np.zeros(np.shape(X), np.float64); X = np.asarray(X, float); Y = np.asarray(Y, float)
    for i in range(len(P) - 1):
        ax, ay = P[i]; bx, by = P[i + 1]
        r_ = 3.5 * max(st['s'][i], st['s'][i + 1]) + 0.5 * (max(st['w'][i], st['w'][i + 1]) if st.get('w') is not None else 0) + 2
        sel = (X > min(ax, bx) - r_) & (X < max(ax, bx) + r_) & (Y > min(ay, by) - r_) & (Y < max(ay, by) + r_)
        if not sel.any(): continue
        d, h = _seg_dist(X[sel], Y[sel], ax, ay, bx, by)
        s = st['s'][i] + h * (st['s'][i + 1] - st['s'][i])
        if st.get('w') is None:
            c = np.exp(-0.5 * (d / s) ** 2)          # capsule (rounded) ends; strands are extended past the annulus anyway
        else:
            w = 0.5 * (st['w'][i] + h * (st['w'][i + 1] - st['w'][i])); sg = np.sqrt(s * s + 1.0 / 12.0) * np.sqrt(2.0)
            c = 0.5 * (erf((w - d) / sg) + erf((w + d) / sg))
        m[sel] = np.maximum(m[sel], c)
    return m

def normals(P):
    P = np.asarray(P, float); t = np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.stack([-t[:, 1], t[:, 0]], 1)

def layer(strands, X, Y, shift_scale=0.0, dark_exp=1.0):
    """multiplicative grey factor M (= T^0.45 in grey above black) and the additive basis u (sum of normalised coverages) for a
    set of strands at points (X, Y). shift_scale in {-1, 0, +1} moves every strand by shift_scale * its dpos."""
    logT = np.zeros(np.shape(X)); u = np.zeros(np.shape(X))
    for st in strands:
        c = coverage(st, X, Y, shift_scale * st.get('dpos', 0.0))
        if st['kind'] == 'model':
            a = np.clip(1 - (1 - np.clip(st['rho'] * c, 0, 0.999)) ** dark_exp, 0, 0.999); logT += np.log1p(-a)
            u += c
        else:
            a = (1.0 - st['Tc'] ** dark_exp) * c; logT += np.log1p(-np.clip(a, 0, 0.999))
            u += c
    return np.exp(GAM * logT), u

def render_map(strands, H, W, shift_scale=0.0):
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    M, u = layer(strands, xs, ys, shift_scale)
    return M, u

def selftest():
    """port check of the analytic coverage against a brute-force 16x supersampled box * Gaussian (the same image model)"""
    from scipy.ndimage import gaussian_filter
    st = dict(P=np.array([[20.0, 10.0], [44.0, 52.0]]), w=np.array([3.0, 3.0]), s=np.array([1.6, 1.6]), rho=1.0, kind='model')
    ss = 16; H = W = 64; yy, xx = np.mgrid[0:H * ss, 0:W * ss] / ss - 0.5 + 0.5 / ss
    d, _ = _seg_dist(xx, yy, 20.0, 10.0, 44.0, 52.0); box = (d <= 1.5).astype(float)
    ref = gaussian_filter(box, 1.6 * ss).reshape(H, ss, W, ss).mean((1, 3))
    ys, xs = np.mgrid[0:H, 0:W].astype(float); c = coverage(st, xs, ys)
    inner = (xs > 25) & (xs < 40)
    return float(np.max(np.abs(c - ref)[inner])), float(np.sqrt(np.mean((c - ref)[inner] ** 2)))

if __name__ == "__main__":
    print("port check max / rms abs coverage difference (segment interior):", selftest())
