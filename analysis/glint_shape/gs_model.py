"""Convolved glint model (image domain) used by GLINT_SHAPE.
grey(x) = clip(BLACK + 241 * Y(x)^GAMMA, 0, 255),  Y = Phi * [E_(A,B,phi) * P_c * G_sigma0 * M_m](x) + Bg(x)
  E   = uniform elliptical source image (semi-axes A >= or < B px, angle phi), unit radiance; Phi = its linear radiance in units
        of the camera's saturation level (Y = 1 <-> grey 255);
  P_c = thin-lens defocus pillbox, diameter c px (geometric blur circle, light_model calibration D 4.49 mm, s 70 mm);
  G   = Gaussian sigma0 (lens + pixel + H.264), M_m = straight motion segment m (2-vector, px) over the exposure.
Rendered in the Fourier domain on a 2x grid, box-averaged to pixels. Saturated pixels (>= SAT_OBS) enter the fit as
CENSORED (only penalised if the model is below the saturation level)."""
import numpy as np
from scipy.special import j1
from scipy.optimize import least_squares
BLACK, GAMMA, SIGMA0 = 14.0, 0.40, 1.7
SAT_OBS = 250.0
NOISE = 3.0

def _jinc(x):
    x = np.asarray(x, float); out = np.ones_like(x); nz = np.abs(x) > 1e-9
    out[nz] = 2 * j1(x[nz]) / x[nz]; return out

class Renderer:
    def __init__(self, s, ss=2):
        self.s, self.ss = s, ss; n = s * ss
        k = np.fft.fftfreq(n, d=1.0 / ss)            # cycles per (original) px
        self.kx, self.ky = np.meshgrid(k, k)
        self.k2 = self.kx ** 2 + self.ky ** 2
        g = (np.arange(n) + 0.5) / ss - 0.5; self.n = n
    def conv(self, x0, y0, A, B, phi, c, sigma0=SIGMA0, m=(0.0, 0.0)):
        """unit-radiance ellipse convolved; returns (s, s) pixel image (box-averaged), value = fraction of radiance"""
        cp, sp = np.cos(phi), np.sin(phi)
        ku = self.kx * cp + self.ky * sp; kv = -self.kx * sp + self.ky * cp
        rho = 2 * np.pi * np.sqrt((A * ku) ** 2 + (B * kv) ** 2)
        F = np.pi * A * B * _jinc(rho)
        kr = np.sqrt(self.k2)
        if c > 1e-3: F = F * _jinc(np.pi * c * kr)
        F = F * np.exp(-2 * np.pi ** 2 * sigma0 ** 2 * self.k2)
        km = self.kx * m[0] + self.ky * m[1]; F = F * np.sinc(km)
        # centre: pixel (x0, y0) of the s x s crop; 2x grid sample j <-> px (j + 0.5)/ss - 0.5
        ox = (x0 + 0.5) * self.ss - 0.5; oy = (y0 + 0.5) * self.ss - 0.5
        F = F * np.exp(-2j * np.pi * (self.kx * ox + self.ky * oy) / self.ss)
        img = np.real(np.fft.ifft2(F)) * self.ss ** 2
        # density per fine sample -> average over the ss x ss fine samples of each pixel
        img = img.reshape(self.s, self.ss, self.s, self.ss).mean((1, 3)) * 1.0
        return img

def to_grey(Y, gamma=GAMMA):
    return np.clip(BLACK + 241.0 * np.clip(Y, 0, None) ** gamma, 0, 255)

def to_lin(g, gamma=GAMMA):
    return np.clip((np.asarray(g, float) - BLACK) / 241.0, 0, None) ** (1 / gamma)

def fit(cr, R, p0, bg, fix=None, gamma=GAMMA, sigma0=SIGMA0, weight=None, motion=False, m_dir=None):
    """cr: grey crop (s x s); bg: linear background image (s x s); p0 dict(x0,y0,A,B,phi,c,lphi[,L]).
    fix: names held at p0. motion: fit a smear length L along unit vector m_dir. Returns dict + residual stats."""
    names = ["x0", "y0", "A", "B", "phi", "c", "lphi"] + (["L"] if motion else [])
    fix = set(fix or [])
    free = [k for k in names if k not in fix]
    obs = cr.astype(float); sat = obs >= SAT_OBS
    w = np.ones_like(obs) if weight is None else weight
    lo = dict(x0=-1e3, y0=-1e3, A=0.3, B=0.3, phi=-10, c=0.0, lphi=-6, L=0.0)
    hi = dict(x0=1e3, y0=1e3, A=60, B=60, phi=10, c=30.0, lphi=12, L=80.0)
    def unpack(v):
        p = dict(p0); p.update(dict(zip(free, v))); return p
    def model(p):
        m = (0.0, 0.0) if not motion else (p["L"] * m_dir[0], p["L"] * m_dir[1])
        Y = np.exp(p["lphi"]) * R.conv(p["x0"], p["y0"], p["A"], p["B"], p["phi"], p["c"], sigma0, m) + bg
        return to_grey(Y, gamma)
    def res(v):
        g = model(unpack(v)); r = (g - obs) / NOISE
        r = np.where(sat, np.minimum(g - SAT_OBS, 0) / NOISE, r)
        return (r * w).ravel()
    x0 = np.array([p0[k] for k in free], float)
    lb = np.array([lo[k] for k in free]); ub = np.array([hi[k] for k in free]); x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
    sol = least_squares(res, x0, bounds=(lb, ub), x_scale="jac", max_nfev=200, diff_step=1e-3)
    p = unpack(sol.x); g = model(p); r = (g - obs); uns = (~sat) & (w > 0)
    p["rms"] = float(np.sqrt(np.mean(r[uns] ** 2))) if uns.any() else np.nan
    p["sat_model"] = int((g >= SAT_OBS).sum()); p["sat_obs"] = int(sat.sum()); p["nfev"] = sol.nfev; p["cost"] = float(sol.cost)
    return p, g
