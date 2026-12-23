"""Item 3: angle- and polarization-dependent reflectance of a generic hot mirror (transfer-matrix method, lossless films).
Generic design (no vendor stack is published): two quarter-wave TiO2/SiO2 stacks (n 2.30 / 1.46, on glass 1.52) designed
at 45 deg AOI with centres chosen so that the 45-deg, unpolarised R > 95 % band spans ~750-1125 nm (Edmund 45-deg hot
mirror spec). Air on the incidence side (the coating faces the eye and the camera)."""
import numpy as np
nH, nL, nS = 2.30, 1.46, 1.52
def tmm(lam, layers, th0, pol, n0=1.0, ns=nS):
    """R for wavelength lam (nm), layers [(n, d_nm)], incidence angle th0 (rad), pol 's'/'p'"""
    lam = np.asarray(lam, float); s0 = n0 * np.sin(th0)
    def eta(n):
        c = np.sqrt(1 - (s0 / n) ** 2 + 0j); return n * c if pol == "s" else n / c
    M = np.broadcast_to(np.eye(2, dtype=complex), lam.shape + (2, 2)).copy()
    for n, d in layers:
        c = np.sqrt(1 - (s0 / n) ** 2 + 0j); dl = 2 * np.pi * n * d * c / lam; e = eta(n)
        L = np.empty(lam.shape + (2, 2), complex); L[..., 0, 0] = np.cos(dl); L[..., 0, 1] = 1j * np.sin(dl) / e
        L[..., 1, 0] = 1j * e * np.sin(dl); L[..., 1, 1] = np.cos(dl); M = M @ L
    e0, es = eta(n0), eta(ns); B = M[..., 0, 0] + M[..., 0, 1] * es; C = M[..., 1, 0] + M[..., 1, 1] * es
    r = (e0 * B - C) / (e0 * B + C); return np.abs(r) ** 2
def qw_stack(lam0, pairs, th_design=np.radians(45)):
    """quarter-wave (HL)^pairs H at lam0 for the design AOI (physical thicknesses)"""
    s0 = np.sin(th_design); out = []
    for i in range(2 * pairs + 1):
        n = nH if i % 2 == 0 else nL; c = np.sqrt(1 - (s0 / n) ** 2); out.append((n, lam0 / (4 * n * c)))
    return out
def design(c1=820.0, c2=1040.0, pairs=14):
    return qw_stack(c1, pairs) + [(nL, 0.5 * c1 / (4 * nL))] + qw_stack(c2, pairs)
def R(lam, aoi_deg, pol="u", layers=None):
    layers = design() if layers is None else layers; th = np.radians(aoi_deg)
    if pol == "u": return 0.5 * (tmm(lam, layers, th, "s") + tmm(lam, layers, th, "p"))
    return tmm(lam, layers, th, pol)
def fresnel(aoi_deg, n=nS, pol="u"):
    th = np.radians(aoi_deg); ct = np.sqrt(1 - (np.sin(th) / n) ** 2); ci = np.cos(th)
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2; rp = ((n * ci - ct) / (n * ci + ct)) ** 2
    return {"s": rs, "p": rp, "u": 0.5 * (rs + rp)}[pol]
if __name__ == "__main__":
    lam = np.arange(600, 1301, 5.0)
    for a in (35, 45, 55):
        r = R(lam, a); band = lam[r > 0.95]
        print("AOI %d: R>95%% band %s-%s nm" % (a, band.min() if len(band) else None, band.max() if len(band) else None))
    for wl in (850, 940):
        print(wl, ["%d:%.4f/%.4f/%.4f" % (a, R(wl, a, "s"), R(wl, a, "p"), R(wl, a)) for a in (35, 40, 45, 50, 55)])
