"""GLINT_SHAPE step 2: per-frame, model-light glint PROFILE for T, N (saturated cores) and M (unsaturated), all frames.
For T / N (crops from gs01, grey):
  - level-set ladder: on a 4x bilinear upsampling, for each grey level L in LEVELS the connected region >= L that contains
    the saturated centroid: area (px^2), centroid, second-moment ellipse (semi-axes a >= b = 2 sqrt(eig), angle of a, deg,
    image coords, x right / y down, 0 = horizontal). For a uniform ellipse the second moments give exactly its semi-axes.
  - roughness: the level-250 contour's radial residual from its own moment ellipse, rms (px) and harmonic energy k = 3..8
    of r(theta) (k <= 2 = the ellipse / centring).
  - HF: rms residual (grey) of the rim / halo (elliptical radius rho 0.75..1.6 of the level-140 ellipse) after subtracting the
    ellipse-symmetric model (median grey per rho bin): what is NOT an ideal smooth elliptical glint.
  - frag: number of separate >= 250 components (>= 2 px) within rho < 1.8; peaks: halo local maxima (top-hat >= 12 grey,
    3x3 max) at rho 1.05..1.8.
For M (unsaturated): linear light Y = ((g - BLACK) / 241) ^ (1 / GAMMA), local background = 20th percentile of the outer ring;
  flux, peak, centroid, second moments (cov xx, yy, xy in px^2, radius 9 px) and 'strehl' = peak / flux.
Usage: python gs02_profile.py <rid>"""
import sys, numpy as np, cv2
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
LEVELS = [252, 230, 200, 170, 140, 110, 80, 60]
BLACK, GAMMA = 14.0, 0.40
UP = 2

def ell(mask, xs, ys):
    w = mask.sum()
    if w < 4: return [np.nan] * 6
    mx, my = xs[mask].mean(), ys[mask].mean(); dx, dy = xs[mask] - mx, ys[mask] - my
    c = np.array([[np.mean(dx * dx), np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy)]])
    ev, V = np.linalg.eigh(c); a, b = 2 * np.sqrt(max(ev[1], 0)), 2 * np.sqrt(max(ev[0], 0))
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180
    return [w / UP ** 2, mx, my, a, b, ang]

def prof_sat(cr):
    """cr: uint8 crop with the saturated centroid at the centre"""
    s = cr.shape[0]; h = s // 2
    up = cv2.resize(cr, (s * UP, s * UP), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ys, xs = np.mgrid[0:s * UP, 0:s * UP]; xs = (xs + 0.5) / UP - 0.5; ys = (ys + 0.5) / UP - 0.5
    out = []; seed = None; e140 = None; m250 = None
    for L in LEVELS:
        m = (up >= L).astype(np.uint8); n, lab = cv2.connectedComponents(m, connectivity=8)
        if n < 2: out += [np.nan] * 6; continue
        if seed is None:
            cy, cx = h * UP, h * UP; lid = lab[cy, cx]
            if lid == 0:
                cnt = np.bincount(lab.ravel()); cnt[0] = 0; lid = int(np.argmax(cnt))
            seed = np.argwhere(lab == lid)[0]
        lid = lab[seed[0], seed[1]]
        if lid == 0: out += [np.nan] * 6; continue
        mk = lab == lid; e = ell(mk, xs, ys); out += e
        if L == 252: m250 = mk
        if L == 140: e140 = e
    rough = [np.nan] * 2
    if m250 is not None and m250.sum() > 20:
        cs, _ = cv2.findContours(m250.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)[:, 0, :].astype(float); px = (c[:, 0] + 0.5) / UP - 0.5; py = (c[:, 1] + 0.5) / UP - 0.5
        mx, my = px.mean(), py.mean(); th = np.arctan2(py - my, px - mx); r = np.hypot(px - mx, py - my)
        o = np.argsort(th); th, r = th[o], r[o]
        tg = np.linspace(-np.pi, np.pi, 128, endpoint=False); rg = np.interp(tg, th, r, period=2 * np.pi)
        F = np.fft.rfft(rg) / len(rg); hk = np.sqrt(2 * np.sum(np.abs(F[3:9]) ** 2))
        fit = np.fft.irfft(np.r_[F[:3], np.zeros(len(F) - 3)] * len(rg), len(rg)); rough = [float(np.sqrt(np.mean((rg - fit) ** 2))), float(hk)]
    hf = frag = peaks = np.nan
    if e140 is not None and np.isfinite(e140[3]) and e140[4] > 1:
        _, mx, my, a, b, ang = e140; t = np.radians(ang)
        yy, xx = np.mgrid[0:s, 0:s].astype(float); dx, dy = xx - mx, yy - my
        u = (dx * np.cos(t) + dy * np.sin(t)) / a; v = (-dx * np.sin(t) + dy * np.cos(t)) / b; rho = np.hypot(u, v)
        g = cr.astype(float); band = (rho > 0.75) & (rho < 1.6)
        bins = np.clip(((rho - 0.75) / 0.85 * 24).astype(int), 0, 23)
        if band.sum() > 50:
            bb = bins[band]; gv = g[band]; cnt = np.bincount(bb, minlength=24); mu = np.bincount(bb, gv, minlength=24) / np.maximum(cnt, 1)
            res = gv - mu[bb]; hf = float(np.sqrt(np.mean(res ** 2)))
        n, lab, st, cc = cv2.connectedComponentsWithStats((cr >= 250).astype(np.uint8), connectivity=8)
        dxc, dyc = cc[1:, 0] - mx, cc[1:, 1] - my
        rc = np.hypot((dxc * np.cos(t) + dyc * np.sin(t)) / a, (-dxc * np.sin(t) + dyc * np.cos(t)) / b)
        frag = int(((st[1:, 4] >= 2) & (rc < 1.8)).sum())
        th_ = cv2.morphologyEx(cr, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(float)
        mxf = cv2.dilate(cr, np.ones((3, 3), np.uint8))
        pk = (cr == mxf) & (th_ >= 12) & (rho > 1.05) & (rho < 1.8) & (cr < 250); peaks = int(pk.sum())
    return out + rough + [hf, frag, peaks]

def prof_med(cr):
    g = cr.astype(float); Y = np.clip((g - BLACK) / 241, 0, None) ** (1 / GAMMA)
    s = g.shape[0]; yy, xx = np.mgrid[0:s, 0:s].astype(float); c = (s - 1) / 2; r = np.hypot(xx - c, yy - c)
    bg = np.percentile(Y[(r > 14) & (r < 19)], 20); Z = Y - bg
    m = r < 9; w = np.clip(Z, 0, None) * m; F = w.sum()
    if F <= 0: return [np.nan] * 8
    mx, my = (w * xx).sum() / F, (w * yy).sum() / F
    cxx = (w * (xx - mx) ** 2).sum() / F; cyy = (w * (yy - my) ** 2).sum() / F; cxy = (w * (xx - mx) * (yy - my)).sum() / F
    pk = cv2.GaussianBlur(Z, (3, 3), 0.6)[int(c) - 2:int(c) + 3, int(c) - 2:int(c) + 3].max()
    return [F, pk, mx, my, cxx, cyy, cxy, pk / F]

def names():
    n = []
    for L in LEVELS: n += ["L%d_%s" % (L, k) for k in ("area", "x", "y", "a", "b", "ang")]
    return n + ["rough_rms", "rough_hk", "hf", "frag", "peaks"]
MNAMES = ["m_flux", "m_peak", "m_cx", "m_cy", "m_cxx", "m_cyy", "m_cxy", "m_strehl"]

def run(rid, step=1):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); n = len(M)
    CT = np.load(D + rid + "_T.npy", mmap_mode="r"); CN = np.load(D + rid + "_N.npy", mmap_mode="r"); CM = np.load(D + rid + "_M.npy", mmap_mode="r")
    ok = np.isfinite(M[:, cols.index("t_x")]); nn = len(names())
    PT = np.full((n, nn), np.nan, np.float32); PN = np.full((n, nn), np.nan, np.float32); PM = np.full((n, 8), np.nan, np.float32)
    idx = np.where(ok)[0][::step]
    for c, i in enumerate(idx):
        PT[i] = prof_sat(np.asarray(CT[i])); PN[i] = prof_sat(np.asarray(CN[i])); PM[i] = prof_med(np.asarray(CM[i]))
        if c % 5000 == 0: print(rid, c, "/", len(idx), flush=True)
    np.savez(D + rid + "_profile.npz", T=PT, N=PN, M=PM, names=np.array(names()), mnames=np.array(MNAMES))
    print(rid, "profile done", len(idx), flush=True)

if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
