"""GLINT_SHAPE step 3: per-frame fit of the convolved source model (gs_model) to T and N, on a frame subsample.
Background: the glint region (saturated core dilated by 9 px) is in-painted (Telea) in LINEAR light from its surroundings, so a
glint sitting on the pupil / iris edge is fitted against the real local background, not a constant. Fitted pixels: within 14 px
of the saturated core (where the glint dominates); saturated pixels are censored. Free: centre, source-image semi-axes A
(along phi) and B, phi, defocus diameter c, log radiance; sigma0 and gamma fixed (gamma scanned separately, gs04).
Usage: python gs03_fit.py <rid> <step> [gamma] [sigma0] [tag]"""
import sys, time, numpy as np, cv2
import gs_model as m
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
SIZES = {"T": 64, "N": 48}
FIELDS = ["x0", "y0", "A", "B", "phi", "c", "lphi", "rms", "sat_model", "sat_obs", "nfev", "ok"]

def prep(cr96, s, gamma):
    h = cr96.shape[0] // 2; cr = np.ascontiguousarray(cr96[h - s // 2:h + s // 2, h - s // 2:h + s // 2])
    sat = (cr >= 245).astype(np.uint8)
    if sat.sum() < 12: return None
    n, lab, st, cen = cv2.connectedComponentsWithStats(sat)
    i = 1 + int(np.argmax(st[1:, 4])); core = (lab == i).astype(np.uint8)
    mask = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    fitm = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0
    lin = m.to_lin(cr, gamma); lin16 = np.clip(lin * 20000, 0, 65535).astype(np.uint16)
    # inpaint works on 8/16-bit: use log-ish scaling through float32 copy
    bg = cv2.inpaint(np.clip(lin * 255 * 4, 0, 255).astype(np.uint8), mask, 6, cv2.INPAINT_TELEA).astype(float) / (255 * 4)
    yy, xx = np.nonzero(core); A0 = np.sqrt(core.sum() / np.pi)
    p0 = dict(x0=float(xx.mean()), y0=float(yy.mean()), A=0.75 * (xx.max() - xx.min() + 1) / 2, B=0.75 * (yy.max() - yy.min() + 1) / 2, phi=0.0, c=12.0, lphi=1.5)
    return cr, bg, fitm.astype(float), p0

def fit_one(cr96, which, R, gamma, sigma0):
    s = SIZES[which]; P = prep(cr96, s, gamma)
    if P is None: return [np.nan] * (len(FIELDS) - 1) + [0]
    cr, bg, w, p0 = P
    try:
        q, g = m.fit(cr, R, p0, bg, gamma=gamma, sigma0=sigma0, weight=w)
    except Exception as e:
        return [np.nan] * (len(FIELDS) - 1) + [0]
    return [q[k] for k in FIELDS[:-1]] + [1]

def run(rid, step, gamma=m.GAMMA, sigma0=m.SIGMA0, tag=""):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"])
    CT = np.load(D + rid + "_T.npy", mmap_mode="r"); CN = np.load(D + rid + "_N.npy", mmap_mode="r")
    ok = np.isfinite(M[:, cols.index("t_x")]) & (M[:, cols.index("blink")] == 0)
    idx = np.where(ok)[0][::step]; Rs = {k: m.Renderer(v, ss=1) for k, v in SIZES.items()}
    out = {k: np.full((len(idx), len(FIELDS)), np.nan) for k in SIZES}; t0 = time.time()
    for c, i in enumerate(idx):
        out["T"][c] = fit_one(np.asarray(CT[i]), "T", Rs["T"], gamma, sigma0)
        out["N"][c] = fit_one(np.asarray(CN[i]), "N", Rs["N"], gamma, sigma0)
        if c % 200 == 0: print(rid, c, "/", len(idx), "%.0f s" % (time.time() - t0), flush=True)
    np.savez(D + rid + "_fit%s.npz" % tag, idx=idx, T=out["T"], N=out["N"], fields=np.array(FIELDS), gamma=gamma, sigma0=sigma0)
    print(rid, "fit done", len(idx), "%.0f s" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    a = sys.argv
    run(a[1], int(a[2]), float(a[3]) if len(a) > 3 else m.GAMMA, float(a[4]) if len(a) > 4 else m.SIGMA0, a[5] if len(a) > 5 else "")
