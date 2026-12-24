"""GLINT_SHAPE: occlusion test per frame. Solidity = area / convex-hull area of the glint's saturated (>= 250) core (largest component
near the crop centre). A lash (or the lid margin) crossing the glint bites a concave notch out of the core (seen by eye, e.g. BN
f29932); a clean glint is convex (solidity ~ 1). Usage: python gs16_solidity.py <rid> -> crops/<rid>_solidity.npz (T, N)"""
import sys, numpy as np, cv2
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
def solidity(cr):
    m = (cr >= 250).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return np.nan
    h = cr.shape[0] / 2; i = 1 + int(np.argmin(np.hypot(cen[1:, 0] - h, cen[1:, 1] - h) - 0.01 * st[1:, 4]))
    if st[i, 4] < 20: return np.nan
    cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len); hull = cv2.convexHull(c)
    return float(cv2.contourArea(c) / max(cv2.contourArea(hull), 1e-6))
def run(rid):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); ok = np.isfinite(M[:, cols.index("t_x")])
    CT = np.load(D + rid + "_T.npy", mmap_mode="r"); CN = np.load(D + rid + "_N.npy", mmap_mode="r")
    S = np.full((len(M), 2), np.nan, np.float32)
    for i in np.where(ok)[0]: S[i] = solidity(np.asarray(CT[i])), solidity(np.asarray(CN[i]))
    np.savez(D + rid + "_solidity.npz", S=S); print(rid, "solidity T p5/50/95", np.nanpercentile(S[:, 0], [5, 50, 95]).round(3), "N", np.nanpercentile(S[:, 1], [5, 50, 95]).round(3))
if __name__ == "__main__":
    run(sys.argv[1])
