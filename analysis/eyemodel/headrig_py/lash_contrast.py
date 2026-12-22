import numpy as np, cv2, sys
def contrast(full, mask, region=None):
    f = cv2.imread(full, 0).astype(float); m = cv2.imread(mask, 0)
    if m.shape != f.shape: m = cv2.resize(m, f.shape[::-1])
    core = m > 160; ring = (cv2.dilate((m > 40).astype(np.uint8), np.ones((9, 9))) > 0) & ~(cv2.dilate((m > 20).astype(np.uint8), np.ones((3, 3))) > 0)
    if region is not None:
        y0, y1 = region; rr = np.zeros_like(core); rr[int(y0*f.shape[0]):int(y1*f.shape[0])] = True; core &= rr; ring &= rr
    bg = cv2.medianBlur(np.where(ring, f, 0).astype(np.uint8), 15).astype(float)
    return core.sum(), np.median(f[core]), np.median(f[ring]), np.median(f[core]) / max(1, np.median(f[ring]))
for nm, full, mask in [("PT pt_gap2 f80", sys.argv[1] + "/pt_gap2/seed00/f00080_full.png", sys.argv[1] + "/pt_gap2/seed00/f00080_mask.png"),
                       ("PT pt_gap2 f305", sys.argv[1] + "/pt_gap2/seed00/f00305_full.png", sys.argv[1] + "/pt_gap2/seed00/f00305_mask.png"),
                       ("raster asym/sym f80", sys.argv[1] + "/asym/sym/seed00/f00080_full.png", sys.argv[1] + "/asym/sym/seed00/f00080_mask.png"),
                       ("raster asym/sym f305", sys.argv[1] + "/asym/sym/seed00/f00305_full.png", sys.argv[1] + "/asym/sym/seed00/f00305_mask.png")]:
    n, c, r, q = contrast(full, mask, (0, 0.45)); print(f"{nm:24s} upper lash px {n:6d}  lash {c:5.1f}  around {r:5.1f}  ratio {q:.2f}")
