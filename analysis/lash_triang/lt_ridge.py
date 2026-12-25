"""Dark-line (lash) ridge measure and ridge-curve extraction (CPU).
ridge(im): Hessian of the frame at sigma 2 px (scale-matched to a 4-6 px lash: Lindeberg's ridge scale ~ width / (2 sqrt 3) .. width / 2);
the larger eigenvalue lam1 (> 0 on a DARK line), sigma^2-normalised; orientation of the line = the eigenvector of the smaller eigenvalue.
Glints / sparkle (white top-hat > 18 or > 230) are replaced by the local median first so their rims do not ring.
curves(R, mask): ridge centre lines = thinned (R > thr) inside mask, split into pixel chains, ordered polylines >= min_len px."""
import numpy as np, cv2
from skimage.morphology import skeletonize

def ridge(im, sigma=2.0):
    g = np.clip(im, 0, 255).astype(np.uint8)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    sp = cv2.dilate(((th > 18) | (g > 230)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    f = im.astype(np.float32).copy(); f[sp] = cv2.medianBlur(g, 11)[sp]
    s = cv2.GaussianBlur(f, (0, 0), sigma)
    dxx = cv2.Sobel(s, cv2.CV_32F, 2, 0, ksize=3) / 4; dyy = cv2.Sobel(s, cv2.CV_32F, 0, 2, ksize=3) / 4; dxy = cv2.Sobel(s, cv2.CV_32F, 1, 1, ksize=3) / 4
    tr = dxx + dyy; dt = np.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2); l1 = 0.5 * (tr + dt)
    ang = 0.5 * np.arctan2(2 * dxy, dxx - dyy)            # direction of the largest curvature (across the line)
    R = np.clip(l1 * sigma ** 2, 0, None); return R.astype(np.float32), (ang + np.pi / 2).astype(np.float32)

def sample(R, q):
    x = np.clip(q[:, 0], 0, R.shape[1] - 1.001); y = np.clip(q[:, 1], 0, R.shape[0] - 1.001); x0 = x.astype(int); y0 = y.astype(int); ax = x - x0; ay = y - y0
    return R[y0, x0] * (1 - ax) * (1 - ay) + R[y0, x0 + 1] * ax * (1 - ay) + R[y0 + 1, x0] * (1 - ax) * ay + R[y0 + 1, x0 + 1] * ax * ay

def resample(q, step=3.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if s[-1] < step: return q.copy()
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1)); return np.stack([np.interp(t, s, q[:, k]) for k in range(2)], 1)

def curves(R, mask, thr=1.5, min_len=40):
    sk = skeletonize((R > thr) & mask).astype(np.uint8)
    # remove junctions to split into simple chains
    nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32)) * sk
    sk[nb > 3] = 0
    n, lab = cv2.connectedComponents(sk, connectivity=8); out = []
    for k in range(1, n):
        ys, xs = np.where(lab == k)
        if len(xs) < min_len: continue
        pts = set(zip(xs.tolist(), ys.tolist()))
        deg = {p: sum((p[0] + dx, p[1] + dy) in pts for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy) for p in pts}
        ends = [p for p, d in deg.items() if d == 1]; start = ends[0] if ends else next(iter(pts)); seq = [start]; seen = {start}
        while True:
            p = seq[-1]; nx = [(p[0] + dx, p[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (p[0] + dx, p[1] + dy) in pts and (p[0] + dx, p[1] + dy) not in seen]
            if not nx: break
            seq.append(nx[0]); seen.add(nx[0])
        if len(seq) >= min_len: out.append(np.array(seq, float))
    return out
