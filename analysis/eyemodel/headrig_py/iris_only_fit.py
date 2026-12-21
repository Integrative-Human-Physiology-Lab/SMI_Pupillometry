"""LED balance from the IRIS annulus only (no sclera): for each variant (nasal-only N and temporal-only T renders), find the
cdN/cdT ratio and scale minimising the RMS of log(model/real) over the iris annulus (pupil r+25 .. r+120 px, glints masked,
sigma-3 maps); report the iris RMS, the iris fan gradient, and how far the sclera patches are off under that lighting
(model/real per side) - i.e. what a nasal vs temporal sclera albedo/sheen term would have to supply.
usage: iris_only_fit.py label=N.f32,T.f32 ..."""
import sys, json, numpy as np, cv2
B = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE"; Tg = json.load(open(B + "/target_BN_f531.json")); pc = Tg["pupil_centre_px"]; pr = Tg["pupil_radius_px"]; lx, ly, lr = 566.04, 505.91, 392
R0 = cv2.imread(B + "/target_BN_f531_picture.png", 0).astype(float); H, W = R0.shape; Rs = np.clip(cv2.GaussianBlur(R0, (0, 0), 3) - 3.0, 1, None)   # minus the camera black level
def pic(p): a = np.fromfile(p, np.float32).reshape(540, 720); return cv2.GaussianBlur(cv2.resize(np.fliplr(np.flipud(a)), (W, H), interpolation=cv2.INTER_AREA), (0, 0), 3)
Y, X = np.mgrid[0:H, 0:W]; d = np.hypot(X - pc[0], Y - pc[1]); glint = cv2.dilate((R0 > 235).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
A = (d > pr + 25) & (d < pr + 120) & ~glint & (Y > 270)          # iris annulus below the lid strip (the strip is a separate test)
def box(x0, x1, y0, y1): return (slice(int(max(0, y0)), int(min(H, y1))), slice(int(max(0, x0)), int(min(W, x1))))
Pt, Pn = box(lx - lr - 130, lx - lr - 30, ly - 50, ly + 50), box(lx + lr + 30, lx + lr + 130, ly - 50, ly + 50)
def grad(L):
    k, *_ = np.linalg.lstsq(np.c_[np.ones(A.sum()), (X[A] - pc[0]) / 100, (Y[A] - pc[1]) / 100], cv2.GaussianBlur(L, (0, 0), 15)[A], rcond=None); return k[1:]
lr_ = np.log(np.clip(Rs, 5, None)); gr = grad(lr_)
print(f"real iris fan gradient: {gr.round(3)}")
for spec in sys.argv[1:]:
    lab, files = spec.split("="); fN, fT = files.split(","); N, T = pic(fN), pic(fT); best = None
    for r in np.exp(np.linspace(np.log(0.03), np.log(6), 120)):
        M = r * N + T; lm = np.log(np.clip(M, 1e-12, None)); s = np.mean(lr_[A] - lm[A]); e = np.sqrt(np.mean((lm[A] + s - lr_[A]) ** 2))
        if best is None or e < best[0]: best = (e, r, s)
    e, r, s = best; M = (r * N + T) * np.exp(s); g = grad(np.log(np.clip(M, 1e-12, None)))
    st = np.median(M[Pt]) / np.median(Rs[Pt]); sn = np.median(M[Pn]) / np.median(Rs[Pn])
    print(f"{lab}: iris-only fit cdN/cdT = {r:.2f}, iris RMS log {e:.3f}, fan gradient {g.round(3)}; sclera model/real temporal {st:.2f}, nasal {sn:.2f}")
    # JOINT fit: iris annulus + both sclera patches (each sclera patch weighted like the iris), same two free numbers
    bj = None
    for r2 in np.exp(np.linspace(np.log(0.03), np.log(20), 160)):
        M2 = r2 * N + T; lm = np.log(np.clip(M2, 1e-12, None))
        tt = np.log(np.median(Rs[Pt])) - np.log(np.median(M2[Pt])); tn = np.log(np.median(Rs[Pn])) - np.log(np.median(M2[Pn]))
        for s2 in np.linspace(-1, 1, 1) * 0 + [np.mean(lr_[A] - lm[A])]:
            sc = (np.mean(lr_[A] - lm[A]) + tt + tn) / 3
            ei = np.sqrt(np.mean((lm[A] + sc - lr_[A]) ** 2)); J = np.sqrt((ei ** 2 + (tt - sc) ** 2 + (tn - sc) ** 2) / 3)
            if bj is None or J < bj[0]: bj = (J, r2, sc, ei, tt - sc, tn - sc)
    J, r2, sc, ei, et, en = bj; M2 = (r2 * N + T) * np.exp(sc); g2 = grad(np.log(np.clip(M2, 1e-12, None)))
    print(f"    joint fit (iris + both sclera): cdN/cdT = {r2:.2f}, joint RMS {J:.3f}, iris RMS {ei:.3f}, fan {g2.round(3)}, sclera log errors T {-et:+.2f} N {-en:+.2f}")
