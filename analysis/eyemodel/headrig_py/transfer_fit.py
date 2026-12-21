"""Per frame (transfer test): N/T single-LED renders -> (1) sclera-patch fit of the two powers + iris scale (as fan_compose),
(2) joint iris+sclera fit (as iris_only_fit), (3) the iris fan gradient model vs real, (4) composite .f32 for brightness_maps.
Real frames minus the camera black level (3 grey). usage: transfer_fit.py <dir> name|target.json|picture.png|lx|ly|lr ..."""
import sys, json, numpy as np, cv2
D = sys.argv[1]; BLACK = 3.0
for spec in sys.argv[2:]:
    name, tj, png, lx, ly, lr = spec.split("|"); lx, ly, lr = float(lx), float(ly), float(lr); T = json.load(open(tj)); pc = T["pupil_centre_px"]; pr = T["pupil_radius_px"]
    R0 = cv2.imread(png, 0).astype(float); H, W = R0.shape; Rs = np.clip(cv2.GaussianBlur(R0, (0, 0), 3) - BLACK, 1, None)
    try: Nr = np.fromfile(f"{D}/{name}/N/final_{name}_fw_full.f32", np.float32).reshape(540, 720); Tr = np.fromfile(f"{D}/{name}/T/final_{name}_fw_full.f32", np.float32).reshape(540, 720)
    except FileNotFoundError: print(name, "renders missing"); continue
    pic = lambda a: cv2.GaussianBlur(cv2.resize(np.fliplr(np.flipud(a)), (W, H), interpolation=cv2.INTER_AREA), (0, 0), 3); N, Tt = pic(Nr), pic(Tr)
    box = lambda x0, x1, y0, y1: (slice(int(max(0, y0)), int(min(H, y1))), slice(int(max(0, x0)), int(min(W, x1))))
    Pt, Pn = box(lx - lr - 130, lx - lr - 30, ly - 50, ly + 50), box(lx + lr + 30, lx + lr + 130, ly - 50, ly + 50)
    md = lambda I, P: np.median(I[P])
    a, b = np.linalg.solve(np.array([[md(N, Pt), md(Tt, Pt)], [md(N, Pn), md(Tt, Pn)]]), np.array([md(Rs, Pt), md(Rs, Pn)]))
    Y, X = np.mgrid[0:H, 0:W]; d = np.hypot(X - pc[0], Y - pc[1]); glint = cv2.dilate((R0 > 235).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    lidy = T.get("upper_lid_y_at_pupil_centre_px", 0); A = (d > pr + 25) & (d < pr + 120) & ~glint & (Y > lidy + 40)
    M = a * N + b * Tt; c = np.median(Rs[A] / np.maximum(M[A], 1e-12))
    def grad(I): L = cv2.GaussianBlur(np.log(np.clip(I, 1e-9, None)), (0, 0), 15); k, *_ = np.linalg.lstsq(np.c_[np.ones(A.sum()), (X[A] - pc[0]) / 100, (Y[A] - pc[1]) / 100], L[A], rcond=None); return k[1:]
    gm, gr = grad(M), grad(Rs)
    lr_ = np.log(Rs); bj = None
    for r2 in np.exp(np.linspace(np.log(0.03), np.log(20), 160)):
        M2 = r2 * N + Tt; lm = np.log(np.clip(M2, 1e-12, None)); tt = np.log(md(Rs, Pt)) - np.log(md(M2, Pt)); tn = np.log(md(Rs, Pn)) - np.log(md(M2, Pn))
        sc = (np.mean(lr_[A] - lm[A]) + tt + tn) / 3; ei = np.sqrt(np.mean((lm[A] + sc - lr_[A]) ** 2)); J = np.sqrt((ei ** 2 + (tt - sc) ** 2 + (tn - sc) ** 2) / 3)
        if bj is None or J < bj[0]: bj = (J, r2, ei, tt - sc, tn - sc)
    XX, YY = np.mgrid[0:540, 0:720][1], np.mgrid[0:540, 0:720][0]; Xp = W - 1 - XX * W / 720.0; Yp = H - YY * H / 540.0; w = np.clip((lr + 20 - np.hypot(Xp - lx, Yp - ly)) / 40, 0, 1)
    ((a * Nr + b * Tr) * (1 + (c - 1) * w)).astype(np.float32).tofile(f"{D}/{name}/composed.f32")
    print(f"| {name} | {a / b:.2f} | {0.12 * c:.3f} | {gm[0]:+.3f}, {gm[1]:+.3f} | {gr[0]:+.3f}, {gr[1]:+.3f} | {bj[1]:.2f} | {bj[0]:.3f} | {-bj[3]:+.2f}, {-bj[4]:+.2f} |")
