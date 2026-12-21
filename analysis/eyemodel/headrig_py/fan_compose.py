"""Fan tests: per variant compose model = a N + b T (LED powers fitted on the sclera patches, as fit_led_frames.py) with
the iris scaled by c (iris patches), write <variant>/composed.f32 (Unity orientation) for brightness_maps.py, print a,b,c.
usage: fan_compose.py <fan dir> variant ..."""
import sys, json, numpy as np, cv2
D = sys.argv[1]; B = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE"
Tj = json.load(open(B + "/target_BN_f531.json")); pc = Tj["pupil_centre_px"]; pr = Tj["pupil_radius_px"]; lx, ly, lr = 566.04, 505.91, 392
R0 = cv2.imread(B + "/target_BN_f531_picture.png", 0).astype(float); H, W = R0.shape; Rs = np.clip(cv2.GaussianBlur(R0, (0, 0), 3) - 3.0, 1, None)   # minus the camera black level
def raw(p): return np.fromfile(p, np.float32).reshape(540, 720)
def pic(a): return cv2.GaussianBlur(cv2.resize(np.fliplr(np.flipud(a)), (W, H), interpolation=cv2.INTER_AREA), (0, 0), 3)
def box(x0, x1, y0, y1): return (int(max(0, x0)), int(min(W, x1)), int(max(0, y0)), int(min(H, y1)))
P = {"temporal": box(lx - lr - 130, lx - lr - 30, ly - 50, ly + 50), "nasal": box(lx + lr + 30, lx + lr + 130, ly - 50, ly + 50),
     "irisL": box(pc[0] - pr - 70 - 40, pc[0] - pr - 70 + 40, pc[1] - 40, pc[1] + 40), "irisB": box(pc[0] - 45, pc[0] + 45, pc[1] + pr + 45 - 25, pc[1] + pr + 45 + 25)}
m = lambda I, k: np.median(I[P[k][2]:P[k][3], P[k][0]:P[k][1]])
yy, xx = np.mgrid[0:540, 0:720]
for v in sys.argv[2:]:
    Nr, Tr = raw(f"{D}/{v}/N/final_BN_f531_fw_full.f32"), raw(f"{D}/{v}/T/final_BN_f531_fw_full.f32"); N, T = pic(Nr), pic(Tr)
    a, b = np.linalg.solve(np.array([[m(N, "temporal"), m(T, "temporal")], [m(N, "nasal"), m(T, "nasal")]]), np.array([m(Rs, "temporal"), m(Rs, "nasal")]))
    M = a * N + b * T; c = np.median([m(Rs, k) / m(M, k) for k in ("irisL", "irisB")])
    # iris mask in raw (Unity) orientation: the limbus circle mapped back (picture x mirrored, y flipped)
    X = (W - 1 - xx * W / 720.0); Y = (H - yy * H / 540.0); d = np.hypot(X - lx, Y - ly)
    w = np.clip((lr + 20 - d) / 40, 0, 1)
    comp = (a * Nr + b * Tr) * (1 + (c - 1) * w)
    comp.astype(np.float32).tofile(f"{D}/{v}/composed.f32")
    # fan gradient: plane fit of the low-pass (sigma 15) log brightness over the iris annulus (as gaze_separation.py)
    Mp = cv2.resize(np.fliplr(np.flipud(comp)), (W, H), interpolation=cv2.INTER_AREA); Lm = cv2.GaussianBlur(np.log(np.clip(Mp, 1e-9, None)), (0, 0), 15)
    Y2, X2 = np.mgrid[0:H, 0:W]; dd = np.hypot(X2 - pc[0], Y2 - pc[1]); A = (dd > pr + 25) & (dd < pr + 120)
    k, *_ = np.linalg.lstsq(np.c_[np.ones(A.sum()), (X2[A] - pc[0]) / 100, (Y2[A] - pc[1]) / 100], Lm[A], rcond=None)
    Lr = cv2.GaussianBlur(np.log(np.clip(R0, 5, None)), (0, 0), 15); kr, *_ = np.linalg.lstsq(np.c_[np.ones(A.sum()), (X2[A] - pc[0]) / 100, (Y2[A] - pc[1]) / 100], Lr[A], rcond=None)
    print(f"{v}: cdNasal/cdTemporal {a / b:.2f}, iris scale c {c:.2f} (iris albedo {0.12 * c:.3f}); iris fan gradient (log/100 px, x right / y down) model {k[1]:+.3f} {k[2]:+.3f} vs real {kr[1]:+.3f} {kr[2]:+.3f}")
