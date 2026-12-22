"""Per-frame geometry from the real picture: (1) pupil = ellipse fit to the dark pupil blob (as BN f531 2026-12-21);
(2) limbus = circle fit to the iris->sclera edge points found on horizontal rows (left and right sides, where the limbus is
not under the lids): per row the strongest brightness rise going outward between 1.2 and 2.3 pupil radii, restricted to
rows within +-0.75 r of the pupil centre and away from glints; RANSAC-style circle fit. Writes an overlay (pupil cyan,
limbus yellow, edge points green/red) and prints JSON. usage: geom_fit.py picture.png out_overlay.png"""
import sys, json, numpy as np, cv2
png, out = sys.argv[1:3]; I = cv2.imread(png, 0).astype(np.float32); H, W = I.shape
sm = cv2.GaussianBlur(I, (0, 0), 3); m = (sm < 0.35 * np.median(sm)).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
# the pupil: the large dark blob nearest the image centre
cands = [k for k in range(1, n) if st[k, 4] > 5000]; k = min(cands, key=lambda k: np.hypot(cen[k][0] - W / 2, cen[k][1] - H / 2))
B = cv2.morphologyEx((lab == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)); B = cv2.morphologyEx(B, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=len); (px, py), (a, b), ang = cv2.fitEllipse(c); pr = np.sqrt(a * b) / 2
S = cv2.GaussianBlur(I, (0, 0), 5); glint = cv2.dilate((I > 220).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
pts = []
for y in range(int(py - 0.75 * pr), int(py + 0.75 * pr), 6):
    if y < 0 or y >= H: continue
    for sgn in (-1, 1):
        xs = np.arange(int(px + sgn * 1.2 * pr), int(px + sgn * 2.3 * pr), sgn); xs = xs[(xs > 2) & (xs < W - 3)]
        if len(xs) < 20: continue
        v = S[y, xs]; d = np.gradient(v); j = np.argmax(d)
        if d[j] > 0.8 and not glint[y, xs[j]]: pts.append((xs[j], y))
P = np.array(pts, float)
def circ(Q): A = np.c_[2 * Q, np.ones(len(Q))]; bb = (Q ** 2).sum(1); s, *_ = np.linalg.lstsq(A, bb, rcond=None); return np.array([s[0], s[1], np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)])
rng = np.random.default_rng(0); best = None
for _ in range(400):
    Q = P[rng.choice(len(P), 3, replace=False)]
    try: cc = circ(Q)
    except Exception: continue
    if not (1.3 * pr < cc[2] < 2.4 * pr): continue
    e = np.abs(np.hypot(P[:, 0] - cc[0], P[:, 1] - cc[1]) - cc[2]); inl = e < 5
    if best is None or inl.sum() > best[1].sum(): best = (cc, inl)
cc = circ(P[best[1]]); e = np.abs(np.hypot(P[:, 0] - cc[0], P[:, 1] - cc[1]) - cc[2]); inl = e < 5
im = cv2.cvtColor(I.astype(np.uint8), cv2.COLOR_GRAY2BGR)
cv2.ellipse(im, ((px, py), (a, b), ang), (255, 255, 0), 2); cv2.circle(im, (int(cc[0]), int(cc[1])), int(cc[2]), (0, 255, 255), 2)
for (x, y), k_ in zip(P, inl): cv2.circle(im, (int(x), int(y)), 3, (0, 255, 0) if k_ else (0, 0, 255), -1)
cv2.imwrite(out, cv2.resize(im, None, fx=0.6, fy=0.6))
res = dict(pupil_centre_px=[float(px), float(py)], pupil_axes_px=[float(a / 2), float(b / 2)], pupil_radius_px=float(pr), limbus=[float(v) for v in cc], limbus_inliers=int(inl.sum()), limbus_points=len(P), pupil_over_limbus=float(pr / cc[2]))
print(json.dumps(res))
