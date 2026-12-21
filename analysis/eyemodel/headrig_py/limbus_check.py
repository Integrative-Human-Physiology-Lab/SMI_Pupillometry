"""Quick limbus circle check: rays from the pupil centre at angles within +-55 deg of horizontal (both sides) and -40..-140
(below); along each ray the strongest rise of low-pass brightness (iris -> sclera) between 1.35 and 2.6 pupil radii;
robust circle fit. Writes an overlay. usage: limbus_check.py picture.png target.json out.png [lx,ly,lr old]"""
import sys, json, numpy as np, cv2
png, tj, out = sys.argv[1:4]; old = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
I = cv2.imread(png, 0).astype(float); T = json.load(open(tj)); c = np.array(T["pupil_centre_px"]); pr = T["pupil_radius_px"]
S = cv2.GaussianBlur(I, (0, 0), 4); pts = []
angs = list(np.arange(-55, 56, 5)) + list(np.arange(125, 236, 5)) + list(np.arange(60, 121, 5))   # image y down: 90 = below
for a in angs:
    t = np.radians(a); rr = np.arange(1.35 * pr, 2.6 * pr); x = c[0] + rr * np.cos(t); y = c[1] + rr * np.sin(t)
    ok = (x > 2) & (x < I.shape[1] - 3) & (y > 2) & (y < I.shape[0] - 3)
    if ok.sum() < 30: continue
    v = cv2.remap(S.astype(np.float32), x[ok].astype(np.float32)[None], y[ok].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    d = np.gradient(cv2.GaussianBlur(v[None], (0, 0), (3, 0.1))[0] if False else v); k = np.argmax(d)
    if d[k] > 0.6: pts.append((x[ok][k], y[ok][k]))
P = np.array(pts)
def circ(P): A = np.c_[2 * P, np.ones(len(P))]; b = (P ** 2).sum(1); s, *_ = np.linalg.lstsq(A, b, rcond=None); return s[0], s[1], np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)
keep = np.ones(len(P), bool)
for _ in range(4):
    cx, cy, r = circ(P[keep]); e = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r); keep = e < max(6, 2.5 * np.median(e[keep]))
im = cv2.cvtColor(I.astype(np.uint8), cv2.COLOR_GRAY2BGR)
for (x, y), k in zip(P, keep): cv2.circle(im, (int(x), int(y)), 4, (0, 255, 0) if k else (0, 0, 255), -1)
cv2.circle(im, (int(cx), int(cy)), int(r), (0, 255, 255), 2)
if old: cv2.circle(im, (int(old[0]), int(old[1])), int(old[2]), (255, 0, 255), 2)
cv2.circle(im, tuple(c.astype(int)), int(pr), (255, 255, 0), 1); cv2.imwrite(out, cv2.resize(im, None, fx=0.6, fy=0.6))
print(f"limbus fit {cx:.1f},{cy:.1f},{r:.1f} from {keep.sum()}/{len(P)} edge points; pupil centre {c.round(1)} r {pr:.1f}; old {old}")
