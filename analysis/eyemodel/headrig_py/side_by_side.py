"""real BN frame (npz gray, crop) | model render (flipped to picture orientation, same crop), with the real pupil (blob) and
limbus-fit circles drawn on both. usage: side_by_side.py real_npz render_png out.png"""
import sys, numpy as np, cv2
z = np.load(sys.argv[1], allow_pickle=False); g = z["gray"].astype(np.uint8); x0, y0, x1, y1 = [int(v) for v in z["crop"]]
im = cv2.imread(sys.argv[2], 0); im = cv2.flip(cv2.resize(im, (1451, 1080), interpolation=cv2.INTER_AREA) if im.shape[1] != 1451 else im, 1)
m = im[y0:y0 + g.shape[0], x0:x0 + g.shape[1]]
def blob(a):
    b = (cv2.GaussianBlur(a, (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(b); k = 1 + np.argmax(st[1:, 4]); return cen[k], np.sqrt(st[k, 4] / np.pi)
out = []
for a in (g, m):
    c = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR); (cx, cy), r = blob(a)
    cv2.circle(c, (int(cx), int(cy)), int(r), (0, 0, 255), 1); cv2.circle(c, (int(cx), int(cy)), 3, (0, 0, 255), -1)
    cv2.putText(c, f"pupil blob r {r:.0f}px", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2); out.append(c)
cv2.putText(out[0], "REAL", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2); cv2.putText(out[1], "MODEL", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
cv2.imwrite(sys.argv[3], cv2.resize(np.hstack(out), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
