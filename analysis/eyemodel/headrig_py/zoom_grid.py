"""zoom of a real BN frame (picture px) with a labelled grid. usage: zoom_grid.py frame x0 y0 x1 y1 scale out.png [clahe]"""
import sys, cv2, numpy as np
f, x0, y0, x1, y1 = map(int, sys.argv[1:6]); sc = float(sys.argv[6]); out = sys.argv[7]
z = np.load(f"D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.uint8); cx, cy = [int(v) for v in z["crop"][:2]]
P = np.zeros((1080, 1451), np.uint8); P[cy:cy + g.shape[0], cx:cx + g.shape[1]] = g
c = P[y0:y1, x0:x1]
if len(sys.argv) > 8: c = cv2.createCLAHE(float(sys.argv[8]), (8, 8)).apply(c)
c = cv2.cvtColor(cv2.resize(c, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
for x in range((x0 // 20 + 1) * 20, x1, 20):
    X = int((x - x0) * sc); cv2.line(c, (X, 0), (X, c.shape[0]), (0, 200, 255) if x % 100 == 0 else (0, 120, 160), 1)
    if x % 100 == 0: cv2.putText(c, str(x), (X + 2, 14), 0, 0.45, (0, 255, 255), 1)
for y in range((y0 // 20 + 1) * 20, y1, 20):
    Y = int((y - y0) * sc); cv2.line(c, (0, Y), (c.shape[1], Y), (0, 200, 255) if y % 100 == 0 else (0, 120, 160), 1)
    if y % 100 == 0: cv2.putText(c, str(y), (2, Y - 3), 0, 0.45, (0, 255, 255), 1)
cv2.putText(c, f"f{f}", (c.shape[1] - 60, 20), 0, 0.6, (0, 255, 0), 2); cv2.imwrite(out, c)
