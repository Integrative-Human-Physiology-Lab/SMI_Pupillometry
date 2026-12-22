"""Step 2 picture (2026-12-22): on a real BN frame, where the glint-validated NASAL rim LED puts the shadow of a lash point
8 px above the corrected lid border at height h = 1 / 2 / 3 mm above the globe (yellow / orange / red dots, line from the
lash point). Real scleral lash shadows (dark streaks below the border, image-right) should fall on these. Geometry: rig
camera (lash_multiframe_geom.json, picture px), sclera sphere r 12 mm, eye-distance shift ignored (<3 %).
usage: shadow_prediction_overlay.py frame out.png"""
import sys, numpy as np, cv2, json
exec(open("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py/glint_led.py").read().split("out = {")[0])
fr = int(sys.argv[1]); B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames/"
z = np.load(B + f"f{fr:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.uint8); x0, y0 = [int(v) for v in z["crop"][:2]]
Pc = np.zeros((1080, 1451), np.uint8); Pc[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g; bd = np.load(B + f"f{fr:05d}_lidBorder.npy", allow_pickle=False); by = lambda x: np.polyval(bd, x)
Lp = np.array([l for l in G["leds"] if l["name"] == "LED_nasal"][0]["pos"]) * 1000
def sph(o, d, r):
    b = o @ d; c = o @ o - r * r; D = b * b - c; return None if D < 0 else o + d * (-b - np.sqrt(D))
c = cv2.cvtColor(cv2.createCLAHE(2.0, (8, 8)).apply(Pc), cv2.COLOR_GRAY2BGR)
xs = np.arange(700, 1300); cv2.polylines(c, [np.c_[xs, by(xs)].astype(np.int32)], False, (0, 255, 0), 1)
for qx in range(880, 1241, 30):
    q = (qx, by(qx) - 8); d = ray(*q); cv2.circle(c, (int(q[0]), int(q[1])), 3, (255, 255, 0), -1)
    for h, col in ((1, (0, 255, 255)), (2, (0, 140, 255)), (3, (0, 0, 255))):
        Lw = sph(C, d, 12 + h)
        if Lw is None: continue
        u = Lw - Lp; u /= np.linalg.norm(u); S = sph(Lw, u, 12.0)
        if S is None: continue
        sp, _ = proj(S); cv2.line(c, (int(q[0]), int(q[1])), (int(sp[0]), int(sp[1])), (200, 200, 200), 1); cv2.circle(c, (int(sp[0]), int(sp[1])), 4, col, -1)
crop = c[180:560, 560:1300]; crop = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
cv2.putText(crop, f"BN f{fr}: nasal-LED shadow of a lash point (cyan, 8 px above border) at h = 1 / 2 / 3 mm (yellow/orange/red)", (8, 22), 0, 0.55, (255, 255, 255), 1)
cv2.imwrite(sys.argv[2], crop)
