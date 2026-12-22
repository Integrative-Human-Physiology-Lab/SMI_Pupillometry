"""Real|model geometry overlay: real picture in grey with real pupil ellipse (cyan) + real limbus edges (Canny of the
low-pass, green); model render (fw f32, flipped like the maps) pupil ellipse (magenta) + model edges (red). Prints both
pupil fits. usage: geom_overlay.py picture.png model.f32 out.png"""
import sys, json, numpy as np, cv2
png, f32, out = sys.argv[1:4]; R = cv2.imread(png, 0); H, W = R.shape
M = np.fromfile(f32, np.float32).reshape(540, 720); M = cv2.resize(np.fliplr(np.flipud(M)), (W, H), interpolation=cv2.INTER_AREA)
M8 = np.clip(M / np.percentile(M, 99) * 220, 0, 255).astype(np.uint8)
def pup(I, c0=None):
    sm = cv2.GaussianBlur(I.astype(np.float32), (0, 0), 3)
    if c0 is None: thr = 0.35 * np.median(sm)
    else:   # threshold half-way between the pupil-centre level and the iris ring level around it (model renders)
        x0, y0 = int(c0[0]), int(c0[1]); pl = np.median(sm[y0 - 30:y0 + 30, x0 - 30:x0 + 30]); yy, xx = np.mgrid[0:H, 0:W]; d = np.hypot(xx - c0[0], yy - c0[1])
        il = np.median(sm[(d > 1.25 * c0[2]) & (d < 1.45 * c0[2])]); thr = 0.5 * (pl + il)
    m = (sm < thr).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    ref = (W / 2, H / 2) if c0 is None else c0[:2]
    k = min([k for k in range(1, n) if st[k, 4] > 5000], key=lambda k: np.hypot(cen[k][0] - ref[0], cen[k][1] - ref[1]))
    B = cv2.morphologyEx((lab == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)); cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.fitEllipse(max(cs, key=len))
er = pup(R); em = pup(M8, (er[0][0], er[0][1], np.sqrt(er[1][0] * er[1][1]) / 2))
im = cv2.cvtColor(R, cv2.COLOR_GRAY2BGR) // 2 + cv2.cvtColor(M8, cv2.COLOR_GRAY2BGR) // 2 * 0
ed_r = cv2.Canny(cv2.GaussianBlur(R, (0, 0), 4), 8, 20); ed_m = cv2.Canny(cv2.GaussianBlur(M8, (0, 0), 4), 8, 20)
im = cv2.cvtColor(R, cv2.COLOR_GRAY2BGR); im[ed_r > 0] = (0, 200, 0); im[ed_m > 0] = (0, 0, 255)
cv2.ellipse(im, er, (255, 255, 0), 2); cv2.ellipse(im, em, (255, 0, 255), 2)
cv2.putText(im, "real: grey + green edges + cyan pupil   model: red edges + magenta pupil", (10, 30), 0, 0.9, (255, 255, 255), 2)
cv2.imwrite(out, cv2.resize(im, None, fx=0.6, fy=0.6))
f = lambda e: f"centre ({e[0][0]:.1f}, {e[0][1]:.1f}) r {np.sqrt(e[1][0] * e[1][1]) / 2:.1f}"
print("real pupil", f(er), "| model pupil", f(em))
