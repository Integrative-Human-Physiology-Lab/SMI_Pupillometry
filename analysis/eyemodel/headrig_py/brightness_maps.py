"""2D brightness-map acceptance test (coordinator 2026-12-21): crop y120-620, x250-1250 of the picture frame, Gaussian
sigma 3, turbo colour on ONE common scale; each model frame scaled so its iris below the pupil (median, x cx+-40,
y pupil bottom+20..+80) equals the real frame's; ratio map log2(model/real) (blue = model darker, red = brighter,
+-1 = 2x). Rows: real | then per variant: map | ratio map. usage: brightness_maps.py out.png target.json real.png label=f32 ...
PER-FRAME option (2026-12-21): env LIMBUS="lx,ly,lr" -> crop centred on that frame's limbus (+-1.3 lr wide, +-0.65 lr high),
RMS only within 1.3 lr of the limbus centre, glints (>235, dilated) excluded; title from the target json's file name."""
import sys, json, numpy as np, cv2
out, tj, real = sys.argv[1:4]; runs = [a.split("=", 1) for a in sys.argv[4:]]; T = json.load(open(tj))
cx, cy = T["pupil_centre_px"]; pR = T["pupil_radius_px"]
import os
R = cv2.imread(real, 0).astype(float); H, W = R.shape; y0, y1, x0, x1 = 120, 620, 250, 1250; LIM = os.environ.get("LIMBUS")
fname = os.path.basename(tj).replace("target_", "").replace(".json", "")
if LIM:
    lx, ly, lr = (float(v) for v in LIM.split(",")); x0, x1 = int(max(0, lx - 1.3 * lr)), int(min(W, lx + 1.3 * lr)); y0, y1 = int(max(0, ly - 0.65 * lr)), int(min(H, ly + 0.65 * lr))
glint = cv2.dilate((R > 235).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
def load(p): a = np.fromfile(p, np.float32).reshape(540, 720); return cv2.resize(np.fliplr(np.flipud(a)), (W, H), interpolation=cv2.INTER_AREA)
def ref(im): return np.median(im[int(cy + pR + 20):int(cy + pR + 80), int(cx - 40):int(cx + 40)])
BLACK = 3.0   # camera black level (darkest stable pixels of the real frames: 1-4 grey)
rs = np.clip(cv2.GaussianBlur(R, (0, 0), 3) - BLACK, 1, None); rref = ref(rs); vmax = np.percentile(rs[y0:y1, x0:x1], 99.5)
def cmap(a, lo, hi): u = np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8); return cv2.applyColorMap(u, cv2.COLORMAP_TURBO)
def lab(img, t): img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1); cv2.putText(img, t, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA); return img
tiles = [[lab(cmap(rs[y0:y1, x0:x1], 0, vmax), f"REAL {fname} (sigma 3, minus black 3)"), lab(np.zeros((y1 - y0, x1 - x0, 3), np.uint8), "ratio log2(model/real): blue darker, red brighter, +-1 = 2x")]]
stats = []
for name, p in runs:
    m = cv2.GaussianBlur(load(p), (0, 0), 3); m = m * rref / max(ref(m), 1e-12)
    r = np.log2(np.clip(m, 1e-6, None) / np.clip(rs, 1, None))
    rr = r[y0:y1, x0:x1]; u = np.clip((rr + 1) / 2 * 255, 0, 255).astype(np.uint8); rc = cv2.applyColorMap(u, cv2.COLORMAP_COOL if False else cv2.COLORMAP_JET)
    # iris+sclera region stats (exclude pupil): RMS log2 ratio
    yy, xx = np.mgrid[y0:y1, x0:x1]; mask = (np.hypot(xx - cx, yy - cy) > pR + 10) & (rs[y0:y1, x0:x1] > 30) & ~glint[y0:y1, x0:x1]
    if LIM: mask &= np.hypot(xx - lx, yy - ly) < 1.3 * lr
    rms = np.sqrt(np.mean(rr[mask] ** 2))
    if LIM: mi = mask & (np.hypot(xx - lx, yy - ly) < lr - 10); rms_i = np.sqrt(np.mean((rr[mi] - np.median(rr[mi])) ** 2)); name_s = f"{name} [iris-only, offset-free RMS {rms_i:.2f}; median offset {np.median(rr[mi]):+.2f}]"
    else: name_s = name
    stats.append((name_s, rms))
    tiles.append([lab(cmap(m[y0:y1, x0:x1], 0, vmax), name), lab(rc, f"{name}: RMS log2 ratio {rms:.2f}")])
rows = [np.hstack([cv2.resize(a, (500, int(500 * (y1 - y0) / (x1 - x0)))), np.zeros((int(500 * (y1 - y0) / (x1 - x0)), 4, 3), np.uint8), cv2.resize(b, (500, int(500 * (y1 - y0) / (x1 - x0))))]) for a, b in tiles]
cv2.imwrite(out, np.vstack([np.pad(r, ((0, 4), (0, 0), (0, 0))) for r in rows])); print("\n".join(f"{n}: RMS log2(model/real) outside the pupil {s:.3f}" for n, s in stats))
