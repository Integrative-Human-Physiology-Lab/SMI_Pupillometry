"""Side-by-side of the shader render on BN f531 (CPU, from sr_validate's saved renders): full-resolution lash band, RAW (nothing drawn)
| shader render | raw - render (128 + 2 x diff), and x3 nearest-neighbour zooms of v1's three A crops (nasal / central / temporal).
Writes SHADER_RENDER/SIDE_BY_SIDE_f531.png and SIDE_BY_SIDE_f531_zoom.png."""
import json, numpy as np, cv2
OUT = "D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/"
B = dict(x0=0, y0=32, w=1451, h=352)
raw = cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)[B["y0"]:B["y0"] + B["h"], :1451]
import os
ren = np.load(OUT + "_scratch/render_shadows_sss30.npy")    # full physics; v1 anchors only: Valentin's sanity hair is HELD OUT (own figure, SANITY_hair_01_nasal.png)
ren0 = np.load(OUT + "_scratch/render_v1_equivalent.npy")
u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
def lab(img, txt):
    im = cv2.cvtColor(u8(img), cv2.COLOR_GRAY2BGR); cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1); cv2.putText(im, txt, (6, 19), 0, 0.6, (0, 255, 0), 1, cv2.LINE_AA); return im
d = 128 + 2 * (raw - ren)
full = np.vstack([lab(raw, "RAW f531 lash band (picture px 0..1450 x 32..383), nothing drawn"),
                  lab(ren, "SHADER RENDER: v1-fitted anchors (w 0.09 mm, darkness 0.4, hair grey 8), defocus 73 / 3.2 mm, data background, lid / skin z-buffer occlusion, LED shadows (0.5 mm subsurface blur)"),
                  lab(d, "raw - render  (128 + 2 x difference)")])
cv2.imwrite(OUT + "SIDE_BY_SIDE_f531.png", full)
rows = []
for nm, (xh, yh) in (("NASAL", (471, 60)), ("CENTRAL", (197, 23)), ("TEMPORAL", (0, 85))):
    x0, y0 = 2 * xh, 2 * yh - B["y0"]; sl = (slice(y0, y0 + 200), slice(x0, x0 + 300))
    z = lambda a: cv2.resize(u8(a[sl]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    pan = [lab(z(raw), f"{nm} raw"), lab(z(ren), "shader render"), lab(z(128 + 2 * (raw - ren)), "raw - render"), lab(z(128 + 2 * (ren - ren0)), "new physics: render - v1-equivalent (x2)")]
    rows.append(np.hstack(pan))
cv2.imwrite(OUT + "SIDE_BY_SIDE_f531_zoom.png", np.vstack(rows))
print("written")
