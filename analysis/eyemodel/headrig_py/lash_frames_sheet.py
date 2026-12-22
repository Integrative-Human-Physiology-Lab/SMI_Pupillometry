"""Check sheet for step A: per frame the grey crop with the lid contour (yellow = GUI ref, green = auto), LASH ridges
(red) and LASH-SHADOW ridges (cyan). Rows = blinks (selected phases), last row(s) = steady frames.
usage: lash_frames_sheet.py frames_dir out.png [offsets e.g. -10,-4,-1,0,2,5,15]"""
import sys, glob, json, numpy as np, cv2
d, out = sys.argv[1:3]; offs = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "-10,-4,-2,0,2,5,15").split(",")]
I = json.load(open(d + "/index.json")); F = {f["frame"]: f for f in I["frames"]}
def tile(fi, label):
    z = np.load(f"{d}/f{fi:05d}.npz", allow_pickle=False); g = z["gray"]; x0, y0, x1, y1 = z["crop"]
    im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); L = z["lash"].astype(float) / 255; S = z["shadow"].astype(float) / 255
    im = im.astype(float); im[..., 2] = np.maximum(im[..., 2], 255 * np.clip(L * 2, 0, 1)); im[..., 0] = np.maximum(im[..., 0], 255 * np.clip(S * 2, 0, 1) * (L < 0.2))
    lid = z["lid"]
    if np.all(np.isfinite(lid)):
        xs = np.arange(x0, x1); ys = np.polyval(lid, xs) - y0; pts = np.c_[xs - x0, ys].astype(np.int32)
        cv2.polylines(im, [pts[(ys > 0) & (ys < y1 - y0)]], False, (0, 255, 255) if str(z["lid_src"]) == "gui" else (0, 255, 0), 2)
    im = cv2.resize(im.astype(np.uint8), (360, int(360 * (y1 - y0) / (x1 - x0))))
    cv2.putText(im, f"{label} f{fi} {z['lid_src']}", (4, 14), 0, 0.42, (255, 255, 255), 1); return im
rows = []
blinks = sorted({int(f["phase"].split("blink")[1].split("+")[0].split("-")[0]) for f in I["frames"] if f["phase"].startswith("blink")})
for b in blinks:
    t = [tile(b + o, f"b{b}{o:+d}") for o in offs if (b + o) in F]
    if t: rows.append(t)
st = [f["frame"] for f in I["frames"] if f["phase"] == "steady"][:len(offs) * 2]
for k in range(0, len(st), len(offs)): rows.append([tile(fi, "steady") for fi in st[k:k + len(offs)]])
H = max(t.shape[0] for r in rows for t in r); W = 360
def pad(t): return cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
img = np.vstack([np.hstack([pad(t) for t in r] + [np.zeros((H, W, 3), np.uint8)] * (len(offs) - len(r))) for r in rows])
cv2.imwrite(out, img); print(out, img.shape)
