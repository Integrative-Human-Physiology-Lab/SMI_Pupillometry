"""Check sheet for step A: per frame the grey crop with the lid contour (yellow = GUI ref, green = auto), LASH ridges
(red) and LASH-SHADOW ridges (cyan). Rows = blinks (selected phases), last row(s) = steady frames.
v3: lids from blink_lids.py (half-open detector) where available; label = white text on a black band ABOVE the tile;
confidence = coloured border (green HIGH, yellow MEDIUM, red LOW-excluded, purple CLOSED-no fissure) + legend row.
usage: lash_frames_sheet.py frames_dir out.png [offsets e.g. -10,-2,-1,0,4,5,6,7,15]"""
import sys, glob, json, numpy as np, cv2
d, out = sys.argv[1:3]; offs = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "-10,-2,-1,0,4,5,6,7,15").split(",")]
I = json.load(open(d + "/index.json")); F = {f["frame"]: f for f in I["frames"]}
try: BL = json.load(open(d + "/blink_lids.json"))
except FileNotFoundError: BL = {}
COL = {"HIGH": (0, 200, 0), "MEDIUM": (0, 220, 255), "LOW": (0, 0, 255), "CLOSED": (200, 0, 200)}
def tile(fi, label):
    z = np.load(f"{d}/f{fi:05d}.npz", allow_pickle=False); g = z["gray"]; x0, y0, x1, y1 = z["crop"]
    # v2: log-gradient underneath (primary observable), event-gated MOVING lash / shadow evidence when available
    lgv = z["loggrad"] if "loggrad" in z.files else g
    im = cv2.applyColorMap(lgv, cv2.COLORMAP_BONE); L = z["lash"].astype(float) / 255; S = z["shadow"].astype(float) / 255; gated = False
    try:
        ev = np.load(f"{d}/f{fi:05d}_ev.npz", allow_pickle=False)
        if ev["lash_ev"].any(): L = ev["lash_ev"].astype(float) / 255; S = ev["shadow_ev"].astype(float) / 255; gated = True
    except FileNotFoundError: pass
    im = im.astype(float); im[..., 2] = np.maximum(im[..., 2], 255 * np.clip(L * 2, 0, 1)); im[..., 0] = np.maximum(im[..., 0], 255 * np.clip(S * 2, 0, 1) * (L < 0.2))
    lid = z["lid"]; src = str(z["lid_src"]); conf = "HIGH" if src in ("gui", "auto_open") else "LOW"
    if str(fi) in BL:
        conf = BL[str(fi)]["conf"]; lid = np.load(f"{d}/f{fi:05d}_lidHO.npy"); src = "halfopen" if conf in ("MEDIUM", "LOW") and BL[str(fi)]["D"] > 0 else src
    if np.all(np.isfinite(lid)) and conf != "CLOSED":
        xs = np.arange(x0, x1); ys = np.polyval(lid, xs) - y0; pts = np.c_[xs - x0, ys].astype(np.int32)
        cv2.polylines(im, [pts[(ys > 0) & (ys < y1 - y0)]], False, (0, 255, 0), 2)
    im = cv2.resize(im.astype(np.uint8), (360, int(360 * (y1 - y0) / (x1 - x0))))
    im = cv2.copyMakeBorder(im, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=COL[conf])            # confidence = border colour
    band = np.zeros((24, im.shape[1], 3), np.uint8)                                           # label: white on black, above
    cv2.putText(band, f"{label}  f{fi}  {src}{' ev' if gated else ''}", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    im = np.vstack([band, im])
    return im
rows = []
blinks = sorted({int(f["phase"].split("blink")[1].split("+")[0].split("-")[0]) for f in I["frames"] if f["phase"].startswith("blink")})
for b in blinks:
    t = [tile(b + o, f"b{b}{o:+d}") for o in offs if (b + o) in F]
    if t: rows.append(t)
st = [f["frame"] for f in I["frames"] if f["phase"] == "steady"][:len(offs) * 2]
for k in range(0, len(st), len(offs)): rows.append([tile(fi, "steady") for fi in st[k:k + len(offs)]])
H = max(t.shape[0] for r in rows for t in r); W = rows[0][0].shape[1]
def pad(t): return cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
img = np.vstack([np.hstack([pad(t) for t in r] + [np.zeros((H, W, 3), np.uint8)] * (len(offs) - len(r))) for r in rows])
leg = np.zeros((34, img.shape[1], 3), np.uint8); x = 8
for name, txt in (("HIGH", "HIGH: open-lid detector / GUI"), ("MEDIUM", "MEDIUM: half-open detector, clear peak"), ("LOW", "LOW: excluded"), ("CLOSED", "CLOSED: no fissure, no lid drawn")):
    cv2.rectangle(leg, (x, 8), (x + 18, 26), COL[name], -1); cv2.putText(leg, txt, (x + 26, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); x += 30 + 11 * len(txt)
cv2.putText(leg, "background: log-gradient; red = lash ridges, blue = lash-shadow ridges; green = upper-lid posterior margin", (x + 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
img = np.vstack([leg, img]); cv2.imwrite(out, img); print(out, img.shape)
