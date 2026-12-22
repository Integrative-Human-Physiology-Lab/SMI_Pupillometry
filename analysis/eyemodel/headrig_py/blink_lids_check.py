"""Overlay check for blink_lids: grey crop + half-open lid (green), step-A lid (thin yellow), conf box. usage: dir blink out.png"""
import sys, json, numpy as np, cv2
d, b, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; J = json.load(open(d + "/blink_lids.json"))
seq = sorted(int(k) for k, v in J.items() if v["blink"] == b); tiles = []
for i in seq:
    z = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False); g = cv2.cvtColor(z["gray"].astype(np.uint8), cv2.COLOR_GRAY2BGR); x0, y0 = z["crop"][:2]
    xs = np.arange(0, g.shape[1], 4); c = np.load(f"{d}/f{i:05d}_lidHO.npy")
    for cc, col, t in (((z["lid"], (0, 220, 255), 1), (c, (0, 255, 0), 3)) if J[str(i)]["conf"] != "CLOSED" else ()):   # no lid drawn when CLOSED
        pts = np.c_[xs, np.polyval(cc, xs + x0) - y0].astype(np.int32); cv2.polylines(g, [pts], False, col, t)
    t = cv2.resize(g, (360, 270)); cf = J[str(i)]["conf"]
    bc = {"HIGH": (0, 200, 0), "MEDIUM": (0, 200, 255), "LOW": (0, 0, 255), "CLOSED": (160, 0, 160)}[cf]; t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=bc)
    band = np.zeros((26, t.shape[1], 3), np.uint8); cv2.putText(band, f"f{i} ({i-b:+d}) {cf} D={J[str(i)]['D']:.0f}px pk={J[str(i)]['peak'] or 0:.1f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(np.vstack([band, t]))
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))
