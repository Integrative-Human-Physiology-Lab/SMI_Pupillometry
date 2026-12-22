"""Sheet for blink_lids2: grey crop, LASH LINE yellow, LID BORDER cyan (solid = measured, dashed = estimated from the
other line + median separation), confidence border colour, white-on-black labels, legend. usage: dir blink out.png"""
import sys, json, numpy as np, cv2
d, b, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; J = json.load(open(d + "/blink_lids.json")); J2 = json.load(open(d + "/blink_lids2.json"))
COL = {"HIGH": (0, 200, 0), "MEDIUM": (0, 165, 255), "LOW": (0, 0, 255), "CLOSED": (200, 0, 200)}
def dashed(img, pts, col, t):
    for k in range(0, len(pts) - 1, 2): cv2.line(img, tuple(pts[k]), tuple(pts[k + 1]), col, t, cv2.LINE_AA)
seq = sorted(int(k) for k, v in J.items() if v["blink"] == b); tiles = []
for i in seq:
    z = np.load(f"{d}/f{i:05d}.npz", allow_pickle=False); g = cv2.cvtColor(z["gray"].astype(np.uint8), cv2.COLOR_GRAY2BGR); x0, y0 = z["crop"][:2]
    r = J2.get(str(i), {"conf": J[str(i)]["conf"]}); cf = r["conf"]; xs = np.arange(0, g.shape[1], 6); txt = ""
    if cf != "CLOSED":
        for key, col, fn in (("lash", (0, 230, 255), "Lash"), ("border", (255, 255, 0), "Border")):
            c = np.load(f"{d}/f{i:05d}_lid{fn}.npy"); pts = np.c_[xs, np.polyval(c, xs + x0) - y0].astype(np.int32)
            if r[key] == "measured": cv2.polylines(g, [pts], False, col, 3, cv2.LINE_AA)
            else: dashed(g, pts, col, 3)
        txt = f" L:{r['lash'][0]} B:{r['border'][0]}"
    t = cv2.copyMakeBorder(cv2.resize(g, (360, 270)), 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=COL[cf])
    band = np.zeros((24, t.shape[1], 3), np.uint8); cv2.putText(band, f"f{i} ({i-b:+d}) {cf}{txt}", (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(np.vstack([band, t]))
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
img = np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)])
leg = np.zeros((60, img.shape[1], 3), np.uint8)
cv2.line(leg, (10, 18), (50, 18), (0, 230, 255), 3); cv2.putText(leg, "LASH LINE (anterior lip edge, lash roots)", (58, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
cv2.line(leg, (480, 18), (520, 18), (255, 255, 0), 3); cv2.putText(leg, "LID BORDER (posterior edge on the eyeball)", (528, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
cv2.putText(leg, "solid = measured, dashed = estimated (other line + median separation); L:/B: m = measured, e = estimated", (950, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
x = 10
for nm in ("HIGH", "MEDIUM", "LOW", "CLOSED"):
    cv2.rectangle(leg, (x, 36), (x + 18, 54), COL[nm], -1); cv2.putText(leg, nm, (x + 24, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA); x += 130
cv2.imwrite(out, np.vstack([leg, img]))
