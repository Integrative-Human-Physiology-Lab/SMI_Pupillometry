"""Puzzle 1 (N2 glint): montage of the RIG_REFIT crops around the nasal glint, every recording (right eyes already flipped to the
anatomical frame, nasal = image right). Two rows per recording: linear grey and a log stretch that shows sub-threshold spots.
Read-only inputs: RIG_REFIT/crops, RIG_REFIT/glints/*_pairs.npz. Output: PUZZLES/fig/P1_N2_montage.png"""
import numpy as np, cv2, glob, os
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/"
OFF = 235; HW, HH = 150, 70
tiles = []
for f in sorted(glob.glob(RR + "glints/*_pairs.npz")):
    rid = os.path.basename(f)[:-10]; P = np.load(f)["rows"]; C = np.load(RR + "crops/%s.npz" % rid)
    byg = {int(r[0]): r for r in P if np.isfinite(r[5])}; row = []
    for k in sorted(C.files, key=int)[:4]:
        g = int(k); im = C[k]
        if g not in byg: continue
        r = byg[g]; x, y = int(round(r[7] - OFF)), int(round(r[8]))
        pad = cv2.copyMakeBorder(im, HH, HH, HW, HW, cv2.BORDER_CONSTANT, value=0); t = pad[y:y + 2 * HH, x - 40 + HW - HW + 40:x + 40 + 2 * HW]
        t = pad[y:y + 2 * HH, x + HW - 60:x + HW + 160]   # from 60 px left of the nasal glint to 160 px right
        lg = (255 * np.log1p(t.astype(float)) / np.log(256)).astype(np.uint8)
        tt = np.vstack([t, lg]); tt = cv2.cvtColor(tt, cv2.COLOR_GRAY2BGR)
        for yy in (HH, HH + 2 * HH): cv2.drawMarker(tt, (60, yy), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 1); cv2.drawMarker(tt, (60 + 64, yy), (255, 255, 0), cv2.MARKER_CROSS, 6, 1)
        row.append(tt)
    if not row: continue
    while len(row) < 4: row.append(np.zeros_like(row[0]))
    rr = np.hstack(row); lab = np.zeros((18, rr.shape[1], 3), np.uint8); cv2.putText(lab, rid, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(np.vstack([lab, rr]))
W = max(t.shape[1] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, 2, 0, W - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
half = (len(tiles) + 1) // 2; a = np.vstack(tiles[:half]); b = np.vstack(tiles[half:]); b = cv2.copyMakeBorder(b, 0, a.shape[0] - b.shape[0], 0, 0, cv2.BORDER_CONSTANT)
cv2.imwrite(OUT + "fig/P1_N2_montage.png", np.hstack([a, np.zeros((a.shape[0], 6, 3), np.uint8), b]))
print("ok")
