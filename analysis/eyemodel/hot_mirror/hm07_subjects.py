"""Item 1 generality: faint compact reflections in every recording (RIG_REFIT crops: 8 picture frames per recording, read
only). For each crop: the two big glints (saturated, largest two inside the limbus, RIG_REFIT glints rows when available,
else the two largest saturated components near the centre), then every compact top-hat spot (>= 40 grey over a 15-px opening,
2-60 px core) within 1.2 x the glint separation of the glint midpoint. Offsets are reported relative to the image-left (L)
and image-right (R) glint, in units of the glint separation, so subjects with different magnification compare.
Writes _scratch/subject_spots.json and a montage subject_spots.jpg (raw pixels, circles = found spots)."""
import numpy as np, cv2, glob, os, json
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"; OUT = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/_scratch/"
res = {}; tiles = []
for f in sorted(glob.glob(RR + "crops/*.npz")):
    name = os.path.basename(f)[:-4]; Z = np.load(f); out = []
    for kk, key in enumerate(Z.files):
        pic = Z[key].astype(np.float32)
        m = (pic > 245).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        cand = [(st[i, 4], cen[i, 0], cen[i, 1]) for i in range(1, n) if st[i, 4] >= 25 and 250 < cen[i, 0] < 1200 and 250 < cen[i, 1] < 850]
        big = sorted(cand, key=lambda c: -c[0])[:2]
        if len(big) < 2: continue
        (aL, xL, yL), (aR, xR, yR) = sorted(big, key=lambda c: c[1]); sep = xR - xL
        if sep < 150: continue
        th = pic - cv2.morphologyEx(pic, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        pk = (th >= 40) & (th == cv2.dilate(th, np.ones((9, 9), np.uint8)))
        ys, xs = np.nonzero(pk); mx, my = (xL + xR) / 2, (yL + yR) / 2
        spots = []
        for x, y in zip(xs, ys):
            if np.hypot(x - mx, y - my) > 0.75 * sep or min(np.hypot(x - xL, y - yL), np.hypot(x - xR, y - yR)) < 14: continue
            if pic[y, x] > 245 and (lab[y, x] > 0 and st[lab[y, x], 4] > 60): continue
            core = int((th[max(y-8,0):y+9, max(x-8,0):x+9] > 0.5 * th[y, x]).sum())
            if core < 3: continue                      # single hot pixels
            spots.append([float((x - xL) / sep), float((y - yL) / sep), float(th[y, x]), float(pic[y, x]), core])
        out.append(dict(frame=key, L=[xL, yL, int(aL)], R=[xR, yR, int(aR)], sep=float(sep), spots=spots))
        if kk == 0:
            v = cv2.cvtColor(np.clip(255 * (np.clip(pic - 10, 0, None) / 120) ** 0.6, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            for s in spots: cv2.circle(v, (int(xL + s[0] * sep), int(yL + s[1] * sep)), 16, (0, 255, 0), 2)
            x0, y0 = int(max(mx - 0.8 * sep, 0)), int(max(my - 0.35 * sep, 0)); t = v[y0:int(my + 0.35 * sep), x0:int(mx + 0.8 * sep)]
            t = cv2.resize(t, (560, 245)); cv2.putText(t, name, (5, 20), 0, 0.6, (0, 0, 255), 2); tiles.append(t)
    res[name] = out; print(name, len(out), [len(o["spots"]) for o in out], flush=True)
json.dump(res, open(OUT + "subject_spots.json", "w"))
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(OUT + "subject_spots.jpg", np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
