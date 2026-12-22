"""Real | model sheet for lash_multiframe output: per frame (rows): real crop (grey) | real log-gradient | model full render
(mirrored to the picture) | model lash mask (DOF) | model shadow ratio full/no-lash (blue = darker) | model corneal
reflection (red = lash, green = lid in the mirror). Lid contours: green = input (measured), magenta = model fitted lid
weight at the pupil column (from frames.json). usage: lash_test_sheet.py frames_dir model_dir seed out.png"""
import sys, json, numpy as np, cv2
fd, md, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
J = [j for j in json.load(open(md + "/frames.json")) if j["seed"] == seed]; S = 1451 / 363.0; T = 300
rows = []
for j in J:
    i = j["frame"]; z = np.load(f"{fd}/f{i:05d}.npz", allow_pickle=False); x0, y0, x1, y1 = z["crop"]
    def crop_model(name):
        im = cv2.imread(f"{md}/seed{seed:02d}/f{i:05d}_{name}.png"); im = im[:, ::-1]; im = cv2.resize(im, (1451, 1080), interpolation=cv2.INTER_LINEAR); return im[y0:y1, x0:x1]
    g = cv2.cvtColor(z["gray"], cv2.COLOR_GRAY2BGR); lg = cv2.applyColorMap(z["loggrad"], cv2.COLORMAP_INFERNO)
    full = crop_model("full"); nol = crop_model("nolash"); mask = crop_model("mask"); refl = crop_model("refl")
    ratio = (cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(float) + 1) / (cv2.cvtColor(nol, cv2.COLOR_BGR2GRAY).astype(float) + 1)
    rv = cv2.applyColorMap(np.clip((ratio - 0.5) / 1.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    lid = z["lid"]; xs = np.arange(x0, x1)
    tiles = []
    for t in (g, lg, full, mask, rv, refl):
        t = t.copy()
        if np.all(np.isfinite(lid)):
            ys = (np.polyval(lid, xs) - y0).astype(int); ok = (ys > 0) & (ys < y1 - y0); cv2.polylines(t, [np.c_[xs[ok] - x0, ys[ok]].astype(np.int32)], False, (0, 255, 0), 2)
        tiles.append(cv2.resize(t, (T, int(T * (y1 - y0) / (x1 - x0)))))
    h = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
    r = np.hstack(tiles); cv2.putText(r, f"f{i} {z['phase']} lid weight {j['lidWeight']:.1f} target {j['lidTarget']:.0f} fit {j['lidFit']:.0f} px, gaze {j['gazeX']:.1f}/{j['gazeY']:.1f}, {j['lashes']} lashes", (4, 14), 0, 0.42, (255, 255, 255), 1)
    rows.append(r)
W = max(r.shape[1] for r in rows); img = np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows])
hdr = np.zeros((24, W, 3), np.uint8); cv2.putText(hdr, "real grey | real log-gradient | model full | model lash mask (DOF) | shadow ratio full/no-lash (blue darker) | corneal reflection (red lash, green lid)", (4, 16), 0, 0.45, (255, 255, 255), 1)
cv2.imwrite(out, np.vstack([hdr, img])); print(out, img.shape)
