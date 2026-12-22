"""Overlay: real frame + measured lid contour (cyan, the job's target) + model occluding edge per column, coloured by the hit's
height above the globe (green < 0.5 mm = posterior border on the globe, yellow 0.5-1.5, red > 1.5 mm = anterior lid / skin).
usage: margin_overlay.py job_dir frames_dir out.png"""
import sys, json, numpy as np, cv2
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4"
jd, fd, out = sys.argv[1:4]; J = json.load(open(jd + "/frames.json")); tiles = []
for j in J:
    try: g = cv2.cvtColor(np.load(f"{fd}/f{j['frame']:05d}.npz", allow_pickle=False)["gray"], cv2.COLOR_GRAY2BGR)
    except FileNotFoundError:   # not a step-A frame (f531): read the clip sequentially (seeking is unreliable), picture x 235..1686
        cap = cv2.VideoCapture(CLIP)
        for _ in range(j["frame"] + 1): ok, fr = cap.read()
        g = cv2.cvtColor(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)[:, 235:1686], cv2.COLOR_GRAY2BGR)
    E = np.array(j["edge"])
    tgt = np.c_[E[:, 0], E[:, 2]].astype(np.int32); cv2.polylines(g, [tgt], False, (255, 255, 0), 3, cv2.LINE_AA)
    for row in E:
        x, ym, yt, dep = row[:4]; isS = len(row) > 5 and row[5] > 0.5
        col = (0, 220, 0) if dep < 0.5 else ((0, 220, 255) if dep < 1.5 else (0, 0, 255)); cv2.circle(g, (int(x), int(ym)), 9, col, -1)
        if isS: cv2.circle(g, (int(x), int(ym)), 12, (255, 255, 255), 2)   # white ring = the margin strip is the visible edge here
    r = E[:, 2] - E[:, 1]; c = np.abs(E[:, 0] - 566) < 400
    t = cv2.resize(g[:700, :1288], (540, 293))
    band = np.zeros((26, t.shape[1], 3), np.uint8)
    cv2.putText(band, f"f{j['frame']}  |res| central {np.abs(r[c]).mean():.0f}px ends {np.abs(r[~c]).mean():.0f}px  depth med {np.median(E[:,3]):.1f}mm", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(np.vstack([band, t]))
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
img = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
leg = np.zeros((30, img.shape[1], 3), np.uint8); x = 8
for col, txt in (((255, 255, 0), "measured contour (target)"), ((0, 220, 0), "model edge on globe <0.5mm"), ((0, 220, 255), "0.5-1.5mm"), ((0, 0, 255), "model edge >1.5mm above globe (anterior lid)"), ((255, 255, 255), "ring = strip hit")):
    cv2.rectangle(leg, (x, 8), (x + 16, 24), col, -1); cv2.putText(leg, txt, (x + 22, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); x += 40 + 10 * len(txt)
cv2.imwrite(out, np.vstack([leg, img]))
