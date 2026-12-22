import numpy as np, cv2, json, sys
B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"
J = json.load(open(B + "/pt_gap2/input.json")); FR = {f["frame"]: f for f in J["frames"]}
rows = []
for f in (80, 305):
    z = np.load(f"{B}/frames/f{f:05d}.npz"); g = z["gray"].astype(np.uint8); x0, y0 = z["crop"][:2]
    full = np.zeros((1080, 1451), np.uint8); full[y0:y0+g.shape[0], x0:x0+g.shape[1]] = g
    m = cv2.flip(cv2.resize(cv2.imread(f"{B}/pt_gap2/seed00/f{f:05d}_nolash.png", 0), (1451, 1080)), 1)
    p = cv2.flip(cv2.resize(cv2.imread(f"{B}/pt_gap2/seed00/f{f:05d}_full.png", 0), (1451, 1080)), 1)
    fr = FR[f]; xs = np.array(fr["lidX"]); ys = np.array(fr["lidY"])
    out = []
    for a in (full, m, p):
        c = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        pts = np.stack([xs, ys], 1).astype(np.int32); cv2.polylines(c, [pts], False, (0, 255, 0), 1)
        out.append(c[int(ys.min())-120:int(ys.min())+200, 300:900])
    rows.append(np.hstack(out))
cv2.imwrite(B + "/margin_fix/before_crops.png", np.vstack(rows))
