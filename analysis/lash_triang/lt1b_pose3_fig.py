"""x4 raw check of the three-cue poses (item 1): margin (red), root (green) and skin KLT points (cyan = tracked, magenta line to the
model prediction) for chosen frames. usage: lt1b_pose3_fig.py tag g [g ...]"""
import sys, json, numpy as np, cv2, lt_common as C, lt_pose as P, lt_pose3 as P3
tag = sys.argv[1]; Pm, Pr = P.margin_model(); rows = []
for g in map(int, sys.argv[2:]):
    d = json.load(open(C.OUT + f"poses3/{tag}/pose_g{g}.json")); v = P3.view7([d[k] for k in ("a_r", "roll", "yaw", "c1", "c2")] + d["eyeT"][:2]); im = C.frame(g)
    qm, _ = C.project(Pm, v); qr, _ = C.project(Pr, v); cells = []
    for xc in (420, 700, 980):
        o = np.argsort(qm[:, 0]); yc = np.interp(xc, qm[o, 0], qm[o, 1]); x0 = xc - 60; y0 = int(yc - 100)
        a = cv2.resize(cv2.cvtColor(C.to_u8(im[y0:y0 + 140, x0:x0 + 120]), cv2.COLOR_GRAY2BGR), (480, 560), interpolation=cv2.INTER_NEAREST); b = a.copy()
        for Q, col in ((qm, (0, 0, 255)), (qr, (0, 220, 0))): cv2.polylines(b, [np.round((Q - [x0, y0]) * 4 + 2).astype(np.int32)], False, col, 1, cv2.LINE_AA)
        C.put(b, [f"g{g} a_r {d['a_r']:+.1f} x{xc}", f"skin med {d['skin_median_px']} px (n {d['skin_n']})"], scale=0.5, col=(0, 255, 255))
        cells.append(np.vstack([a, b]))
    rows.append(np.hstack(cells))
hd = C.header(rows[0].shape[1], [f"ITEM 1 three-cue lid poses ({tag}): raw x4; top raw only, bottom RED = margin (posterior border), GREEN = root curve.",
                                 "Accept only if RED sits on the visible margin (lid -> eye) in every zoom."], scale=0.5)
cv2.imwrite(C.REV + f"S4_pose3_{tag}.png", np.vstack([hd] + rows)); print("ok")
