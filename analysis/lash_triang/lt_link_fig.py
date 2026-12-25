"""raw x4 figure of link predictions (item 2): per link, the target frame crop with the PREDICTED lash (red = observed part, thin red =
the rest), the snapped curve (cyan); left = raw only. Also the source-span frame closest in lid angle for comparison of appearance."""
import json, numpy as np, cv2, lt_common as C, lt_ridge as LR
LJ = json.load(open(C.OUT + "step2/links.json")); cells = []
for k, L in LJ.items():
    g = L["g"]; im = C.frame(g); Pp = np.array(L["pred"]); Ps = np.array(L["snapped"]); c = Pp.mean(0); w = 120
    x0 = int(np.clip(c[0] - w / 2, 0, C.W - w)); y0 = int(np.clip(c[1] - w / 2, 0, C.H - w))
    a = cv2.resize(cv2.cvtColor(C.to_u8(im[y0:y0 + w, x0:x0 + w]), cv2.COLOR_GRAY2BGR), (w * 4, w * 4), interpolation=cv2.INTER_NEAREST); b = a.copy()
    pp = lambda P_: np.round((P_ - [x0, y0]) * 4 + 2).astype(np.int32)
    cv2.polylines(b, [pp(Pp)], False, (0, 0, 255), 2, cv2.LINE_AA); cv2.polylines(b, [pp(Ps)], False, (255, 255, 0), 1, cv2.LINE_AA)
    C.put(b, [f"{k}: link err {L['link_err_px']} px, accepted {L['accepted']}", "nulls: " + ", ".join(f"{n['shift']:+d}px->{n['dist_to_true_snap_px']}px" for n in L["nulls"])], scale=0.45, col=(0, 255, 255))
    cells.append(np.hstack([a, b]))
hd = C.header(cells[0].shape[1], ["ITEM 2 link by PREDICTION into f531 (lid pose = identity, exact by definition): raw x4; right: RED = the 3D lash fitted on C2 span A",
                                  "(its observed part) projected into f531, CYAN = ridge snapped from it. Accepted only if snaps from +-14 px shifted starts end elsewhere."], scale=0.45)
cv2.imwrite(C.REV + "S5_link_f531.png", np.vstack([hd] + cells)); print("ok")
