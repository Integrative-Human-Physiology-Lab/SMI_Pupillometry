"""Annotate the eye_cutaway renders: labels (leader lines to the job's projected anchors) + a mm scale bar (scale at the
iris plane depth, perpendicular to the view). usage: cutaway_annotate.py <dir> name1 [name2 ...] -> <name>_annotated.png"""
import sys, json, cv2, numpy as np
d = sys.argv[1]
for nm in sys.argv[2:]:
    im = cv2.imread(f"{d}/{nm}.png"); J = json.load(open(f"{d}/{nm}.json")); H, W = im.shape[:2]
    for k, L in enumerate(J["labels"]):
        x, y = int(L["x"]), int(L["y"])
        if not (0 <= x < W and 0 <= y < H) or L["z"] <= 0: continue
        tx = 40 if x < W / 2 else W - 330; ty = 60 + k * 70; ty = int(min(max(ty, 40), H - 40))
        cv2.line(im, (x, y), (tx + (300 if tx < W / 2 else 0), ty), (40, 40, 40), 1, cv2.LINE_AA); cv2.circle(im, (x, y), 5, (0, 0, 200), -1)
        cv2.putText(im, L["name"], (tx, ty + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    ppm = J["px_per_mm"]; x0, y0 = 60, H - 60; cv2.line(im, (x0, y0), (int(x0 + 5 * ppm), y0), (0, 0, 0), 5)
    for k in range(6): cv2.line(im, (int(x0 + k * ppm), y0 - 10), (int(x0 + k * ppm), y0 + 10), (0, 0, 0), 2)
    cv2.putText(im, "5 mm (at the iris plane)", (x0, y0 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(f"{d}/{nm}_annotated.png", im); print(nm, "px/mm", round(ppm, 1), "labels", len(J["labels"]))
