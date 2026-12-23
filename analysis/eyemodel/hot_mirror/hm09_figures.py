"""Pictures for RESULTS.md (raw pixels, predicted vs found):
GLINTS_F531.png - BN f531 (clip L Scratch frame 531 = raw part-0 48686), picture px, gamma-stretched raw pixels; circles =
  predictions (rig geometry, Le Grand eye, hot mirror), crosses = spots found by the detector.
GHOST_STACKS.png - the glint-aligned top-hat median stacks (1976 / 1986 frames) with the predicted back-surface ghost
  positions for t = 0.5 ... 4 mm (coating toward the eye: dx = -51 t; coating on the back: +51 t)."""
import numpy as np, cv2, hm_optics as O
S = "D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/"
z = np.load(S + "_scratch/bn_clip_f500_559.npz"); g = z["531"][:, 235:1686].astype(np.float32)
x0, y0, x1, y1 = 140, 430, 900, 640; F = 2
v = np.clip(255 * (np.clip(g[y0:y1, x0:x1] - 6, 0, None) / 120) ** 0.55, 0, 255).astype(np.uint8)
v = cv2.resize(cv2.cvtColor(v, cv2.COLOR_GRAY2BGR), None, fx=F, fy=F, interpolation=cv2.INTER_NEAREST)
def mark(x, y, col, lab, r=13, cross=False, dy=-18):
    X, Y = int((x - x0) * F), int((y - y0) * F)
    if cross: cv2.drawMarker(v, (X, Y), col, cv2.MARKER_CROSS, 22, 2)
    else: cv2.circle(v, (X, Y), r * F // 2 + 6, col, 2)
    cv2.putText(v, lab, (X - 30, Y + dy * F // 2 - 10), 0, 0.55, col, 2)
cc = O.T_REF + O.COR_C
pick = lambda x, ref: np.atleast_2d(x)[np.argmin(np.abs(np.atleast_2d(x)[:, 0] - ref))]
P = {"P2 T": pick(O.purkinje_px(O.LED_T, 2)[0], 340), "P2 N": pick(O.purkinje_px(O.LED_N, 2)[0], 730),
     "P4 N": pick(O.purkinje_px(O.LED_N, 4)[0], 400), "P4 T": pick(O.purkinje_px(O.LED_T, 4)[0], 740)}
for k, p in P.items(): mark(p[0], p[1], (255, 0, 255) if "P4" in k else (0, 165, 255), k + " pred", dy=+40 if "T" in k and "P4" in k else -18)
m48 = O.mirror(45, 48); p = pick(O.purkinje_px(O.reflect_pt(O.LED_T, m48), 1)[0], 640); mark(p[0], p[1], (0, 0, 255), "T mirror img, plate 48", dy=+44)
rc = O.reflect_pt(O.C0); 
for s, lab in ((15, "lens LED +15"), (-15, "lens LED -15"), (0, "coaxial")):
    p = pick(O.purkinje_px(O.reflect_pt(rc + np.array([0, 0, s])), 1)[0], 560); mark(p[0], p[1], (255, 255, 0), lab, dy=+40 if s else -18)
for (x, y, lab) in ((678.3, 533.8, "med (found)"), (335.2, 546.5, "found"), (736.3, 523.5, "found"), (395.9, 526.4, "found"), (835, 519.5, "N2 (found)")):
    mark(x, y, (0, 255, 0), "" if lab == "found" else lab, cross=True, dy=-30)
cv2.putText(v, "BN_070622 L f531 raw (gamma-stretched). green +: found; orange: P2 pred; magenta: P4 pred; red: T-LED mirror image (Unity plate 48 mm);",
            (8, 22), 0, 0.5, (255, 255, 255), 1)
cv2.putText(v, "cyan: lens-side LEDs via the mirror (nothing there). med = T-LED mirror image when the plate is 20-40 mm from the lens (fit) - see RESULTS",
            (8, 42), 0, 0.5, (255, 255, 255), 1)
cv2.imwrite(S + "GLINTS_F531.png", v)
G = np.load(S + "_scratch/bn/ghost_stack.npz"); HX = 260; rows = []
for s in ("T", "N"):
    a = np.clip(G[s + "_median"] * 6, 0, 255).astype(np.uint8); a = cv2.resize(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), None, fx=2, fy=6, interpolation=cv2.INTER_NEAREST)
    for t in (0.5, 1, 1.5, 2, 3, 4):
        for sg, col in ((-1, (0, 0, 255)), (1, (255, 200, 0))):
            X = int((HX + sg * 51 * t) * 2)
            if 0 <= X < a.shape[1]: cv2.line(a, (X, 0), (X, 12), col, 2); cv2.putText(a, "%g" % t, (X - 8, 30), 0, 0.4, col, 1)
    cv2.putText(a, "%s glint stack (n=%d), top-hat median x6; red = ghost if coating faces eye (t mm), blue = coating on back" % (s, G[s + "_n"]), (5, a.shape[0] - 8), 0, 0.45, (255, 255, 255), 1)
    rows.append(a)
cv2.imwrite(S + "GHOST_STACKS.png", np.vstack(rows))
print("ok")
