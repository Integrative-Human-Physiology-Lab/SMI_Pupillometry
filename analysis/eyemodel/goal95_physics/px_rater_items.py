"""streaks for the blinded raters: raw polylines + frame ranges in which the lid moves >= 30 px against the eye. Lid motion measured in the picture (lash band beside K1..N4, template search); eye motion from the lower-lid-side sclera/limbus band."""
from px_common import *; import json
A = np.load(DAT + "closing.npy", mmap_mode="r"); G = np.load(DAT + "closing_g.npy"); P = json.load(open(DAT + "partly.json")); S = json.load(open(OUT + "streaks_f531.json"))["streaks"]
def track(g0, box, lo, hi):
    """vertical/horizontal shift of a box from g0, frame to frame, NCC reported"""
    x, y, w, h = box; f = lambda g: cv2.GaussianBlur(np.asarray(A[int(np.where(G == g)[0][0])]), (0, 0), 1.5).astype(np.float32); out = {g0: (0., 0., 1.)}
    for d in (-1, 1):
        cx, cy, g = x, y, g0; tpl = f(g0)[y:y + h, x:x + w]
        while lo <= g + d <= hi:
            g += d; F = f(g); x0, y0 = max(cx - 14, 0), max(cy - 40, 0); r = cv2.matchTemplate(F[y0:cy + h + 40, x0:cx + w + 14], tpl, cv2.TM_CCOEFF_NORMED); _, v, _, m = cv2.minMaxLoc(r); cx, cy = x0 + m[0], y0 + m[1]
            if v < .5: break
            out[g] = (cx - x, cy - y, round(float(v), 2)); tpl = F[cy:cy + h, cx:cx + w].copy()
    return dict(sorted(out.items()))
items = []; SEG = {50009: (49998, 50018), 50041: (50035, 50049), 42616: (42610, 42650), 42955: (42943, 43002)}
for g, (lo, hi) in SEG.items():
    k = np.array(P[str(g)]["K1"]); lid = track(g, (int(k[-1][0]) - 40, int(k[-1][1]) - 60, 200, 70), lo, hi); dy = {a: v[1] for a, v in lid.items()}; mn, mx = min(dy.values()), max(dy.values()); print(g, "tracked", min(dy), max(dy), "lid y range", mn, mx, {a: v for a, v in list(dy.items())[::4]}, "min ncc", min(v[2] for v in lid.values()))
    for s in ("Sa", "Sc"): items.append(dict(id=f"{s}_{g}", frame=g, polyline_raw=(np.array(P[str(g)][s])[::3] + [235, 0]).round(1).tolist(), frame_range=[int(min(dy)), int(max(dy))], lid_motion_px=int(mx - mn), motion_ok=bool(mx - mn >= 30)))
import px_casters as K
near = np.argsort(np.abs(K.R[:, 0] - 48686))[:12] if K.R[:, 0].max() > 5000 else None; print("R head", K.R[:3].round(2).tolist(), "near f531", None if near is None else [(int(K.R[i, 0]), round(float(K.R[i, 1]), 1)) for i in near]); json.dump(items, open(DAT + "rater_tmp.json", "w"))
