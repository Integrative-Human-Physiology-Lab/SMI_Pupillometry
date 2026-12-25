"""Overlay of closing_3d_sets(.json|_smoke.json): lash + predicted shadow band per light, on raw pixels."""
import sys, json, cv2, numpy as np
from px_common import *
sfx = sys.argv[1] if len(sys.argv) > 1 else ""; J = json.load(open(OUT + f"closing_3d_sets{sfx}.json")); A = np.load(DAT + "closing.npy", mmap_mode="r"); G = np.load(DAT + "closing_g.npy").tolist(); TR = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/phone_map/tracks.json")); print(A.shape, A.dtype)
C = dict(K1=(60, 200, 60), K2=(60, 60, 255), K3=(255, 160, 0), N4=(0, 220, 255), N5=(255, 80, 255)); LS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["LED_N_near", "az40_el40", "az60_el0"]; X0, Y0, W_, H_, z = 780, 380, 560, 420, 2
rows = []
for g in (50009, 42616):
    if g not in G: print("no frame", g); continue
    im = np.asarray(A[G.index(g)]).astype(float); im = im[..., 0] if im.ndim == 3 else im; dx = 235 if im.shape[1] < 1500 else 0; r = []
    for ln in [None] + LS:
        c = im[Y0:Y0 + H_, X0 + 235 - dx:X0 + 235 - dx + W_]; c = cv2.createCLAHE(2., (4, 4)).apply(np.clip((np.minimum(c, 200) - 10) / 190 * 255, 0, 255).astype(np.uint8)); c = cv2.cvtColor(cv2.resize(c, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR); P = lambda a: ((np.array([p for p in a if p]) - [X0 + 235, Y0] + .5) * z).astype(int)
        m = [m for m in TR if str(g) in TR[m]][0]
        if ln:
            for l, q in J["lashes"].items():
                cv2.polylines(c, [P(TR[m][str(g)][l])], False, C[l], 2, 16); s = q["shadows"][ln].get(str(g))
                if s:
                    for k in s["curves"]:
                        if sum(p is not None for p in k) > 1: cv2.polylines(c, [P(k)], False, C[l], 1, 16)
        cv2.putText(c, f"{g} {ln or 'raw'}", (8, 28), 0, .9, (255, 255, 255), 2); r.append(c)
    rows.append(np.hstack(r[:2])); rows.append(np.hstack(r[2:]))
cv2.imwrite(REV + f"12a_sets{sfx}.png" if "REV" in globals() else OUT + f"REVIEW/12a_sets{sfx}.png", np.vstack(rows))
