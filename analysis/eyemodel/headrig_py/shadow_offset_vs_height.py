"""Step 2d (2026-12-22): image displacement lash -> scleral shadow vs the lash point's height above the globe, for the
glint-validated rim LEDs (rig geometry, glint_led.py). Lash point on the camera ray of picture pixel q at height h above the
sclera sphere (r 12 mm about the eye centre); its shadow = where the ray LED -> lash point meets the sphere; reported: the
shadow's picture position, displacement, and how far below the lid border it lands (BN f480 border parabola).
usage: shadow_offset_vs_height.py out.json"""
import sys, json, numpy as np
sys.argv_ = sys.argv; exec(open("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py/glint_led.py").read().split("out = {")[0])
lid = np.load("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames/f00480.npz", allow_pickle=False)["lid"]; by = lambda x: lid[0] * x * x + lid[1] * x + lid[2]
def sph(o, d, r):
    b = o @ d; c = o @ o - r * r; D = b * b - c
    return None if D < 0 else o + d * (-b - np.sqrt(D))
res = []
for nm in ("LED_nasal", "LED_temporal"):
    Lp = np.array([l for l in G["leds"] if l["name"] == nm][0]["pos"]) * 1000
    for qx in (950, 1050, 1150):
        q = (qx, by(qx) - 8)   # lash pixel just above the border
        d = ray(*q)
        for h in (0.5, 1, 2, 3, 4, 6):
            Lw = sph(C, d, 12 + h)
            if Lw is None: continue
            u = Lw - Lp; u /= np.linalg.norm(u); S = sph(Lw, u, 12.0)
            if S is None: continue
            sp, _ = proj(S); res.append(dict(led=nm, lash_px=[qx, round(q[1], 1)], h_mm=h, shadow_px=sp.round(1).tolist(), disp_px=(sp - q).round(1).tolist(), below_border_px=round(float(sp[1] - by(sp[0])), 1)))
            print(res[-1])
json.dump(res, open(sys.argv[1], "w"), indent=0)
