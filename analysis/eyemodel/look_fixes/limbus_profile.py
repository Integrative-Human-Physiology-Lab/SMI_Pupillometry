"""Radial limbus profile (horizontal sectors +-30 deg, both sides) about the limbus centre, real (mirrored) vs a Unity render."""
import numpy as np, cv2, sys, json
C = np.array([896.85, 528.59])
def prof(g, rr=np.arange(300, 460, 2.0)):
    out = {}
    for side, a0 in (("nasal_left", 180.0), ("temporal_right", 0.0)):
        vals = []
        for r in rr:
            a = np.radians(a0 + np.linspace(-30, 30, 61)); x = C[0] + r * np.cos(a); y = C[1] + r * np.sin(a)
            vals.append(np.median(cv2.remap(g, x.astype(np.float32)[None], y.astype(np.float32)[None], cv2.INTER_LINEAR)))
        out[side] = np.array(vals)
    return rr, out
def edge(rr, v):
    lo, hi = np.median(v[(rr > 330) & (rr < 360)]), np.median(v[rr > 420]); f = (v - lo) / (hi - lo)
    r50 = float(np.interp(0.5, f, rr)) if f[-1] > f[0] else np.nan; r10 = float(np.interp(0.1, f, rr)); r90 = float(np.interp(0.9, f, rr))
    return dict(iris=round(float(lo), 1), sclera=round(float(hi), 1), r50=round(r50, 1), w10_90=round(r90 - r10, 1), min_near_edge=round(float(v[(rr > r50 - 40) & (rr < r50 + 5)].min()), 1))
if __name__ == "__main__":
    res = {}
    for nm, f, flip in [("real", "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/UNITY_CHECK/real_f531_picture.png", True)] + [(a, a, False) for a in sys.argv[1:]]:
        g = cv2.imread(f, 0).astype(np.float32); g = cv2.flip(g, 1) if flip else g
        rr, P = prof(g); res[nm] = {s: edge(rr, v) for s, v in P.items()}; res[nm]["profile"] = {s: v.round(1).tolist() for s, v in P.items()}
        print(nm, {s: res[nm][s] for s in P})
    json.dump(res, open("limbus_profiles.json", "w"))
