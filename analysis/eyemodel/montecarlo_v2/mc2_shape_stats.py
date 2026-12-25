"""Shape statistics of 3D strand sets (RESULTS 'Shape statistics'; the step4/shape_stats.json table), CPU only.
Per strand (3D polyline, rig mm): length; total turn = sum of the angles between consecutive segment directions; max curvature = max over
the joints of angle / mean adjacent segment length; turn > pi / > 1 rad; 2D self-crossing (any two non-adjacent segments of the f531
projection intersect). The biology / Kerbiriou prior row is copied from the existing step4/shape_stats.json (not recomputed).
usage: mc2_shape_stats.py out.json name=path.npz [name=path.npz ...]   (npz with P3; px / px_f531 for the 2D test if present)"""
import sys, json, numpy as np

def seg_cross(a, b, c, d):
    def o(p, q, r): return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0

def stats(P, Q=None):
    L, T, K, X = [], [], [], []
    for i, p in enumerate(P):
        d = np.diff(p, axis=0); l = np.linalg.norm(d, axis=1); ok = l > 1e-9; d, l = d[ok], l[ok]
        u = d / l[:, None]; ang = np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1))
        L.append(l.sum()); T.append(ang.sum()); K.append((ang / (0.5 * (l[1:] + l[:-1]))).max() if len(ang) else 0.0)
        if Q is not None:
            q = Q[i]; n = len(q) - 1
            X.append(any(seg_cross(q[a], q[a + 1], q[b], q[b + 1]) for a in range(n) for b in range(a + 2, n)))
    L, T, K = map(np.array, (L, T, K))
    return dict(n=int(len(P)), length_mm_median=round(float(np.median(L)), 2), total_turn_rad_median=round(float(np.median(T)), 3),
                total_turn_rad_p90=round(float(np.percentile(T, 90)), 3), max_curv_rad_per_mm_median=round(float(np.median(K)), 3),
                pct_turn_over_pi=round(100 * float((T > np.pi).mean()), 1), pct_turn_over_1rad=round(100 * float((T > 1).mean()), 1),
                pct_self_crossing_2d=None if Q is None else round(100 * float(np.mean(X)), 1))

if __name__ == "__main__":
    out = {}
    for a in sys.argv[2:]:
        nm, p = a.split("=", 1); z = np.load(p); Q = z["px_f531"] if "px_f531" in z.files else (z["px"] if "px" in z.files else None)
        out[nm] = stats(z["P3"].astype(float), Q); print(nm, out[nm])
    prev = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/step4/shape_stats.json"))
    for k, v in prev.items():
        if k.startswith("biology"): out[k] = v
    json.dump(out, open(sys.argv[1], "w"), indent=1)
