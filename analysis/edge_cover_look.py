"""covered against shaded, real frames. left: raw; right: orange = COVERED (picture brighter than the pupil just inside the edge: edge hidden, do not measure), blue = SHADED (iris darker than elsewhere: edge there, may be pushed), green = clear. Marks from features of edge_reliability.py: X[:,3] > .15 / X[:,1] < .7. usage: none"""
import numpy as np, cv2
from edge_correct_planted import dat
d = dat(); D = list(np.load("D:/Komisaruk_Lab/Iris Study/EDGE_RELIABILITY/shadow_goal/points.npy", allow_pickle=True)); S = []; G = []
def cls(m): X = m["X"]; return np.where(X[:, 3] > .15, 2, np.where(X[:, 1] < .7, 1, 0))
for m in D: c = cls(m); G.append([(c == 2).sum(), (c == 1).sum(), len(c)])
G = np.array(G); used = set()
for want in (0, 1):
    n = 0
    for i in np.argsort(-G[:, want]):
        m = D[i]
        if m["tag"][:2] in used and n < 2 and want == 0 or (want, m["tag"][:2]) in used: continue
        used.add((want, m["tag"][:2])); n += 1; t = m["tag"]; I = np.asarray(np.load(d + ("cover_BNL.npy" if t == "BNL" else f"local_cache_{t}.npy"), mmap_mode="r")[m["f"]]); P = m["P"]; x0, y0 = np.maximum(P.min(0) - 60, 0).astype(int); x1, y1 = np.minimum(P.max(0) + 60, [I.shape[1], I.shape[0]]).astype(int); c = I[y0:y1, x0:x1].astype(float); k = min(640 / c.shape[1], 480 / c.shape[0]); lo, hi = np.percentile(c, [1, 97]); a = np.zeros((480, 640, 3), np.uint8); z = cv2.cvtColor(cv2.resize(np.clip((c - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), None, fx=k, fy=k), cv2.COLOR_GRAY2BGR); a[:z.shape[0], :z.shape[1]] = z[:480, :640]; b = a.copy()
        for q, g in zip((P - [x0, y0]) * k, cls(m)): cv2.circle(b, tuple(int(v) for v in q), 3, [(110, 220, 90), (255, 160, 40), (30, 130, 255)][g], -1, cv2.LINE_AA)
        cv2.putText(a, f"{t}  most {'covered' if want == 0 else 'shaded'}", (10, 465), 0, .8, (255, 255, 255), 2, cv2.LINE_AA); S.append(np.hstack([a, b]))
        if n == 3: break
cv2.imwrite("D:/Komisaruk_Lab/Iris Study/EDGE_RELIABILITY/shadow_goal/cover_look.png", np.vstack([np.hstack([S[i], S[i + 3]]) for i in range(3)]))
