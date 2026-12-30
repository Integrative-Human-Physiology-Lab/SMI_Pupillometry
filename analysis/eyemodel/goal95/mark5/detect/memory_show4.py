"""the trusted lashes of one pass of memory v4 in openings minutes apart: same number = same colour; solid = seen, thin = remembered at its predicted place. usage: memory_show4.py walk"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from lash_memory4 import *; import colorsys
k = int(sys.argv[1]); B, R = pickle.load(open(T + f"memory4_{k}.pkl", "rb")); K = {b[0]: b for b in B if b[1] / b[2] >= .4 and b[5] >= 3}; print("trusted, 3+ openings:", len(K)); pick = [max((f for f in good if EP[f] == o), key=lambda f: sum(i in K for i in R[f])) for o, _ in Counter(EP.values()).most_common(6)]; S = []; ids = sorted(K, key=lambda i: np.median([x[:, 0].mean() for x, _ in K[i][6].values()])); nm = {i: n + 1 for n, i in enumerate(ids)}; col = lambda n: tuple(int(255 * c) for c in colorsys.hsv_to_rgb((n * .382) % 1, .8, 1))
for f in sorted(pick):
    I = np.load(T + f"p{f}.npy"); P = np.concatenate(G[f]); x0, y0 = np.maximum(P.min(0) - 50, 0).astype(int); x1, y1 = np.minimum(P.max(0) + 50, [960, 1080]).astype(int); a = cv2.resize(cv2.cvtColor(cv2.createCLAHE(3, (8, 8)).apply(I), cv2.COLOR_GRAY2BGR)[y0:y1, x0:x1], None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC); b = a.copy(); d = lambda x: ((x - [x0, y0]) * 2.4).round().astype(np.int32)
    for i in ids:
        if f not in K[i][6]: continue
        x, s = K[i][6][f]; c = col(nm[i]); p = d(x); cv2.polylines(b, [p], False, c if s else tuple(v // 2 for v in c), 2 if s else 1, cv2.LINE_AA)
        if s: q = tuple(int(v) for v in p[len(p) // 2]); cv2.putText(b, str(nm[i]), q, 0, .6, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(b, str(nm[i]), q, 0, .6, c, 1, cv2.LINE_AA)
    s = np.hstack([a, b]); cv2.putText(s, f"frame {f}", (8, 24), 0, .7, (255, 255, 255), 2, cv2.LINE_AA); S.append(cv2.resize(s, (1000, int(s.shape[0] * 1000 / s.shape[1])), interpolation=cv2.INTER_AREA))
h = min(r.shape[0] for r in S); S = [r[:h] for r in S]; cv2.imwrite(f"nets/memory4_{k}.png", np.vstack([np.hstack(S[i:i + 2]) for i in range(0, 6, 2)]))
