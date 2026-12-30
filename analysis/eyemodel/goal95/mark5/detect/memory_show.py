"""look at the lash memory: same number = same colour in frames of different openings; solid = seen now, thin grey = remembered. usage: memory_show.py old|t1"""
import os, sys; os.environ["LINES"] = sys.argv[1]; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import lash_memory as m, numpy as np, cv2, pickle, colorsys
D = m.real(); q = pickle.load(open(m.T + ("memory.pkl" if sys.argv[1] == "old" else f"memory_{sys.argv[1]}.pkl"), "rb")); V = q["V"]; m.HZ = q["HZ"]; n = m.Counter(b for l in V for b in set(l) if b >= 0); eo = m.defaultdict(set); [eo[b].add(m.EP[d[0]]) for d, l in zip(D, V) for b in l if b >= 0]; top = {b for b in n if len(eo[b]) >= 5}; print("numbers in 5+ openings", len(top), "lines per number and frame", round(np.mean([c for l in V for b, c in m.Counter(l).items() if b >= 0]), 2))
B = {i: x for i, x, *_ in q["B"]}; e = [m.EP[d[0]] for d in D]; pick = [max((k for k in range(len(D)) if e[k] == o), key=lambda k: sum(b in top for b in V[k])) for o, _ in m.Counter(e).most_common(6)]; col = lambda i: tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * .618) % 1, .75, 1)); R = []
for k in sorted(pick):
    f, z, L = D[k]; I = np.load(m.T + f"p{f}.npy"); M = m.pose(f); P = np.concatenate(m.G[f]); x0, y0 = np.maximum(P.min(0) - 50, 0).astype(int); x1, y1 = np.minimum(P.max(0) + 50, [960, 1080]).astype(int); a = cv2.resize(cv2.cvtColor(cv2.createCLAHE(3, (8, 8)).apply(I), cv2.COLOR_GRAY2BGR)[y0:y1, x0:x1], None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC); b = a.copy(); d = lambda l: ((m.ap(M, np.asarray(l)) - [x0, y0]) * 2.4).round().astype(np.int32)
    for i in top - set(V[k]): cv2.polylines(b, [d(B[i])], False, (110, 110, 110), 1, cv2.LINE_AA)
    for l, i in zip(L, V[k]):
        if i in top: p = d(l); cv2.polylines(b, [p], False, col(i), 2, cv2.LINE_AA); cv2.putText(b, str(i), tuple(int(v) for v in p[len(p) // 2]), 0, .5, col(i), 1, cv2.LINE_AA)
    s = np.hstack([a, b]); cv2.putText(s, f"frame {f}", (8, 20), 0, .6, (255, 255, 255), 1, cv2.LINE_AA); R.append(cv2.resize(s, (1000, int(s.shape[0] * 1000 / s.shape[1])), interpolation=cv2.INTER_AREA))
h = min(r.shape[0] for r in R); R = [r[:h] for r in R]; cv2.imwrite(f"nets/memory_{sys.argv[1]}.png", np.vstack([np.hstack(R[i:i + 2]) for i in range(0, 6, 2)]))
