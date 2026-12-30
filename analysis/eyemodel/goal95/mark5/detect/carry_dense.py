"""does a dense movement field carry the lashes over a blink better than the flat pose? lines of frame a (another opening, most alike eye opening) -> frame b. judged by the OTHER finder's map (d3) and by the lines t1 sees in b.
ways: flat pose | + DIS flow with smooth levels (gaussian 0/8/16/30 px) | median of 3 start frames. control: line pushed 6 / 12 px sideways BEFORE carrying"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from lash_memory3 import *
from scipy.ndimage import gaussian_filter as gf
N1 = pickle.load(open(T + "own_t1.pkl", "rb")); cv2.setNumThreads(1)
def dense(a, b, sm=(0, 8, 16, 30)):
    A = np.load(T + f"p{a}.npy"); Bm = np.load(T + f"p{b}.npy"); M = pose(b); Mi = inv(pose(a)); H_ = np.vstack([M, [0, 0, 1]]) @ np.vstack([Mi, [0, 0, 1]]); W = cv2.warpAffine(A, H_[:2], (960, 1080), borderMode=cv2.BORDER_REPLICATE); g = lambda I: hpv(I); d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d.setFinestScale(1); F = d.calc(np.ascontiguousarray(g(W)), np.ascontiguousarray(g(Bm)), None)
    P = np.concatenate(G[b]); m = np.zeros(F.shape[:2], np.float32); cv2.fillConvexPoly(m, cv2.convexHull(P.round().astype(np.int32)), 1.); w = gf(m, 10) + 1e-3; return H_[:2], {s: F if s == 0 else np.stack([gf(F[..., k] * w, s) / gf(w, s) for k in (0, 1)], -1) for s in sm}
def carry(l, H_, F=None): p = ap(H_, l); return p if F is None else p + np.stack([mc(F[..., k], [p[:, 1], p[:, 0]], order=1, mode="nearest") for k in (0, 1)], 1)
def one(b):
    A = sorted((a for a in good if EP[a] != EP[b]), key=lambda a: abs(Z[a] - Z[b])); s = []; u = set()
    for a in A:
        if EP[a] not in u: u.add(EP[a]); s.append(a)
        if len(s) == 3: break
    E = evid("d3", b); Pg = np.concatenate(G[b]); LB = [rs(np.asarray(l, float)) for l in N1[b]]; tr = cKDTree(np.concatenate(LB)) if LB else None; tb = np.concatenate([tang(l) for l in LB]); r = defaultdict(list)
    for a in s:
        H_, F = dense(a, b); La = [rs(np.asarray(l, float)) for l in N1[a]]; Pa = np.concatenate(G[a]); lo, hi = Pa.min(0) - 10, Pa.max(0) + 10; La = [l for l in La if len(l) >= 9 and (l > lo).all() and (l < hi).all()]
        for push in (0, 6, 12):
            for l in La:
                t = tang(l); q = l + push * np.c_[-t[:, 1], t[:, 0]]
                for k, f in [("flat", None)] + [(f"flow {s_}", F[s_]) for s_ in F]:
                    x = carry(q, H_, f); tx = tang(x); d, i = tr.query(x); r[k, push].append((look(E, x, tx).mean(), ((d < 2) & (np.abs((tx * tb[i]).sum(1)) > .93)).mean() >= .5))
    return EP[b], {k: np.mean(v, 0) for k, v in r.items() if v}
if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex: R = list(ex.map(one, good[::3], chunksize=2))
    e = np.array([x for x, _ in R]); ks = list(R[0][1])
    for k in ("flat", "flow 0", "flow 8", "flow 16", "flow 30"):
        o = []
        for p in (0, 6, 12): v = np.array([[*x[k, p]] for _, x in R if (k, p) in x]); eo = np.array([a for a, x in R if (k, p) in x]); o += list(np.mean([v[eo == q].mean(0) for q in np.unique(eo)], 0))
        print("%-8s other finder's map: right place %.3f, pushed 6 px %.3f, 12 px %.3f | a line of the same finder there: %.2f, pushed %.2f, %.2f" % (k, o[0], o[2], o[4], o[1], o[3], o[5]))
    print("CARRYDONE")
