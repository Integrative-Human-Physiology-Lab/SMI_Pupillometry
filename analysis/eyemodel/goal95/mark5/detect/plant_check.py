"""is the planted test fair? same measure for real lines and planted ones: carried by the field from another opening / the frame before, how far away (sideways) is the nearest parallel line; for real lines minus the chance level (pushed 9 px)."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from memory_plant import *
def near(x, C):
    if len(x) < 8: return 99.
    t = tang(x); b = 99.
    for y in C:
        d, k = cKDTree(y).query(x); m = np.abs((t * tang(y)[k]).sum(1)) > .93; m &= (k > 0) & (k < len(y) - 1)
        if m.sum() >= 6: b = min(b, np.median(d[m]))
    return b
def job(b):
    LN = lines_of("t1"); r = np.random.default_rng(b); o = []
    P = np.concatenate(G[b]); top = P[:, 1].max() + 20
    for kind, A in (("same opening", [a for a in good if EP[a] == EP[b] and a != b][:2]), ("other opening", sorted((a for a in good if EP[a] != EP[b]), key=lambda a: abs(Z[a] - Z[b]))[:3])):
        for a in A:
            H_, F = field(a, b); R = [rs(np.asarray(l, float)) for l in LN[b]]
            for l in LN[a]:
                l = rs(np.asarray(l, float))
                if len(l) < 12 or l[:, 1].mean() > top: continue
                x = rs(carry(l, H_, F)); o.append(("real", kind, near(x, R))); o.append(("real pushed", kind, near(x + 9 * r.choice([-1, 1]) * nrm_(x), R)))
            for mv in (0., 1.5, 3.):
                S_ = PL[mv]; q = {k: y for k, y, *_ in S_.get(b, [])}
                for k, y, *_ in S_.get(a, []):
                    if k in q: o.append((f"planted {mv}", kind, near(rs(carry(y, H_, F)), [q[k]])))
    return o
def ini(p): globals().update(PL=p)
if __name__ == "__main__":
    PL = {m: plant(1, m) for m in (0., 1.5, 3.)}
    with ProcessPoolExecutor(6, initializer=ini, initargs=(PL,)) as ex: D = defaultdict(list); [D[a, b].append(c) for r in ex.map(job, good[::4]) for a, b, c in r]
    for k, v in sorted(D.items()): v = np.array(v); print("%-14s %-14s n %5d | within 1/2/3/4/6 px: %s" % (*k, len(v), " ".join("%.2f" % (v < t).mean() for t in (1, 2, 3, 4, 6))))
