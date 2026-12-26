"""second attempt: shift from the IRIS texture (peak within 40 px of the pupil shift, must beat every shift >= 12 px from the peak); then the sclera, held out, at that shift +-14 px (eye rotation moves sclera and iris differently) against 20-54 px. Controls: neighbouring closing frame as reference (same method, texture must match if visible)"""
from px_fine_regtest import *
import px_fine_regtest as Q
BIG = [(x, y) for x in range(-52, 53, 4) for y in range(-52, 53, 4)]
def win(o, c, near, far): n = max((v for g, v in o.items() if np.hypot(g[0] - c[0], g[1] - c[1]) <= near and np.isfinite(v)), default=np.nan); f = max((v for g, v in o.items() if np.hypot(g[0] - c[0], g[1] - c[1]) >= far and np.isfinite(v)), default=np.nan); return n, f
R = {}
for n, (a, s, b) in CLIPS.items():
    A, g = grab(a, b + 12); G_ = g.tolist(); of = [q for q in OPEN[n[:5]]["open"] if q in G_ and pup(A[G_.index(q)]) is not None]; Lk = lash_track(A, g, TK[n[:5]]); refs = [(q, pup(A[G_.index(q)]), hp2(lg(A[G_.index(q)])), ok_(A[G_.index(q)])) for q in {of[0], of[-1]}]; rows = []; prev = None
    for q in [q for q in range(s, b + 1) if q in Lk and q not in of]:
        i = G_.index(q); p = pup(A[i])
        if p is None: continue
        reg = regions(p, Lk[q][0][-1]); L = hp2(lg(A[i])); m = ok_(A[i]); best = None
        for rq, rp, HT, mT in refs:
            sh = np.array(p[:2]) - rp[:2]; Q.GRID, Q.FINE = GRID, FINE; o = surf(L, m, HT, mT, reg["iris"], sh)
            if not o: continue
            c = max((k for k in o if np.isfinite(o[k])), key=o.get); nr, fr = win(o, c, 0, 12)
            if best is None or nr - fr > best[0]: best = (nr - fr, rq, sh + c, nr, fr, HT, mT)
        if best is None: continue
        ys = np.where(reg["sclera"] & m); e = dict(g=q, ref=best[1], shift=best[2].tolist(), iris=(best[3], best[4])); Q.GRID, Q.FINE = BIG, []; o = surf(L, m, best[5], best[6], reg["sclera"], best[2]); e["sclera"] = win(o, (0, 0), 14, 20) if o else None; e["sclera_texture_sd"] = float(np.std(L[ys])) if len(ys[0]) else None
        if prev is not None and q - prev[0] <= 3: o = surf(L, m, prev[2], prev[3], reg["sclera"], np.array(p[:2]) - prev[1][:2]); e["sclera_neighbour"] = win(o, (0, 0), 14, 20) if o else None
        prev = (q, p, L, m); rows.append(e)
    R[n] = rows; good = [e for e in rows if e["iris"][0] - e["iris"][1] > .05]; f = lambda k, Z: (lambda v: f"{sum(x[0] > x[1] for x in v)}/{len(v)} (near {np.median([x[0] for x in v]):.3f} wrong {np.median([x[1] for x in v]):.3f})" if v else "none")([e[k] for e in Z if e.get(k)])
    print(n, "frames", len(rows), "| iris peak clear by >.05:", len(good), "median", np.median([e["iris"] for e in rows], 0).round(3), "| sclera held out, those frames:", f("sclera", good), "| all:", f("sclera", rows), "| neighbour frame control:", f("sclera_neighbour", rows), "| sclera texture sd %.4f" % np.median([e["sclera_texture_sd"] for e in rows if e["sclera_texture_sd"]]), flush=True)
json.dump(R, open(OUT + "fine_regtest2.json", "w"), indent=1, default=float)
