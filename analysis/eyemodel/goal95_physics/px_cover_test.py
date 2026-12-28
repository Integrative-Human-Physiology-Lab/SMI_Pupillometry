"""diameter of covered pupils against the open frames before / after (interpolated in time). new = px_cover_outline, old = px_local_start.outline with its self-check; floor = the two open frames against each other. shape comes from the open frame BEFORE"""
from px_cover_outline import *
def job(p):
    X = np.load(DAT + "cover_BNL.npy", mmap_mode="r"); W = np.load(DAT + "cover_BNL_meta.npz")["W"]; ix = {int(f): i for i, f in enumerate(W)}; s, f, a, b = p[0], *map(int, p[1:]); U = {k: np.asarray(X[ix[k]]) for k in (f, a, b)}; oa, ob = outline(U[a]), outline(U[b]); r = dict(s=float(s), f=f, a=a, b=b)
    if not (oa["ok"] and ob["ok"]): return dict(r, why="open frame rejected")
    sh = shape_of(oa); na, nb = cover_outline(U[a], sh), cover_outline(U[b], sh)
    if not (na["ok"] and nb["ok"]): return dict(r, why="new fails on open")
    w = (f - a) / (b - a); r.update(ta=na["R"], tb=nb["R"], oa=oa["R"], ob=ob["R"], truth=(1 - w) * na["R"] + w * nb["R"], told=(1 - w) * oa["R"] + w * ob["R"]); n = cover_outline(U[f], sh); o = outline(U[f]); r.update(new=n.get("R", np.nan), nok=n["ok"], span=n.get("span", 0), res=n.get("res", np.nan), se=n.get("se", np.nan), old=o.get("R", np.nan), ook=o["ok"], c=np.array(n.get("c", (np.nan, np.nan))), use=n.get("use"), e=n.get("e"), sh=sh); return r
if __name__ == "__main__":
    PK = np.load(DAT + "cover_BNL_meta.npz")["PK"]
    with Pool(12) as p: D = p.map(job, [tuple(q) for q in PK], chunksize=4)
    np.save(DAT + "cover_BNL_test.npy", np.array(D, object), allow_pickle=True); G = [d for d in D if "truth" in d]; from collections import Counter; print(len(D), "moments, usable", len(G), Counter(d.get("why", "used") for d in D)); G = [d for d in G if abs(d["ta"] - d["tb"]) < 6]; fl = np.array([d["ta"] - d["tb"] for d in G]); print("before and after agree within 6 px (radius):", len(G), "| radius median %.0f px, before minus after |d| median %.2f" % (np.median([d["ta"] for d in G]), np.median(np.abs(fl))))
    print("open share | new outline: kept, radius error median / mean abs / 90 % / bias | old outline: kept, mean abs, bias")
    for lo, hi in ((.85, .93), (.7, .85), (.55, .7), (.4, .55), (.25, .4), (.25, .93)):
        g = [d for d in G if lo < d["s"] <= hi]; k = [d for d in g if d["nok"]]; e = np.array([d["new"] - d["truth"] for d in k]); q = [d for d in g if d["ook"]]; eo = np.array([d["old"] - d["told"] for d in q]); f_ = lambda e: "%.2f / %.2f / %.2f / %+.2f" % (np.median(np.abs(e)), np.abs(e).mean(), np.percentile(np.abs(e), 90), np.median(e)) if len(e) > 2 else "-"; print("%.2f-%.2f n %3d | %3.0f %% %s | %3.0f %% %s" % (lo, hi, len(g), 100 * len(k) / max(len(g), 1), f_(e), 100 * len(q) / max(len(g), 1), f_(eo)))
    X = np.load(DAT + "cover_BNL.npy", mmap_mode="r"); ix = {int(f): i for i, f in enumerate(np.load(DAT + "cover_BNL_meta.npz")["W"])}; S = []; rg = np.random.default_rng(1)
    for lo, hi in ((.7, .85), (.55, .7), (.4, .55)):
        g = [d for d in G if lo < d["s"] <= hi]
        for j in rg.permutation(len(g))[:5]:
            d = g[j]; im = np.asarray(X[ix[d["f"]]]).astype(np.float32); a = cv2.cvtColor(u8((im - 8) * 1.8), cv2.COLOR_GRAY2BGR)
            if np.isfinite(d["new"]) and d["use"] is not None:
                r = d["new"] * d["sh"]; P = np.c_[d["c"][0] + r * C2, d["c"][1] + r * S2]; cv2.polylines(a, [np.round(P).astype(np.int32)], True, (0, 220, 255) if d["nok"] else (80, 80, 255), 3); [cv2.circle(a, tuple(int(v) for v in P[t]), 7, (0, 230, 0), -1) for t in np.flatnonzero(d["use"])[::2]]
            a = cv2.resize(a, None, fx=.27, fy=.27, interpolation=cv2.INTER_AREA); cv2.putText(a, "%d  err %+.1f px" % (d["f"], d["new"] - d["truth"]), (6, 18), 0, .5, (255, 255, 255), 1, 16); S.append(a)
    cv2.imwrite("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/nets/cover_test.png", np.vstack([np.hstack(S[k:k + 5]) for k in range(0, len(S) - 4, 5)]))
