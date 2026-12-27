"""local half-level outline, repeated until the start no longer matters. usage: real | plant"""
import px_ride_local as PL; from px_ride_local import *; from px_ride_local import _Z; from px_ride_local_seed import lower, about
def local_iter(u, c, ab, phi, n=8):
    o = None
    for _ in range(n):
        o = local(u, c, ab, phi); e = ellipse(o, c) if np.isfinite(o).sum() > 150 else None
        if e is None: return o, c
        d = max(abs(e[0][0] - c[0]), abs(e[0][1] - c[1]), abs(sum(e[1]) - sum(ab)) / 2); c, ab, phi = e
        if d < .02: break
    return local(u, c, ab, phi), c
def job(j):
    r, k, ri = j; Z = _Z.setdefault(r, data(r)); u = u8(np.round(picture(r, Z["i"][k]))); c, ab, a = tuple(Z["c"][k]), tuple(Z["ab"][k]), float(Z["ang"][k]); S = dict(base=(c, ab, a), small5=(c, (ab[0] - 5, ab[1] - 5), a), big5=(c, (ab[0] + 5, ab[1] + 5), a), nograd=lower(ri, c)); o = {}
    for n, s in S.items(): o[n] = about(*local_iter(u, *s), c) if s else np.full(360, np.nan)
    return o
def real():
    out = {}
    for r in REC_:
        z = np.load(DAT + f"ride_real_cross_{r}.npz", allow_pickle=True)["R"]; Z = data(r); k = np.array([q["k"] for q in z]); G = Z["gap"][k] / (float(np.median(Z["LR"])) / 386); B = Z["g"][k] // 9000; lo, hi = G < 60, G > 80
        with Pool(3) as p: D = p.map(job, [(r, int(a), q["raw|intensity"]) for a, q in zip(k, z)], chunksize=10)
        np.savez(DAT + f"ride_local_iter_{r}.npz", k=k, G=G, B=B, **{n: np.array([d[n] for d in D]) for n in D[0]}); g = np.array([dia(q["raw|gradient"], 1) for q in z]); V = {n: np.array([dia(d[n], 1) for d in D]) for n in D[0]}; V["raw intensity"] = np.array([dia(q["raw|intensity"], 1) for q in z]); U = np.unique(B); s = []
        for n, v in V.items():
            rg = np.random.default_rng(0); e = v - g; bs = []
            for _ in range(2000):
                q = np.concatenate([np.flatnonzero(B == x) for x in rg.choice(U, len(U))]); a, b = e[q][lo[q]], e[q][hi[q]]; bs.append(np.nanmean(a) - np.nanmean(b) if len(a) and len(b) else np.nan)
            D0 = np.nanmean(e[lo]) - np.nanmean(e[hi]); ci = np.nanpercentile(bs, [2.5, 97.5]); out.setdefault(NAME.get(r, r), {})[n] = dict(D=float(D0), median=float(np.nanmedian(e[lo]) - np.nanmedian(e[hi])), ci=ci.tolist(), sd=float(np.nanstd(e)), leak=float(np.nanmedian(np.abs(v - V["base"]))), lost=float(np.isnan(v).mean())); s.append("%s %+.2f [%+.2f, %+.2f] med %+.2f sd %.2f leak %.2f lost %.0f%%" % (n, D0, *ci, out[NAME.get(r, r)][n]["median"], np.nanstd(e), np.nanmedian(np.abs(v - V["base"])), 100 * np.isnan(v).mean()))
        print("%-10s" % NAME.get(r, r), " | ".join(s), flush=True)
    json.dump(out, open(OUT + "ride_local_iter.json", "w"), indent=1)
PL_local = PL.local
def plant(): PL.plant1.__globals__["local"] = lambda u, *a: about(*local_iter(u, *a), a[0]); PL.plant()
_first = PL.local
def _swap(): PL.plant1.__globals__["local"] = lambda u, *a: about(*local_iter(u, *a), a[0])
if __name__ == "__main__": real()
