"""is the local half-level outline tied to its gradient start? displaced starts and a start without the gradient"""
from px_ride_local import *; from px_ride_local import _Z
def lower(r, c):
    t = np.degrees(TH) + .5; q = r.copy(); q[(t > 190) & (t < 350)] = np.nan; ok = np.isfinite(q); p = np.c_[c[0] + q * np.cos(np.radians(t)), c[1] + q * np.sin(np.radians(t))][ok]
    if len(p) < 60: return None
    A_ = np.c_[p, np.ones(len(p))]; w = np.ones(len(p), bool)
    for _ in range(4): s = np.linalg.lstsq(A_[w], (p[w] ** 2).sum(1), rcond=None)[0]; x, y = s[0] / 2, s[1] / 2; R = np.sqrt(s[2] + x * x + y * y); w = np.abs(np.hypot(p[:, 0] - x, p[:, 1] - y) - R) < 3
    return (x, y), (R, R), 0. 
def about(o, c1, c): t = TH + np.pi / 360; ok = np.isfinite(o); return polar(np.c_[c1[0] + o * np.cos(t), c1[1] + o * np.sin(t)][ok], np.array(c))
def job(j):
    r, k, ri = j; Z = _Z.setdefault(r, data(r)); u = u8(np.round(picture(r, Z["i"][k]))); c, ab, a = tuple(Z["c"][k]), tuple(Z["ab"][k]), float(Z["ang"][k]); S = dict(base=(c, ab, a), right3=((c[0] + 3, c[1]), ab, a), down3=((c[0], c[1] + 3), ab, a), small5=(c, (ab[0] - 5, ab[1] - 5), a), big5=(c, (ab[0] + 5, ab[1] + 5), a), nograd=lower(ri, c)); return {n: (dia(about(local(u, *s), s[0], c)) if s else np.nan) for n, s in S.items()}
if __name__ == "__main__":
    for r in REC_:
        z = np.load(DAT + f"ride_real_cross_{r}.npz", allow_pickle=True)["R"]; Z = data(r); k = np.array([q["k"] for q in z]); G = Z["gap"][k] / (float(np.median(Z["LR"])) / 386); lo, hi = G < 60, G > 80
        with Pool(3) as p: D = p.map(job, [(r, int(a), q["raw|intensity"]) for a, q in zip(k, z)], chunksize=10)
        g = np.array([dia(q["raw|gradient"], 1) for q in z]); V = {n: np.array([d[n] for d in D]) for n in D[0]}; print("%-10s" % NAME.get(r, r), " | ".join("%s: low-open %+.2f, change from base median %+.2f, 90 %% within %.2f" % (n, np.nanmean((v - g)[lo]) - np.nanmean((v - g)[hi]), np.nanmedian(v - V["base"]), np.nanpercentile(np.abs(v - V["base"]), 90)) for n, v in V.items()), flush=True)
