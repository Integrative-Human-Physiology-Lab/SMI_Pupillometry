"""third test of PREREG_ride_diameter.md: intensity outline at the LOCAL half level (pupil | iris beside it), immune to a multiplicative shadow. usage: px_ride_local.py real | plant"""
import json, sys, warnings; warnings.filterwarnings("ignore"); from px_ride_cross import *; from px_ride_diam_lib import dia
from scipy.ndimage import median_filter
_Z = {}; O_ = np.arange(-14, 14.01, .5)
def local(u, c, ab, phi):
    t = TH + np.pi / 360; ct, st_ = np.cos(t - phi), np.sin(t - phi); r0 = ab[0] * ab[1] / np.hypot(ab[1] * ct, ab[0] * st_); r = r0[:, None] + O_; X, Y = c[0] + r * np.cos(t)[:, None], c[1] + r * np.sin(t)[:, None]; I = sm(u.astype(np.float32), X, Y).reshape(X.shape); g = sm(glare(u).astype(np.float32), X, Y, 1).reshape(X.shape) > .2
    bad = g.any(1) | ~np.isfinite(I).all(1); d, b = np.median(I[:, O_ <= -9], 1), np.median(I[:, O_ >= 8], 1); fill = lambda v: np.interp(np.arange(360), np.flatnonzero(~bad), v[~bad], period=360) if (~bad).any() else v
    d, b = (median_filter(fill(v), 11, mode="wrap") for v in (d, b)); J = I - ((d + b) / 2)[:, None]; o = np.full(360, np.nan)
    for a in np.flatnonzero(~bad & (b - d >= 12)):
        q = np.flatnonzero((J[a, :-1] < 0) & (J[a, 1:] >= 0))
        if len(q): x = O_[q] + .5 * J[a, q] / (J[a, q] - J[a, q + 1]); o[a] = r0[a] + x[np.argmin(np.abs(x))]
    return o
def real1(j):
    r, k = j; Z = _Z.setdefault(r, data(r)); im = picture(r, Z["i"][k]); return local(u8(np.round(im)), Z["c"][k], Z["ab"][k], float(Z["ang"][k]))
def real():
    out = {}
    for r in REC_:
        z = np.load(DAT + f"ride_real_cross_{r}.npz", allow_pickle=True)["R"]; Z = data(r); sc = float(np.median(Z["LR"])) / 386; k = np.array([q["k"] for q in z]); G = Z["gap"][k] / sc; B = Z["g"][k] // 9000; lo, hi = G < 60, G > 80
        with Pool(3) as p: L = np.array(p.map(real1, [(r, int(a)) for a in k], chunksize=10))
        g = np.array([dia(q["raw|gradient"], 1) for q in z]); row = []; U = np.unique(B); rg = np.random.default_rng(0)
        for n, V in (("intensity", [q["raw|intensity"] for q in z]), ("local", L)):
            e = np.array([dia(v, 1) for v in V]) - g; f = lambda w: np.nanmean(e[w & lo]) - np.nanmean(e[w & hi]); bs = []
            for _ in range(2000):
                q_ = np.concatenate([np.flatnonzero(B == u) for u in rg.choice(U, len(U))]); a, b = e[q_][lo[q_]], e[q_][hi[q_]]; bs.append(np.nanmean(a) - np.nanmean(b) if len(a) and len(b) else np.nan)
            ew = np.array([np.nanmedian(np.abs((v - q["raw|gradient"])[210:330] - np.nanmedian(v - q["raw|gradient"]))) for v, q in zip(V, z)]); mx = np.array([np.nanmax(np.abs((v - q["raw|gradient"])[210:330]), initial=0) for v, q in zip(V, z)]); row.append(dict(D=float(f(np.ones(len(e), bool))), ci=np.nanpercentile(bs, [2.5, 97.5]).tolist(), sd=float(np.nanstd(e)), lost=float(np.isnan(e).mean()), escaped_low=float((mx[lo] > 8).mean()), cover=float(np.mean([np.isfinite(v).mean() for v in V]))))
        ok = (abs(row[1]["D"]) < .5 or abs(row[1]["D"]) < .5 * abs(row[0]["D"])) and row[1]["sd"] <= row[0]["sd"]; out[NAME.get(r, r)] = dict(intensity=row[0], local=row[1], ok=bool(ok)); print("%-10s" % NAME.get(r, r), "low %d open %d" % (lo.sum(), hi.sum()), *["| %s D %+.2f [%+.2f, %+.2f] spread %.2f, low-lid pictures with points > 8 px off %.0f %%, lost %.0f %%, cover %.0f %%" % (n, q["D"], *q["ci"], q["sd"], 100 * q["escaped_low"], 100 * q["lost"], 100 * q["cover"]) for n, q in zip(("intensity", "local"), row)], "| OK" if ok else "| no", flush=True)
    json.dump(out, open(OUT + "ride_local.json", "w"), indent=1)
def plant1(j):
    s, q, bs, seed = j; Z, _ = load(); V = plant_pics(Z, s, q, bs, seed); k = s[q]; a = (tuple(Z["c"][k]), tuple(Z["ab"][k]), float(Z["ang"][k])); o = dict(gap=float(Z["gap"][k]), truth=V["truth"])
    for n in ("none", "real"): u = u8(np.round(V[n])); d = detect(u, *a); o[n] = dict(d, local=local(u, *a))
    return o
def plant():
    Z, st = load(); F_ = np.load(DAT + f"ride_fit{TAG}.npz"); J = []
    for t, s in enumerate(st):
        o = np.argsort(Z["gap"][s]); BH = F_["BH"][F_["fold"][t]]; J += [(s, int(q), (BH[0], BH[1]), i) for i, q in enumerate(np.unique(o[np.linspace(0, len(s) - 1, 5).round().astype(int)]))]
    with Pool(3) as p: R = p.map(plant1, J, chunksize=2)
    for a, b in ((15, 45), (45, 60), (60, 80), (80, 400)):
        Q = [r for r in R if a <= r["gap"] < b]; print("planted, gap", a, b, "n", len(Q)); 
        for m in ("gradient", "intensity", "local"):
            e = [dia(r["real"][m], 1) - dia(r["none"][m], 1) for r in Q]; x = [np.sqrt(np.nanmean((r["real"][m] - r["none"][m]) ** 2)) for r in Q]; v = [np.sqrt(np.nanmean((r["real"][m] - r["truth"] - np.nanmedian(r["real"][m] - r["truth"])) ** 2)) for r in Q]
            if Q: print("   %-9s diameter shift by the shadow: median %+.2f, 90 %% within %.2f px | outline shift rms %.2f | shape error against truth %.2f px" % (m, np.nanmedian(e), np.nanpercentile(np.abs(e), 90), np.nanmedian(x), np.nanmedian(v)))
if __name__ == "__main__": globals()[sys.argv[1]]()
