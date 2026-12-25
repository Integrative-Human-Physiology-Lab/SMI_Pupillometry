"""Run px_ill_solve: free light vs fixed lights, lid / lid + lashes / shuffled lashes, empirical baseline; held-out blocks. -> illumination.json,
REVIEW/6a_light_map.png, data/ill_light.npz"""
from px_ill_solve import *
import px_predtest as PT, time
z = dict(np.load(DAT + "ill_data.npz")); z["fr"] = z["fr"].astype(int); z["reg"] = z["reg"].astype(int); meta = z["meta"]; tr = meta[z["fr"], 8]; src, nm, Dir = dictionary(); nd = len(Dir); print("dictionary", len(src), "receivers", len(z["r"]), flush=True)
_k = np.random.default_rng(0).random(len(z["r"])) < np.where(z["reg"] == 0, .2, np.where(z["reg"] == 1, .6, 1.0)); z.update({q: z[q][_k] for q in ("X", "n", "r", "d", "reg", "fr", "px")}); tr = tr[_k]
z["r"] = np.clip(z["r"], 0, 1.6); cnt = np.bincount(z["reg"], minlength=3); z["wt"] = 1 / np.sqrt(cnt[z["reg"]]) * np.sqrt(cnt.sum() / 3); use = z["d"] < 230
cs = Dir @ Dir.T; nb = np.zeros((len(src),) * 2); near = np.argsort(-cs, 1)[:, 1:7]
for o in (0, nd):
    for i in range(nd):
        for j in near[i]: a, b = o + i, o + j; nb[a, a] += 1; nb[b, b] += 1; nb[a, b] -= 1; nb[b, a] -= 1
nb /= 12
def cached(n, f):
    p = DAT + f"_{n}.pt"
    if os.path.exists(p): return torch.load(p, weights_only=False)
    v = f(); v = [(k, c.half(), a.half(), b.half()) for k, c, a, b in v]; torch.save(v, p); return v
P, w, rho = PT.lashes("ens2_s2_perlash"); w = w * rho / .61; t0 = time.time(); S = T(src); BL = cached('maps_lash', lambda: build(z, S, P, w)); print("maps %.0fs" % (time.time() - t0), flush=True); rng = np.random.default_rng(0)
ds = rng.choice([-1, 1], len(P)) * rng.uniform(.7, 4, len(P)); BS = cached('maps_shuf', lambda: build(z, S, PT.slide(P, ds), w)); print("shuffled maps", flush=True)
free = np.arange(2 * nd); L_ = {k: nm.index(k) for k in ("LED T", "LED N near", "LED N far", "T mirror", "other unit N", "other unit T")}; blk = (np.load(DAT + "hour_meta.npz")["g"][meta[:, 0].astype(int)] // 9000)[z["fr"]]
patch = (z["reg"] == 0) & (z["px"][:, 0] > 950) & (z["px"][:, 0] < 1095) & (z["d"] < 130)
def score(p, h): 
    o = {}; 
    for a, k in (("nasal", z["reg"] == 0), ("temporal", z["reg"] == 1), ("iris", z["reg"] == 2), ("patch", patch)): g = k & use & (tr == h) & np.isfinite(p); e = z["r"][g] - p[g]; o[a] = (round(float(np.sqrt((e ** 2).mean())), 3), round(float(1 - (e ** 2).sum() / ((z["r"][g] - z["r"][g].mean()) ** 2).sum()), 2))
    return o
def diffuse_solve(B, mode, cols):                              # cols + one uniform-field column (cosine-free: all far directions with equal weight)
    D = B[0][1].shape[1]; tot = []; u = np.zeros(D); u[:nd] = 1 / nd; B = [(k, c.float(), v.float(), vl.float()) for k, c, v, vl in B]; B2 = [(k, torch.cat([c, (c @ T(u).cpu())[:, None]], 1), torch.cat([v, ((c * v) @ T(u).cpu() / (c @ T(u).cpu()).clamp(min=1e-9))[:, None]], 1), torch.cat([vl, ((c * v * vl) @ T(u).cpu() / ((c * v) @ T(u).cpu()).clamp(min=1e-9))[:, None]], 1)) for k, c, v, vl in B]; w_ = fit_light(B2, z, use, tr, mode, np.r_[cols, D]); return w_, B2
R = {}; W_ = {}
best = None
for lam in (1e-3, 1e-2, 1e-1, 1.0):                            # smoothness chosen inside TRAIN
    e = 0
    for hb in ((0, 4), (2, 6)): t2 = np.where((tr == 1) & ~np.isin(blk, hb), 1, 0); w0 = fit_light(BL, z, use, t2, "both", free, nb, lam); p = predict(BL, w0, "both", len(tr)); g = use & (tr == 1) & np.isin(blk, hb); e += ((z["r"][g] - p[g]) ** 2 * z["wt"][g] ** 2).mean()
    print("lam", lam, "train-CV", round(e, 5), flush=True); best = min(best or (9, 0), (e, lam))
lam = best[1]
for name, B, mode in (("free light, lid + lashes", BL, "both"), ("free light, lid only", BL, "lid"), ("free light, lashes only", BL, "lash"), ("free light, lid + SHUFFLED lashes", BS, "both")): W_[name] = fit_light(B, z, use, tr, mode, free, nb, lam); p = predict(B, W_[name], mode, len(tr)); R[name] = dict(held=score(p, 0), train=score(p, 1)); np.save(DAT + "_p_" + name[:22].replace(" ", "_").replace(",", "") + ".npy", p)
for name, cols in (("fixed LEDs T + N near", ["LED T", "LED N near"]), ("fixed LEDs T + N far", ["LED T", "LED N far"]), ("all six LEDs / images", list(L_))):
    ci = np.array([L_[c] for c in cols]); w0 = fit_light(BL, z, use, tr, "both", ci); R[name] = dict(held=score(predict(BL, w0, "both", len(tr)), 0), weights={c: round(float(w0[L_[c]]), 3) for c in cols}); w1, B2 = diffuse_solve(BL, "both", ci); R[name + " + uniform bounce"] = dict(held=score(predict(B2, w1, "both", len(tr)), 0), weights={**{c: round(float(w1[L_[c]]), 3) for c in cols}, "uniform": round(float(w1[-1]), 3)})
db = np.arange(8, 231, 8); p = np.full(len(tr), np.nan)
for g_ in range(3): m = [np.mean(z["r"][(z["reg"] == g_) & (tr == 1) & (np.abs(z["d"] - q) < 6)]) if ((z["reg"] == g_) & (tr == 1) & (np.abs(z["d"] - q) < 6)).any() else np.nan for q in db]; k = np.isfinite(m); p[z["reg"] == g_] = np.interp(z["d"][z["reg"] == g_], db[k], np.array(m)[k])
R["EMPIRICAL distance curve per region"] = dict(held=score(p, 0)); R["no shadow (r = 1)"] = dict(held=score(np.ones(len(tr)), 0))
print("\nHELD-OUT rms (R2):"); [print("  %-42s" % k, {a: f"{b[0]:.3f} ({b[1]:.2f})" for a, b in v["held"].items()}, v.get("weights", "")) for k, v in R.items()]
w0 = W_["free light, lid + lashes"]; az = np.degrees(np.arctan2(-src[:, 0], -src[:, 2])); el = np.degrees(np.arcsin(src[:, 1] / np.linalg.norm(src, axis=1))); print("\nLIGHT FOUND: share far %.2f, near (36 mm) %.2f" % (w0[:nd].sum(), w0[nd:2 * nd].sum())); [print("   az %4.0f el %4.0f %-5s share %.3f" % (az[i], el[i], nm[i], w0[i])) for i in np.argsort(-w0)[:14]]
np.savez(DAT + "ill_light.npz", src=src, w=w0, w_lid=W_["free light, lid only"], az=az, el=el, nd=nd, lam=lam, names=nm); json.dump(dict(results=R, lam=lam), open(OUT + "illumination.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
for a, (t, wv) in zip(ax, (("lid + lashes", w0), ("lid only", W_["free light, lid only"]))):
    v = wv[:nd] + wv[nd:2 * nd]; q = a.scatter(az[:nd], el[:nd], c=v, s=150, cmap="viridis"); plt.colorbar(q, ax=a, label="share of the light"); [a.annotate(k, (az[i], el[i]), color="red", fontsize=8, ha="center") or a.plot(az[i], el[i], "r+", ms=12) for k, i in L_.items() if abs(az[i]) < 90]; a.set_title(f"Light solved from the shadows ({t})"); a.set_xlabel("azimuth, deg (+ = nasal)"); a.set_ylabel("elevation, deg (+ = up)")
plt.tight_layout(); plt.savefig(REV + "6a_light_map.png", dpi=80)
