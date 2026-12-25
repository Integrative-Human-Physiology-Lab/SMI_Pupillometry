"""IS THE COMPACT SPOT REAL? The free light solve (no light position assumed) puts a spot near the temporal LED's mirror image once lashes are in the model.
Null: the same solve with n shuffled lash sets (each strand slid along the lid by its own 0.7-4 mm). Statistic: share of far light within 12 deg of the
mirror image, the largest such spot anywhere within 60 deg of the camera axis, and held-out patch rms. -> spot_null.json"""
import runpy, sys, io, contextlib
from px_ill_solve import *
import px_predtest as PT, time
z = dict(np.load(DAT + "ill_data.npz")); z["fr"] = z["fr"].astype(int); z["reg"] = z["reg"].astype(int); meta = z["meta"]; tr = meta[z["fr"], 8]; src, nm, Dir = dictionary(); nd = len(Dir)
_k = np.random.default_rng(0).random(len(z["r"])) < np.where(z["reg"] == 0, .2, np.where(z["reg"] == 1, .6, 1.0)); z.update({q: z[q][_k] for q in ("X", "n", "r", "d", "reg", "fr", "px")}); tr = tr[_k]
z["r"] = np.clip(z["r"], 0, 1.6); cnt = np.bincount(z["reg"], minlength=3); z["wt"] = 1 / np.sqrt(cnt[z["reg"]]) * np.sqrt(cnt.sum() / 3); use = z["d"] < 230; cs = Dir @ Dir.T; nb = np.zeros((len(src),) * 2); near = np.argsort(-cs, 1)[:, 1:7]
for o in (0, nd):
    for i in range(nd):
        for j in near[i]: a, b = o + i, o + j; nb[a, a] += 1; nb[b, b] += 1; nb[a, b] -= 1; nb[b, a] -= 1
nb /= 12; free = np.arange(2 * nd); patch = (z["reg"] == 0) & (z["px"][:, 0] > 950) & (z["px"][:, 0] < 1095) & (z["d"] < 130) & use & (tr == 0); uni = lambda v: v / np.linalg.norm(v); az = lambda a, e: np.array([-np.sin(np.radians(a)) * np.cos(np.radians(e)), np.sin(np.radians(e)), -np.cos(np.radians(a)) * np.cos(np.radians(e))]); TM = az(25, -1.5); cen = np.where(-Dir[:, 2] > .5)[0]
def stat(B, mode="both"):
    w = fit_light(B, z, use, tr, mode, free, nb, 1e-3); s = np.array([w[:nd][cs[i] > np.cos(np.radians(12))].sum() / max((cs[i] > np.cos(np.radians(12))).sum(), 1) * nd for i in cen]); j = int(np.argmax(s)); D = Dir[cen[j]]; p = predict(B, w, mode, len(tr)); g = patch & np.isfinite(p); return dict(at_mirror=float(w[:nd][Dir @ TM > np.cos(np.radians(12))].mean() * nd), top=float(s[j]), top_az=float(np.degrees(np.arctan2(-D[0], -D[2]))), top_el=float(np.degrees(np.arcsin(D[1]))), patch_rms=float(np.sqrt(((z["r"][g] - p[g]) ** 2).mean())))
if __name__ == "__main__":
    P, w, rho = PT.lashes("ens2_s2_perlash"); w = w * rho / .61; J = {}; BL = torch.load(DAT + "_maps_lash.pt", weights_only=False); J["real"] = stat(BL); J["lid only"] = stat(BL, "lid"); print("real", J["real"], "\nlid only", J["lid only"], flush=True); S_ = T(src)
    for s in range(int(sys.argv[1])): r = np.random.default_rng(900 + s); q = stat(build(z, S_, PT.slide(P, r.choice([-1, 1], len(P)) * r.uniform(.7, 4, len(P))), w)); J[f"sh{s}"] = q; print(s, {k: round(v, 3) for k, v in q.items()}, flush=True); json.dump(J, open(OUT + "spot_null.json", "w"), indent=1)
