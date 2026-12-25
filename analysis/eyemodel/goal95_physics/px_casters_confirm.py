"""Confirmation of the caster test's one strong result (T mirror image, sheet motion): (1) 60 new shuffles on NEW samples (none used in px_casters), full
selection repeated; (2) a light MAP: the same score for every direction (far source), train and held-out, to see where the peak is; (3) which strands
carry it: score with only confidence 2, and per lid opening."""
import px_casters as K, sys
from px_casters import *
used = set(ITR + IHO); r2 = np.random.default_rng(77)
def pick2(t, n):
    out = []
    for lo in np.arange(-7, 13, 20 / n): k = [i for i in np.where((tr == t) & (R[:, 1] >= lo) & (R[:, 1] < lo + 20 / n))[0] if i not in used]; out += list(r2.choice(k, min(2, len(k)), replace=False)) if k else []
    return out
K.ITR, K.IHO = pick2(True, 6), pick2(False, 14); [OB.__setitem__(i, obs(i)) for i in K.ITR + K.IHO]; L = S["T_mirror"]; t0 = time.time(); a = select(L, 0.0); print("NEW samples: train", len(K.ITR), "held", len(K.IHO), "| T mirror, sheet: train %.3f HELD %.3f" % a[:2], a[2], flush=True)
P = PS16[:, a[2][0]]; v = np.array([predict(P, L, i, 0.0, a[2][1]) for i in K.IHO]); ao = R[K.IHO, 1]; print("  by lid opening:", [(int(lo), round(float(v[(ao >= lo) & (ao < lo + 5)].mean()), 3), int(((ao >= lo) & (ao < lo + 5)).sum())) for lo in (-7, -2, 3, 8) if ((ao >= lo) & (ao < lo + 5)).any()], "positive in %d of %d" % ((v > 0).sum(), len(v)), flush=True)
nl = np.array([select(L, 0.0, 1000 + s)[1] for s in range(60)]); print("  60 shuffles: median %.3f p95 %.3f max %.3f -> p = %d / 61   %.0fs" % (np.median(nl), np.percentile(nl, 95), nl.max(), 1 + (nl >= a[1]).sum(), time.time() - t0), flush=True)
G = []
for az in range(-20, 91, 10):
    for el in range(-40, 61, 10):
        aa, e = np.radians(az), np.radians(el); D_ = 100 * np.array([-np.sin(aa) * np.cos(e), np.sin(e), -np.cos(aa) * np.cos(e)]); q = select(D_, 0.0); G.append((az, el, q[0], q[1]))
G = np.array(G); np.save(DAT + "caster_light_map.npy", G); o = np.argsort(-G[:, 2]); print("light map (100 mm), best by TRAIN:", [tuple(G[i].round(2)) for i in o[:6]]); print("best by HELD:", [tuple(G[i].round(2)) for i in np.argsort(-G[:, 3])[:6]]); print("T mirror is at az %.0f el %.0f r %.0f" % azel(L), " %.0fs" % (time.time() - t0)); json.dump(dict(held=a[1], train=a[0], null=nl.tolist(), map=G.tolist()), open(OUT + "casters_confirm.json", "w"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for q, c, t in ((ax[0], 2, "fitted hours"), (ax[1], 3, "held-out hours")):
    h = q.scatter(G[:, 0], G[:, 1], c=G[:, c], s=210, marker="s", cmap="viridis"); plt.colorbar(h, ax=q, label="match of predicted and real streaks (r)"); q.set_title("Which light casts the nice shadow? " + t); q.set_xlabel("azimuth, deg (+ = nasal)"); q.set_ylabel("elevation, deg (+ = up)")
    for nm, L_ in S.items():
        p = azel(L_)
        if p[0] > -25: q.plot(p[0], p[1], "r+", ms=10); q.annotate(nm.replace("LED_", "").replace("_", " "), p[:2], color="red", fontsize=8)
plt.tight_layout(); plt.savefig(REV + "7d_light_from_lashes.png", dpi=80)
