"""Source map with the VISIBILITY rule: the caster of each feature lies on the ray from its f531 shadow point toward the source, at a distance s, and must be
seen by the camera at or above the lid's contact line (lid / fringe), not over bare sclera. Per source: motion error (held-out) against s, the smallest
visible s, and the error there. One s per feature; the lid pose per sample as px_source."""
from px_source import *
con = np.load(DAT + "contact531.npz"); cy = lambda x: np.interp(x, con["x"], con["y"], left=1e4, right=600.0); Y0_ = eye_hit(rays(REF[:, 0], REF[:, 1]), P531)[0]; SS = np.r_[np.arange(.5, 10.1, .5), 11, 12, 14]
def err(L, s, k):
    X = Y0_[k] + s * unit(L - Y0_[k]); q = cast(L, X, Mj)
    e = np.hypot(q[:, 0] - C[:, 0], q[:, 1] - C[:, 1]) if k == 0 else np.abs(((q - (F1 if k == 1 else F2)) * (N1 if k == 1 else N2)).sum(1)); p = proj(X[None])[0]; e = np.where(np.isfinite(e), e, 60.0); return np.median(np.minimum(e[tr], 60)), np.median(np.minimum(e[~tr], 60)), p, p[1] <= cy(p[0]) + 6
def scan(L):
    d = L - Y0_[0]; nn = unit(Y0_[0] - P531.T)
    if (unit(d) @ nn) < .05: return None
    E = [[err(L, s, k) for s in SS] for k in range(3)]; best = [min(range(len(SS)), key=lambda i: E[k][i][0]) for k in range(3)]; v = [[i for i in range(len(SS)) if E[k][i][3]] for k in range(3)]
    if any(len(q) == 0 for q in v): return dict(best=[(SS[b], E[k][b][1]) for k, b in enumerate(best)], vis=None, E=E)
    bv = [min(v[k], key=lambda i: E[k][i][0]) for k in range(3)]; return dict(best=[(SS[b], E[k][b][1]) for k, b in enumerate(best)], vis=[(SS[b], E[k][b][1], *E[k][b][2]) for k, b in enumerate(bv)], tr=np.mean([E[k][b][0] for k, b in enumerate(bv)]), E=E)
print("held-out px (corner, left edge, right edge) at the best s, and at the best s whose caster is VISIBLE on the lid / fringe:")
for nm, L in S.items():
    r = scan(L)
    if r is None: print("  %-14s below the horizon of the patch" % nm); continue
    print("  %-14s free s: %s | visible: %s" % (nm, [f"{b[1]:.0f} (s {b[0]:.1f})" for b in r["best"]], None if r["vis"] is None else [f"{b[1]:.0f} (s {b[0]:.1f}, seen at {b[2]:.0f},{b[3]:.0f})" for b in r["vis"]]))
G = []
for rr in (30, 45, 80, 1000):
    for az in range(-70, 91, 10):
        for el in range(-60, 81, 10):
            a, e = np.radians(az), np.radians(el); L = rr * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)]); r = scan(L)
            if r is not None and r["vis"] is not None: G.append((r["tr"], az, el, rr, *[b[1] for b in r["vis"]], *[b[0] for b in r["vis"]]))
G = np.array(sorted(G)); np.save(DAT + "source_visible.npy", G); print("\nsources whose caster is visible, best 14 (train mean px; held corner, left, right; s):"); [print("   az %4.0f el %4.0f r %4.0f | train %.1f | held %.1f %.1f %.1f | s %.1f %.1f %.1f" % (g[1], g[2], g[3], g[0], *g[4:7], *g[7:10])) for g in G[:14]]
k = G[:, 0] < G[0, 0] + 2; print("within 2 px of the best: az %d..%d el %d..%d n %d" % (G[k, 1].min(), G[k, 1].max(), G[k, 2].min(), G[k, 2].max(), k.sum()))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
for a, rr in zip(ax, (30, 45, 80, 1000)):
    g = G[G[:, 3] == rr]; q = a.scatter(g[:, 1], g[:, 2], c=np.minimum(g[:, 0], 25), s=130, marker="s", cmap="viridis_r", vmin=G[0, 0], vmax=25); a.set_title(f"source at {rr} mm"); a.set_xlabel("azimuth (+ nasal), deg"); a.set_ylabel("elevation (+ up), deg"); a.set_xlim(-75, 95); a.set_ylim(-65, 85); plt.colorbar(q, ax=a, label="error, px")
    for nm, L in S.items(): v = azel(L); a.plot(v[0], v[1], "r+", ms=9); a.annotate(nm.replace("LED_", ""), v[:2], fontsize=7, color="red")
plt.tight_layout(); plt.savefig(REV + "7c_source_map_visible_caster.png", dpi=75)
