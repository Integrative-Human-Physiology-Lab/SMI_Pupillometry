"""Does the source answer survive the lid's MOTION MODEL? The caster point X (f531 lid frame) in sample j is
  rotate   M_j (X - c) + c'          rigid rotation about the globe centre (taken so far)
  sheet    X + (root_j - root_0)     the fringe slides with the lid root and keeps its direction (centreline job: 0-2 px parallax)
  mix k    rotation of the caster's height above the root by k x the lid angle (k = 0 sheet, 1 rotate), k free
The lid root's own motion is the measured one in all. Per source: held-out errors at the best s whose caster is visible; bootstrap over the held-out
5-min blocks. Same search for the wrong lights."""
from px_source import *
import px_source as PX
con = np.load(DAT + "contact531.npz"); cy = lambda x: np.interp(x, con["x"], con["y"], left=1e4, right=600.0); Y0_ = eye_hit(rays(REF[:, 0], REF[:, 1]), P531)[0]; SS = np.r_[np.arange(.5, 8.1, .5), 9, 10, 12]; g_ = np.load(DAT + "hour_meta.npz")["g"][np.load(DAT + "smap_nasal.npz")["use"][R[:, 0].astype(int)]]; blk = g_ // 9000
V = np.degrees(np.arcsin(Mj[:, 2, 1])); root = np.einsum("jkl,l->jk", Mj, XR - P531.T); r0 = XR - P531.T
from scipy.spatial.transform import Rotation as Ro
rv = Ro.from_matrix(Mj).as_rotvec()
def castk(L, X, k):
    Mk = Ro.from_rotvec(k * rv).as_matrix(); Y = root + np.einsum("jkl,l->jk", Mk, X - P531.T - r0) + TJ; d = unit(Y - L); s = sph(np.broadcast_to(L, Y.shape), d, TJ, SCL_R)[0]; return to531(L + s[:, None] * d)
def E(L, s, f, k): X = Y0_[f] + s * unit(L - Y0_[f]); q = castk(L, X, k); e = np.hypot(*(q - C).T) if f == 0 else np.abs(((q - (F1 if f == 1 else F2)) * (N1 if f == 1 else N2)).sum(1)); p = proj(X[None])[0]; return np.minimum(np.where(np.isfinite(e), e, 60), 60), p[1] <= cy(p[0]) + 6, p
def run(L, k):
    out, tot = [], 0
    for f in range(3):
        c = [(np.median(E(L, s, f, k)[0][tr]), s) for s in SS if E(L, s, f, k)[1]]
        if not c: return None
        m, s = min(c); e, _, p = E(L, s, f, k); out.append((e, s, p)); tot += m
    return tot / 3, out
allS = dict(S); allS.pop("LED_T"); allS.update({"wrong: az 20 el 40": 40 * np.array([-.26, .64, -.72]), "wrong: az 0 el 0": np.array([0., 0, -60.]), "wrong: az 70 el 50": 60 * np.array([-.6, .77, -.22]), "wrong: az 70 el -60": 60 * np.array([-.47, -.87, -.17])}); hb = np.unique(blk[~tr]); J = {}
for k in (1.0, .5, 0.0):
    print("motion k = %.1f (%s): held-out px corner / left / right (s) ; mean, range over held-out blocks" % (k, {1.0: "rotates with the lid", 0.0: "slides as a sheet"}.get(k, "half")))
    for nm, L in allS.items():
        r = run(L, k)
        if r is None: print("    %-20s no visible caster" % nm); J[f"{nm}|{k}"] = None; continue
        e = np.stack([q[0] for q in r[1]]); mb = [np.mean([np.median(e[f][blk == b]) for f in range(3)]) for b in hb if (blk == b).sum() > 8]; print("    %-20s %4.1f %4.1f %4.1f (s %.1f %.1f %.1f) mean %.1f  blocks %.1f-%.1f  caster corner seen at %d,%d" % (nm, *[np.median(q[0][~tr]) for q in r[1]], *[q[1] for q in r[1]], np.mean([np.median(q[0][~tr]) for q in r[1]]), min(mb), max(mb), *r[1][0][2])); J[f"{nm}|{k}"] = [float(np.median(q[0][~tr])) for q in r[1]]
def Lp(az, el, rr): a, e = np.radians(az), np.radians(el); return rr * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
for k in (1.0, 0.0):
    G = []
    for rr in (45, 1000):
        for az in range(-40, 91, 10):
            for el in range(-50, 71, 10): 
                r = run(Lp(az, el, rr), k)
                if r: G.append((r[0], az, el, rr))
    G = np.array(sorted(G)); q = G[:, 0] < G[0, 0] + 1; print("free source, k %.0f: best az %d el %d r %d (train %.1f px); within 1 px: az %d..%d el %d..%d" % (k, *G[0, 1:], G[0, 0], G[q, 1].min(), G[q, 1].max(), G[q, 2].min(), G[q, 2].max()))
json.dump(J, open(OUT + "source_motion_model.json", "w"), indent=1)
