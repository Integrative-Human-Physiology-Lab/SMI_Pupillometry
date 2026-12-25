"""WHERE IS THE COMPACT SOURCE of the nice shadow? Shadow-edge triangulation over all lid openings (px_edge). Each edge feature f has ONE caster
point X_f, rigid with the lid; in sample j its shadow is where the line source -> M_j X_f meets the eye. M_j = rotation about the globe centre
(pitch + yaw) that reproduces the LOCALLY measured motion of the lash roots right above the patch. Features: the corner (2D) and one point 45 px up
each straight edge (error across the edge only). Fit on TRAIN blocks (caster 3 numbers per feature; source fixed or free), error on HELD-OUT.
Other laws with the same caster freedom: seen directly (source = the camera), mirrored in the tear film (camera ray reflected at the eye).
NULL: lid motions permuted among samples."""
from px_common import *
from scipy.optimize import least_squares
import json
R = np.load(DAT + "edges.npz")["R"]; R = R[(R[:, 14] > .75) & (R[:, 3] > .5) & (np.abs(R[:, 10]) < 38) & (np.abs(R[:, 11]) < 38)]; tr = R[:, 2] == 1; n = len(R); PSS = [Pose(*r[17:21]) for r in R]
ROOT = proj_ref = np.array([[1030.0, 285.0]]); d0 = rays(ROOT[:, 0], ROOT[:, 1]); t0 = sph(CAM.pos[None], d0, P531.T, 13.4)[0]; XR = (CAM.pos + t0[:, None] * d0)[0]
def rotm(p, y): p, y = np.radians(p), np.radians(y); return np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]]) @ np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
Mj = []
for r, ps in zip(R, PSS):
    f = lambda v: (proj((rotm(*v) @ (XR - P531.T) + ps.T)[None])[0] - ROOT[0] - r[4:6]); o = least_squares(f, [0, 0]); Mj.append(rotm(*o.x))
Mj = np.array(Mj); TJ = np.array([p.T for p in PSS]); RJ = np.array([p.R for p in PSS]); CCJ = np.array([p.cc for p in PSS])
def to531(P): return proj(np.einsum("jk,jkl->jl", P - TJ, RJ) @ P531.R.T + P531.T)            # goggle point on the eye -> eye-registered f531 px (row vectors)
def cast(L, X, M):
    Y = np.einsum("jkl,l->jk", M, X - P531.T) + TJ; o = np.broadcast_to(L, Y.shape); d = unit(Y - o); s = sph(o, d, TJ, SCL_R)[0]; return to531(o + s[:, None] * d)
def direct(X, M): return cast(CAM.pos, X, M)
def mirror(X, M):
    """the eye point whose camera ray, reflected, passes through the caster (fixed point on the normal = bisector)"""
    Y = np.einsum("jkl,l->jk", M, X - P531.T) + TJ; n_ = unit(unit(CAM.pos - TJ) + unit(Y - TJ))
    for _ in range(40): S = TJ + SCL_R * n_; n_ = unit(.5 * n_ + .5 * unit(unit(CAM.pos - S) + unit(Y - S)))
    return to531(TJ + SCL_R * n_)
C = R[:, 6:8]; e1 = np.stack([-np.cos(R[:, 8]), -np.sin(R[:, 8])], 1); e2 = np.stack([np.cos(R[:, 9]), -np.sin(R[:, 9])], 1); N1 = np.stack([np.sin(R[:, 8]), -np.cos(R[:, 8])], 1); N2 = np.stack([-np.sin(R[:, 9]), -np.cos(R[:, 9])], 1); F1, F2 = C + 45 * e1, C + 45 * e2
def resid(law, p, M, L=None):
    X = p.reshape(3, 3); q = [law(X[k], M) if L is None else cast(L, X[k], M) for k in range(3)]; return np.stack([q[0][:, 0] - C[:, 0], q[0][:, 1] - C[:, 1], ((q[1] - F1) * N1).sum(1), ((q[2] - F2) * N2).sum(1)], 1)
jr = int(np.argmin(np.abs(R[:, 1]))); REF = np.stack([np.median(v[np.abs(R[:, 1]) < 1.2], 0) for v in (C, F1, F2)])
def start(o, s): P = eye_hit(rays(REF[:, 0], REF[:, 1]), P531)[0]; return (P + s * unit(o - P)).ravel()
def fit(o=None, law=None, L=None, free=False, M=Mj, ss=(1, 3, 6)):
    best = None
    for s in ss:
        p0 = start(o if L is None else L, s); g = lambda p: np.nan_to_num(resid(law, p[:9], M, (p[9:] if free else L)), nan=60.0)[tr].ravel() / 5; q0 = np.r_[p0, L] if free else p0
        try: r = least_squares(g, q0, loss="soft_l1", x_scale=np.r_[np.ones(9), 10 * np.ones(3)] if free else 1.0, max_nfev=80)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    return best
def report(nm, r, law=None, L=None, free=False, M=Mj):
    e = np.abs(resid(law, r.x[:9], M, (r.x[9:] if free else L))); h = ~tr; c = np.hypot(e[:, 0], e[:, 1]); X = r.x[:9].reshape(3, 3); hh = np.linalg.norm(X - P531.T, axis=1) - SCL_R; bl = [float(np.nanmedian(c[h & (np.abs(R[:, 1] - a) < 3)])) for a in (-5, 0, 5, 10)]
    out = dict(held_corner=float(np.nanmedian(c[h])), held_edges=float(np.nanmedian(e[h][:, 2:])), train_corner=float(np.nanmedian(c[tr])), height_mm=hh.round(1).tolist(), by_opening=np.round(bl, 1).tolist(), cost=float(r.cost)); print("  %-26s held-out corner %5.1f px, edges %5.1f px | by opening -5/0/5/10: %s | caster height above the eye (corner, left, right) mm %s" % (nm, out["held_corner"], out["held_edges"], out["by_opening"], out["height_mm"]) + ("" if not free else " | SOURCE az %.0f el %.0f r %.0f mm" % azel(r.x[9:]))); return out
def azel(P): r = np.linalg.norm(P); return np.degrees(np.arctan2(-P[0], -P[2])), np.degrees(np.arcsin(P[1] / r)), r
S = dict(LED_N_near=LED["Nnear"], LED_N_far=LED["Nfar"], T_mirror=np.array([-40.29, -2.38, -87.03]), other_unit_N=np.array([-40.63, .62, -26.81]), other_unit_T=np.array([-88.38, -2.48, -24.12]), LED_T=LED["T"])
if __name__ == "__main__":
    print("samples", n, "train", tr.sum(), "| lid-local pitch range", np.percentile(np.degrees(np.arcsin(Mj[:, 2, 1])), [2, 98]).round(1)); OUTJ = {}
    for nm, L in S.items():
        r = fit(L=L); 
        if r is None: print("  ", nm, "cannot light the patch"); continue
        OUTJ[nm] = report(nm, r, L=L)
    OUTJ["direct"] = report("seen directly", fit(o=CAM.pos, law=direct), law=direct); OUTJ["mirror"] = report("mirrored in tear film", fit(o=CAM.pos, law=mirror), law=mirror)
    fr = [(fit(L=L0, free=True, ss=(2, 5)), nm) for nm, L0 in (("N near", S["LED_N_near"]), ("mirror", S["T_mirror"]), ("up", np.array([-15., 35, -45])), ("centre", np.array([0., 5, -60])), ("down", np.array([-20., -25, -40])))]; fr = [f for f in fr if f[0] is not None]; fr.sort(key=lambda f: f[0].cost)
    for r, nm in fr: OUTJ["free from " + nm] = report("FREE source (" + nm + ")", r, free=True)
    pm = np.random.default_rng(0).permutation(n); OUTJ["NULL permuted"] = report("NULL: lid motion permuted", fit(L=S["LED_N_near"], M=Mj[pm]), L=S["LED_N_near"], M=Mj[pm]); json.dump(OUTJ, open(OUT + "source_triangulation.json", "w"), indent=1)
    print("edge softness sigma px: left (tips) %.1f, right (side) %.1f" % tuple(np.median(np.abs(R[:, 10:12]), 0)))
