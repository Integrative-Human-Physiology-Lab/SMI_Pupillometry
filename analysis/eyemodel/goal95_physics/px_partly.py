"""PARTLY CLOSED FRAMES: which light and which lash explain the streaks? For light L, the caster of streak point S lies on the ray S -> L and is seen on the lash's image curve: that
fixes the lash in 3D (frame A). It is moved to frame B with the lid (rotation about the globe centre = tilt, or translation = slide; 3 numbers) so that it falls on the SAME lash's image
curve and on K1's tip in B; its shadow in B is then a pure prediction, compared with the streak in B (px, mean distance). A lash is admissible if it covers >= 60 % of the streak,
height above the eye 0.3-9 mm, 3D length / image length sane (< 14 mm). NULL: the streak in B replaced by the other streak / the lash in B by another lash."""
from px_common import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
import json, itertools
C = {int(g): {k: np.array(v) for k, v in q.items()} for g, q in json.load(open(DAT + "partly.json")).items()}; C[42955].pop("K3"); m = np.load(DAT + "hour_meta.npz")["g"]; Q = np.load(DAT + "hour_pose.npz"); T = {}
for g in C: k = np.where((Q["src"] >= 0) & (Q["res"] < 6))[0]; j = k[np.argmin(np.abs(m[k] - g))]; T[g] = Pose(*Q["P"][j]).T; print(g, "globe centre from sample", m[j], T[g].round(2), "res", Q["res"][j].round(2), "src", Q["src"][j])
for g in C:                                                    # lashes go on past the traced end: 40 px straight on
    for k in C[g]:
        if k[0] == "N": p = C[g][k]; t = unit(p[-1] - p[-8]); C[g][k] = np.r_[p, p[-1] + np.arange(2, 42, 2)[:, None] * t]
def on_eye(p, Tg): d = rays(p[:, 0], p[:, 1]); s = sph(np.broadcast_to(CAM.pos, d.shape), d, Tg, SCL_R)[1 if False else 0]; return CAM.pos + s[:, None] * d
def lash3d(L, sig, lam, Tg):
    """-> streak index, 3D caster points"""
    S = on_eye(sig, Tg); r = rays(lam[:, 0], lam[:, 1]); N = np.cross(S - CAM.pos, L - CAM.pos); v = N @ r.T; c = np.where(np.diff(np.sign(v), axis=1) != 0); I, Y = [], []
    for i in np.unique(c[0]):
        best = None
        for u in c[1][c[0] == i]:
            f = v[i, u] / (v[i, u] - v[i, u + 1]); d = unit(r[u] * (1 - f) + r[u + 1] * f); e = unit(L - S[i]); w = S[i] - CAM.pos; b = d @ e; den = 1 - b * b
            if den < 1e-7: continue
            t = ((w @ e) * -1 + (w @ d) * b) / den; y = S[i] + t * e; h = np.linalg.norm(y - Tg) - SCL_R
            if t > 0 and .3 < h < 9 and (best is None or t < best[0]): best = (t, y)
        if best: I.append(i); Y.append(best[1])
    return np.array(I), np.array(Y)
def dcurve(p, q): a, b = q[:-1], q[1:]; ab = b - a; u = np.clip(((p[:, None] - a) * ab).sum(-1) / (ab ** 2).sum(-1), 0, 1); return np.linalg.norm(p[:, None] - a - u[..., None] * ab, axis=-1).min(1)
def cast(L, Y, Tg): d = unit(Y - L); s = sph(np.broadcast_to(L, Y.shape), d, Tg, SCL_R)[0]; return proj(L + s[:, None] * d)
def tip(g): p = C[g]["K1"][-1]; d = rays(p[:1], p[1:]) if False else rays(np.array([p[0]]), np.array([p[1]])); s = sph(CAM.pos[None], d, T[g], SCL_R + 2.0)[0]; return (CAM.pos + s[:, None] * d)[0]
def predict(L, a, b, sk, lk, mode, lkB=None):
    I, Y = lash3d(L, C[a][sk], C[a][lk], T[a])
    if len(I) < .6 * len(C[a][sk]) or np.linalg.norm(np.diff(Y, axis=0), axis=1).sum() > 14: return None
    K = tip(a); mv = (lambda X, p: (X - T[a]) @ Ro.from_rotvec(p).as_matrix().T + T[b]) if mode == "tilt" else (lambda X, p: X + p * 12 + T[b] - T[a]); lb = C[b][lkB or lk]
    f = lambda p: np.r_[dcurve(proj(mv(Y, p)), lb) / np.sqrt(len(Y)), (proj(mv(K[None], p))[0] - C[b]["K1"][-1]) / 1.0, 20 * p[2 if mode == "tilt" else 2]]; o = least_squares(f, np.zeros(3), x_scale=.1); Z = mv(Y, o.x); s = cast(L, Z, T[b]); return s, Y, float(np.sqrt((dcurve(proj(Z), lb) ** 2).mean()))
def err(s, sig): ok = np.isfinite(s).all(1); s = s[ok]; return .5 * (dcurve(s, sig).mean() + dcurve(sig[(sig[:, 1] > s[:, 1].min() - 4) & (sig[:, 1] < s[:, 1].max() + 4)], s).mean()) if ok.sum() > 4 and ((sig[:, 1] > s[:, 1].min() - 4) & (sig[:, 1] < s[:, 1].max() + 4)).sum() > 3 else 99.
def dirv(a, e, r): a, e = np.radians(a), np.radians(e); return r * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
PHY = dict(LED_N_near=LED["Nnear"], LED_N_far=LED["Nfar"], T_mirror=np.array([-40.29, -2.38, -87.03]), other_unit_N=np.array([-40.63, .62, -26.81]), other_unit_T=np.array([-88.38, -2.48, -24.12]), LED_T=LED["T"]); PAIRS = [(a, b) for a in C for b in C if a != b and abs(a - b) > 20]
if __name__ == "__main__":
    LG = dict(PHY); LG.update({(a, e): dirv(a, e, 60.) for a in range(-60, 81, 10) for e in range(-40, 81, 10)}); LN = ["K1", "K2", "K3", "N4", "N5"]; R_ = {}
    for nm, L in LG.items():
        for sk in ("Sa", "Sc"):
            for lk in LN:
                for mode in ("tilt", "slide"):
                    e, fl, hh = [], [], []
                    for a, b in PAIRS:
                        if lk not in C[a] or lk not in C[b]: continue
                        try: q = predict(L, a, b, sk, lk, mode)
                        except Exception: q = None
                        if q is None: continue
                        e.append(err(q[0], C[b][sk])); fl.append(q[2]); h = np.linalg.norm(q[1] - T[a], axis=1) - 12; hh.append((h[0], h[-1]))
                    if len(e) >= 6: R_[(nm, sk, lk, mode)] = (float(np.median(e)), float(np.median(fl)), len(e), np.median(hh, 0).round(1).tolist())
    print("still-image baseline: streak in A moved by K1's tip shift:", {sk: round(float(np.median([err(C[a][sk] + C[b]["K1"][-1] - C[a]["K1"][-1], C[b][sk]) for a, b in PAIRS])), 1) for sk in ("Sa", "Sc")}, "| not moved:", {sk: round(float(np.median([err(C[a][sk], C[b][sk]) for a, b in PAIRS])), 1) for sk in ("Sa", "Sc")})
    for sk in ("Sa", "Sc"):
        print("\n", sk, "physical lights (light, lash, motion: held-out error px, lash misfit px, n pairs, height top/bottom mm)"); [print("  ", k[0], k[2], k[3], v) for k, v in sorted(R_.items(), key=lambda t: t[1][0]) if k[1] == sk and isinstance(k[0], str)][:0]; top = [(k, v) for k, v in sorted(R_.items(), key=lambda t: t[1][0]) if k[1] == sk]; print("  best over the whole grid:"); [print("    ", k[0], k[2], k[3], v) for k, v in top[:12]]
    # joint: one light for both streaks, each streak its own lash
    J = []
    for nm in LG:
        for mode in ("tilt", "slide"):
            b = [min(((R_[(nm, s, l, mode)][0], l) for l in LN if (nm, s, l, mode) in R_), default=(99, "-")) for s in ("Sa", "Sc")]; J.append((np.mean([q[0] for q in b]), str(nm), mode, b[0], b[1]))
    J.sort(key=lambda t: t[0]); print("\nONE LIGHT FOR BOTH STREAKS, best:"); [print("   %.1f px" % j[0], *j[1:]) for j in J[:15]]; print("physical lights:"); [print("   %.1f px" % j[0], *j[1:]) for j in J if j[1] in PHY]; json.dump([[k[0] if isinstance(k[0], str) else list(k[0]), *k[1:], *v] for k, v in R_.items()], open(OUT + "partly_lights.json", "w"))
