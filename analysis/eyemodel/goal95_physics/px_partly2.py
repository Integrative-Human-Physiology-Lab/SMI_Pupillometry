"""px_partly, second pass. (1) slide model repaired: the lash keeps its direction, its ROOT stays on the lid shell (2 free numbers + depth from the shell). (2) NULL: fake streak pairs, the
real ones displaced together by the same offset in every frame (so they move with the lid exactly like the real ones) and the same full search. (3) eye radius 11.5 / 12 / 12.5 mm. (4) solution set."""
import warnings; warnings.filterwarnings("ignore")
import px_partly as M; from px_partly import *
GR = {(a, e): dirv(a, e, 60.) for a in range(0, 91, 10) for e in range(-20, 61, 10)}; LG = {**PHY, **GR}; LN = ["K1", "K2", "K3", "N4", "N5"]
def mover(Y, a, b, mode):
    if mode == "tilt": return lambda X, p: (X - T[a]) @ Ro.from_rotvec([p[0], p[1], p[2]]).as_matrix().T + T[b]
    r0 = Y[0] - T[a]; R0 = np.linalg.norm(r0)
    def f(X, p): q = r0[:2] + 12 * np.array(p[:2]); z = -np.sqrt(max(R0 ** 2 - q @ q, 1e-3)); return X + np.r_[q, z] - r0 + T[b] - T[a]
    return f
def run(CC, lights, rad=12.0):
    M.SCL_R = rad; out = {}
    for nm, L in lights.items():
        for sk in ("Sa", "Sc"):
            for lk in LN:
                YA = {a: lash3d(L, CC[a][sk], CC[a][lk], T[a]) for a in CC if lk in CC[a]}
                for mode in ("tilt", "slide"):
                    e, hh = [], []
                    for a, b in PAIRS:
                        if a not in YA or b not in YA: continue
                        I, Y = YA[a]
                        if len(I) < .6 * len(CC[a][sk]) or np.linalg.norm(np.diff(Y, axis=0), axis=1).sum() > 14: continue
                        mv = mover(Y, a, b, mode); K = tip(a); n = 3 if mode == "tilt" else 2; f = lambda p: np.r_[dcurve(np.nan_to_num(proj(mv(Y, p))), CC[b][lk]) / np.sqrt(len(Y)), (proj(mv(K[None], p))[0] - CC[b]["K1"][-1]), 20 * p[2:]]
                        try: p = least_squares(f, np.zeros(n), x_scale=.1, max_nfev=25).x; e.append(min(err(cast(L, mv(Y, p), T[b]), CC[b][sk]), 60)); h = np.linalg.norm(Y - T[a], axis=1) - rad; hh.append((h[0], h[-1]))
                        except Exception: pass
                    if len(e) >= 6: out[(str(nm), sk, lk, mode)] = (float(np.mean(e)), np.median(hh, 0).round(1).tolist(), e)
    M.SCL_R = 12.0; return out
def joint(o, modes=("tilt", "slide")):
    J = []
    for nm in {k[0] for k in o}:
        for mode in modes:
            b = [min(((o[(nm, s, l, mode)][0], l, o[(nm, s, l, mode)][1]) for l in LN if (nm, s, l, mode) in o), default=(60, "-", [])) for s in ("Sa", "Sc")]; J.append((b[0][0] / 2 + b[1][0] / 2, nm, mode, b[0][1:], b[1][1:]))
    return sorted(J, key=lambda t: t[0])
if __name__ == "__main__":
    J = joint(run(C, LG)); print("REAL, best:"); [print("  %.1f px" % j[0], *j[1:]) for j in J[:14]]; print("physical:"); [print("  %.1f px" % j[0], *j[1:]) for j in J if j[1] in PHY]; print("best slide:", J[[j[2] for j in J].index("slide")]); res = dict(real=[[j[0], j[1], j[2], str(j[3]), str(j[4])] for j in J])
    print("eye radius:"); 
    for r in (11.5, 12.5): q = joint(run(C, {**PHY, **{k: v for k, v in GR.items() if k[0] % 20 == 0 and k[1] % 20 == 0}}, r)); print("  ", r, "best", [("%.1f" % j[0], *j[1:]) for j in q[:3]], "| physical", [(j[1], j[2], "%.1f" % j[0]) for j in q if j[1] in PHY][:4], flush=True)
    rg = np.random.default_rng(5); NB, NP = [], []; sub = {**PHY, **{k: v for k, v in GR.items() if k[1] in (-20, 0, 10, 20, 30, 40)}}; rs = joint(run(C, sub)); print("real on the null's grid: best %.1f" % rs[0][0])
    for n in range(20):
        o = np.array([rg.uniform(-70, 70), rg.uniform(-40, 60)]); f = rg.choice([-1, 1]); F = {g: {k: ((v - v[0]) * [f, 1] + v[0] + o if k[0] == "S" else v) for k, v in q.items()} for g, q in C.items()}; q = joint(run(F, sub)); NB.append(q[0][0]); NP.append(min(j[0] for j in q if j[1] in PHY)); print("  fake", n, o.round(), "mirrored" if f < 0 else "", "best %.1f %s | best physical %.1f" % (q[0][0], q[0][1:3], NP[-1]), flush=True)
    res.update(fake_best=NB, fake_physical=NP); json.dump(res, open(OUT + "partly_lights2.json", "w"), indent=1); print("fake best: median %.1f min %.1f; physical median %.1f" % (np.median(NB), min(NB), np.median(NP)))
