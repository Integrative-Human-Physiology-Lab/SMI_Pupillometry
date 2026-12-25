"""TWO CASTERS IN KNOWN ORDER (after Valentin's mark: streak at 49997 = lower part of Sc, cast by K3; Valentin's hole K2-K3 = the bright gap Sa-Sc, so K2 -> Sa, K3 -> Sc).
Light limited to the nasal family. In moment A each streak and its lash give the lash in 3D (ray matching, heights 0.3-9 mm); both lashes then move with ONE common lid motion (3 numbers) to moment B, fitted to the
lash images and K1's tip only; predicted there: both streaks and the middle of the gap. Error = mean distance, px. Only pairs between the two closings (5000x <-> 42xxx) and 50009 <-> 50041.
Null: streak PAIRS displaced together (same slopes, same spacing) and pairs with the same slopes but another spacing; same search over lights (and orders)."""
import warnings; warnings.filterwarnings("ignore")
import px_partly2 as Q; from px_partly2 import *; import sys
RAWP = {int(g): {k: np.array(v) for k, v in q.items()} for g, q in json.load(open(DAT + "partly.json")).items()}
C = {g: dict(q) for g, q in C.items()}                                # K3 absent in 42955 (bad trace)
LGT = {k: v for k, v in PHY.items() if k in ("LED_N_near", "LED_N_far", "other_unit_N", "other_unit_T")}; LGT.update({(a, e): dirv(a, e, 60.) for a in (40, 50, 60, 70, 80) for e in (0, 10, 20)})
ORD = [("K2", "K3"), ("K3", "N4"), ("K2", "N4"), ("K3", "N5"), ("N4", "N5")]
def ext(p): return np.r_[p[:1] - unit(p[4] - p[0]) * 60, p, p[-1:] + unit(p[-1] - p[-5]) * 60]
def one(CC, L, o, det=False):
    e = []
    Y = {(g, s): lash3d(L, CC[g][s], ext(CC[g][l]), T[g]) for g in CC for s, l in zip(("Sa", "Sc"), o) if l in CC[g]}
    for a, b in itertools.permutations(CC, 2):
        if any((g, s) not in Y for g in (a, b) for s in ("Sa", "Sc")): continue
        (i1, y1), (i2, y2) = Y[a, "Sa"], Y[a, "Sc"]
        if len(i1) < .5 * len(CC[a]["Sa"]) or len(i2) < .5 * len(CC[a]["Sc"]): continue
        K = tip(a); mv = lambda X, p: (X - T[a]) @ Ro.from_rotvec(p).as_matrix().T + T[b]; l1, l2 = ext(CC[b][o[0]]), ext(CC[b][o[1]])
        f = lambda p: np.r_[dcurve(np.nan_to_num(proj(mv(y1, p))), l1) / np.sqrt(len(y1)), dcurve(np.nan_to_num(proj(mv(y2, p))), l2) / np.sqrt(len(y2)), proj(mv(K[None], p))[0] - CC[b]["K1"][-1], 20 * p[2:]]
        p = least_squares(f, np.zeros(3), x_scale=.1, max_nfev=15).x; s1, s2 = cast(L, mv(y1, p), T[b]), cast(L, mv(y2, p), T[b]); u1, u2 = CC[b]["Sa"], CC[b]["Sc"]; r = np.linspace(0, 1, 15); rs = lambda c: np.stack([np.interp(r, np.linspace(0, 1, len(c)), c[:, k]) for k in (0, 1)], 1)
        ok1, ok2 = np.isfinite(s1).all(1), np.isfinite(s2).all(1)
        if ok1.sum() < 4 or ok2.sum() < 4: continue
        x = (min(err(s1, u1), 60), min(err(s2, u2), 60), float(np.linalg.norm((rs(s1[ok1]) + rs(s2[ok2])) / 2 - (rs(u1) + rs(u2)) / 2, axis=1).mean())); h = [np.linalg.norm(y - T[a], axis=1)[[0, -1]] - 12 for y in (y1, y2)]; e.append((a, b, *x, h, s1[ok1], s2[ok2]))
    return e
def best(CC, det=False):
    out = {}
    for o in ORD:
        R = [];
        for n, L in LGT.items():
            e = one(CC, L, o)
            if len(e) >= (12 if "K3" not in o else 6) * .5: R.append((float(np.mean([min(np.mean(q[2:4]), 60) for q in e])), str(n), len(e), float(np.mean([q[4] for q in e])), np.median([np.concatenate(q[5]) for q in e], 0).round(1).tolist()))
        out[o] = sorted(R, key=lambda t: t[0])
    return out
if __name__ == "__main__":
    t0 = time.time() if "time" in globals() else 0; R = best(C)
    for o, r in R.items(): print("Sa<-%s Sc<-%s" % o, [("%.1f px" % q[0], q[1], "pairs %d" % q[2], "gap middle %.1f" % q[3], "heights Sa,Sc top/bottom", q[4]) for q in r[:3]], "| physical", [("%.1f" % q[0], q[1]) for q in r if q[1] in PHY][:3], flush=True)
    rg = np.random.default_rng(11); N = {k: {o: [] for o in ORD} for k in ("moved together", "other spacing")}; ANY = {k: [] for k in N}
    for n in range(30):
        for kind in N:
            of = np.array([rg.uniform(-70, 70), rg.uniform(-40, 60)]) if kind == "moved together" else np.zeros(2); ds = np.array([rg.choice([-1, 1]) * rg.uniform(20, 60), 0.]) if kind == "other spacing" else np.zeros(2)
            F = {g: {k: (v + of + (ds if k == "Sc" else 0) if k in ("Sa", "Sc") else v) for k, v in q.items()} for g, q in C.items()}; r = best(F); m = {o: (r[o][0][0] if r[o] else 99.) for o in ORD}; [N[kind][o].append(m[o]) for o in ORD]; ANY[kind].append(min(m.values()))
        if n in (4, 14, 29):
            print("nulls after", n + 1); m0 = {o: (R[o][0][0] if R[o] else 99.) for o in ORD}
            for kind in N: print("  ", kind, {"-".join(o): "real %.1f, null median %.1f, p %.2f" % (m0[o], np.median(v), (1 + sum(x <= m0[o] for x in v)) / (1 + len(v))) for o, v in N[kind].items()}, "| any order: real %.1f p %.2f" % (min(m0.values()), (1 + sum(x <= min(m0.values()) for x in ANY[kind])) / (1 + len(ANY[kind]))), flush=True)
    json.dump(dict(real={"-".join(o): r[:5] for o, r in R.items()}, null={k: {"-".join(o): v for o, v in q.items()} for k, q in N.items()}), open(OUT + "pair_test.json", "w"), indent=1)
