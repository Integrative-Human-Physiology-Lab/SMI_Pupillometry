"""Offline glint-PAIR selection from the stored components (collect.py), per recording. Candidates: components with >= 12
saturated (> 235) px; positions = centroid of the saturated pixels. Pair = left/right candidates with
  dx in [0.8, 2.3] x limbus R, |dy| < 0.25 R, both within |y - cy| < 0.7 R;
pass 1 picks the pair maximising log(saturated px) - |midpoint - limbus centre| / 0.35 R (the glints straddle the cornea); the recording's median pair vector (dx, dy) and median midpoint offset from the
limbus centre are then the template; pass 2 picks the pair minimising |vector - template| / 20 px + |midpoint - template| / 60 px
- 0.5 log(saturated px) (template = robust to a minority of wrong pairs). Pairs > 0.13 R (~50 px) from the template vector are dropped.
rho_t / rho_n = glint distance from the limbus centre / limbus R: < 0.97 on the cornea, > 1.05 on the sclera (DB's temporal glint),
0.97-1.05 = the limbus band where neither sphere is right (excluded from the fits). Writes glints/<rid>_pairs.npz:
rows = g t_s limbus_x limbus_y limbus_R gl_t_x gl_t_y gl_n_x gl_n_y sat_t sat_n rho_t rho_n (FULL-frame px, right flipped)."""
import sys, numpy as np
from sessions import OUT
def run(rid, verbose=True):
    z = np.load(OUT + "glints/%s.npz" % rid); R = z["rows"]; C = z["comps"]; byg = {}
    for c in C:
        if c[5] >= 12: byg.setdefault(int(c[0]), []).append(c)
    def cands(r):
        cs = byg.get(int(r[0]), []); cx, cy, LR = r[2], r[3], r[4]; out = []
        for a in cs:
            for b in cs:
                ax, ay, bx, by = a[8], a[9], b[8], b[9]; dx, dy = bx - ax, by - ay
                if not (0.8 * LR < dx < 2.3 * LR and abs(dy) < 0.25 * LR and abs(ay - cy) < 0.7 * LR and abs(by - cy) < 0.7 * LR): continue
                out.append((ax, ay, bx, by, a[5], b[5]))
        return out
    allc = [cands(r) for r in R]
    p1 = [max(c, key=lambda p: np.log(p[4] + p[5]) - np.hypot((p[0] + p[2]) / 2 - r[2], (p[1] + p[3]) / 2 - r[3]) / (0.35 * r[4])) if c else None for c, r in zip(allc, R)]
    v = np.array([[p[2] - p[0], p[3] - p[1], (p[0] + p[2]) / 2 - r[2], (p[1] + p[3]) / 2 - r[3]] for p, r in zip(p1, R) if p is not None])
    if len(v) == 0:
        print(rid, "NO PAIRS"); out = np.full((len(R), 13), np.nan); out[:, :5] = R[:, :5]
    else:
        tv = np.median(v, 0); out = np.full((len(R), 13), np.nan); out[:, :5] = R[:, :5]
        for i, (c, r) in enumerate(zip(allc, R)):
            if not c: continue
            sc = [np.hypot(p[2] - p[0] - tv[0], p[3] - p[1] - tv[1]) / 20 + np.hypot((p[0] + p[2]) / 2 - r[2] - tv[2], (p[1] + p[3]) / 2 - r[3] - tv[3]) / 60 - 0.5 * np.log(p[4] + p[5]) for p in c]
            p = c[int(np.argmin(sc))]
            if np.hypot(p[2] - p[0] - tv[0], p[3] - p[1] - tv[1]) > 0.13 * r[4]: continue
            out[i, 5:11] = p; out[i, 11] = np.hypot(p[0] - r[2], p[1] - r[3]) / r[4]; out[i, 12] = np.hypot(p[2] - r[2], p[3] - r[3]) / r[4]
    ok = np.isfinite(out[:, 5]); oc = ok & (out[:, 11] < 0.97) & (out[:, 12] < 0.97); sc = ok & ((out[:, 11] > 1.05) | (out[:, 12] > 1.05)); gap = ok & ~oc & ~sc
    if verbose: print("%-14s frames %5d  pair %4.0f%%  both on cornea (<0.97R) %4.0f%%  one on sclera (>1.05R) %4.0f%%  limbus band %4.0f%%  template sep (%.0f, %.0f) mid-limbus (%.0f, %.0f)  R %.0f" % (rid, len(R), 100 * ok.mean(), 100 * oc.mean(), 100 * sc.mean(), 100 * gap.mean(), *(tv if len(v) else [np.nan] * 4), np.median(R[:, 4])))
    np.savez_compressed(OUT + "glints/%s_pairs.npz" % rid, rows=out, cols=np.array("g t_s limbus_x limbus_y limbus_R gl_t_x gl_t_y gl_n_x gl_n_y sat_t sat_n rho_t rho_n".split()),
                        side=z["side"], subject=z["subject"], fps=z["fps"])
    return out
if __name__ == "__main__":
    import glob, os
    ids = sys.argv[1:] or sorted(os.path.basename(f)[:-4] for f in glob.glob(OUT + "glints/*.npz") if not f.endswith("_pairs.npz"))
    for r in ids: run(r)
