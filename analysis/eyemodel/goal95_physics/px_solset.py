"""ALL SOLUTIONS, not only the best (Valentin's idea): light direction x lash height x tilt / slide. Far light (100 mm) on a 20 deg grid, same samples, casters and
shuffles as px_height2 (softness 4 mm only, 5 lid positions, 100 shuffles). A combination is KEPT if, on held-out blocks, its paired difference to the best one
is within the noise (bootstrap over time clusters: one-sided 95 % bound of best - this includes 0). The same rule is applied to every shuffle.
Usage: px_solset.py <motion k> ; px_solset.py report"""
import sys
import px_height2 as HM_
from px_height2 import *; HM = HM_
# variants declared 2026-12-25 before any height / solution result was seen: Valentin's blind labels of the strands along the margin
_A = json.load(open(DA.LM + "goal95/centreline/phone_review/answers_joined.json")); _s = lambda f: np.isin(np.arange(N), [a["strand"] for a in _A if a.get("strand") is not None and a["kind"] != "decoy" and f(a)])
_no, _un = _s(lambda a: a["answer"] == "not"), _s(lambda a: a["answer"] == "unsure" or a["jumps"]); SETS = {**SETS, "primary_noNot": SETS["primary"] & ~_no, "primary_strict": SETS["primary"] & ~_no & ~_un, "all_noNot": ~_no, "all_strict": ~_no & ~_un}; SM = np.stack(list(SETS.values())).astype(np.float32)
KEEP = list(range(NF)) + list(range(NF, NF + NI, 2)) + list(range(NF + NI, len(ALLI), 2)); HM.ALLI = [ALLI[j] for j in KEEP]; HM.RL = (4.0,); HM.DS = np.array([0, -1, 1, -2.8, 2.8]); HM.NSH = 100; HM.SH = np.concatenate([np.zeros((1, N), int), np.random.default_rng(12).integers(1, 5, (100, N))])
GAZ = np.arange(-40, 81, 20); GEL = np.arange(-40, 41, 20); GR = [(a, e) for a in GAZ for e in GEL]; PHYS = list(LIGHTS)[:5]; SG = (0, 1, 2, 3, 4, 6)               # indices into SC: 0 .25 .5 .75 1 1.5
def dirv(a, e, r=100.): a, e = np.radians(a), np.radians(e); return r * np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
HM.cell.__globals__.update(ALLI=HM.ALLI, RL=HM.RL, DS=HM.DS, NSH=100, SH=HM.SH)
def cell1(L, si, k):
    C = np.zeros((len(SM), 101, 1, len(HM.ALLI)), np.float32); idx = np.arange(N)
    for b, i in enumerate(HM.ALLI):
        o, m = OB[i]; f = lambda q: cv2.GaussianBlur(q, (0, 0), 6); wm = np.maximum(f(m.astype(np.float32)), 1e-3); on = np.sqrt((o[m] ** 2).sum()); t = np.stack([taus(turn(PTS[si], x), RADS[si], L, i, k, 4.0) for x in HM.DS])
        if t[0].max() < 1e-4 and t.max() < 1e-4: continue
        for h in range(101):
            M = (SM @ t[HM.SH[h], idx]).reshape(len(SM), *gx.shape)
            for u in range(len(SM)): v = np.where(m, np.minimum(M[u], 3), 0).astype(np.float32); v = np.where(m, v - f(v) / wm, 0); n = np.sqrt((v ** 2).sum()); C[u, h, 0, b] = (v * o).sum() / (n * on) if n > 1e-3 else 0
    return C[:, :, 0]
def report():
    CA = np.stack([np.load(DAT + f"solset_{TAG_}{k}.npz")["C"] for k in (0, 1)]); C = CA[:, :len(GR)]; nk = NF; g = R[HM.ALLI, 0]; mins = (GH[g.astype(int)] // 1800)[nk:]; ex = np.array([j >= NF + NI for j in KEEP])[nk:]; cells = [(k, a, e, SC[s]) for k in (0, 1) for a, e in GR for s in SG]; J = {}
    ub = np.unique(mins); rg = np.random.default_rng(0); W_ = np.stack([np.bincount(rg.integers(0, len(ub), len(ub)), minlength=len(ub))[np.searchsorted(ub, mins)] for _ in range(1500)]).astype(float); W_ /= np.maximum(W_.sum(1, keepdims=True), 1); print("held-out samples", len(mins), "time clusters", len(ub), "combinations", len(cells))
    def keep(X):                                                 # X (cells, held samples)
        m = X.mean(1); b = int(m.argmax()); D = X[b] - X; return b, m, np.percentile(D @ W_.T, 5, axis=1) <= 0
    for u, un in enumerate(SETS):
        for tag, sel in (("all held-out", slice(None)), ("other lid heights only", ex)):
            X = C[:, :, :, u].reshape(len(cells), 101, -1)[:, :, nk:][:, :, sel]; 
            if tag != "all held-out": Wb = W_; W2 = W_[:, ex]; W_ = W2 / np.maximum(W2.sum(1, keepdims=True), 1e-9)
            b, m, kp = keep(X[:, 0]); sh = [keep(X[:, h]) for h in range(1, 101)]; top = np.array([s[1].max() for s in sh]); ns = np.array([s[2].sum() for s in sh]); thr = np.percentile(top, 95); good = kp & (m > 0)
            if tag != "all held-out": W_ = Wb
            q = [cells[i] for i in np.where(good)[0]]; print(f"\n=== {un}, {tag}: best {cells[b]} r {m[b]:.3f}; shuffles' own best: median {np.median(top):.3f} p95 {thr:.3f}, p {(1 + (top >= m[b]).sum()) / 101:.3f} | kept {len(q)} of {len(cells)} (shuffles keep median {np.median(ns):.0f})")
            if q: Q = np.array(q); print("   az", np.unique(Q[:, 1], return_counts=True), "\n   el", np.unique(Q[:, 2], return_counts=True), "\n   height", np.unique(Q[:, 3], return_counts=True), "\n   tilt", int(Q[:, 0].sum()), "slide", int((Q[:, 0] == 0).sum())); [print("     ", cells[i], round(float(m[i]), 3), "beats shuffled p95" if m[i] > np.percentile(X[i, 1:].mean(1), 95) else "") for i in np.argsort(-m)[:14] if good[i]]
            # separate groups: single linkage, neighbours = one grid step in one of az / el / height, or motion flipped
            Z = [(k, GAZ.tolist().index(a), GEL.tolist().index(e), [SC[s] for s in SG].index(h)) for k, a, e, h in q]; lab = list(range(len(Z)))
            for i in range(len(Z)):
                for j in range(i):
                    if sum(abs(p - r_) for p, r_ in zip(Z[i], Z[j])) <= 1: a_, b_ = lab[i], lab[j]; lab = [b_ if v == a_ else v for v in lab]
            G_ = {}; [G_.setdefault(l, []).append(i) for i, l in enumerate(lab)]; print("   separate groups:", [(len(v), [q[i] for i in v][:3]) for v in sorted(G_.values(), key=len, reverse=True)][:6]); J[f"{un}|{tag}"] = dict(best=[float(v) for v in cells[b]], r=float(m[b]), p=float((1 + (top >= m[b]).sum()) / 101), kept=[[float(v) for v in c_] for c_ in q], shuffles_keep=ns.tolist(), groups=len(G_))
    print("\nPHYSICAL LIGHTS, held-out r by height", [float(SC[q]) for q in SG], "(* above the shuffles' 95 %)")
    for u, un in enumerate(SETS):
        print(un, int(SETS[un].sum()))
        for p, ln in enumerate(PHYS):
            for k in (0, 1): v = CA[k, len(GR) + p, :, u][..., nk:].mean(-1); print("   %-14s %s" % (ln, "tilt " if k else "slide"), " ".join("%6.3f%s" % (a, "*" if a > np.percentile(b, 95) else " ") for a, b in zip(v[:, 0], v[:, 1:])))
    json.dump(J, open(OUT + f"solution_set{TAG_}.json", "w"), indent=1)
if __name__ == "__main__":
    if sys.argv[1] == "report": GH = np.load(DAT + "hour_meta.npz")["g"]; TAG_ = sys.argv[2] if len(sys.argv) > 2 else ""; GR[:] = [(0, 0), (20, 0), (40, 0), (20, 20), (60, 0)] if TAG_ else GR; report(); sys.exit()
    k = int(sys.argv[1]); [OB.__setitem__(i, obs(i)) for i in HM.ALLI]
    if len(sys.argv) > 2 and sys.argv[2] == "plant":
        # POSITIVE CONTROL: obs = shadow of the real strands (all, no 'not') from the T mirror image at height 0.5, sliding; + the real map of ANOTHER sample as noise, at the signal share given
        q_ = float(sys.argv[3]); u_ = SETS["all_noNot"].astype(np.float32); real = {i: OB[i] for i in HM.ALLI}; pr = np.random.default_rng(4).permutation(len(HM.ALLI))
        for b, i in enumerate(HM.ALLI):
            m = real[i][1]; v = np.minimum((u_[:, None] * taus(PTS[2], RADS[2], LIGHTS["T_mirror"], i, 0.0, 4.0)).sum(0), 3).reshape(gx.shape); v = hp(v, m); nz = np.where(m, real[HM.ALLI[pr[b]]][0][::-1, ::-1], 0); OB[i] = (q_ * v / max(np.sqrt((v ** 2).sum()), 1e-6) + np.sqrt(1 - q_ ** 2) * nz / max(np.sqrt((nz ** 2).sum()), 1e-6), m)
        GR[:] = [(0, 0), (20, 0), (40, 0), (20, 20), (60, 0)]; TAG_ = f"plant{int(q_ * 100)}_"
    else: TAG_ = ""
    C = np.zeros((len(GR) + 5, len(SG), len(SM), 101, len(HM.ALLI)), np.float32); t0 = time.time()
    for a, (az_, el_) in enumerate(GR + [(p, 0) for p in PHYS]):
        for b, si in enumerate(SG): C[a, b] = cell1(LIGHTS[az_] if isinstance(az_, str) else dirv(az_, el_), si, k)
        print(az_, el_, "%.0fs" % (time.time() - t0), flush=True); np.savez(DAT + f"solset_{TAG_}{k}.npz", C=C)
