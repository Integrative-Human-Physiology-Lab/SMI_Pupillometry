"""PUPIL EDGE GOAL, planted test of the CORRECTION: known lash shadows put on clean open frames of 8 people, removed again by a model that is wrong on purpose (place, strength, softness), edge measured by the GUI's own code.
Answers: how exact must the lash and shadow model be? Truth = the edge of the same frame before planting. Loss: noise 1.5 grey + rounding in 4x4 blocks (QP 26, single frame; not the full recorder). No GUI file, no saved model touched.   usage: edge_correct_planted.py n_frames"""
import os, sys, numpy as np
METH = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("BOUNDARY", "shadow-proof"); os.environ["BOUNDARY"] = METH; ME = os.path.abspath(__file__); HERE = os.path.dirname(ME); sys.path.insert(0, HERE); O = "D:/Komisaruk_Lab/Iris Study/EDGE_RELIABILITY/shadow_goal/"
__file__ = os.path.join(HERE, "edge_reliability.py"); exec(open(__file__, encoding="utf8").read().split('if __name__ == "__main__":')[0]); __file__ = ME
def dat(): sys.path.insert(0, PH); cwd = os.getcwd(); os.chdir(PH); from px_common import DAT; d = os.path.abspath(DAT) + "/"; os.chdir(cwd); return d
def edge(im, pe=None):
    import iris_inspect_qt as Q; from pupil_detectors import Detector2D
    det = Detector2D(dict(pupil_size_min=20, pupil_size_max=250)); im = im.copy()
    for _ in range(8): z = det.detect(cv2.resize(im, None, fx=Q.SCALE, fy=Q.SCALE, interpolation=cv2.INTER_AREA))
    if pe is None and z.get("confidence", 0) < SET["min_conf"]:
        if "start" not in _S: c_ = os.getcwd(); sys.path.insert(0, PH); os.chdir(PH); from px_local_start import start; os.chdir(c_); _S["start"] = start
        t = _S["start"](im); pe = (t[0], (2 * t[1][0], 2 * t[1][1]), 0.) if t else None
    a = Q.analyze(im, det, compare=False, prev_el=pe, **SET); return a if a["ok"] and len(a["pts"]) > 200 else None
def radii(a, c): p = np.asarray(a["pts"], float)[~a["miss"]] - c; v = np.full(360, np.nan); v[(np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360).astype(int)] = np.hypot(*p.T); return v
_K = np.arange(4); _D = np.cos((2 * _K[None] + 1) * _K[:, None] * np.pi / 8) * np.sqrt(.5); _D[0] /= np.sqrt(2)
def loss(I, r, qp=26):
    I = I + r.normal(0, 1.5, I.shape); h, w = I.shape[0] // 4 * 4, I.shape[1] // 4 * 4; q = .625 * 2 ** (qp / 6); b = I[:h, :w].reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3); f = _D @ b @ _D.T; f[..., 0, 0] = np.round(f[..., 0, 0]); k = np.ones((4, 4), bool); k[0, 0] = False; g = f[..., k]; f[..., k] = np.sign(g) * np.floor(np.abs(g) / q + 1 / 3) * q
    J = I.copy(); J[:h, :w] = (_D.T @ f @ _D).transpose(0, 2, 1, 3).reshape(h, w); return np.clip(J, 0, 255).round().astype(np.uint8)
def shade(shape, c, R, r):
    """density map of 3-7 soft lash shadows crossing the upper pupil edge, as polylines -> function(dx, dy, width factor)"""
    L = []
    for _ in range(r.integers(3, 8)):
        t = np.radians(r.uniform(-150, -30)); x, y = c[0] + R * np.cos(t), c[1] + R * np.sin(t); a = np.radians(90 + r.uniform(-35, 35)); k = r.uniform(-.004, .004); s = np.arange(-90, r.uniform(15, 90), 2.); th = a + k * s; L.append((x + s * np.cos(th), y + s * np.sin(th), r.uniform(3, 9), r.uniform(.1, .45)))
    def f(dx=0., dy=0., wf=1., move=None):
        T = np.zeros(shape, np.float32)
        for i, (x, y, w, d) in enumerate(L):
            m = np.zeros(shape, np.float32); mx, my = (0, 0) if move is None else move[i % len(move)]; q = np.stack([x + dx + mx, y + dy + my], 1); cv2.polylines(m, [np.round(q * 16).astype(np.int32)], False, 1., 1, cv2.LINE_AA, 4) if 0 else [cv2.circle(m, (int(round(px * 16)), int(round(py * 16))), 8, 1., -1, cv2.LINE_AA, 4) for px, py in q]
            m = cv2.GaussianBlur(m, (0, 0), w * wf); T += d * m / max(m.max(), 1e-6)
        return T
    return f
def one(j):
    tag, i, sd = j; cv2.setNumThreads(1); r = np.random.default_rng(sd)
    if tag not in _S: _S[tag] = np.load(_S["DAT"] + ("cover_BNL.npy" if tag == "BNL" else f"local_cache_{tag}.npy"), mmap_mode="r")
    im = np.asarray(_S[tag][i]).copy(); im[:, np.percentile(im, 90, 0) < 6] = 90
    try:
        a = edge(im)
        if a is None: return "no pupil"
        import iris_inspect_qt as Q; p, gap = _prof(a, Q.lid_eval)
        if (gap < 25).any() or (~a["miss"]).mean() < .85: return "not open"
        c = np.array([a["cx"], a["cy"]]); v0 = radii(a, c); R = np.nanmedian(v0); pe = ((float(c[0]), float(c[1])), (2 * float(R), 2 * float(R)), 0.); f = shade(im.shape, c, R, r); T = f(); th = np.radians(np.arange(360) + .5); hit = np.interp(0, [0, 1], [0, 1]) * 0 + _at(T, c[0] + v0 * np.cos(th), c[1] + v0 * np.sin(th)) > .05; hit &= np.isfinite(v0); blk = float(np.percentile(im, .5))
        if hit.sum() < 20: return "shadow misses edge"
        J = loss(blk + (im - blk) * np.exp(-T), r); out = {}
        def sc(I, n):
            b = edge(I, pe)
            if b is None: out[n] = (np.nan, np.nan, np.nan); return
            v = radii(b, c); e = np.abs(v - v0); out[n] = (np.nanmean(e[hit]), np.isnan(v[hit]).mean(), np.nanmean(v[hit] - v0[hit]))
        fix = lambda M: np.clip(blk + (J - blk) * np.exp(M), 0, 255).round().astype(np.uint8); u = lambda s: (lambda t: (s * np.cos(t), s * np.sin(t)))(r.uniform(0, 2 * np.pi))
        sc(loss(im.astype(float), r), "no shadow at all (floor)"); sc(J, "shadow, nothing done"); sc(fix(T), "model exact")
        for s in (.5, 1, 2, 3, 5, 8): sc(fix(f(*u(s))), f"model {s} px off, all together")
        for s in (1, 2, 5): sc(fix(f(move=[u(s) for _ in range(9)])), f"model {s} px off, each its own way")
        for k in (.5, .75, 1.25, 1.5): sc(fix(T * k), f"strength x {k}")
        for k in (.6, 1.6): sc(fix(f(wf=k)), f"softness x {k}")
        sc(fix(f(40, 0)), "control: 40 px beside"); return dict(tag=tag, i=i, out=out, n=int(hit.sum()))
    except Exception as e: return "error " + repr(e)[:80]
if __name__ == "__main__":
    from multiprocessing import Pool; from collections import Counter, defaultdict; d = dat(); J = jobs(d); by = defaultdict(list); [by[t[:2]].append((t, b)) for t, _, b, _ in J]; g = np.random.default_rng(3); n = int(sys.argv[1]); T = [(*by[p][k], 1000 * a + int(k)) for a, p in enumerate(sorted(by)) for k in g.permutation(len(by[p]))[:n]]
    with Pool(8, _init, (d,)) as p: D = p.map(one, T, chunksize=2)
    print(METH, Counter(x if isinstance(x, str) else "used" for x in D)); D = [x for x in D if not isinstance(x, str)]; np.save(O + f"planted_{METH}.npy", np.array(D, object), allow_pickle=True); P = np.array([x["tag"][:2] for x in D]); pe = np.unique(P); print("people", len(pe), "frames", len(D)); M = {}
    for k in D[0]["out"]:
        A = np.array([x["out"][k] for x in D]); m = np.array([np.nanmean(A[P == q], 0) for q in pe]); M[k] = m; print("%-34s error at shadowed edge %.2f px | points missing %.2f | bias %+.2f | better than nothing done in %d of %d people" % (k, *m.mean(0), (m[:, 0] < M["shadow, nothing done"][:, 0]).sum() if "shadow, nothing done" in M else 0, len(pe)))
    print("PLANTEDDONE")
