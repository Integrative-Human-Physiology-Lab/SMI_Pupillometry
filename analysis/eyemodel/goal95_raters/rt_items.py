"""Known-truth items from rt_synth: lash / shadow / surface / nothing (decoys: shifted-rotated, foreign) / near (a line beside a hair).
The line of a true item is the true projected curve; every third of it must be visibly darker than both flanks in the frame itself. A
'nothing' line lies off every curve and edge of the scene AND shows no darker line in the frame."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from rt_common import *
import rt_synth as SY
BINS = ((2.5, 5), (5, 10), (10, 60))                             # darkness against both flanks in the frame, grey
def finish(F, a, P, **meta):
    tr = track(F, a, P); ids = pick_strip(tr, a); return None if ids is None else dict(a=a, tr=tr, ids=ids, F={i: F[i] for i in ids}, meta=meta)
def inside(P): return P[:, 0].min() > 60 and P[:, 0].max() < W - 60 and P[:, 1].min() > 45 and P[:, 1].max() < H - 45
def clip_items(args):
    """all items wanted from one clip: want = [(cls, contrast bin)]"""
    seed, want = args; c = SY.clip(seed); rng = np.random.default_rng(seed + 10**6); C = c["C"][c["a"]]; F, a, J = c["F"], c["a"], c["J"]; out = []; edges = [c["edge"]["margin"], c["edge"]["lower"]]
    good = lambda k: k["P"][np.isfinite(k["P"]).all(1)]; curves = [good(k) for k in C if np.isfinite(k["P"]).all(1).sum() > 5]; lashes = [good(k) for k in C if k["cls"] == "lash"]
    def true(cls, b):
        pool = [k for k in C if k["cls"] == cls]
        for t in rng.permutation(len(pool))[:45]:
            k = pool[t]; Q = good(k)
            if len(Q) < 10 or (cls == "shadow" and k["s"][np.isfinite(k["s"])].min() > 9): continue
            D = without(k) - J; D = cv2.GaussianBlur(D.astype(np.float32), (0, 0), .8); R = resample(Q, 1.0); v = cv2.remap(D, R[:, 0].astype(np.float32)[None], R[:, 1].astype(np.float32)[None], 1)[0]
            ok = v > 2.5; best = (0, 0); i = 0
            while i < len(ok):
                j = i
                while j < len(ok) and ok[j]: j += 1
                if j - i > best[1] - best[0]: best = (i, j)
                i = j + 1
            if best[1] - best[0] < 38: continue
            P = smooth(window(R[best[0]:best[1]], rng.uniform(38, 110), rng)); sg = float(np.median(np.interp(np.linspace(0, 1, 50), np.linspace(0, 1, np.isfinite(k["s"]).sum()), k["s"][np.isfinite(k["s"])])))
            q = np.array([line_contrast(F[a], h, max(9, 2.4 * sg)) for h in np.array_split(P, 3)]); m = float(np.median(q))         # what is really visible in the frame: darker than both flanks
            if q.min() < 1.5 or near_share(P, [good(x) for x in C if x["id"] != k["id"] and len(good(x)) > 5], 5, 30) > .25: continue
            if not (BINS[b][0] <= m < BINS[b][1]) or not inside(P): continue
            if cls != "lash" and near_share(P, lashes, 6, 30) > .15: continue                 # the marked thing must not be covered by a hair
            if cls == "surface" and near_share(P, [good(x) for x in C if x["cls"] == "shadow" and len(good(x)) > 5], 6, 30) > .15: continue
            return P, dict(kind=k["kind"], contrast=round(m, 1), source=k["id"])
        return None
    def without(k):
        """the picture without this one thing (exact where no hair covers it: covered lines are not used)"""
        T = np.exp(-SY.splat([(k["P"], k["w"], k["s"], k["tau"])]))
        if cls == "lash": return 26 + (J - 26) / np.maximum(T, .05)
        return J / np.maximum(T if cls == "surface" else 1 - c["pw"][k["led"]] * (1 - T), .05)
    def nothing(kind):
        for _ in range(120):
            Q = curves[rng.integers(len(curves))]
            if length(Q) < 40: continue
            P = smooth(window(Q, rng.uniform(38, 110), rng))
            if kind == "shifted": P = move(P, rng.choice([-1, 1]) * rng.uniform(15, 80), rng.uniform(-40, 40), rng.choice([-1, 1]) * rng.uniform(20, 60))
            else: P = move(P, *(np.array([rng.uniform(150, W - 150), rng.uniform(200, 900)]) - P.mean(0)))
            band = min(np.abs(np.interp(P[:, 0], e[:, 0], e[:, 1]) - P[:, 1]).min() for e in edges)
            if inside(P) and band < 260 and near_share(P, curves + edges, 7, 35) <= .10 and line_contrast(F[a], P) < 1.5: return P, dict(kind=kind, contrast=round(line_contrast(F[a], P), 1), source="")
        return None
    def near():
        for t in rng.permutation(len(lashes))[:25]:
            if length(lashes[t]) < 45: continue
            P = smooth(window(lashes[t], rng.uniform(38, 100), rng)); T = tang(P).mean(0); P = move(P, *(np.array([-T[1], T[0]]) * rng.choice([-1, 1]) * rng.uniform(9, 13)))
            if inside(P) and near_share(P, curves + edges, 4, 35) <= .10 and line_contrast(F[a], P) < 1.5: return P, dict(kind="beside", contrast=round(line_contrast(F[a], P), 1), source="")
        return None
    for cls, b in want:
        r = near() if cls == "near" else nothing(b) if cls == "nothing" else true(cls, b)
        if r is None: continue
        if any(np.linalg.norm(r[0].mean(0) - o["tr"][a].mean(0)) < 60 for o in out): continue
        it = finish(F, a, r[0], state=c["state"], clip=f"y{seed}", known=True, **r[1])
        if it: it["cls"] = cls; it["bin"] = b; out.append(it)
    return out
def known(quota, seed0, per_clip=3, workers=2, chunk=8):
    """quota: {(cls, bin or kind): n}. Clips are drawn in seed order until every quota is full; at most per_clip items per clip."""
    left = dict(quota); out = []; seed = seed0; tries = 0
    with ProcessPoolExecutor(workers) as ex:
        while sum(left.values()) and tries < 400:
            rng = np.random.default_rng(seed); js = []
            for q in range(chunk):
                ks = [k for k in left if left[k] > 0]; js.append((seed + q, [ks[i] for i in rng.permutation(len(ks))])); 
            seed += chunk; tries += chunk
            for R in ex.map(clip_items, js):
                n = 0
                for it in R:
                    k = (it["cls"], it["bin"])
                    if n < per_clip and left[k] > 0: left[k] -= 1; n += 1; it.pop("bin"); out.append(it)
            print("clips", tries, "still missing", {str(k): v for k, v in left.items() if v}, flush=True)
    assert not sum(left.values()), "quota not reached"; return out
def deal(items, forms, rng, cls_key=lambda it: (it["cls"], it["meta"].get("kind"), it["meta"]["contrast"])):
    """forms balanced by class, kind and contrast: sorted, then dealt in shuffled blocks"""
    items = sorted(items, key=lambda it: tuple(map(str, cls_key(it)[:1])) + (cls_key(it)[2],))
    for i in range(0, len(items), forms):
        for it, f in zip(items[i:i + forms], rng.permutation(forms)): it["form"] = int(f)
    for i, it in enumerate(items): it["uid"] = f"u{i:03d}"
    return items
