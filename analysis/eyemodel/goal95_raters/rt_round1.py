"""Round k >= 1: real held-out clips with the model's answers, decoys, misses and known-truth items (PREREG sections 2-4).
usage: rt_round1.py <round name> <answers.json> <frames.json> [--pilot] [--kit D:/neutral/path/]
answers.json: {"model": name, "model_sha256": hash of the frozen model, "coords": "picture px = full px - 235, x right, y down",
 "trained_frames": [[g0, g1], ...]  every frame any fit or tuning step has used,
 "frames": {"<g>": {"domain": [[x, y], ...]}}  polygon inside which the model claims to be complete (needed for misses and decoys),
 "answers": [{"id": str, "frame": g, "polyline": [[x, y], ...], "label": "lash" | "shadow" | "undetermined", "confidence": 0-1}, ...]}"""
import sys, json, numpy as np
from rt_common import *
import rt_frames as FR, rt_items as I, rt_kit as K
PER = dict(lash=14, shadow=8, miss=8, undetermined=4, shifted=4, foreign=4); FORMS, PERF, REP = 4, 5, 6
SAN = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/SANITY/sanity_features.json"
def region(P): x = P[:, 0].mean(); return "temporal" if x < 316 else "nasal" if x > 816 else "central"
def sanity_cols():
    out = []
    for f in json.load(open(SAN, encoding="utf-8-sig"))["features"]:
        for k, v in f.items():
            if k.startswith("polyline"): v = np.array(v); out.append((v[:, 0].min() - 40, v[:, 0].max() + 40, v[:, 1].min() - 150, v[:, 1].max() + 150))
    return out
def ridges(im, dom, minlen=38, pct=88):
    """plain dark-ridge lines (Hessian at 2 and 3 px), traced both ways from the strongest pixels; knows no model"""
    g = im.astype(np.float32); R = np.zeros_like(g); A = np.zeros_like(g)
    for s in (2.0, 3.0):
        b = cv2.GaussianBlur(g, (0, 0), s); xx, yy, xy = (cv2.Sobel(b, cv2.CV_32F, *o, ksize=3) for o in ((2, 0), (0, 2), (1, 1))); d = np.sqrt((xx - yy)**2 / 4 + xy**2); l = ((xx + yy) / 2 + d) * s * s; a = .5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2; m = l > R; R[m] = l[m]; A[m] = a[m]
    m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [np.round(dom).astype(np.int32)], 1); R[m == 0] = 0; th_ = cv2.morphologyEx(im, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))); bright = cv2.dilate(((im > 215) | (th_ > 22)).astype(np.uint8), np.ones((11, 11), np.uint8)); R[bright > 0] = 0; th = np.percentile(R[(m > 0) & (bright == 0)], pct); used = np.zeros(g.shape, np.uint8); out = []
    ys, xs = np.where(R > max(th, 1e-3)); o = np.argsort(-R[ys, xs])
    for y, x in zip(ys[o][:20000 if pct > 80 else 90000:3], xs[o][:20000 if pct > 80 else 90000:3]):
        if used[y, x]: continue
        arms = []
        for sg in (0, np.pi):
            p = np.array([x, y], float); a = A[y, x] + sg; L = []
            for _ in range(130):
                n = np.array([-np.sin(a), np.cos(a)]); c = [p + k * n for k in (-1, 0, 1)]; v = [R[int(round(q[1])), int(round(q[0]))] if 1 < q[0] < W - 2 and 1 < q[1] < H - 2 else 0 for q in c]; j = int(np.argmax(v))
                if v[j] < .5 * th or used[int(round(c[j][1])), int(round(c[j][0]))]: break
                p = c[j]; L.append(p); b = A[int(round(p[1])), int(round(p[0]))]; b += np.pi * np.round((a - b) / np.pi)
                if abs(b - a) > .6: break
                a = .5 * a + .5 * b; p = p + [np.cos(a), np.sin(a)]
            arms.append(L)
        P = np.array(arms[1][::-1] + arms[0][1:]) if len(arms[1]) + len(arms[0]) > 3 else np.zeros((0, 2))
        if len(P) > 5: cv2.polylines(used, [np.round(P).astype(np.int32)], False, 1, 9)
        if len(P) >= minlen and dark(im, P): out.append(P)
    return out
def dark(im, P):
    """every third of the line is darker than BOTH flanks"""
    c = [line_contrast(im, h) for h in np.array_split(smooth(P), 3)]; return min(c) >= 1.5 and np.median(c) >= 2.5
def glare(im, P): q = np.round(resample(P)).astype(int); return (cv2.dilate(im, np.ones((7, 7), np.uint8))[q[:, 1], q[:, 0]] > 215).mean() > .05
def main(name, ans, frames, pilot=False, kit=None):
    M = json.load(open(ans)); FL = json.load(open(frames)); st = {f["frame"]: f["state"] for f in FL["frames"]}; rng = np.random.default_rng(20261225 + sum(map(ord, name))); forms, per, perf, rep = (1, {k: 2 for k in PER}, 1, 2) if pilot else (FORMS, PER, PERF, REP)
    for a, b in M["trained_frames"]:
        bad = [g for g in st if a - 60 - FR.HALF <= g <= b + 60 + FR.HALF]
        if bad: raise SystemExit(f"test frames {bad} lie within 60 frames of training frames {a}-{b}: refused")
    if any(banned(g) for g in st): raise SystemExit("a test frame lies in a banned range")
    miss = [g for g in st if str(g) not in M["frames"]]; print("test frames without model answers (reported):", miss)
    V = FR.clips(list(st)); cur = {g: [] for g in st}; lab = {g: [] for g in st}; dom = {g: np.array(M["frames"][str(g)]["domain"], float) for g in st if g not in miss}; san = sanity_cols()
    for q in M["answers"]:
        if q["frame"] in cur and len(q["polyline"]) > 1: cur[q["frame"]].append(np.array(q["polyline"], float)); lab[q["frame"]].append(q)
    near_san = lambda P: any(((P[:, 0] > a) & (P[:, 0] < b) & (P[:, 1] > c) & (P[:, 1] < d)).mean() > .3 for a, b, c, d in san)
    indom = lambda P, g: all(cv2.pointPolygonTest(np.round(dom[g]).astype(np.int32)[:, None], (float(x), float(y)), False) >= 0 for x, y in P[::8])
    pool = {k: [] for k in per}; cnt = {}
    for g in dom:
        im = V[g]
        for P, q in zip(cur[g], lab[g]):
            if length(P) >= 38: pool[q["label"]].append((g, P, q))
        rd = [P for P in ridges(im, dom[g]) if not near_san(P)]; un = [P for P in rd if near_share(P, cur[g], 7, 35) <= .15]; cnt[g] = (len(rd), len(un)); pool["miss"] += [(g, P, {}) for P in un]
    items, taken = [], []; rej = {}; perframe = {}
    def add(g, P, cls, meta, cap):
        why = None; c = P.mean(0); t = tang(P).mean(0)
        if not I.inside(P): why = "edge"
        elif near_san(P): why = "sanity"
        elif perframe.get(g, 0) >= cap: why = "frame full"
        elif any(st[h] == st[g] and np.linalg.norm(c - d) < 20 and abs(t @ u) > .94 for h, d, u in taken): why = "same place taken"
        else:
            it = I.finish([V[g + d] for d in range(-FR.HALF, FR.HALF + 1)], FR.HALF, P, clip=f"g{g}", frame=int(g), state=st[g], region=region(P), contrast=round(line_contrast(V[g], P), 1), known=False, **meta)
            if it is None: why = "not trackable"
        if why: rej[(cls, why)] = rej.get((cls, why), 0) + 1; return False
        it["cls"] = cls; items.append(it); taken.append((g, c, t)); perframe[g] = perframe.get(g, 0) + 1; return True
    for cls in ("shadow", "undetermined", "miss", "lash"):
        J = pool[cls]; need = per[cls] * forms
        if not J: print("NO", cls, "in the answers"); continue
        W_ = [smooth(window(P, rng.uniform(38, 110), rng)) for _, P, _ in J]
        if cls == "miss": k = [dark(V[g], w) for (g, _, _), w in zip(J, W_)]; J = [j for j, o in zip(J, k) if o]; W_ = [w for w, o in zip(W_, k) if o]
        c = np.array([line_contrast(V[g], w) for (g, _, _), w in zip(J, W_)]); q = np.digitize(c, np.quantile(c, [1 / 3, 2 / 3])); S = {}
        for i, (g, _, _) in enumerate(J): S.setdefault((region(W_[i]), st[g], int(q[i])), []).append(i)
        S = {k: list(rng.permutation(v)) for k, v in S.items()}; size = {k: len(v) for k, v in S.items()}; n = 0
        while n < need and any(S.values()):
            for k in [list(S)[i] for i in rng.permutation(len(S))]:
                while S[k] and n < need:
                    i = S[k].pop(); g, _, a = J[i]
                    if add(g, W_[i], cls, dict(source=str(a.get("id", "ridge")), model_confidence=a.get("confidence"), stratum="|".join(map(str, k)), stratum_size=size[k]), 8): n += 1; break
        print(cls, "wanted", need, "got", n, "of", len(J))
    L = pool["lash"]
    for kind in ("shifted", "foreign"):
        n = 0
        for _ in range(20000):
            if n == per[kind] * forms or not L: break
            _, P, a = L[rng.integers(len(L))]; g = int(rng.choice(list(dom))); P = smooth(window(P, rng.uniform(38, 110), rng)); r0 = region(P)
            if kind == "shifted": g = _; P = move(P, rng.choice([-1, 1]) * rng.uniform(25, 90), rng.uniform(-30, 30), rng.choice([-1, 1]) * rng.uniform(20, 60))
            else: P = move(P, *(np.array([rng.uniform(dom[g][:, 0].min(), dom[g][:, 0].max()), rng.uniform(dom[g][:, 1].min(), dom[g][:, 1].max())]) - P.mean(0)))
            if not I.inside(P) or not indom(P, g) or near_share(P, cur[g], 6, 30) > .15 or glare(V[g], P) or (kind == "foreign" and region(P) == r0): continue
            n += add(g, P, "decoy", dict(kind=kind, source=str(a["id"])), 8)
        print("decoy", kind, "wanted", per[kind] * forms, "got", n)
    print("refused:", {f"{a}/{b}": v for (a, b), v in rej.items()})
    import rt_plant as PL; k = forms; kn, left = PL.known({("lash", ""): 4 * k, ("nothing", "along"): 2 * k, ("nothing", "across"): 2 * k}, 800000 + 1000 * sum(map(ord, name)))
    for it in kn: it.pop("bin")
    for it in kn: it["cls"] = "known_" + it["cls"]
    items = I.deal(items + kn, forms, rng); ex = {it["cls"]: it for it in I.known({("lash", 1): 1, ("shadow", 1): 1, ("surface", 1): 1, ("nothing", "shifted"): 1}, 700000, per_clip=1)}
    K.build(name, items, forms, perf, rep, ex, 20261225, dict(note="real held-out clips + known items", answers_sha256=K.sha(ans), frames_sha256=K.sha(frames), model=M["model"], model_sha256=M.get("model_sha256"), frames_without_answers=miss, ridge_counts={str(g): v for g, v in cnt.items()}, refused={f"{a}/{b}": v for (a, b), v in rej.items()}), kit=kit)
if __name__ == "__main__": main(*sys.argv[1:4], pilot="--pilot" in sys.argv, kit=sys.argv[sys.argv.index("--kit") + 1] if "--kit" in sys.argv else None)
