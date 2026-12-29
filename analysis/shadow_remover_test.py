"""exam of shadow_remover.py; every person only judged by the network that never saw them; edge = the GUI's own shadow-proof edge.
1 planted: shadows of edge_correct_planted.py (another generator than in training) on open frames: error at the shadowed edge with nothing done / exact / network.  2 shape: pupils bent by a known odd shape, no shadow and with shadow: is the shape kept (slope 1 = kept, 0 = rounded)?
3 real: covered frames against the open frames just before / after (as in edge_reliability.py): error near the lid before / after; control = the network's layer mirrored left-right.   usage: planted N | real [every]"""
import os, sys, numpy as np; os.environ["BOUNDARY"] = "shadow-proof"; ME = os.path.abspath(__file__); HERE = os.path.dirname(ME); sys.path.insert(0, HERE)
_a = sys.argv; sys.argv = [_a[0]]; from edge_correct_planted import *; sys.argv = _a; import edge_correct_planted as E_; import shadow_remover as R_
TMP = "D:/Komisaruk_Lab/Iris Study/_cache_remover/"; os.makedirs(TMP, exist_ok=True); S = R_.S; h_ = S // 2
def cut(im, c): x, y = (int(round(v)) - h_ for v in c); return np.pad(im, h_, mode="edge")[y + h_:y + h_ + S, x + h_:x + h_ + S], (x, y)
def full(T, xy, shape):       # layer of the crop put back in the picture, faded out at the crop border
    w = np.clip(np.minimum(np.arange(S), np.arange(S)[::-1]) / 40., 0, 1); T = T * w[None] * w[:, None]; o = np.zeros((shape[0] + 2 * S, shape[1] + 2 * S), np.float32); x, y = xy; o[y + S:y + 2 * S, x + S:x + 2 * S] = T; return o[S:S + shape[0], S:S + shape[1]]
def load():
    sys.path.insert(0, os.path.join(HERE, "eyemodel", "montecarlo_v2")); import mc2_gpu; mc2_gpu.acquire("exam of the shadow remover"); import torch; N = {}
    for f in "AB": n = R_.net_().cuda(); n.load_state_dict(torch.load(R_.O + f"remover_{f}.pt", map_location="cuda", weights_only=True)); N[f] = n.eval()
    @torch.no_grad()
    def go(p, person):        # crops u8 -> layer full size; the network NOT trained on this person
        n = N["B" if person in R_.FOLD["A"] else "A"]; x = R_.prep(torch.nn.functional.avg_pool2d(torch.from_numpy(np.stack(p)).cuda().float()[:, None], 2))
        with torch.autocast("cuda", torch.float16): t = n(x)
        return torch.nn.functional.interpolate(t.float(), scale_factor=2, mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    return go, mc2_gpu
def warp(im, c, R, r, amp=.03):
    yy, xx = np.mgrid[:im.shape[0], :im.shape[1]].astype(np.float32); x, y = xx - c[0], yy - c[1]; q = np.hypot(x, y); t = np.arctan2(y, x); f = sum(amp / k ** .7 * r.normal() * np.cos(k * t + r.uniform(0, 6.283)) for k in (2, 3, 4, 5)); s = 1 - f * np.exp(-((q - R) / (.5 * R)) ** 2); return cv2.remap(im, (c[0] + x * s).astype(np.float32), (c[1] + y * s).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def P1(j):
    tag, i, sd = j; cv2.setNumThreads(1); r = np.random.default_rng(sd)
    if tag not in E_._S: E_._S[tag] = np.load(E_._S["DAT"] + ("cover_BNL.npy" if tag == "BNL" else f"local_cache_{tag}.npy"), mmap_mode="r")
    im = np.asarray(E_._S[tag][i]).copy(); im[:, np.percentile(im, 90, 0) < 6] = 90
    try:
        a = edge(im)
        if a is None: return None
        import iris_inspect_qt as Q; p, gap = E_._prof(a, Q.lid_eval)
        if (gap < 25).any() or (~a["miss"]).mean() < .85: return None
        c = np.array([a["cx"], a["cy"]]); v0 = radii(a, c); R = float(np.nanmedian(v0)); pe = ((float(c[0]), float(c[1])), (2 * R, 2 * R), 0.); b = warp(im, c, R, r); ab = edge(b, pe)
        if ab is None: return None
        vb = radii(ab, c); T = shade(im.shape, c, R, r)(); th = np.radians(np.arange(360) + .5); hit = lambda v: (E_._at(T, c[0] + np.nan_to_num(v, nan=R) * np.cos(th), c[1] + np.nan_to_num(v, nan=R) * np.sin(th)) > .05) & np.isfinite(v); blk = float(np.percentile(im, .5)); sh = lambda I: loss(blk + (I - blk) * np.exp(-T), r)
        if hit(v0).sum() < 20: return None
        return dict(tag=tag, i=i, c=c, pe=pe, v0=v0, vb=vb, hit=hit(v0), hb=hit(vb), blk=blk, T=T.astype(np.float16), I=[loss(im.astype(float), r), sh(im.astype(float)), loss(b.astype(float), r), sh(b.astype(float))])
    except Exception as e: return None
def P2(a):
    d, L = a; cv2.setNumThreads(1); f = lambda J, T: np.clip(d["blk"] + (J - d["blk"]) * np.exp(T), 0, 255).round().astype(np.uint8); o = {}
    def m(n, I, v, hit): b = edge(I, d["pe"]); w = radii(b, d["c"]) if b else np.full(360, np.nan); o[n] = (np.nanmean(np.abs(w - v)[hit]), np.nanmean((w - v)[hit]), w)
    I = d["I"]; m("floor", I[0], d["v0"], d["hit"]); m("nothing", I[1], d["v0"], d["hit"]); m("exact", f(I[1], d["T"].astype(np.float32)), d["v0"], d["hit"]); m("network", f(I[1], L[1]), d["v0"], d["hit"]); m("mirrored", f(I[1], L[4]), d["v0"], d["hit"]); m("network, no shadow there", f(I[0], L[0]), d["v0"], np.isfinite(d["v0"]))
    m("bent, floor", I[2], d["vb"], np.isfinite(d["vb"])); m("bent, network", f(I[2], L[2]), d["vb"], np.isfinite(d["vb"])); m("bent + shadow, nothing", I[3], d["vb"], d["hb"]); m("bent + shadow, network", f(I[3], L[3]), d["vb"], d["hb"]); return d["tag"], o, d["v0"], d["vb"]
def fixed(j):       # moment() on corrected pictures: _run reads the picture through E_._S, so a small stand-in stack is given
    m, files = j; tag = m["tag"]; z = np.load(files); out = {}
    for k in ("nothing", "network", "mirrored"):
        st = {int(i): im for i, im in zip(z["i"], z[k])}
        class A:
            def __getitem__(s, i): return st[int(i)]
        E_._S[tag] = A(); r = E_.moment((tag, *(int(i) for i in z["i"]))); out[k] = r if isinstance(r, str) else (r["P"] if "P" in r else None, r["e"], r["gap"], r["floor"])
    E_._S.pop(tag, None); return tag, out
if __name__ == "__main__":
    from multiprocessing import Pool; from collections import Counter, defaultdict; d = dat(); go, gp = load()
    if sys.argv[1] == "planted":
        J = jobs(d); by = defaultdict(list); [by[t[:2]].append((t, b)) for t, _, b, _ in J]; g = np.random.default_rng(11); n = int(sys.argv[2]); T_ = [(*by[p][k], 7000 * a + int(k)) for a, p in enumerate(sorted(by)) for k in g.permutation(len(by[p]))[:n]]
        with Pool(5, E_._init, (d,)) as p:
            D = [x for x in p.imap_unordered(P1, T_, chunksize=2) if x]; print("frames", len(D), Counter(x["tag"][:2] for x in D), flush=True); W = []
            for x in D:
                c = [cut(I, x["c"]) for I in x["I"]]; L = go([q for q, _ in c], x["tag"][:2]); F = [full(l, xy, x["T"].shape) for l, (_, xy) in zip(L, c)]; F.append(full(L[1][:, ::-1].copy(), c[1][1], x["T"].shape)); W.append((x, F))
            gp.release(); R = list(p.imap_unordered(P2, W, chunksize=1))
        w = np.array([t[:2] for t, *_ in R]); pe = np.unique(w); np.save(R_.O + "remover_planted.npy", np.array(R, object), allow_pickle=True)
        for k in R[0][1]: v = np.array([[*o[k][:2]] for _, o, *_ in R]); print("%-28s error %.2f px, shift %+.2f | by person %s" % (k, *np.mean([np.nanmean(v[w == q], 0) for q in pe], 0), " ".join("%s %.2f" % (q, np.nanmean(v[w == q, 0])) for q in pe)))
        for k in ("bent, floor", "bent, network", "bent + shadow, network"):
            s = []
            for _, o, v0, vb in R: a = vb - v0; b = o[k][2] - v0; ok = np.isfinite(a + b); a = a[ok] - a[ok].mean(); b = b[ok] - b[ok].mean(); s.append((a @ b) / (a @ a))
            print("SHAPE KEPT, %-24s slope %.3f (1 = kept, 0 = made round)" % (k, np.mean([np.mean(np.array(s)[w == q]) for q in pe])))
    else:
        D = list(np.load(R_.O + "points.npy", allow_pickle=True)); ev = int(sys.argv[2]) if len(sys.argv) > 2 else 1; D = D[::ev]; Jm = {(t, f): (f, b, c) for t, f, b, c in jobs(d)}; C = {}; W = []
        for q, m in enumerate(D):
            t = m["tag"]
            if t not in C: C[t] = np.load(d + ("cover_BNL.npy" if t == "BNL" else f"local_cache_{t}.npy"), mmap_mode="r")
            I = [int(i) for i in Jm[t, m["f"]]]; ims = [np.asarray(C[t][i]).copy() for i in I]
            for im in ims: im[:, np.percentile(im, 90, 0) < 6] = 90
            c = [cut(im, m["c"]) for im in ims]; L = go([a for a, _ in c], t[:2]); z = {"i": I, "nothing": np.stack(ims)}
            for k, fl in (("network", 1), ("mirrored", -1)): z[k] = np.stack([np.clip((b := np.percentile(im, .5)) + (im - b) * np.exp(full(l[:, ::fl].copy(), xy, im.shape)), 0, 255).round().astype(np.uint8) for im, l, (_, xy) in zip(ims, L, c)])
            fn = TMP + f"{q}.npz"; np.savez(fn, **z); W.append(({"tag": t}, fn))
        gp.release(); print("pictures corrected", len(W), flush=True)
        with Pool(8, E_._init, (d,)) as p: R = list(p.imap_unordered(fixed, W, chunksize=2))
        np.save(R_.O + "remover_real.npy", np.array(R, object), allow_pickle=True); print({k: Counter(o[k] if isinstance(o[k], str) else "used" for _, o in R).most_common(4) for k in ("nothing", "network", "mirrored")}); ok = [(t, o) for t, o in R if not any(isinstance(v, str) for v in o.values())]; w = np.array([t[:2] for t, _ in ok]); pe = np.unique(w); base = None; print("moments used in all three", len(ok))
        for k in ("nothing", "network", "mirrored"):
            v = np.array([[np.abs(e[g < 70]).mean(), np.median(np.abs(e[g < 70])), e[g < 70].mean(), np.abs(e[g < 25]).mean() if (g < 25).any() else np.nan, fl] if (g < 70).any() else [np.nan] * 5 for _, e, g, fl in (o[k] for _, o in ok)]); a = np.array([np.nanmean(v[w == q], 0) for q in pe]); base = a if base is None else base; print("REAL %-10s near lid: mean %.2f, median %.2f, shift %+.2f px | closer than 25 px to the lid %.2f | open against open %.2f | better in %d of %d people" % (k, *np.nanmean(a, 0), (a[:, 0] < base[:, 0]).sum(), len(pe)), " ".join("%s %.2f" % (q, x) for q, x in zip(pe, a[:, 0])))
        import shutil; [os.remove(f) for _, f in W]
    print("REMOVERTESTDONE")
