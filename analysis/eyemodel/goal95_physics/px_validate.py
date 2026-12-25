"""Validation of the line classifier BEFORE any real use: features of px_lines on synthetic scenes (px_synth); softmax classifier fitted on
TRAIN scenes, confusion matrix on TEST scenes; label only if the posterior >= 0.9, else UNDETERMINED. Also against the amount of lid motion."""
from px_synth import *
import json, pickle
FE = ("m_ls", "m_0s", "m_0l", "m_w", "width", "depth", "root", "texture", "sparkle", "pair_x"); CL = ("lash", "shadow", "still")
def lab(k): return dict(lash_up="lash", lash_lo="still", surface="still", shadow_up="shadow", shadow_lo="still")[k]
def frames_of(S): return [dict(R=Rm(p), t=np.array([p[2], p[3], 0.0])) for p in S["poses"]]
def prep(im):
    im = [cv2.GaussianBlur(f.astype(np.float32), (0, 0), .7) for f in im]; L = [np.log(np.clip(f - 14, 3, None)) / .45 for f in im]; return im, [a - cv2.GaussianBlur(a, (0, 0), 9) for a in L]
def still_map(im, hp):
    m = np.median(hp, 0).astype(np.float32); f = lambda a: (cv2.GaussianBlur(a, (0, 0), .8) - cv2.GaussianBlur(a, (0, 0), 3)).astype(np.float32); th = lambda a: cv2.morphologyEx(a.astype(np.float32), cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)); return dict(hp=f(m), hpf=[f(a) for a in hp]), dict(map=np.percentile([th(a) for a in im], 80, axis=0).astype(np.float32), obs=[th(a) for a in im])
def clipq(q, S, m=8): k = (q[:, 0] > S["x0"] + m) & (q[:, 0] < S["x0"] + S["w"] - m) & (q[:, 1] > S["y0"] + m) & (q[:, 1] < S["y0"] + S["h"] - m); return k
def resample(q, n=13): s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1), s[-1]
def features(S, sel=None, jitter=0.8, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(S["im"])) if sel is None else sel; F = [frames_of(S)[i] for i in idx]; im, hp = prep([S["im"][i] for i in idx]); tex, sp = still_map(im, hp); tr = (np.arange(len(idx)) // 6) % 2 == 0; out = []
    for l in S["lines"]:
        k = clipq(l["q"], S); q = l["q"][k]
        if len(q) < 5: continue
        q, L = resample(q[np.argsort(q[:, 1])] if q[-1, 1] < q[0, 1] and False else (q if q[0, 1] <= q[-1, 1] else q[::-1]))
        if L < 40: continue
        q = q + cv2.GaussianBlur(rng.standard_normal((len(q), 2)), (0, 0), sigmaX=.01, sigmaY=2.5) * jitter * 2; e = evidence(q, F, hp, im, S["x0"], S["y0"], tr, S["margin"], tex, sp); e.update(kind=l["kind"], len=L); out.append(e)
    return out
def vec(e): v = np.array([np.nan if e.get(k) is None else e.get(k, np.nan) for k in FE], float); v[6] = np.sqrt(max(v[6], 0)); return v
class Soft:
    def __init__(s, X, y, l2=2e-2, it=3000):
        s.med = np.nanmedian(X, 0); s.sd = np.nanstd(X, 0) + 1e-6; Z = TT(s.z(X)); t = torch.as_tensor(y); cw = TT(1.0 / np.maximum(np.bincount(y, minlength=len(CL)), 1)); 
        with torch.enable_grad():
            s.W = torch.zeros(Z.shape[1], len(CL), requires_grad=True); op = torch.optim.Adam([s.W], lr=.02)
            for _ in range(it): op.zero_grad(); l = torch.nn.functional.cross_entropy(Z @ s.W, t, weight=cw) + l2 * (s.W[:-1] ** 2).sum(); l.backward(); op.step()
        s.W = s.W.detach()
    def z(s, X): m = ~np.isfinite(X); A = np.clip((np.where(m, s.med, X) - s.med) / s.sd, -4, 4); q = np.clip(A, -2, 2) ** 2; return np.concatenate([A, q, np.ones((len(X), 1))], 1)
    def p(s, X): return torch.softmax(TT(s.z(X)) @ s.W, 1).numpy()
def table(P, kinds, th=.9):
    j = P.argmax(1); c = P.max(1) >= th; print("   true \\ said     lash shadow still  undetermined   n"); 
    for k in ("lash_up", "shadow_up", "lash_lo", "surface", "shadow_lo"):
        m = kinds == k; n = m.sum()
        if n: print("   %-12s " % k, "  ".join("%4.0f%%" % (100 * ((j == a) & c & m).sum() / n) for a in range(3)), "   %4.0f%%" % (100 * (~c & m).sum() / n), "   %d" % n)
    y = np.array([CL.index(lab(k)) for k in kinds]); d = c; print("   decided %.0f%%, right among decided %.1f%%; said shadow -> true shadow %.0f%%; said lash -> true lash %.0f%%" % (100 * d.mean(), 100 * (j == y)[d].mean(), *[100 * (y == a)[d & (j == a)].mean() if (d & (j == a)).any() else float("nan") for a in (1, 0)]))
if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2]); fn = DAT + "synth_feat_%d.pkl"
    for s in range(a, b):
        if os.path.exists(fn % s): continue
        S = scene(s, density=3 + (s % 4) * 1.5); f = features(S, seed=s); pickle.dump(dict(f=f, sway=S["sway"], share=S["share"]), open(fn % s, "wb"))
        if s % 4 == 0: pickle.dump(S, open(DAT + f"synth_scene_{s}.pkl", "wb"))
        print("scene", s, len(f), flush=True)
