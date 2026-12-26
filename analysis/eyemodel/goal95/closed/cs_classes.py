"""Splits the unexplained fine structure of a model on the held-out train frames by pixel class (CPU). For each class: area, share of the unexplained energy above camera noise,
and the score if the class were predicted as well as the neighbour frames (+-1, affine) do. usage: cs_classes.py MODEL [BOUND2TAG] [row]"""
import os, sys; os.environ["CL_CPU"] = "1"; os.environ.setdefault("DEV", "1")
from cs_core import *
TAG = sys.argv[1]; B2 = sys.argv[2] if len(sys.argv) > 2 else None; ROW = sys.argv[3] if len(sys.argv) > 3 else "std"
zp = np.load(OUT95 + f"gapsplit_{TAG}_pred.npz"); zb = np.load(OUT95 + f"bound2_{B2}_pred.npz") if B2 else None; za = np.load(OUT95 + "frames_all.npz"); ax = {int(g): i for i, g in enumerate(za["g"])}; aI = za["I"]
def aff(s, d, m):
    M = np.eye(2, 3, dtype=np.float32)
    try: _, M = cv2.findTransformECC(cv2.GaussianBlur(d, (0, 0), 1.5), cv2.GaussianBlur(s, (0, 0), 1.5), M, cv2.MOTION_AFFINE, (3, 200, 1e-6), m.astype(np.uint8), 5)
    except cv2.error: pass
    return cv2.warpAffine(s, M, (d.shape[1], d.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
def hp(x, m): w = m.astype(np.float32); return (x - cv2.GaussianBlur(x * w, (0, 0), 6) / np.maximum(cv2.GaussianBlur(w, (0, 0), 6), 1e-3))
def ridge(x, s=2.0):
    g = cv2.GaussianBlur(x, (0, 0), s); a, b, c = cv2.Sobel(g, -1, 2, 0, ksize=3) / 4, cv2.Sobel(g, -1, 0, 2, ksize=3) / 4, cv2.Sobel(g, -1, 1, 1, ksize=3) / 4; return s * s * ((a + b) / 2 + np.sqrt(((a - b) / 2) ** 2 + c ** 2))
out = {}; ALLR = []
for g in HE:
    o = IA[ix[g]].astype(np.float32); m = MA[ix[g]]; p = zp[f"{ROW}_{g}"]; cv_ = zp[f"cov_{'o58' if ROW.startswith('o') else 'std'}_{g}"]; nb = [aff(aI[ax[k]].astype(np.float32), o, m) for k in (g - 1, g + 1) if k in ax]; nm = np.mean(nb, 0)
    oh, ph = hp(o, m), hp(p, m); a, c = np.polyfit(ph[m], oh[m], 1); E = (oh - a * ph - c) ** 2; N = np.mean([(oh - hp(n, m)) ** 2 for n in nb], 0) / 2
    cov = cv_.sum(0).astype(int); wide = cv2.dilate((cov > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; rd = ridge(nm); left = m.copy(); C = {}
    def take(k, x): C[k] = left & x; left[C[k]] = False
    gx, gy = cv2.Sobel(cv2.GaussianBlur(nm, (0, 0), 1.2), -1, 1, 0), cv2.Sobel(cv2.GaussianBlur(nm, (0, 0), 1.2), -1, 0, 1); J = [cv2.GaussianBlur(x, (0, 0), 3) for x in (gx * gx, gy * gy, gx * gy)]; coh = np.sqrt((J[0] - J[1]) ** 2 + 4 * J[2] ** 2) / np.maximum(J[0] + J[1], 1e-3)
    take("bright spots (hp > +12 grey)", (hp(nm, m) > 12)); q = np.percentile(rd[m], [50, 75, 90]); take("dark lines crossing / touching (two directions)", (rd > q[1]) & (coh < .5)); take("strongest dark lines (top 10 %)", rd > q[2]); take("middle dark lines (75-90 %)", rd > q[1]); take("faint lines (50-75 %)", rd > q[0]); take("between the lines", np.ones_like(m))
    r = dict(hp_r=hp_corr(p, o, m), r1=float(np.mean([hp_corr(n, o, m) for n in nb])), noise_share=float(N[m].sum() / E[m].sum())); tot = (E - N)[m].sum()
    for k, x in C.items(): r[k] = dict(area=float(x.sum() / m.sum()), share=float((E - N)[x].sum() / tot), swap=hp_corr(np.where(x, (nm - nm[m].mean()) / a + p[m].mean() if False else p + (hp(nm, m) / max(a, .1) - ph), p), o, m) - hp_corr(p, o, m))
    # is the unexplained part a structure that stays? partial residual of frame g against frames k further away (affine + smooth flow onto g)
    rg = np.where(m, oh - a * ph - c, 0)
    for lag in (1, 2, 3, 4, 8, 16):
        v = []
        for k in (g - lag, g + lag):
            if k not in ax: continue
            w = aff(aI[ax[k]].astype(np.float32), o, m); f8 = lambda x: np.clip(x, 0, 255).astype(np.uint8); fl = cv2.DISOpticalFlow_create(1).calc(f8(cv2.GaussianBlur(p, (0, 0), 1.5) * 1.5), f8(cv2.GaussianBlur(w, (0, 0), 1.5) * 1.5), None); fl = np.dstack([cv2.GaussianBlur(fl[..., i], (0, 0), 12) for i in (0, 1)]); w = cv2.remap(w, (xt_ + fl[..., 0]).astype(np.float32), (yt_ + fl[..., 1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); wh = hp(w, m); aa, cc = np.polyfit(ph[m], wh[m], 1); v.append(np.corrcoef(rg[m], (wh - aa * ph - cc)[m])[0, 1])
        if v: r[f"resid_lag{lag}"] = float(np.mean(v))
    out[g] = r
md = lambda f: float(np.median([f(r) for r in out.values()])); res = dict(hp_r=md(lambda r: r["hp_r"]), r1=md(lambda r: r["r1"]), noise_share=md(lambda r: r["noise_share"]), classes={k: {q: round(md(lambda r: r[k][q]), 3) for q in ("area", "share", "swap")} for k in C})
res["residual_shared_with_frame_at_lag"] = {l: round(float(np.median([r[f"resid_lag{l}"] for r in out.values() if f"resid_lag{l}" in r])), 3) for l in (1, 2, 3, 4, 8, 16) if any(f"resid_lag{l}" in r for r in out.values())}
print(TAG, ROW, json.dumps(res, indent=1)); json.dump(dict(median=res, per=out), open(OUT95 + f"classes_{TAG}_{ROW}.json", "w"), indent=1, default=float)
