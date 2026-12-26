"""FINE lid-riding map: high-passed log light = eye texture (free per still stretch, eye coordinates) + F(lash-fixed coordinates; law kx, kd) + noise.
Lash-fixed coordinates come from template matching of the lash band itself (not the lid line). prep -> data/fine_prep.npz, reg sheet; fit helpers used by px_fine_test.py"""
import json, warnings; warnings.filterwarnings("ignore", category=RuntimeWarning); from px_ride import *
STEP = 6; EX, EY = np.meshgrid(np.arange(9, W, STEP, dtype=float), np.arange(60, 1000, STEP, dtype=float)); E_ = np.c_[EX.ravel(), EY.ravel()]; WX = np.arange(130, 1330, 100); REFG = 48684
def bl(im, s=1.5): return cv2.GaussianBlur(im, (0, 0), s)
def hpl(im): l = np.log(bl(im, 1.2) + 5).astype(np.float32); return l - cv2.GaussianBlur(l, (0, 0), 25)
def tmpl(I, lid, x): y = int(np.interp(x, np.arange(len(lid)) * 4., lid)) - 105; x0 = int(np.clip(x - 80, 0, W - 160)); y0 = int(np.clip(y, 0, H - 120)); return x0, y0, I[y0:y0 + 110, x0:x0 + 160]
def match(I, T, x, y, px, py, sx=30, sy=45):
    """template T cut at (x, y); expected new corner (px, py) -> displacement, ncc (subpixel)"""
    a0, b0 = int(max(px - sx, 0)), int(max(py - sy, 0)); w = I[b0:int(py + sy + 110), a0:int(px + sx + 160)]
    if w.shape[0] < 112 or w.shape[1] < 162: return np.nan, np.nan, 0
    r = cv2.matchTemplate(w, T, cv2.TM_CCOEFF_NORMED); _, v, _, (i, j) = cv2.minMaxLoc(r); q = lambda a, k: 0. if not 0 < k < len(a) - 1 else .5 * (a[k - 1] - a[k + 1]) / (a[k - 1] - 2 * a[k] + a[k + 1] - 1e-9); return a0 + i + q(r[j], i) - x, b0 + j + q(r[:, i], j) - y, v
def lashreg(Z, mm):
    """displacement of the lash band of every sample relative to the reference sample, by columns; chained through samples of neighbouring lid height"""
    n = len(Z["g"]); o = np.argsort(Z["a"]); r = int(np.argmin(np.abs(Z["g"] - REFG))) if (np.abs(Z["g"] - REFG) < 40).any() else int(o[n // 2]); D = np.full((n, len(WX), 3), np.nan); D[r] = [0, 0, 1]; pos = int(np.where(o == r)[0][0]); H_ = {}
    def im(k):
        if k not in H_: H_[k] = hpl(np.asarray(mm[Z["i"][k]]).astype(np.float32) / 128)
        return H_[k]
    for d in (1, -1):
        keys = [r]; p = pos + d
        while 0 <= p < n:
            k = int(o[p]); I = im(k); best = np.full((len(WX), 3), np.nan); best[:, 2] = 0
            for K in keys[-3:]:
                for c, x in enumerate(WX):
                    if not np.isfinite(D[K, c, 0]): continue
                    x0, y0, T = tmpl(im(K), Z["lid"][K], x); lk = np.interp(x, np.arange(363) * 4., Z["lid"][k]) - np.interp(x, np.arange(363) * 4., Z["lid"][K]); dx, dy, v = match(I, T, x0, y0, x0, y0 + lk)
                    if v > best[c, 2]: best[c] = [D[K, c, 0] + dx, D[K, c, 1] + dy, v]
            D[k] = np.where(best[:, 2:] > .55, best, np.nan)
            if abs(Z["a"][k] - Z["a"][keys[-1]]) > .35 and np.nanmedian(best[:, 2]) > .75 and np.isfinite(D[k, :, 0]).sum() >= 8: keys.append(k)
            for q in list(H_):
                if q != k and q not in keys[-3:] and q != r: del H_[q]
            p += d
    return D, r
def smooth_reg(D):
    """robust curve over the columns: dx linear, dy quadratic -> coefs, residual, n"""
    x = (WX + 0. - 700) / 600; out = np.full((len(D), 5), np.nan); res = np.full(len(D), np.nan)
    for k, d in enumerate(D):
        ok = np.isfinite(d[:, 0])
        for _ in range(3):
            if ok.sum() < 6: break
            a = np.polyfit(x[ok], d[ok, 0], 1); b = np.polyfit(x[ok], d[ok, 1], 2); e = np.hypot(d[:, 0] - np.polyval(a, x), d[:, 1] - np.polyval(b, x)); ok = np.isfinite(d[:, 0]) & (e < max(4, 2.5 * np.nanmedian(e[ok])))
        if ok.sum() >= 6: out[k] = np.r_[a, b]; res[k] = np.sqrt(np.mean(e[ok] ** 2))
    return out, res
def lid_shift(c, x): q = (x - 700) / 600; return np.polyval(c[:2], q), np.polyval(c[2:], q)
def eye_to_pic(Z, r, k):
    """eye grid (picture px of sample r) -> picture px of sample k: iris stretched radially between pupil and limbus, sclera shifted with the limbus"""
    pr, pk = Pose(*Z["P"][r]), Pose(*Z["P"][k]); o = [proj((p.T + 10.478 * p.axis)[None])[0] for p in (pr, pk)]; LR = 385.; q = E_ - Z["c"][r]; th = np.arctan2(q[:, 1], q[:, 0]); rr = np.hypot(*q.T); e = np.stack([np.cos(th), np.sin(th)], 1)
    def RL(j, oo): d = Z["c"][j] - oo; b = e @ d; return -b + np.sqrt(np.maximum(b ** 2 - d @ d + LR ** 2, 1))
    Lr, Lk = RL(r, o[0]), RL(k, o[1]); f = np.clip((rr - Z["R"][r]) / (Lr - Z["R"][r]), 0, None); ir = f < 1; p = np.where(ir[:, None], Z["c"][k] + (Z["R"][k] + f * (Lk - Z["R"][k]))[:, None] * e, E_ + o[1] - o[0]); return p, ir, rr > Z["R"][r] + 10
def values(im, Z, k):
    """high-passed log light, valid weight"""
    u = u8(np.round(im)); g = bl(im, 1.2); bh = cv2.morphologyEx(u8(g), cv2.MORPH_BLACKHAT, np.ones((1, 13), np.uint8)); bv = cv2.morphologyEx(u8(g), cv2.MORPH_BLACKHAT, np.ones((13, 1), np.uint8)); th = cv2.morphologyEx(u8(g), cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8)); bad = cv2.dilate(((bh > 12) | (bv > 14) | (th > 16)).astype(np.uint8), np.ones((5, 5), np.uint8)) | glare(u); y = np.arange(H)[:, None]; lid = np.interp(np.arange(W), np.arange(363) * 4., Z["lid"][k])[None]; pu = np.hypot(np.arange(W)[None] - Z["c"][k][0], y - Z["c"][k][1]) < Z["R"][k] + 9; m = (~((bad > 0) | (y < lid + 9) | pu)).astype(np.float32); l = np.log(lum(im)).astype(np.float32); a, wa = nconv(l, m, 2.5); b, wb = nconv(l, m, 20.); return a - b, np.where((wa > .55) & (wb > .2), 1., 0.).astype(np.float32)
def prep():
    z = np.load(DAT + "ride_prep.npz"); Z = {k: z[k] for k in z.files}; j = np.where(Z["gap"] >= 15)[0]; Z = {k: v[j] for k, v in Z.items()}; mm, _ = hour(); t0 = time.time(); D, r = lashreg(Z, mm); C, res = smooth_reg(D); print("lash registration: ok %d of %d, residual px median %.2f p90 %.2f, ncc median %.2f, %.0fs" % (np.isfinite(res).sum(), len(res), np.nanmedian(res), np.nanpercentile(res, 90), np.nanmedian(D[:, :, 2]), time.time() - t0), flush=True)
    ok = np.isfinite(res) & (res < 4); hd = C[:, 4]; ld = np.array([np.interp(700, np.arange(363) * 4., l) for l in Z["lid"]]); ld = ld - ld[r]; print("lash dy vs lid line dy: slope %.2f, residual sd %.1f px" % (np.polyfit(ld[ok], hd[ok], 1)[0], np.std(hd[ok] - np.polyval(np.polyfit(ld[ok], hd[ok], 1), ld[ok]))))
    j = np.where(ok)[0]; Z = {k: v[j] for k, v in Z.items()}; C = C[j]; st = [s for s in stretches(Z["i"], Z["g"], Z["P"], Z["R"], 6) if np.ptp(C[s, 4]) > 12]; V = np.zeros((len(j), len(E_)), np.float16); M = np.zeros((len(j), len(E_)), bool); IR = np.zeros((len(st), len(E_)), bool); XY = np.zeros((len(j), len(E_), 2), np.float32); reg = []
    for n, s in enumerate(st):
        rr = s[np.argsort(C[s, 4])[len(s) // 2]]; T0 = None
        for k in [rr] + [q for q in s if q != rr]:
            im = np.asarray(mm[Z["i"][k]]).astype(np.float32) / 128; v, w = values(im, Z, k); p, ir, keep = eye_to_pic(Z, rr, k); IR[n] = ir; f = lambda dx, dy: (sm(v, p[:, 0] + dx, p[:, 1] + dy, 0), sm(w, p[:, 0] + dx, p[:, 1] + dy, 0) > .8)
            low = (E_[:, 1] > np.interp(E_[:, 0], np.arange(363) * 4., Z["lid"][rr]) + 110) & keep
            if T0 is None: T0 = f(0, 0); sh = (0, 0)
            else:
                def cost(d): a, m = f(*d); m = m & T0[1] & low; return -np.corrcoef(a[m], T0[0][m])[0, 1] if m.sum() > 500 else 0
                sh = min(((x, y) for x in (-6, -3, 0, 3, 6) for y in (-6, -3, 0, 3, 6)), key=cost)
                for h in (1.5, .75): sh = min(((sh[0] + x, sh[1] + y) for x in (-h, 0, h) for y in (-h, 0, h)), key=cost)
                reg.append((*sh, -cost(sh)))
            a, m = f(*sh); V[k], M[k], XY[k] = a, m & keep, p + sh
        if n % 10 == 0: print(n, len(st), "%.0fs" % (time.time() - t0), flush=True)
    reg = np.array(reg); print("eye registration: shift sd", reg[:, :2].std(0).round(2), "corr median %.2f" % np.median(reg[:, 2])); keep = np.concatenate(st); print("stretches", len(st), "samples", len(keep), "blocks", np.unique([Z["g"][s[0]] // 9000 for s in st], return_counts=True), "lash dy range per stretch pct", np.percentile([np.ptp(C[s, 4]) for s in st], [10, 50, 90]).round(0))
    np.savez(DAT + "fine_prep.npz", V=V[keep], M=M[keep], XY=XY[keep], C=C[keep], g=Z["g"][keep], a=Z["a"][keep], c=Z["c"][keep], R=Z["R"][keep], lid=Z["lid"][keep], P=Z["P"][keep], i=Z["i"][keep], st=np.concatenate([np.full(len(s), n) for n, s in enumerate(st)]), IR=IR, ref_lid=Z["lid"][np.argmin(np.abs(C[:, 4]))], ref_g=REFG)
    o = keep[np.argsort(C[keep, 4])[np.linspace(0, len(keep) - 1, 6).astype(int)]]; out = []
    for k in o:
        im = np.asarray(mm[Z["i"][k]]).astype(np.float32) / 128; X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(-40, 700, dtype=np.float32)); dx, dy = lid_shift(C[k], X); out.append(text(cv2.resize(u8((cv2.remap(im, (X + dx).astype(np.float32), (Y + dy).astype(np.float32), cv2.INTER_LINEAR) - 10) * 1.6), None, fx=.5, fy=.5), f"g{Z['g'][k]} lash-fixed, dy {C[k,4]:.0f}"))
    cv2.imwrite(OUT + "tmp/fine_reg.png", vst([hst([cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a for a in out[i:i + 2]]) for i in (0, 2, 4)]))
if __name__ == "__main__": prep()
