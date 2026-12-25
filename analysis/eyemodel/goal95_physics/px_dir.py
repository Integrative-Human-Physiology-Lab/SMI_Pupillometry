"""LIGHT DIRECTION FROM THE WHOLE SHADING, all partly closed stretches of the even blocks. Model as in px_full.py, but the eye texture is free PER CLOSURE, so closures are independent and every
hold-out is a sum of per-fold tables: A = <predicted shadow, data>, B = |predicted shadow|^2 (both after removing texture + smooth light).
modes: prep   lid registration, still-frame averages, lid pose, eye-still check; contrast / noise of the known streaks for 1..n frames
       tables power | tables real   (GPU) A, B for all lights x heights x {true, mirrored light, lashes shuffled along the lid x40, lid pose time-shifted x8}
       power | real"""
import warnings; warnings.filterwarnings("ignore")
import os, sys, json, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "montecarlo_v2")]
MODE = sys.argv[1] if len(sys.argv) > 1 else ""
if MODE == "tables": import mc2_gpu; mc2_gpu.acquire("goal95 physics: light direction")
import px_holes as HO; from px_holes import *; import px_full as FU; from px_full import PX, BX, BY
HG = FU.HG; LGF = FU.LGF; NSH, NTS, NF = 40, 8, 10; P531T = np.array([.4464, -.5347, 0.])
def prep():
    J = json.load(open(DAT + "dir_frames.json")); F = np.load(DAT + "dir_frames.npy", mmap_mode="r"); X0, Y0 = J["x0"], J["y0"]; pos = {g: i for i, g in enumerate(J["g"])}; off = np.array([X0, Y0]); hq = np.load(DAT + "hour_pose.npz"); hg = np.load(DAT + "hour_meta.npz")["g"]; val = np.where((hq["src"] >= 0) & (hq["res"] < 6))[0]; bl = lambda im, s=1.5: cv2.GaussianBlur(im, (0, 0), s)
    KT = {}
    for g0, m in FU.KEY.items(): tp = im2(m, g0, "K1")[-1]; x, y = int(tp[0]) - 60, int(tp[1]) - 80; KT[g0] = (m, tp, (x, y), bl(np.asarray(A[G.index(g0)]).astype(np.float32))[y:y + 90, x:x + 260])
    X50 = {l: shell(im2("b", 50009, l), 3., TG["b"]) - TG["b"] for l in ("K1", "K2", "N4", "N5")}; clips = []; why = {}
    for ci, c in enumerate(J["clips"]):
        c = [g for g in c if g in pos]; I = {g: np.asarray(F[pos[g]]).astype(np.float32) for g in c}; best = (0,)
        for g in c[::2]:
            f = bl(I[g])
            for g0, (m, tp, (x, y), t) in KT.items(): r = cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED); r[:, :max(0, x - X0 - 70)] = -1; r[:, x - X0 + 70:] = -1; _, v, _, q = cv2.minMaxLoc(r); best = max(best, (v, g, g0, q[0] + X0 - x, q[1] + Y0 - y))
        if best[0] < .72: why["lashes do not match a key (< 0.72)"] = why.get("lashes do not match a key (< 0.72)", 0) + 1; continue
        v, gs, g0, dx, dy = best; m, tp, (x, y), t0 = KT[g0]; D = {gs: np.array([dx, dy], float)}; i0 = c.index(gs)
        for d in (-1, 1):
            cur, i = D[gs].copy(), i0
            while 0 <= i + d < len(c):
                yy, xx = int(y - Y0 + cur[1]), int(x - X0 + cur[0]); tpl = bl(I[c[i]])[yy:yy + 90, xx:xx + 260]; i += d; f = bl(I[c[i]]); a0, b0 = max(xx - 14, 0), max(yy - 45, 0); w = f[b0:yy + 135, a0:xx + 274]
                if tpl.shape != (90, 260) or min(w.shape) < 91 or w.shape[1] < 261: break
                r = cv2.matchTemplate(w, tpl, cv2.TM_CCOEFF_NORMED); _, u, _, q = cv2.minMaxLoc(r); r0 = cv2.matchTemplate(w, t0, cv2.TM_CCOEFF_NORMED).max()
                if u < .75 or r0 < .55: break
                cur = np.array([a0 + q[0] + X0 - x, b0 + q[1] + Y0 - y], float); D[c[i]] = cur.copy()
        # eye still? horizontal place of the limbus / iris edge below the lashes
        gl = sorted(D); low = max(int(tp[1] + max(D[g][1] for g in gl)) + 40 - Y0, 300); pr = {g: np.gradient(cv2.GaussianBlur(np.median(I[g][min(low, 640):min(low + 100, 750), 20:330], 0)[None].astype(np.float32), (0, 0), 3)[0]) for g in gl}; ref = np.median([pr[g] for g in gl], 0); ex = {}
        for g in gl: s = range(-14, 15); cc = [np.corrcoef(ref[20:-20], np.roll(pr[g], k)[20:-20])[0, 1] for k in s]; ex[g] = -list(s)[int(np.argmax(cc))]
        keep = [g for g in gl if abs(ex[g]) <= 4]; T = Pose(*hq["P"][val[np.argmin(np.abs(hg[val] - gs))]]).T if np.abs(hg[val] - gs).min() < 900 else P531T; mom = []
        if ci == 0: T = TG["b"]
        for b in np.unique([round(D[g][1] / 18) for g in keep]):
            k = [g for g in keep if round(D[g][1] / 18) == b]; md = np.median([D[g] for g in k], 0); k = [g for g in k if np.abs(D[g] - md).max() <= 3]
            if not k: continue
            tip = tp + md; z = lambda l: (lambda t: np.r_[t[:1] - unit(t[2] - t[0]) * 90, t, t[-1:] + unit(t[-1] - t[-3]) * 90])(im2(m, g0, l) + md)
            h = lambda q: np.concatenate([(proj(X50["K1"][-1:] @ Ro.from_rotvec(q).as_matrix().T + T)[0] - tip)] + [dcurve(proj(X50[l] @ Ro.from_rotvec(q).as_matrix().T + T), z(l)) / 4 for l in X50] + [q * 10]); mom.append(dict(frames=k, shift=md.tolist(), tip=tip.tolist(), pose=least_squares(h, np.zeros(3), x_scale=.1).x.tolist(), im=np.mean([I[g] for g in k], 0).astype(np.float32)))
        ys = [q["shift"][1] for q in mom]
        if len(mom) < 3 or np.ptp(ys) < 30: why["fewer than 3 lid heights or < 30 px of lid motion"] = why.get("fewer than 3 lid heights or < 30 px of lid motion", 0) + 1; continue
        clips.append(dict(first=c[0], last=c[-1], key=g0, ncc=round(float(v), 2), T=np.asarray(T), mom=mom))
    M = sum(len(c["mom"]) for c in clips); pt = np.degrees([q["pose"][0] for c in clips for q in c["mom"]]); np.savez(DAT + "dir_clips.npz", C=np.array(clips, object), x0=X0, y0=Y0); print("closures kept", len(clips), "of", len(J["clips"]), why, "| lid positions", M, "| frames averaged", sum(len(q["frames"]) for c in clips for q in c["mom"]), "| pitch %.1f..%.1f deg, 5-95 %%: %s" % (pt.min(), pt.max(), np.percentile(pt, [5, 95]).round(1)), "| pitch range per closure, median %.1f max %.1f" % tuple(np.percentile([np.ptp(np.degrees([q["pose"][0] for q in c["mom"]])) for c in clips], [50, 100]))); print("blocks", {int(b): n for b, n in zip(*np.unique([c["first"] // 9000 for c in clips], return_counts=True))})
    # contrast / noise of the traced streaks against the number of averaged frames
    sys.path.insert(0, os.path.join(HERE, "..", "goal95_raters")); import rt_plant_motion as PM, rt_plant_data as PD; from rt_common import resample, smooth; PJ = json.load(open(DAT + "partly.json")); mo = FU.moments(); print("contrast / noise of my traced streaks: single frames (median) -> average of n still frames")
    for g0, m in FU.KEY.items():
        k = [o for o in mo if o["clip"] == g0 and np.abs(o["shift"]).max() <= 6]; fr = k[0]["frames"] if k else [g0]
        for s in ("Sa", "Sc"): P = smooth(resample(np.array(PJ[str(g0)][s]), 1.0)); f = lambda im: float(np.median([PM.cn(im.astype(np.uint8), P, 14, np.random.default_rng(q)) for q in range(5)])); fl = lambda im: float(np.median([PM.cn(im.astype(np.float32), P, 14, np.random.default_rng(q)) for q in range(5)])); print("  ", g0, s, "single %.2f" % np.median([f(np.asarray(A[G.index(g)])) for g in fr]), "-> n=%d: %.2f" % (len(fr), fl(np.mean([np.asarray(A[G.index(g)]).astype(np.float32) for g in fr], 0))))
# ---------------------------------------------------------------- data side
def load():
    HO.frame0(); z = np.load(DAT + "dir_clips.npz", allow_pickle=True); C = list(z["C"]); x0, y0 = int(z["x0"]), int(z["y0"]); u, v = (PX[:, 0] - BX[0]) / np.ptp(BX), (PX[:, 1] - BY[0]) / np.ptp(BY); COS = np.stack([np.cos(np.pi * i * u) * np.cos(np.pi * j * v) for i in range(7) for j in range(7) if i + j <= 7], 1); i = PX.astype(int) - [x0, y0]; out = []
    for c in C:
        D, L, ok = [], [], []
        for q in c["mom"]:
            im = q["im"]; D.append(cv2.GaussianBlur(np.maximum(dark(im), -.2), (0, 0), 3.)); l = (-np.log(np.clip((np.minimum(im, 235) - 14) / 241, .01, 1)) / .45).astype(np.float32); hot = cv2.dilate(((im - cv2.medianBlur(im.astype(np.uint8), 9)) > 14).astype(np.uint8) | (im > 200).astype(np.uint8), np.ones((11, 11))) > 0; L.append(cv2.GaussianBlur(l, (0, 0), 2.5)[i[:, 1], i[:, 0]]); r = PX - np.array(q["tip"]); ok.append((r[:, 1] > 22) & (r[:, 1] > .55 * r[:, 0] + 18) & ~hot[i[:, 1], i[:, 0]] & (im[i[:, 1], i[:, 0]] > 62))
        ok = np.array(ok); ok &= (ok.sum(0) >= 3)[None]; g = ok.sum(1) > 200
        if g.sum() < 3: continue
        ok = ok[g] & (ok[g].sum(0) >= 3)[None]; mom = [q for q, a in zip(c["mom"], g) if a]; Q = np.zeros((len(mom), len(PX), COS.shape[1]), np.float32)
        for m_, k in enumerate(ok): Q[m_, k] = np.linalg.qr(COS[k])[0]
        out.append(dict(first=c["first"], T=np.asarray(c["T"], float), mom=mom, D=np.array(D)[g], obs=np.array(L, np.float32)[g], ok=ok, Q=Q))
    F = np.array_split(np.arange(len(out)), NF); fold = np.concatenate([np.full(len(f), k) for k, f in enumerate(F)]); [c.__setitem__("fold", int(k)) for c, k in zip(out, fold)]; return out, x0, y0
def projn(c, V, n=8):
    """numpy version: V (..., M, P)"""
    ok = c["ok"]; w = np.maximum(ok.sum(0), 1); V = np.where(ok, V, 0).astype(np.float32)
    for _ in range(n): V = V - np.einsum("mpk,...mk->...mp", c["Q"], np.einsum("mpk,...mp->...mk", c["Q"], V)); V = np.where(ok, V - (V.sum(-2) / w)[..., None, :], 0)
    return V
def truths(n=24, seed=1):
    rg = np.random.default_rng(seed); base = ["LED_N_near", "LED_N_far", "other_unit_N", "T_mirror"]; out = []
    for t in range(n):
        L = PHY[base[t // 2 % 4]] + rg.normal(0, 1.5, 3) if t % 2 == 0 else dirv(rg.uniform(15, 75), rg.uniform(-5, 45), 60.); h = (rg.uniform(.3, 1.6), rg.uniform(-.08, .08), rg.uniform(-.2, .2)); w = rg.normal(size=(12, 3)) * 2 * np.pi / 4 / 1.7; ph = rg.uniform(0, 6.3, 12); out.append(dict(L=np.asarray(L, float), h=h, w=w, ph=ph, bl=rg.uniform(1.5, 5)))
    return out
STRESS = os.environ.get("STRESS") == "1"; BUMP = .8 if STRESS else .4
def cast_truth(c, t, x0, y0):
    if not STRESS: return cast_one(c, t, x0, y0)
    r = np.random.default_rng(int(c["first"]) * 31 + int(t["bl"] * 1e4)); jt = [np.radians(r.normal(0, 1.0, 3)) for _ in c["mom"]]; h = t["h"]          # lid pose wrong by 1 deg per axis and lid height; half of the lashes in a second layer 0.8 mm/mm steeper
    return .5 * cast_one(c, t, x0, y0, jt) + .5 * cast_one(c, dict(t, h=(h[0] + .8, h[1], h[2])), x0, y0, jt)
def cast_one(c, t, x0, y0, jt=None):
    bump = lambda Y: BUMP * np.sqrt(2 / 12) * np.cos(Y @ t["w"].T + t["ph"]).sum(1); S = []; TG["_"] = c["T"]
    for n_, (q, D) in enumerate(zip(c["mom"], c["D"])): q = q if jt is None else dict(q, pose=np.array(q["pose"]) + jt[n_]); Y, ok = FU.material2(dict(m="_", pose=q["pose"]), t["L"], t["h"], PX, bump); p = proj(Y @ Ro.from_rotvec(q["pose"]).as_matrix().T + c["T"]); r = p - np.array(q["tip"]); S.append(np.where(ok & (r[:, 0] > -160) & (r[:, 0] < 330) & (r[:, 1] > -95) & (r[:, 1] < np.minimum(.55 * r[:, 0] + 8, 200)), samp(cv2.GaussianBlur(D, (0, 0), t["bl"]), p - [x0, y0]), 0))
    return np.array(S, np.float32)
def quiet(C, seed=4):
    """background without visible streaks: open-lid samples of the hour (even blocks, lid far above the box), one run of neighbouring samples per closure"""
    mm, m = hour(); z = np.load(DAT + "lidtrack.npz"); a = z["pose"][:, 0]; g = m["g"]; Qh = np.load(DAT + "hour_pose.npz"); good = (g // 9000 % 2 == 0) & (a > 4) & (Qh["src"] >= 0) & (Qh["res"] < 6); rg = np.random.default_rng(seed); st = np.where(good)[0]; out = []; i = PX.astype(int); used = []
    for c in C:
        n = len(c["mom"])
        for _ in range(4000):
            s = int(rg.choice(st)); k = np.arange(s, s + n)
            if k[-1] < len(g) and good[k].all() and np.ptp(Qh["P"][k, 0]) < .12 and g[k[-1]] - g[k[0]] < 12 * n + 60: break
        else: k = np.sort(rg.choice(st, n, replace=False))
        used.append(int(g[k[0]])); V = []
        for j in k: im = np.minimum(grey(mm, j), 235); l = (-np.log(np.clip((im - 14) / 241, .01, 1)) / .45).astype(np.float32); hot = im - cv2.medianBlur(im.astype(np.uint8), 9) > 14; l[cv2.dilate(hot.astype(np.uint8), np.ones((9, 9))) > 0] = np.nan; l = np.where(np.isnan(l), cv2.medianBlur(np.nan_to_num(l, nan=float(np.nanmedian(l[480:850, 930:1330]))), 5), l); V.append(cv2.GaussianBlur(l, (0, 0), 2.5)[i[:, 1], i[:, 0]])
        out.append(projn(c, np.clip(np.array(V), 0, 4)))
    return out, used
def updown(c, R):
    Q = np.zeros_like(R)
    for m_ in range(len(R)):
        for x in BX: k = np.where(c["ok"][m_] & (PX[:, 0] == x))[0]; Q[m_][k] = R[m_][k][::-1]
    return projn(c, Q)
def scale_to(c, V, ref): return V * (np.sqrt((ref[c["ok"]] ** 2).mean()) / max(np.sqrt((V[c["ok"]] ** 2).mean()), 1e-9))
# ---------------------------------------------------------------- tables
def tables(which):
    import torch; torch.set_grad_enabled(False); dv = "cuda"; t0 = time.time(); C, x0, y0 = load(); tt = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dv); TRU = truths(); lights = list(LGF); c0, ang = dirs(); cx = c0[0]
    X = np.random.default_rng(0).normal(size=(60, 3)) * 4 + P531T - np.array([0, 0, 12]); uv = proj(X); H4 = np.c_[X, np.ones(60)]; K = np.linalg.svd(np.r_[np.c_[H4, 0 * H4, -uv[:, :1] * H4], np.c_[0 * H4, H4, -uv[:, 1:] * H4]])[2][-1].reshape(3, 4); K = K / np.abs(K).max(); Kt = tt(K); XR = [tt(v) for v in HO.XR]; Hs = tt(np.array(HG)); rg = np.random.default_rng(77); offs = np.r_[0, (rg.uniform(60, 245, NSH) * rg.choice([-1, 1], NSH))]; names = ["true"] + [f"lash{int(o)}" for o in offs[1:]] + [f"time{k}" for k in range(NTS)] + ["mirror"]; nv = len(names); nh = len(HG)
    if which == "power": Yn = ["negated", "updown", "quiet"] + [f"t{i}" for i in range(len(TRU))]; q_, used = quiet(C)
    else: Yn = ["real"]
    AT = np.zeros((nv, len(lights) * nh, NF, len(Yn)), np.float32); BT = np.zeros((nv, len(lights) * nh, NF), np.float32); YY = np.zeros((NF, len(Yn), len(Yn)))
    for ci, c in enumerate(C):
        R0 = projn(c, c["obs"]); Y = [R0] if which == "real" else [-R0, scale_to(c, updown(c, R0), R0), scale_to(c, q_[ci], R0)] + [projn(c, cast_truth(c, t, x0, y0)) for t in TRU]; Y = np.array(Y).reshape(len(Yn), -1); YY[c["fold"]] += Y @ Y.T; Y = tt(Y); M, P = c["ok"].shape; ok = torch.as_tensor(c["ok"], device=dv); w = ok.sum(0).clamp(min=1); Q = tt(c["Q"]); S0 = tt(shell(PX, 0., c["T"]) - c["T"]); Rm = tt(np.array([Ro.from_rotvec(q["pose"]).as_matrix() for q in c["mom"]])); tips = tt(np.array([q["tip"] for q in c["mom"]])); D = tt(c["D"])[:, None]; h_, w_ = D.shape[-2:]; T = tt(c["T"]); perms = [np.random.default_rng(1000 * ci + k).permutation(M) if M < 4 else np.roll(np.arange(M), 1 + k % (M - 1)) for k in range(NTS)]
        for li, n in enumerate(lights):
            for mir in (0, 1):
                Lp = LGF[n].copy()
                if mir: Lp[0] = 2 * cx - Lp[0]
                e = tt(Lp) - T - S0; e = e / e.norm(dim=-1, keepdim=True); b = (S0 * e).sum(-1); eL = torch.einsum("pi,mij->mpj", e, Rm); SL = torch.einsum("pi,mij->mpj", S0, Rm); h = torch.full((nh, M, P), 3., device=dv)
                for _ in range(8):
                    tr = -b + torch.sqrt((b * b - SCL_R ** 2 + (SCL_R + h) ** 2).clamp(min=0)); Yp = SL + tr[..., None] * eL; U = Yp / Yp.norm(dim=-1, keepdim=True); xx, dd = 12 * torch.asin((U @ XR[1]).clamp(-1, 1)), 12 * torch.asin((U @ XR[2]).clamp(-1, 1)); hf = (1.4 + Hs[:, 0, None, None] * dd + Hs[:, 1, None, None] * dd * dd + Hs[:, 2, None, None] * xx).clamp(.3, 9.); h = .5 * h + .5 * hf
                good = (Yp.norm(dim=-1) - SCL_R - hf).abs() < .25; G_ = torch.einsum("hmpj,mij->hmpi", Yp, Rm) + T; p = G_ @ Kt[:, :3].T + Kt[:, 3]; r = p[..., :2] / p[..., 2:] - tips[:, None]
                def look(o):
                    q = r
                    if o: x = (r[..., 0] + 160 + o) % 490 - 160; q = torch.stack([x, r[..., 1] + .45 * (x - r[..., 0])], -1)
                    inb = good & (r[..., 0] > -160) & (r[..., 0] < 330) & (r[..., 1] > -95) & (r[..., 1] < (.55 * r[..., 0] + 8).clamp(max=200)); z = q + tips[:, None] - tt([x0, y0]); z = torch.stack([2 * z[..., 0] / (w_ - 1) - 1, 2 * z[..., 1] / (h_ - 1) - 1], -1); s = torch.nn.functional.grid_sample(D, z.permute(1, 0, 2, 3), align_corners=True)[:, 0]; return torch.where(inb, s.permute(1, 0, 2), torch.zeros((), device=dv))
                if mir: V = [look(0)]; idx = [nv - 1]
                else: V = [look(float(o)) for o in offs]; V += [V[0][:, k] for k in perms]; idx = list(range(nv - 1))
                for a in range(0, len(V), 12):
                    W_ = torch.stack(V[a:a + 12]) * ok
                    for _ in range(8): W_ = W_ - torch.einsum("mpk,vhmk->vhmp", Q, torch.einsum("mpk,vhmp->vhmk", Q, W_)); W_ = (W_ - (W_.sum(2) / w)[:, :, None]) * ok
                    W_ = W_.reshape(len(W_), nh, -1); j = slice(li * nh, li * nh + nh); aa = (W_ @ Y.T).cpu().numpy(); bb = (W_ * W_).sum(-1).cpu().numpy()
                    for q, v in enumerate(idx[a:a + 12]): AT[v, j, c["fold"]] += aa[q]; BT[v, j, c["fold"]] += bb[q]
            if li % 20 == 0: mc2_gpu.guard("dir")
        print(ci + 1, "of", len(C), "M", M, "%.0fs" % (time.time() - t0), flush=True)
    np.savez(DAT + f"dir_tables_{which}{'_stress' if STRESS else ''}.npz", A=AT, B=BT, YY=YY, names=names, Y=Yn, folds=[c["fold"] for c in C], firsts=[c["first"] for c in C], quiet=used if which == "power" else [])
# ---------------------------------------------------------------- scoring (the same function for synthetic and real)
def score(A_, B_, yy):
    """A_ (N, F), B_ (N, F), yy (F): leave one fold out; choose light x height on the rest; -> held-out skill (share of the shading explained by the prediction with the training amplitude), chosen index on all"""
    At, Bt = A_.sum(1, keepdims=True) - A_, B_.sum(1, keepdims=True) - B_; g = np.where(At > 0, At ** 2 / np.maximum(Bt, 1e-6), 0); j = g.argmax(0); f = np.arange(A_.shape[1]); a = np.maximum(At[j, f], 0) / np.maximum(Bt[j, f], 1e-6); gain = 2 * a * A_[j, f] - a * a * B_[j, f]; s = np.where(A_.sum(1) > 0, A_.sum(1) ** 2 / np.maximum(B_.sum(1), 1e-6), 0); return float(gain.sum() / yy.sum()), int(s.argmax()), j, gain / yy
def angd(n, L, c0): return float(np.degrees(np.arccos(np.clip(unit(LGF[n] - c0) @ unit(L - c0), -1, 1))))
if __name__ == "__main__" and MODE == "prep": HO.frame0(); prep()
if __name__ == "__main__" and MODE == "tables": tables(sys.argv[2])
