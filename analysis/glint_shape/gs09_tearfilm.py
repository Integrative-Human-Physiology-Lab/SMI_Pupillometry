"""GLINT_SHAPE step 9: tear-film analysis exactly as PRESPEC_TEARFILM.md (written before the data were looked at).
Usage: python gs09_tearfilm.py <rid> <blinks_json> <lens_off_s or -1>"""
import sys, json, numpy as np
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"

def residualise(y, X, ok, it=30):
    """robust (Huber, IRLS, delta = 1.345 robust sd) linear regression of y on X; returns y - fit + median(y)"""
    out = np.full_like(y, np.nan, dtype=float); s = ok & np.isfinite(y) & np.all(np.isfinite(X), 1)
    mu, sd = X[s].mean(0), X[s].std(0) + 1e-9; Z = np.c_[np.ones(s.sum()), (X[s] - mu) / sd]; yy = y[s]; w = np.ones(len(yy))
    for _ in range(it):
        b = np.linalg.lstsq(Z * np.sqrt(w)[:, None], yy * np.sqrt(w), rcond=None)[0]; r = yy - Z @ b
        sc = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9; a = np.abs(r) / (1.345 * sc); w = np.where(a <= 1, 1.0, 1.0 / a)
    out[s] = yy - Z @ b + np.median(yy); return out

def covariates(rid, n):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); c = lambda k: M[:, cols.index(k)]
    p = np.load(D + rid + "_pose.npz"); gz = np.full((n, 2), np.nan); gz[p["idx"]] = p["gaze"]
    pr = np.load(D + rid + "_pupil.npy") if False else None
    X = np.c_[gz[:, 0], gz[:, 1], gz[:, 0] ** 2, gz[:, 1] ** 2, gz[:, 0] * gz[:, 1], c("limbus_R"),
              np.hypot(c("t_x") - c("limbus_x"), c("t_y") - c("limbus_y"))]
    return X, c

def ibis(events, n, fps, lens_off_s, bad):
    ev = sorted(events, key=lambda e: e["start_f"]); out = []
    for a, b in zip(ev[:-1], ev[1:]):
        if a["kind"] not in ("full", "partial") or b["kind"] == "long" or a["kind"] == "long": continue
        s, e = a["end_f"], b["start_f"]
        if (e - s) / fps < 3.0 or s / fps < lens_off_s: continue
        if bad[s:e].any(): continue
        out.append((s, e))
    return out

def curves(Q, iv, fps, kmult=3.0):
    t0, t1 = int(0.3 * fps), int(1.3 * fps); dQ = []; base = []
    for s, e in iv:
        q = Q[s:e]; b = np.nanmedian(q[t0:t1]); d = q - b; dQ.append(d); base.append(d[t0:t1])
    bb = np.concatenate(base); bb = bb[np.isfinite(bb)]; k = kmult * 1.4826 * np.median(np.abs(bb - np.median(bb)))
    BUT, cens, slope = [], [], []
    w = int(fps); hold = int(0.5 * fps)
    for d in dQ:
        L = len(d); rm = np.array([np.nanmedian(d[max(0, i - w // 2):i + w // 2 + 1]) for i in range(L)])
        above = rm > k; t_b = None
        for i in range(t1, L - hold):
            if above[i:i + hold].all(): t_b = i / fps; break
        BUT.append(t_b if t_b is not None else L / fps); cens.append(t_b is None)
        e = min(L, int(6 * fps)); tt = np.arange(t0, e) / fps; yy = d[t0:e]; s = np.isfinite(yy)
        slope.append(np.polyfit(tt[s], yy[s], 1)[0] if s.sum() > 10 else np.nan)
    return dQ, np.array(BUT), np.array(cens), np.array(slope), k

def km_median(T, cens):
    o = np.argsort(T); T, cens = T[o], cens[o]; S = 1.0; n = len(T)
    for i, (t, c) in enumerate(zip(T, cens)):
        if not c: S *= 1 - 1 / (n - i)
        if S <= 0.5: return float(t)
    return np.nan

def group_curve(dQ, fps, tmax=10.0, dt=0.25, nboot=2000, seed=0):
    nb = int(tmax / dt); M = np.full((len(dQ), nb), np.nan)
    for i, d in enumerate(dQ):
        for b in range(nb):
            a, e = int(b * dt * fps), int((b + 1) * dt * fps)
            if e <= len(d): M[i, b] = np.nanmean(d[a:e])
    med = np.nanmedian(M, 0); rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        bs.append(np.nanmedian(M[rng.integers(0, len(M), len(M))], 0))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], 0); cnt = np.isfinite(M).sum(0)
    return (np.arange(nb) + 0.5) * dt, med, lo, hi, cnt

def pupil_r(rid, n_meta_g):
    import sys
    sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
    from sessions import REC
    out = []; 
    for vid, cal, n in REC[rid][2]:
        if cal is None: out.append(np.full(n, np.nan))
        else: out.append(np.load(cal)["pupil"][:, 2])
    pr = np.concatenate(out); g = n_meta_g.astype(int); return pr[np.clip(g, 0, len(pr) - 1)]

def run(rid, bj, lens_off_s, metric_sets=None):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); fps = float(z["fps"]); c = lambda k: M[:, cols.index(k)]
    g = c("g").astype(int); NG = g.max() + 1
    P = np.load(D + rid + "_profile.npz"); nm = list(P["names"]); mn = list(P["mnames"])
    pose = np.load(D + rid + "_pose.npz"); gz = np.full((len(M), 2), np.nan); gz[pose["idx"]] = pose["gaze"]
    X = np.c_[gz[:, 0], gz[:, 1], gz[:, 0] ** 2, gz[:, 1] ** 2, gz[:, 0] * gz[:, 1], c("limbus_R"), pupil_r(rid, c("g")),
              np.hypot(c("t_x") - c("limbus_x"), c("t_y") - c("limbus_y"))]
    valid = np.isfinite(c("t_x")) & (c("blink") == 0)
    raw = {"T_hf": P["T"][:, nm.index("hf")], "N_hf": P["N"][:, nm.index("hf")], "T_rough": P["T"][:, nm.index("rough_rms")],
           "M_strehl": P["M"][:, mn.index("m_strehl")], "T_frag": P["T"][:, nm.index("frag")], "T_peaks": P["T"][:, nm.index("peaks")]}
    # map meta rows (possibly strided) onto a full frame axis
    def full(y):
        out = np.full(NG, np.nan); out[g] = y; return out
    if bj and bj != "calib":
        R = json.load(open(bj)); R = R.get("recordings", [R])[0]
    else:   # fallback (no BLINKS output yet): runs of the calib cache's lid-closure flag as 'full' blinks
        bl = np.zeros(NG, bool); bl[g] = c("blink") != 0; d = np.diff(np.r_[0, bl.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0] - 1
        R = dict(events=[dict(start_f=int(a), end_f=int(b), kind="long" if (b - a) / fps > 1.0 else "full") for a, b in zip(st, en)], no_image=[], no_eye=[])
    bad = np.zeros(NG, bool)
    for k in ("no_image", "no_eye"):
        for e in R[k]: bad[e["start_f"]:e["end_f"] + 1] = True
    for e in R["events"]:
        if e["kind"] == "long": bad[e["start_f"]:e["end_f"] + 1] = True
    stride = int(np.median(np.diff(g))) if len(g) > 1 else 1
    iv0 = ibis(R["events"], NG, fps, lens_off_s, bad)
    res = {}
    TV = full(valid.astype(float)); TV[np.isnan(TV)] = 0
    iv = [(s, e) for s, e in iv0 if np.mean(TV[s:e:stride] > 0) >= 0.8]
    for k, y in raw.items():
        q = residualise(y, X, valid) if k in ("T_hf", "N_hf", "T_rough", "M_strehl") else y
        Q = full(np.where(valid, q, np.nan))
        dQ, BUT, cens, slope, kk = curves(Q, iv, fps)
        tc, med, lo, hi, cnt = group_curve(dQ, fps)
        res[k] = dict(t=tc, med=med, lo=lo, hi=hi, cnt=cnt, BUT=BUT, cens=cens, slope=slope, k=kk, km=km_median(BUT, cens))
    return dict(ibis=np.array(iv), res=res, fps=fps, events=R["events"])
