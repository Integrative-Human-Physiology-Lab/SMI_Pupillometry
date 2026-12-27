"""pupil outline, local half level, with its own start and self-check (fifth test). Start: largest circle inside the dark area at several levels, sharpened by a Daugman-type search on the RATIO iris / pupil across the lower and side edge (shadow-proof). usage: dev TAG [show] | test | score"""
import sys, json, warnings; warnings.filterwarnings("ignore"); from px_ride_local_iter import *; import px_ride2 as R2
AN_ = np.radians(np.r_[np.arange(-35, 216, 5)]); CA, SA = np.cos(AN_), np.sin(AN_)          # y down: 90 = bottom; leaves out the top 110 degrees
LV = (6, 10, 15, 22, 30, 40)
def clean(u):
    """black border strip -> bright; small glints inside the dark filled"""
    v = u.copy(); st = (np.percentile(u, 90, 0) < 6); v[:, cv2.dilate(st.astype(np.uint8)[None], np.ones((1, 9), np.uint8))[0] > 0] = 200; return v
def circ(q, cx, cy, r):
    """edge ratio score for arrays of circles on the small smoothed log picture q"""
    f = lambda d: cv2.remap(q, (cx[:, None] + (r[:, None] + d) * CA).astype(np.float32), (cy[:, None] + (r[:, None] + d) * SA).astype(np.float32), cv2.INTER_LINEAR, borderValue=np.nan)
    e = f(2.) - f(-2.); n = np.isfinite(e).sum(1); e = np.clip(np.nan_to_num(e, nan=0.), 0, 1.2); k = np.maximum(n, .6 * len(CA)); return e.sum(1) / k * (e > .15).sum(1) / k
def start(u):
    v = clean(u); s = cv2.resize(cv2.GaussianBlur(v, (0, 0), 1.5), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); s = cv2.morphologyEx(s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))); d0 = np.percentile(s, .5); q = np.log(np.maximum(cv2.resize(cv2.GaussianBlur(v, (0, 0), 2.), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(np.float32) - d0 + 12, 6)); C_ = []
    gl = cv2.resize(cv2.dilate((v > 150).astype(np.uint8), np.ones((3, 3), np.uint8)), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); k_, lb, st_, _ = cv2.connectedComponentsWithStats(gl); gl = np.isin(lb, [j for j in range(1, k_) if st_[j, 4] < 300]); gl = cv2.dilate(gl.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0; q[gl] = np.nan; s_ = s; s = s.copy(); s[cv2.dilate(gl.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = d0      # reflections say nothing about the edge
    for l, s in [(l, a) for l in LV for a in (s, s_)]:
        D = cv2.distanceTransform((s < d0 + l).astype(np.uint8), cv2.DIST_L2, 5)
        for _ in range(2):
            _, m, _, p = cv2.minMaxLoc(D)
            if m < 9 or m > 400: break          # > 400: whole picture dark
            C_.append((p[0], p[1], m)); cv2.circle(D, p, int(m), 0, -1)
    best = (0, None)
    for x, y, r in C_:
        for w, n in ((8, 7), (3, 7), (1, 5)):
            g = np.linspace(-w, w, n); X, Y, R = (a.ravel() for a in np.meshgrid(x + g, y + g, np.linspace(max(12, r * (1 - w / 40)), min(100, r * (1 + w / 16)), 9))); f = circ(q, X, Y, R); i = int(f.argmax()); x, y, r = X[i], Y[i], R[i]
        if f[i] > best[0]: best = (float(f[i]), (x, y, r))
    if best[1] is None: return None
    x, y, r = best[1]; return (4 * x + 1.5, 4 * y + 1.5), (4 * r, 4 * r), 0., best[0]
def harm_(v): 
    ok = np.isfinite(v); c = np.linalg.lstsq(PA[ok], v[ok], rcond=None)[0]
    for _ in range(4):
        w = ok & (np.abs(np.nan_to_num(v - PA @ c, nan=99)) < 4)
        if w.sum() < 120: return None, 0.
        c = np.linalg.lstsq(PA[w], v[w], rcond=None)[0]
    return c, float(w.sum() / max(ok.sum(), 1))
from px_ride_diam_lib import A as PA
def lidline(u, c, r):
    try: D = R2.LT.two_lines(u, (c[0], c[1], r))
    except ValueError: return None
    return None if D["border"] is None else np.polyfit(D["xs"], D["border"](D["xs"]), 2)
UP = np.radians(np.arange(-60, 61, 5))
def gap_(c, r, b): return float(np.min(c[1] - r * np.cos(UP) - np.polyval(b, c[0] + r * np.sin(UP))))
def outline(u):
    """-> dict(c, v = r(theta) about c, ok = passed the self-check, why)"""
    s = start(u)
    if s is None: return dict(ok=False, why="no dark circle")
    v, c = local_iter(u, *s[:3]); b = lidline(u, s[0], s[1][0]); t = TH + np.pi / 360
    if b is not None: v = np.where(c[1] + v * np.sin(t) > np.polyval(b, c[0] + v * np.cos(t)) + 6, v, np.nan)
    n = np.isfinite(v).mean(); o = dict(c=c, v=v, lid=b, sc=s[3], cover=float(n))
    if n < .6: return dict(o, ok=False, why="cover")
    h, good = harm_(v)
    if h is None: return dict(o, ok=False, why="shape")
    k = np.hypot(*h[3:5]) / h[0]; o.update(R=float(h[0]), good=good, k2=float(k)); w = "" if good > .8 and k < .12 and np.hypot(*h[1:3]) < 4 and 45 < h[0] < 330 and abs(2 * h[0] - 2 * s[1][0]) < .25 * 2 * h[0] else "shape"
    return dict(o, ok=not w, why=w)
def frame(j):
    tag, i = j; A_ = np.load(DAT + f"local_cache_{tag}.npy", mmap_mode="r"); u = np.asarray(A_[i]); o = outline(u); r = dict(i=i, ok=o["ok"], why=o["why"], new=o)
    # reference and old outline, as in the fourth test
    pu = R2.LT.pupil(u); r["ref"] = None
    if pu is None: return r
    q = detect(u, np.array(pu[:2], float), (pu[2], pu[2]), 0.); e = ellipse(q["gradient"], np.array(pu[:2], float)) if np.isfinite(q["gradient"]).sum() >= 150 else None
    if e is None: return r
    c_, ab, ph = e; q = detect(u, c_, ab, ph); rr = float(np.mean(ab))
    try: D = R2.LT.two_lines(u, (c_[0], c_[1], rr))
    except ValueError: return r
    if D["border"] is None or np.isfinite(q["gradient"]).sum() < 150: return r
    b = np.polyfit(D["xs"], D["border"](D["xs"]), 2); up = np.radians(np.arange(-60, 61, 5)); r["ref"] = dict(c=c_, R=rr, gap=float(np.min(c_[1] - rr * np.cos(up) - np.polyval(b, c_[0] + rr * np.sin(up)))), good=harm_(q["gradient"]), g=dia(q["gradient"], 1), it=dia(q["intensity"], 1), lid=b); return r
def scale(tag):
    s, eye = [e for e in EYES_ if e[0].split("_")[0] + e[1][0] == tag][0]; L = float(np.load(DAT + f"local_all_{tag}.npz", allow_pickle=True)["LR"]); return L / 386 if 330 < L < 440 else 1.
from px_local_all import EYES as EYES_
def summary(tag, F):
    F = [f for f in F if f["ref"]]; n0 = len(F); F = [f for f in F if f["ref"]["good"][0] is not None and f["ref"]["good"][1] >= .8 and np.hypot(*f["ref"]["good"][0][3:5]) / f["ref"]["good"][0][0] < .12]; bad_ref = 1 - len(F) / max(n0, 1)
    for f in F:
        n_ = f["new"]
        if f["ok"] and n_.get("lid") is not None: f["ref"]["gap"] = min(f["ref"]["gap"], gap_(n_["c"], n_["R"], n_["lid"]))
    mc, mr = np.median([f["ref"]["c"] for f in F], 0), np.median([f["ref"]["R"] for f in F]); F = [f for f in F if 15 <= f["ref"]["gap"] / scale(tag) <= 250 and np.hypot(*(np.array(f["ref"]["c"]) - mc)) < 350 and .45 < f["ref"]["R"] / mr < 1.8]; G = np.array([f["ref"]["gap"] for f in F]) / scale(tag); lo, hi = G < 60, G > 80; g = np.array([f["ref"]["g"] for f in F]); it = np.array([f["ref"]["it"] for f in F]) - g; n = np.array([2 * f["new"]["R"] if f["ok"] else np.nan for f in F]) - g; D = lambda e, m=np.nanmean: float(m(e[lo]) - m(e[hi])) if min(lo.sum(), hi.sum()) >= 10 else np.nan
    o = dict(bad_ref=float(bad_ref), low=int(lo.sum()), open=int(hi.sum()), old=D(it), new=D(n), new_med=D(n, np.nanmedian), sd=float(np.nanstd(n)), off5=float((np.abs(n - np.nanmedian(n)) > 5).sum() / max(np.isfinite(n).sum(), 1)), lost_low=float(np.isnan(n[lo]).mean()), lost_open=float(np.isnan(n[hi]).mean())); o["pass_"] = bool(o["lost_low"] <= .3 and (abs(o["new"]) < .5 or abs(o["new"]) < .5 * abs(o["old"]))); return o, F, n
def line_(t, o): return "%-4s low %4d open %4d | old D %+.2f | new D %+.2f (median %+.2f) spread %.2f, >5 px off %.1f %%, lost low %.0f %% open %.0f %%, reference bad %.0f %% | %s" % (t, o["low"], o["open"], o["old"], o["new"], o["new_med"], o["sd"], 100 * o["off5"], 100 * o["lost_low"], 100 * o["lost_open"], 100 * o["bad_ref"], "pass" if o["pass_"] else "FAIL")
if __name__ == "__main__":
    if sys.argv[1] == "dev":
        for tag in sys.argv[2].split(","):
            g = np.load(DAT + f"local_cache_{tag}_g.npy"); I = np.flatnonzero(g % 45 == 0)[3::4]
            with Pool(6) as p: F = p.map(frame, [(tag, int(i)) for i in I], chunksize=8)
            o, K, n = summary(tag, F); print(line_(tag, o), "| rejected:", {w: sum(f["why"] == w for f in K) for w in ("cover", "shape", "no dark circle")}, flush=True)
            A_ = np.load(DAT + f"local_cache_{tag}.npy", mmap_mode="r"); t = TH + np.pi / 360; S = []; med = np.nanmedian(n); bad = [f for f, e in zip(K, n) if np.isfinite(e) and abs(e - med) > 5][:5] + [f for f in K if not f["ok"]]; bad = [bad[int(k)] for k in np.linspace(0, len(bad) - 1, 10)] if len(bad) >= 10 else bad
            for f in bad:
                a = cv2.cvtColor(u8((A_[f["i"]].astype(np.float32) - 8) * 1.8), cv2.COLOR_GRAY2BGR); q = f["new"]
                if "v" in q:
                    for j in np.flatnonzero(np.isfinite(q["v"])): cv2.circle(a, (int(q["c"][0] + q["v"][j] * np.cos(t[j])), int(q["c"][1] + q["v"][j] * np.sin(t[j]))), 4, (0, 230, 0) if f["ok"] else (0, 140, 255), -1)
                a = cv2.resize(a, None, fx=.33, fy=.33, interpolation=cv2.INTER_AREA); cv2.putText(a, "%s %d %s new-ref %.0f" % (tag, g[f["i"]], f["why"], 2 * q.get("R", np.nan) - f["ref"]["g"]), (6, 18), 0, .5, (0, 255, 255), 1); S.append(a)
            while S and len(S) % 5: S.append(S[-1] * 0)
            if S: cv2.imwrite(OUT + f"tmp/start_dev_{tag}.png", np.vstack([np.hstack(S[k:k + 5]) for k in range(0, len(S), 5)]))
    elif sys.argv[1] == "test":
        out = {}
        for s, e in EYES_:
            tag = s.split("_")[0] + e[0]; g = np.load(DAT + f"local_cache_{tag}_g.npy"); I = np.flatnonzero(g % 45 == 22)[::2]
            with Pool(5) as p: F = p.map(frame, [(tag, int(i)) for i in I], chunksize=8)
            np.save(DAT + f"local_test5_{tag}.npy", np.array(F, object), allow_pickle=True); o = summary(tag, F)[0]; out[tag] = o; print(line_(tag, o), flush=True)
        q = [o for o in out.values() if min(o["low"], o["open"]) >= 10]; print("passed", sum(o["pass_"] for o in q), "of", len(q), "| spread <= 2 px in", sum(o["sd"] <= 2 for o in q)); json.dump(out, open(OUT + "local_test5.json", "w"), indent=1)
