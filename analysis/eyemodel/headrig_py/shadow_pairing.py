"""DIRECT lash -> shadow pairing by motion (2026-12-22, no rendering). A lid-borne streak and the lash point that casts it move
TOGETHER during lid motion (different lashes move differently: rotation about the lid axis). Frames 516..546 read sequentially
(picture = video columns 235..1686, defects filled); frames with |globe shift| <= 8 and |lid shift| <= 12 px used.
  streaks: connected components (>= 25 px) of f531's qualified lid-borne mask (shadow_qualify.py); lash points: every 3rd point of
  f531's own measured lashes (LASH_MATCH/depth/BN_lashes_3d.json, picture px + rig xyz) within 450 px of the streak.
  tracking: template matching of the high-pass (sigma 4) patch around the streak / lash point (reference f531), +-14 px, sub-px.
  pairing: Pearson correlation of the concatenated x/y VELOCITY series (frame-to-frame displacement); accepted if corr >= 0.6,
  the best beats the second-best lash by >= 0.1 and beats the globe's own motion series.
3D: lash point = depth model xyz; shadow point = camera ray (job camera, c_strip frames.json) first hit on the globe (sclera
sphere r 12 at the origin U cornea sphere r 7.89 at z -5.96). The source lies on the line shadow -> lash, beyond the lash.
Sources: least-squares nearest point to all lines (1 source) and RANSAC for 2 sources; per-line residual distances; compared
with the glint-implied sources and the coaxial lens-post candidate. Pairs also written in the GUI's lash_shadow_pairs.json
format ([lx, ly, sx, sy], full-frame px = picture x + 235) to LASH_MATCH/depth/auto_pairs_f531.json (NOT GUI_RECORDS).
usage: shadow_pairing.py margin_fix_dir out_prefix"""
import sys, json, numpy as np, cv2
o, outp = sys.argv[1], sys.argv[2]; F0, LO, HI = 531, 516, 546; X0, X1 = 235, 1686
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4"
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
zc = np.load(CAL, allow_pickle=False); dd = np.r_[zc["hot"], zc["dead"]].astype(int); dd = dd[(dd[:, 1] >= X0) & (dd[:, 1] < X1)]
DEF = np.zeros((1080, X1 - X0), np.uint8); DEF[dd[:, 0], dd[:, 1] - X0] = 1; DEF = cv2.dilate(DEF, np.ones((13, 13), np.uint8))
def fill(g):
    w = (1 - DEF).astype(np.float32); gf = g.astype(np.float32); num = cv2.GaussianBlur(gf * w, (0, 0), 4); den = cv2.GaussianBlur(w, (0, 0), 4); out = gf.copy(); m = DEF > 0; out[m] = num[m] / np.maximum(den[m], 1e-3); return out
cap = cv2.VideoCapture(CLIP); Fr = {}; i = 0
while i <= HI:
    ok, im = cap.read()
    if not ok: break
    if i >= LO: Fr[i] = fill(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, X0:X1])
    i += 1
cap.release()
hp = lambda g: (g - cv2.GaussianBlur(g, (0, 0), 4)).astype(np.float32)
def blob(g):
    m = (cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); return np.array(cen[k])
Q = json.load(open(f"{o}/shadowq_f{F0}.json")); good = [u["frame"] for u in Q["motions"] if u["sep"] > 1.5 and u["resp"] >= 0.05 and np.linalg.norm(u["dg"]) <= 8 and np.linalg.norm(u["dl"]) <= 12]
T = sorted(set(good) | {F0}); H0 = {t: hp(Fr[t]) for t in T}; c0 = blob(Fr[F0]); globe = np.array([blob(Fr[t]) - c0 for t in T])
def track(x, y, hw, hh):
    x, y = int(round(x)), int(round(y)); tpl = H0[F0][y - hh:y + hh + 1, x - hw:x + hw + 1]; S = 14; out = []
    if tpl.shape != (2 * hh + 1, 2 * hw + 1) or tpl.std() < 0.3: return None
    for t in T:
        sr = H0[t][y - hh - S:y + hh + S + 1, x - hw - S:x + hw + S + 1]
        if sr.shape != (2 * (hh + S) + 1, 2 * (hw + S) + 1): return None
        r = cv2.matchTemplate(sr, tpl, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(r); px, py = ml
        if 0 < px < r.shape[1] - 1 and 0 < py < r.shape[0] - 1:   # parabolic sub-px
            dx = 0.5 * (r[py, px - 1] - r[py, px + 1]) / (r[py, px - 1] - 2 * r[py, px] + r[py, px + 1] + 1e-9); dy = 0.5 * (r[py - 1, px] - r[py + 1, px]) / (r[py - 1, px] - 2 * r[py, px] + r[py + 1, px] + 1e-9)
        else: dx = dy = 0.0
        out.append((px + dx - S, py + dy - S, mv))
    return np.array(out)
def vel(d): return np.r_[np.diff(d[:, 0]), np.diff(d[:, 1])]
def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-6 and np.std(b) > 1e-6 else 0.0
m = np.load(f"{o}/shadowq_f{F0}_mask.npy"); n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)))
streaks = [dict(id=k, c=cen[k], bb=st[k, :4], n=int(st[k, 4])) for k in range(1, n) if st[k, 4] >= 25]
A = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/BN_lashes_3d.json")); L = [l for l in A["frames"][str(F0)]["lashes"] if l.get("rooted")]
LP = []
for l in L:
    for k in range(0, len(l["points"]), 3):
        p = l["points"][k]; LP.append(dict(lash=l["id"], px=np.array(p["px"]), xyz=np.array(p["xyz_mm"]), tr=None))
gv = vel(globe); pairs = []
for s in streaks:
    x, y, w, h = s["bb"]; ds = track(s["c"][0], s["c"][1], max(8, min(20, w // 2 + 4)), max(8, min(20, h // 2 + 4)))
    if ds is None or np.median(ds[:, 2]) < 0.5: continue
    vs = vel(ds); best = []
    for p in LP:
        if np.linalg.norm(p["px"] - s["c"]) > 450: continue
        if p["tr"] is None: p["tr"] = track(p["px"][0], p["px"][1], 10, 10)
        if p["tr"] is None or np.median(p["tr"][:, 2]) < 0.5: continue
        best.append((corr(vs, vel(p["tr"])), p))
    if not best: continue
    best.sort(key=lambda b: -b[0]); cg = corr(vs, gv); c1 = best[0][0]; c2 = best[1][0] if len(best) > 1 else -1
    ok = c1 >= 0.6 and c1 - max(c2, -1) >= 0.1 and c1 > cg
    pairs.append(dict(streak=int(s["id"]), streak_px=s["c"].tolist(), streak_n=s["n"], lash=best[0][1]["lash"], lash_px=best[0][1]["px"].tolist(), lash_xyz=best[0][1]["xyz"].tolist(),
                      corr=c1, corr_second=c2, corr_globe=cg, accepted=bool(ok)))
fj = [f for f in json.load(open(f"{o}/c_strip/frames.json")) if f["frame"] == F0][0]["cam"]; Cc = np.array(fj["pos"]); Fw, Up, Rt = (np.array(fj[k]) for k in ("fwd", "up", "right")); Fp = 540 / np.tan(np.radians(fj["vfov"]) / 2)
def ray(px, py): d = Fw + Rt * ((1450 - px - 725.5) / Fp) + Up * ((1080 - py - 540) / Fp); return d / np.linalg.norm(d)
def entry(d, c, r):
    oc = Cc - c; b = d @ oc; disc = b * b - (oc @ oc - r * r); return np.inf if disc < 0 else -b - np.sqrt(disc)
for p in pairs:
    d = ray(*p["streak_px"]); t = min(entry(d, np.zeros(3), 12.0), entry(d, np.array([0, 0, -5.96]), 7.89)); p["shadow_xyz"] = (Cc + d * t).tolist() if np.isfinite(t) else None
acc = [p for p in pairs if p["accepted"] and p["shadow_xyz"]]
def lsq(P):
    M = np.zeros((3, 3)); v = np.zeros(3)
    for p in P:
        S_, L_ = np.array(p["shadow_xyz"]), np.array(p["lash_xyz"]); u = (L_ - S_) / np.linalg.norm(L_ - S_); Pm = np.eye(3) - np.outer(u, u); M += Pm; v += Pm @ S_
    X = np.linalg.lstsq(M, v, rcond=None)[0]; return X
def dist(X, p):
    S_, L_ = np.array(p["shadow_xyz"]), np.array(p["lash_xyz"]); u = (L_ - S_) / np.linalg.norm(L_ - S_); w = X - S_; return float(np.linalg.norm(w - (w @ u) * u)), float(w @ u - np.linalg.norm(L_ - S_))
res = dict(frames_used=T, n_streaks=len(streaks), n_pairs=len(pairs), n_accepted=len(acc), pairs=pairs)
REF = {"glint nasal (mirror plate M_-12+0)": [-12.1, 0.0, -23.0], "glint temporal rim": [25.0, -6.0, -20.0], "coaxial lens post P_+0+0": [-0.1, 0.0, -77.0], "old fitted LED nasal": [-23.6, -0.9, -23.7], "old fitted LED temporal": [23.9, -3.7, -22.2]}
if len(acc) >= 2:
    X = lsq(acc); r = [dist(X, p) for p in acc]; res["source_1"] = dict(xyz=X.tolist(), line_residual_mm=[x[0] for x in r], beyond_lash_mm=[x[1] for x in r])
    dirs = np.array([(np.array(p["lash_xyz"]) - np.array(p["shadow_xyz"])) / np.linalg.norm(np.array(p["lash_xyz"]) - np.array(p["shadow_xyz"])) for p in acc]); res["mean_direction_from_shadow"] = (dirs.mean(0) / np.linalg.norm(dirs.mean(0))).tolist()
    res["ref_line_residual_mm"] = {k: float(np.median([dist(np.array(v), p)[0] for p in acc])) for k, v in REF.items()}
    if len(acc) >= 4:   # RANSAC 2 sources
        rng = np.random.default_rng(1); best = None
        for _ in range(400):
            idx = rng.choice(len(acc), 4, replace=False); X1 = lsq([acc[i] for i in idx[:2]]); X2 = lsq([acc[i] for i in idx[2:]])
            d = np.array([[dist(X1, p)[0], dist(X2, p)[0]] for p in acc]); cost = d.min(1).sum()
            if best is None or cost < best[0]: best = (cost, X1, X2, d.argmin(1))
        g1 = [p for p, a in zip(acc, best[3]) if a == 0]; g2 = [p for p, a in zip(acc, best[3]) if a == 1]
        if len(g1) >= 2 and len(g2) >= 2:
            Y1, Y2 = lsq(g1), lsq(g2); res["two_sources"] = [dict(xyz=Y.tolist(), n=len(g), median_residual_mm=float(np.median([dist(Y, p)[0] for p in g]))) for Y, g in ((Y1, g1), (Y2, g2))]
json.dump(res, open(outp + ".json", "w"), indent=1, default=float)
GP = acc if acc else [p for p in pairs if p["corr"] >= 0.6]
gui = {"what": ("AUTO lash->shadow pairs by motion correlation (shadow_pairing.py), lash point (lx,ly) and its shadow (sx,sy), full-frame px; " +
                ("accepted pairs" if acc else "NONE ACCEPTED: best candidates with corr >= 0.6 but AMBIGUOUS (the second-best lash moves almost identically) - for visual checking only")),
       "video": CLIP, "pairs": {str(F0): [[round(p["lash_px"][0] + X0, 1), round(p["lash_px"][1], 1), round(p["streak_px"][0] + X0, 1), round(p["streak_px"][1], 1)] for p in GP]}}
json.dump(gui, open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/auto_pairs_f531.json", "w"), indent=1)
print(f"frames used {len(T)}; streaks {len(streaks)}; tracked/paired {len(pairs)}; accepted {len(acc)}")
for p in pairs: print(f"  streak {p['streak']:3d} n {p['streak_n']:4d} -> {p['lash']:10s} corr {p['corr']:.2f} (2nd {p['corr_second']:.2f}, globe {p['corr_globe']:.2f}) {'ACCEPT' if p['accepted'] else ''}")
if "source_1" in res: print("1-source LSQ:", np.round(res["source_1"]["xyz"], 1).tolist(), "line residuals (mm):", np.round(res["source_1"]["line_residual_mm"], 2).tolist(), "\n  median line residual of reference sources (mm):", {k: round(v, 2) for k, v in res["ref_line_residual_mm"].items()})
if "two_sources" in res: print("2 sources:", res["two_sources"])
c = cv2.cvtColor(np.clip(Fr[F0], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); c[m > 0] = (0, 0, 200)
for p in pairs:
    col = (0, 255, 255) if p["accepted"] else (128, 128, 128); a = tuple(int(v) for v in p["lash_px"]); b = tuple(int(v) for v in p["streak_px"])
    cv2.circle(c, a, 4, (0, 255, 255) if p["accepted"] else (160, 160, 160), -1); cv2.circle(c, b, 4, (255, 128, 0), -1); cv2.line(c, a, b, col, 1); cv2.putText(c, f"{p['corr']:.2f}", b, 0, 0.4, col, 1)
xs_ = [p["streak_px"][0] for p in pairs] + [p["lash_px"][0] for p in pairs]; ys_ = [p["streak_px"][1] for p in pairs] + [p["lash_px"][1] for p in pairs]
if xs_:
    x0, x1, y0, y1 = int(max(0, min(xs_) - 80)), int(min(1450, max(xs_) + 80)), int(max(0, min(ys_) - 80)), int(min(1079, max(ys_) + 80))
    cv2.imwrite(outp + ".png", cv2.resize(c[y0:y1, x0:x1], None, fx=1.6, fy=1.6))
