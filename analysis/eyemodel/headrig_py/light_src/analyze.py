"""Light-source test, analysis (2026-12-22). BN_070622 LEFT L Scratch, frames 305 93 95 98 531, render dir render_g<gamma>.
Model (linear light) = a * LED (the fitted glint LEDs as they are) + b * SRC_r (CoTracker source az -1, el +10, at r = 150 / 364 /
1000 mm), a, b >= 0 by least squares against the REAL frame in linear light Y = (grey - 14)^(1/gamma), ONE (a, b) for all five
frames (goggle-fixed lights, fixed exposure). Fit pixels: the visible globe band (border + 3 .. pupil-blob y + 250, within the
measured border's x range), pupil (r < r_blob + 12) and specular pixels (real > 200 or model LED-glint core, dilated) excluded.
Nothing else is tuned. Predictions (no refit):
  shadows    model lash-shadow map = full / no-lash ratio of the fitted composite; outlined at 0.92; vs the real shadows
             (Valentin's clump track f93/95/98; CoTracker shadow-class tracks of blink 85; shadow_qualify lid-borne streak masks
             f305/f531): ratio at the real shadow points, distance to the nearest model shadow, enrichment vs control sclera
  band       dark band under the border: median linear profile vs distance below the border, image-right sclera
  feyn       iris top/bottom grey ratio (the coordinator's per-angle edge code, as feyn_render.py) on model grey = 14 + M^gamma
  fan        iris fan gradient (fan_atlas: log(grey - 3), plane fit over r 0.65-0.9 limbus radii, visible iris) per frame
  glint      the source's corneal reflection: analytic (mirror point on the cornea sphere) + rendered; real local peak there
usage: analyze.py gamma   (repo .venv)"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import nnls, brentq
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G
GAM = float(sys.argv[1]); D = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_src"; RUN = os.environ.get("RUN", "")   # RUN=ext: the extended-source (area light) run
TAG = "ext_" if RUN == "ext" else ""; RD = f"{D}/render_{TAG}g{GAM:.2f}/seed00"
J = json.load(open(f"{D}/input_{TAG}g{GAM:.2f}.json")); SRC = json.load(open(f"{D}/input_{TAG}g{GAM:.2f}_sources.json")); W, H = J["width"], J["height"]
if RUN == "ext":
    LAB = [f"a{a['alpha_deg']:.0f}r{a['r_mm']:.0f}" for a in SRC["areas"]] + ["pt364"]; FILES = [f"A{i:03d}" for i in range(len(SRC["areas"]))] + ["B000"]
    POS = [a["pos_rig_mm"] for a in SRC["areas"]] + [SRC["point"]["pos_rig_mm"]]; ALPHA = [a["alpha_deg"] for a in SRC["areas"]] + [0.0]
else:
    LAB = [f"r{r:.0f}" for r in SRC["r_mm"]]; FILES = [f"B{i:03d}" for i in range(len(LAB))]; POS = SRC["pos_rig_mm"]; ALPHA = [0.0] * len(LAB)
NB = len(LAB)
FR = {f["frame"]: f for f in J["frames"]}; FRAMES = [305, 93, 95, 98, 531]; X = np.arange(1451.0)
M = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4/_clip_LScratch_u8.npy", mmap_mode="r")
import v4_scan_streaks as S4; DEF = S4.defects()
CLUMP = {93: (1284 - 235, 344), 95: (1279 - 235, 302), 98: (1276 - 235, 285)}   # Valentin-confirmed shadow clump (v9_clump.py SH), picture px
SQ = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix"

def rd(name):
    a = np.fromfile(f"{RD}/{name}.f32", np.float32).reshape(H, W)[::-1, ::-1].copy()   # screen -> picture (mirrored, as light_fit.py)
    return a if (W, H) == (1451, 1080) else cv2.resize(a, (1451, 1080), interpolation=cv2.INTER_LINEAR)
def real(f): return S4.fill(np.array(M[f]), DEF).astype(np.float32)
def lin(g): return np.clip(g - 14.0, 0, None) ** (1 / GAM)
def enc(Y): return 14.0 + np.clip(Y, 0, None) ** GAM
def blob(g):
    m = (cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4])
    return cen[k][0], cen[k][1], float(np.sqrt(st[k, 4] / np.pi))
def border(f): fr = FR[f]; return np.interp(X, fr["lidX"], fr["lidY"]), (min(fr["lidX"]), max(fr["lidX"]))

DATA = {}
for f in FRAMES:
    g = real(f); cx, cy, rp = blob(g); b, (xa, xb) = border(f); yy, xx = np.mgrid[0:1080, 0:1451]; bord = b[None, :].repeat(1080, 0)
    led, led_nl = rd(f"f{f:05d}_LED"), rd(f"f{f:05d}_LED_nolash"); src = [rd(f"f{f:05d}_{FILES[i]}") for i in range(NB)]; src_nl = [rd(f"f{f:05d}_{FILES[i]}_nolash") for i in range(NB)]
    spec = (g > 200) | (led_nl > 8 * np.median(led_nl[(yy > bord + 3) & (yy < cy + 250)]))
    spec = cv2.dilate(spec.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    fit = (yy > bord + 3) & (yy < cy + 250) & (xx > xa) & (xx < xb) & (np.hypot(xx - cx, yy - cy) > rp + 12) & ~spec
    Sreg = (xx > cx + 250) & (xx < xb - 10) & (yy > bord + 3) & (yy < bord + 120) & (np.hypot(xx - cx, yy - cy) > 446) & ~spec
    DATA[f] = dict(g=g, Y=lin(g), cx=cx, cy=cy, rp=rp, b=b, xa=xa, xb=xb, led=led, led_nl=led_nl, src=src, src_nl=src_nl, fit=fit, S=Sreg, spec=spec)
    print(f"f{f}: blob ({cx:.0f},{cy:.0f}) r {rp:.0f}, fit px {fit.sum()}, LED median {np.median(led[fit]):.3g}, src medians {[float('%.3g' % np.median(s[fit])) for s in src]}", flush=True)

def hp(a): return a - cv2.GaussianBlur(a, (0, 0), 4)
RES = dict(gamma=GAM, source=SRC, fits={})
yy0, xx0 = np.mgrid[0:1080, 0:1451]
def lidskin(d): b = d["b"][None, :]; return (yy0 < b - 25) & (yy0 > b - 200) & (xx0 > d["xa"] + 50) & (xx0 < d["xb"] - 50) & ~d["spec"]
REGIONS = {"globe": lambda d: d["fit"], "eye": lambda d: d["fit"] | lidskin(d)}   # declared LS regions: the visible globe band; + the lid skin the source also lights
for reg, mk in REGIONS.items():
    for i in range(NB + 1):   # i = NB: LED only (b = 0)
        if i == NB and reg != "globe": continue
        A = np.concatenate([np.stack([d["led"][mk(d)]] + ([d["src"][i][mk(d)]] if i < NB else []), 1) for d in DATA.values()]); y = np.concatenate([d["Y"][mk(d)] for d in DATA.values()])
        w, _ = nnls(A, y); r2 = 1 - np.sum((A @ w - y) ** 2) / np.sum((y - y.mean()) ** 2); a = float(w[0]); bb = float(w[1]) if i < NB else 0.0
        wl = np.linalg.lstsq(A, y, rcond=None)[0] if i < NB else None
        key = f"{reg}_{LAB[i]}" if i < NB else "LED_only"; per = {}
        for f, d in DATA.items():
            Mf = a * d["led"] + (bb * d["src"][i] if i < NB else 0); Mn = a * d["led_nl"] + (bb * d["src_nl"][i] if i < NB else 0); m = mk(d); s = d["S"]
            sh = float(np.median((bb * d["src_nl"][i])[s] / np.maximum(Mn[s], 1e-12))) if i < NB else 0.0
            hc = float(np.corrcoef(hp(Mf)[s], hp(d["Y"])[s])[0, 1]); r2f = float(1 - np.sum((Mf[m] - d["Y"][m]) ** 2) / np.sum((d["Y"][m] - d["Y"][m].mean()) ** 2))
            per[f] = dict(R2_fit_region=r2f, src_share_S_noLash=sh, streak_hp_corr_S=hc, model_over_real_S=float(np.median(Mf[s]) / np.median(d["Y"][s])))
        # irradiance of the source at the eye relative to the NASAL glint LED (basis cd was set to the nasal LED's level, 345 cd x (r/33)^2)
        RES["fits"][key] = dict(region=reg, a_LED=a, b_src=bb, b_over_a=bb / a if a > 0 else None, unconstrained_b_over_a=(float(wl[1] / wl[0]) if wl is not None else None), R2_all=float(r2), per_frame=per)
        print(f"{key}: a {a:.4g} b {bb:.4g} (b/a {bb / a:.3f}, unconstrained {RES['fits'][key]['unconstrained_b_over_a']}) R2 {r2:.3f} | " + " ".join(f"f{f} share {v['src_share_S_noLash']:.2f} hp {v['streak_hp_corr_S']:+.2f}" for f, v in per.items()), flush=True)

for i in range(NB):   # SOURCE ALONE (diagnostic, not a fit): scaled so its median over the globe band matches the real one - what this light's geometry alone predicts
    sc = float(np.median(np.concatenate([d["Y"][d["fit"]] for d in DATA.values()])) / np.median(np.concatenate([d["src"][i][d["fit"]] for d in DATA.values()])))
    RES["fits"][f"srconly_{LAB[i]}"] = dict(region="globe (median scale only)", a_LED=0.0, b_src=sc, b_over_a=None, R2_all=None, per_frame={})
def composite(d, key):
    F_ = RES["fits"][key]; i = LAB.index(key.split("_", 1)[1]) if key != "LED_only" else None
    Mf = F_["a_LED"] * d["led"] + (F_["b_src"] * d["src"][i] if i is not None else 0); Mn = F_["a_LED"] * d["led_nl"] + (F_["b_src"] * d["src_nl"][i] if i is not None else 0); return Mf, Mn

# ---------------- shadows
# the full / no-lash ratio is ALSO low where the camera sees the lash itself (silhouette, the same for every light): silhouette mask =
# the job's lashes projected with the render camera (geom_bn), drawn 25 px wide (hair + defocus blur), excluded from every shadow map
LJ = json.load(open(J["lashes3dFile"]))["lashes"]
def silhouette(f):
    m = np.zeros((1080, 1451), np.uint8)
    for l in LJ:
        if l["frame"] != f: continue
        q, _ = G.proj(np.c_[l["x"], l["y"], l["z"]]); cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, 25)
    return m.astype(bool)
Kb = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/classified_b85.npz", allow_pickle=True); kfr = list(Kb["frames"]); coords = str(Kb["coords"])
def cot_shadows(f):
    if f not in kfr: return np.zeros((0, 2))
    t = kfr.index(f); m = (Kb["cls"] == "shadow") & Kb["ok"][t]; p = Kb["tracks"][t][m].astype(float)
    if "full" in coords: p[:, 0] -= 235
    return p
def real_dip(d, x, y):
    """real clump contrast in LINEAR light: 1 - median(9 px disc at the clump) / median(ring 30-50 px, below the border)"""
    r = np.hypot(xx0 - x, yy0 - y); below = yy0 > d["b"][None, :] + 3; c = np.median(d["Y"][(r < 9) & below]); bg = np.median(d["Y"][(r > 30) & (r < 50) & below & ~d["spec"]]); return float(1 - c / bg)
SH = {}; THR = 0.7   # geometric shadow of the SOURCE alone: source-only full / no-lash < 0.7 (a cast shadow, independent of the fitted intensity)
for f, d in DATA.items():
    sil = cv2.dilate(silhouette(f).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); d["sil"] = sil; below = yy0 > d["b"][None, :] + 3
    for i in range(NB + 1):
        key = f"src_{LAB[i]}" if i < NB else "LED"
        ratio = (d["src"][i] / np.maximum(d["src_nl"][i], 1e-12)) if i < NB else (d["led"] / np.maximum(d["led_nl"], 1e-12))
        sm = (ratio < THR) & below & ~sil; d[f"shadow_{key}"] = sm; dist = cv2.distanceTransform((~sm).astype(np.uint8), cv2.DIST_L2, 5); e = {}
        if f in CLUMP:
            x, y = CLUMP[f]; win = (np.hypot(xx0 - x, yy0 - y) < 15) & ~sil; e["clump_src_ratio_min_r15"] = float(ratio[win].min()) if win.any() else None
            e["clump_dist_to_shadow_px"] = float(dist[y, x]); e["real_clump_dip_linear"] = real_dip(d, x, y)
            n_, lab_, st_, cen_ = cv2.connectedComponentsWithStats(sm.astype(np.uint8)); k_ = [k for k in range(1, n_) if st_[k, 4] > 30]
            if k_:
                kk = min(k_, key=lambda k: np.hypot(cen_[k][0] - x, cen_[k][1] - y)); e["nearest_shadow_blob_centroid"] = [float(cen_[kk][0]), float(cen_[kk][1])]; e["nearest_blob_offset_px"] = [float(cen_[kk][0] - x), float(cen_[kk][1] - y)]
        P = cot_shadows(f); P = P[(P[:, 0] > d["cx"] + 250) & (P[:, 0] < 1450) & (P[:, 1] > 0) & (P[:, 1] < 1079)] if len(P) else P
        if len(P):
            xi, yi = P[:, 0].astype(int), P[:, 1].astype(int); e["cotracker_shadow_n"] = int(len(P)); e["cotracker_within_10px"] = float(np.mean(dist[yi, xi] < 10))
            ctl = d["S"] & ~sil; e["control_S_within_10px"] = float(np.mean(dist[ctl] < 10))
        if os.path.exists(f"{SQ}/shadowq_f{f}_mask.npy"):
            q = np.load(f"{SQ}/shadowq_f{f}_mask.npy").astype(bool) & d["S"] & ~sil; c = d["S"] & ~sil & ~cv2.dilate(q.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            e["streak_px"] = int(q.sum()); e["streak_within_6px"] = float(np.mean(dist[q] < 6)) if q.any() else None; e["control_within_6px"] = float(np.mean(dist[c] < 6))
        dip = 1 - ratio; ctl2 = d["S"] & ~sil
        if f in CLUMP: x, y = CLUMP[f]; e["clump_dip_source_alone_r9"] = float(np.median(dip[(np.hypot(xx0 - x, yy0 - y) < 9) & ~sil])) if ((np.hypot(xx0 - x, yy0 - y) < 9) & ~sil).any() else None
        if os.path.exists(f"{SQ}/shadowq_f{f}_mask.npy"): e["streak_mean_dip"] = float(dip[q].mean()) if q.any() else None; e["control_mean_dip"] = float(dip[c].mean())
        e["S_mean_dip"] = float(dip[ctl2].mean()); e["S_p95_dip"] = float(np.percentile(dip[ctl2], 95))
        if i < NB:   # the least-squares composite (eye region): predicted shadow dip at the clump / in the streaks
            Mf_, Mn_ = composite(d, f"eye_{LAB[i]}"); cd = 1 - Mf_ / np.maximum(Mn_, 1e-12)
            if f in CLUMP: e["clump_dip_composite_r9"] = float(np.median(cd[(np.hypot(xx0 - x, yy0 - y) < 9) & ~sil]))
            if os.path.exists(f"{SQ}/shadowq_f{f}_mask.npy") and q.any(): e["streak_dip_composite"] = float(cd[q].mean()); e["control_dip_composite"] = float(cd[c].mean())
            e["hp_corr_S_source_alone_vs_real"] = float(np.corrcoef(hp(d["src"][i])[ctl2], hp(d["Y"])[ctl2])[0, 1])
        e["shadow_px_in_S"] = int((sm & d["S"]).sum()); e["shadow_px_below_border"] = int(sm.sum()); SH.setdefault(key, {})[f] = e
RES["shadows"] = SH; RES["shadow_threshold_source_only_ratio"] = THR
for k in SH: print(k, {f: {a: (round(v, 2) if isinstance(v, float) else v) for a, v in e.items()} for f, e in SH[k].items()}, flush=True)
# ---------------- band profile under the border (image-right sclera)
def band(Y, d):
    out = []
    for dd in range(0, 121, 4):
        xs = np.arange(int(d["cx"] + 250), int(min(d["xb"] - 10, 1440))); ys = (d["b"][xs] + dd).astype(int); ok = (ys < 1080) & ~d["spec"][np.clip(ys, 0, 1079), xs]
        out.append(float(np.median(Y[ys[ok], xs[ok]])) if ok.sum() > 10 else np.nan)
    o = np.array(out); return (o / np.nanmedian(o[-5:])).tolist()
RES["band"] = {}
for f, d in DATA.items():
    RES["band"][f] = dict(d_px=list(range(0, 121, 4)), real=band(d["Y"], d), **{k: band(composite(d, k)[0], d) for k in RES["fits"]})
# ---------------- feyn iris top/bottom (coordinator's per-angle code, as feyn_render.py)
def feyn(g, d, geom=None):
    cx, cy, r = blob(g) if geom is None else geom   # model: the REAL blob geometry (the raster pupil backdrop is lit by a near-axis source, so the model pupil is not < 45 grey)
    ys = lambda x: np.interp(x, X, d["b"]); out_ = []
    for t in np.deg2rad(np.arange(0, 360, 3)):
        dx, dy = np.cos(t), -np.sin(t); rr = np.arange(r - 35, r + 35, 0.5); Xs = cx + rr * dx; Ys = cy + rr * dy
        ok = (Xs > 1) & (Xs < g.shape[1] - 2) & (Ys > 1) & (Ys < g.shape[0] - 2)
        if ok.sum() < 100: out_.append((np.nan, np.nan, np.nan)); continue
        xi = Xs.astype(int); yi = Ys.astype(int); fx = Xs - xi; fy = Ys - yi
        pp = g[yi, xi] * (1 - fx) * (1 - fy) + g[yi, xi + 1] * fx * (1 - fy) + g[yi + 1, xi] * (1 - fx) * fy + g[yi + 1, xi + 1] * fx * fy
        pp = np.convolve(pp, np.ones(5) / 5, 'same'); dd = np.gradient(pp); kk = np.argmax(dd[5:-5]) + 5
        ex, ey = cx + rr[kk] * dx, cy + rr[kk] * dy; out_.append((rr[kk], pp[min(kk + 30, len(pp) - 1)], ey < ys(ex) + 5))
    o = np.array(out_, float); deg = np.arange(0, 360, 3); top = (deg >= 60) & (deg <= 120); bot = (deg >= 240) & (deg <= 300); vis = o[:, 2] == 0
    it = float(np.nanmedian(o[top & vis, 1])) if (top & vis).sum() > 3 else np.nan; ib = float(np.nanmedian(o[bot, 1])); return dict(gap=float((cy - r) - ys(cx)), top_bot=it / ib)
REAL_CURVE = {r_["frame"]: r_ for r_ in json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/feynman/edge_vs_gap_fixedborder.json"))}
RES["feyn"] = {}
for f, d in DATA.items():
    RES["feyn"][f] = dict(real=feyn(d["g"], d), real_curve_json=dict(gap=REAL_CURVE[f]["gap"], top_bot=REAL_CURVE[f]["iris_top"] / REAL_CURVE[f]["iris_bot"]) if f in REAL_CURVE else None,
                          **{k: feyn(enc(composite(d, k)[0]), d, (d["cx"], d["cy"], d["rp"])) for k in RES["fits"]})
# ---------------- fan gradient (fan_atlas convention: log(grey - 3), u nasal = image right, v down, per 0.1 limbus radius)
def fan(g, d, RL=391.0):
    yy, xx = np.mgrid[0:1080, 0:1451]; u = (xx - d["cx"]) / RL; v = (yy - d["cy"]) / RL; rr = np.hypot(u, v)
    A = (rr > 0.65) & (rr < 0.9) & (yy > d["b"][None, :] + 5) & ~d["spec"] & (g > 4)
    L = np.log(cv2.GaussianBlur(np.clip(g - 3, 1, None).astype(np.float32), (0, 0), 8)); k, *_ = np.linalg.lstsq(np.c_[np.ones(A.sum()), u[A] / 0.1, v[A] / 0.1], L[A], rcond=None)
    return [float(k[1]), float(k[2])]
RES["fan"] = {f: dict(real=fan(d["g"], d), **{k: fan(enc(composite(d, k)[0]), d) for k in RES["fits"]}) for f, d in DATA.items()}
RES["fan_atlas_BN070622_L"] = [0.008, 0.025]
# ---------------- glint of the source
def mirror_point(Lp, gaze=(0.0, 0.0)):
    cc = G.gaze_rot(gaze) @ np.array([0, 0, G.COR_Z]); best = None
    def resid(th, ph):
        n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)]); P = cc + G.COR_R * n; a = (G.C - P) / np.linalg.norm(G.C - P); l = (Lp - P) / np.linalg.norm(Lp - P); h = a + l; h /= np.linalg.norm(h); return P, n, h
    from scipy.optimize import minimize
    def cost(p): P, n, h = resid(*p); return np.sum((n - h) ** 2)
    o = minimize(cost, [0.1, 1.5], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-14, maxiter=4000)); P, n, h = resid(*o.x); return P
RES["glint"] = {}
MED531 = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/_scratch/f531_median_516_546.npy").astype(np.float32)
def nasal_led_flux(d):
    """real nasal LED glint (image-right of the two big glints on the cornea) flux in LINEAR light over its 31 px box minus the local
    median: a LOWER bound (the core saturates at 255)"""
    g = d["g"]; m = ((g > 200) & (np.hypot(xx0 - d["cx"], yy0 - d["cy"]) < 380) & (yy0 > d["b"][None, :] + 15)).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    k = [i for i in range(1, n) if st[i, 4] >= 15]; k = max(k, key=lambda i: cen[i][0]); x, y = int(cen[k][0]), int(cen[k][1])
    Y = d["Y"]; box = Y[y - 15:y + 16, x - 15:x + 16]; bg = np.median(Y[y - 30:y + 31, x - 30:x + 31]); return float(np.sum(np.clip(box - bg, 0, None))), [x, y], float(bg)
SIG = 3.6   # px, the pupil-edge blur (LASH_MATCH/depth calibration): a point glint's image
for f, d in DATA.items():
    flux, pos, _ = nasal_led_flux(d); e = dict(nasal_led_glint_px=pos, nasal_led_flux_linear_lowerbound=flux)
    for i, lb in enumerate(LAB):
        Pm = mirror_point(np.array(POS[i])); rpx = (G.COR_R / 2) * np.radians(ALPHA[i]) * 66.8; q, _ = G.proj(Pm); x, y = int(round(q[0])), int(round(q[1]))
        for reg in ("eye", "globe"):
            ba = (RES["fits"][f"{reg}_{lb}"]["b_over_a"] or 0.0) * (np.pi * np.sin(np.radians(ALPHA[i])) ** 2 * J.get("basisAreaNits", 1.0) / (345.0 / 33.0 ** 2) if ALPHA[i] > 0 else 1.0)   # -> irradiance at the eye relative to the nasal LED (area: E = L pi sin^2 alpha; point basis: 345 cd x (r/33)^2) bgl = float(np.median(d["Y"][y - 20:y + 21, x - 20:x + 21])); pk = ba * flux / (np.pi * rpx ** 2 + 2 * np.pi * SIG ** 2)   # point: blur only; disc source: the corneal image disc of radius (R/2) alpha
            bgl = float(np.median(d["Y"][y - 20:y + 21, x - 20:x + 21])); pk = ba * flux / (np.pi * rpx ** 2 + 2 * np.pi * SIG ** 2)   # point: blur only; disc source: corneal image disc of radius (R/2) alpha
            e[f"{reg}_{lb}"] = dict(irradiance_rel_nasal_led=ba, predicted_peak_over_bg_grey_lowerbound=float(enc(bgl + pk) - enc(bgl)))
        gr = d["g"]; loc = gr[y - 3:y + 4, x - 3:x + 4].max() - np.median(gr[y - 20:y + 21, x - 20:x + 21])
        e[f"{lb}_px"] = [float(q[0]), float(q[1])]; e[f"{lb}_real_peak_over_bg_grey"] = float(loc); e[f"{lb}_real_sd_grey"] = float(np.std(gr[y - 20:y + 21, x - 20:x + 21]))
        e[f"{lb}_inside_pupil"] = bool(np.hypot(x - d["cx"], y - d["cy"]) < d["rp"])
        if f == 531: e[f"{lb}_median31_peak_over_bg_grey"] = float(MED531[y - 3:y + 4, x - 3:x + 4].max() - np.median(MED531[y - 20:y + 21, x - 20:x + 21])); e[f"{lb}_median31_sd_grey"] = float(np.std(MED531[y - 20:y + 21, x - 20:x + 21]))
    RES["glint"][f] = e
json.dump(RES, open(f"{D}/result_{TAG}g{GAM:.2f}.json", "w"), indent=1, default=float)
np.save(f"{D}/_scratch/cache_keys.npy", np.array(list(RES["fits"])))
print(json.dumps(dict(shadows=SH, feyn=RES["feyn"], fan=RES["fan"], glint=RES["glint"]), indent=0, default=float)[:6000])
