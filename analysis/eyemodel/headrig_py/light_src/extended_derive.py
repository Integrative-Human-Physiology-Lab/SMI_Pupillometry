"""EXTENDED-SOURCE SIZE FROM THE DATA, before any rendering (2026-12-22, coordinator step 1). BN_070622 LEFT L Scratch. Source
direction fixed at the CoTracker solution az -1, el +10 (geom_bn rig frame). Three independent estimates of the angular RADIUS alpha
of a uniform disc source:
 (a) PENUMBRA. On the f531 31-frame median (linear light, gamma 0.30 / 0.45, black 14) the real lid-borne streak pixels
     (shadow_qualify mask) are cut across (blur.lash_profile, the lash cross-section fit, along the streak's own direction from the
     structure tensor). For each streak point X the caster is the nearest measured 3D lash point (v3 f531 lashes) to the ray X -> source
     (within 0.3 mm); D = |caster - X|. Second moments add: s^2 = sigma_cam^2 + w_img^2/12 + (k * D * alpha / 2)^2, with w_img the lash's
     opaque-equivalent width on the receiver, sigma_cam the camera blur at X (in-focus floor 1.7 px + thin-lens defocus at X's depth),
     k the receiver stretch (image px per mm of shadow width across the streak: px/mm at X x cos(view angle) / cos(incidence)).
     A uniform disc of angular radius alpha, seen from the caster, gives a shadow-edge blur of variance (D alpha)^2 / 4.
 (b) GLINT BOUND. The cornea (R 7.89 mm) images a far source of angular radius alpha as a disc of radius (R/2) alpha (mm) = r_px.
     Its flux = (b/a) x the real nasal-LED glint flux (lower bound: saturated), b/a from the least-squares fit (eye region, gamma
     0.45). Spread over the disc, its grey excess over the pupil must stay below the observed limit (3 grey, the single-frame noise;
     and the 31-frame median: |upper pupil - lower pupil| measured). alpha_min = the smallest alpha that satisfies it.
 (c) IRIS TOP/BOTTOM vs LID. For each frame of the real curve (edge_vs_gap_fixedborder.json; CoTracker borders where they exist) the
     iris top sample point Q (pupil margin + 15 px, real pupil depth 4.48 mm behind the apex) sees the outside world through the
     cornea; the ray from Q that exits the cornea exactly at the lid edge (border back-projected on the cornea) has outside elevation
     el_lim. The lid hides the part of the source above el_lim: visible fraction F = disc segment below el_lim. Fit
     top/bottom = c0 + c1 F((el_lim - el_c) / alpha) -> alpha and el_c (el_c should come out near the CoTracker +10).
usage: extended_derive.py   (repo .venv); writes ../extended_derive.json, ../extended_derive.png"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import geom_bn as G, blur as BL, v4_scan_streaks as S4
D0 = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_src"; DEP = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth"
def sdir(a, e): a, e = np.radians(a), np.radians(e); return np.array([-np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
U = sdir(-1.0, 10.0); OUT = {}
CAL = json.load(open(f"{DEP}/calibration.json")); FPX = CAL["f_px"]; DAP = CAL["D_nominal"]; SFOC = CAL["focus_nominal"]
def cam_sigma(P):
    z = (P - G.C) @ G.Fw; c = DAP * FPX * abs(z - SFOC) / (z * SFOC); return float(np.hypot(1.7, c / 4))
# ------------------------------------------------------------------ (a) penumbra
med = np.load(f"{DEP}/_scratch/f531_median_516_546.npy").astype(np.float32)
q = np.load("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix/shadowq_f531_mask.npy").astype(bool)
LJ = json.load(open(f"{D0}/lashes_own_g0.45.json"))["lashes"]; LP = np.concatenate([np.c_[l["x"], l["y"], l["z"]] for l in LJ if l["frame"] == 531])
LW = np.concatenate([np.full(len(l["x"]), l["width"]) for l in LJ if l["frame"] == 531])
ys, xs = np.nonzero(q); sel = np.arange(0, len(xs), 3); RA = {}
for gam in (0.30, 0.45):
    Y = np.clip(med - 14, 0.5, None) ** (1 / gam); Y = Y / np.percentile(Y, 99.5) * 200
    gx = cv2.Sobel(cv2.GaussianBlur(Y, (0, 0), 3), cv2.CV_32F, 1, 0); gy = cv2.Sobel(cv2.GaussianBlur(Y, (0, 0), 3), cv2.CV_32F, 0, 1)
    Jxx, Jyy, Jxy = (cv2.GaussianBlur(a, (0, 0), 6) for a in (gx * gx, gy * gy, gx * gy)); rows = []
    for k in sel:
        x, y = float(xs[k]), float(ys[k]); th = 0.5 * np.arctan2(2 * Jxy[int(y), int(x)], Jxx[int(y), int(x)] - Jyy[int(y), int(x)]); t = np.array([-np.sin(th), np.cos(th)])   # along the streak
        pr = BL.lash_profile(Y, np.array([x, y]), t)
        if not pr or pr["snr"] < 3 or not (0.8 < pr["s"] < 13) or abs(pr["u0"]) > 3: continue
        X, nX = G.globe_hit(x, y); X = X if X.ndim == 1 else X[0]; nX = nX if nX.ndim == 1 else nX[0]
        dv = LP - X; tt = dv @ U; perp = np.linalg.norm(dv - tt[:, None] * U[None], axis=1); ok = (tt > 0.3) & (perp < 0.3)
        if not ok.any(): continue
        j = np.argmin(np.where(ok, perp, 9)); Dmm = float(tt[j])
        pxmm = FPX / ((X - G.C) @ G.Fw); view = -(G.C - X) / np.linalg.norm(G.C - X)
        nrm_img = np.array([np.cos(th), np.sin(th)])   # across-streak direction in the picture
        # across-streak direction on the surface: tangent plane direction projecting to nrm_img (picture x mirrored: screen x = -x)
        Pa, _ = G.globe_hit(x + 2 * nrm_img[0], y + 2 * nrm_img[1]); Pa = Pa if Pa.ndim == 1 else Pa[0]; dsurf = Pa - X; k_img = 2.0 / np.linalg.norm(dsurf)   # px per mm along the surface
        e = dsurf / np.linalg.norm(dsurf); cos_inc_e = abs(U @ nX) / max(np.sqrt(max(1 - (U @ e) ** 2, 1e-6)), 1e-6)   # penumbra stretch on the surface: 1 / sin(angle between light and the surface direction e) in the plane
        stretch = 1.0 / max(np.sqrt(max(1 - (U @ e) ** 2, 1e-6)), 1e-3)
        sc = cam_sigma(X); w_img = LW[j] * pxmm   # caster width imaged at the receiver scale (shadow of a w-wide hair is w wide before blur)
        var_src = pr["s"] ** 2 - sc ** 2 - w_img ** 2 / 12
        rows.append(dict(x=x, y=y, s=pr["s"], cam=sc, w_img=w_img, D=Dmm, k=k_img * stretch, var_src=var_src, alpha=float(2 * np.sqrt(max(var_src, 0)) / (k_img * stretch * Dmm)) if var_src > 0 else 0.0, snr=pr["snr"]))
    a = np.array([r["alpha"] for r in rows]); RA[gam] = rows
    OUT[f"a_penumbra_g{gam}"] = dict(n=len(rows), alpha_deg_median=float(np.degrees(np.median(a))) if len(a) else None, alpha_deg_q25=float(np.degrees(np.percentile(a, 25))) if len(a) else None,
                                    alpha_deg_q75=float(np.degrees(np.percentile(a, 75))) if len(a) else None, frac_unresolved=float(np.mean(a == 0)) if len(a) else None,
                                    s_px_median=float(np.median([r["s"] for r in rows])) if rows else None, cam_px_median=float(np.median([r["cam"] for r in rows])) if rows else None,
                                    w_img_px_median=float(np.median([r["w_img"] for r in rows])) if rows else None, D_mm_median=float(np.median([r["D"] for r in rows])) if rows else None,
                                    k_px_per_mm_median=float(np.median([r["k"] for r in rows])) if rows else None)
    print("a", gam, OUT[f"a_penumbra_g{gam}"], flush=True)
# ------------------------------------------------------------------ (b) glint bound
R5 = json.load(open(f"{D0}/result_g0.45.json")); ba = R5["fits"]["eye_r364"]["b_over_a"]; flux = float(np.median([R5["glint"][f]["nasal_led_flux_linear_lowerbound"] for f in R5["glint"]]))
gam = 0.45; enc = lambda Yl: Yl ** gam   # grey above black for a linear value (same scaling as the real linear Y = (grey - 14)^(1/gamma))
M = np.load(f"{DEP}/v4/_clip_LScratch_u8.npy", mmap_mode="r"); DEF = S4.defects()
diffs = []
for f in (305, 531, 93, 95, 98):
    g = S4.fill(np.array(M[f]), DEF).astype(np.float32); bl = (cv2.GaussianBlur(np.clip(g, 0, 255).astype(np.uint8), (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(bl); kk = 1 + np.argmax(st[1:, 4])
    cx, cy = cen[kk]; r = np.sqrt(st[kk, 4] / np.pi); yy, xx = np.mgrid[0:1080, 0:1451]; inn = (np.hypot(xx - cx, yy - cy) < r - 20) & (g < 60)
    diffs.append(float(np.median(g[inn & (yy < cy - 40)]) - np.median(g[inn & (yy > cy + 40)])))
lim_haze = max(1.0, float(np.max(np.abs(diffs))) + 1.0)   # grey: upper - lower pupil (where the haze centre 55 px above the centre would sit) + 1 grey margin
RCm = 7.89 / 2; PXMM = 66.8
def alpha_min(lim):
    for a_deg in np.arange(0.5, 90.01, 0.25):
        rpx = RCm * np.radians(a_deg) * PXMM; Ylin = ba * flux / (np.pi * rpx ** 2 + 2 * np.pi * 3.6 ** 2)
        if enc(Ylin) < lim: return float(a_deg)
    return None
OUT["b_glint"] = dict(b_over_a=ba, nasal_led_flux_lowerbound=flux, point_peak_grey=float(enc(ba * flux / (2 * np.pi * 3.6 ** 2))), pupil_upper_minus_lower_grey=diffs,
                      alpha_min_deg_single_frame_3grey=alpha_min(3.0), alpha_min_deg_pupil_uniformity=alpha_min(lim_haze), pupil_limit_grey=lim_haze,
                      note="lower bounds on alpha: the LED flux is saturated (true flux larger -> larger alpha); disc radius on the cornea = (R/2) alpha")
print("b", OUT["b_glint"], flush=True)
# ------------------------------------------------------------------ (c) iris top/bottom vs lid gap
NC = 1.3375; CC = np.array([0, 0, G.COR_Z]); APEX_Z = G.COR_Z - G.COR_R
def refract(d, n, n1, n2):
    d = d / np.linalg.norm(d); c = -n @ d; r = n1 / n2; k = 1 - r * r * (1 - c * c)
    return None if k < 0 else r * d + (r * c - np.sqrt(k)) * n
def exit_ray(Q, el_in):
    """ray from Q (inside the eye) going up-forward at inside elevation el_in (toward -z): exit point on the cornea front + outside direction"""
    d = np.array([0, np.sin(el_in), -np.cos(el_in)]); oc = Q - CC; b = oc @ d; c = oc @ oc - G.COR_R ** 2; t = -b + np.sqrt(b * b - c); P = Q + t * d
    nn = (P - CC) / G.COR_R; o = refract(d, -nn, NC, 1.0); return P, o
REAL = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/feynman/edge_vs_gap_fixedborder.json")); BRD = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/borders.npz")
bkeys = {int(k.split("_f")[1]): k for k in BRD.files}; pts = []
for e in REAL:
    if not e.get("iris_top") or not e.get("iris_bot"): continue
    f = e["frame"]; g = np.array(M[f]); bl = (cv2.GaussianBlur(g, (9, 9), 0) < 45).astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(bl)
    if n < 2: continue
    kk = 1 + np.argmax(st[1:, 4]); cx, cy = cen[kk]; r = e["r"]
    by = float(BRD[bkeys[f]][int(round(cx))]) if f in bkeys else (cy - r) - e["gap"]; gap = (cy - r) - by
    L, _ = G.globe_hit(cx, by); L = L if L.ndim == 1 else L[0]   # lid edge on the cornea / sclera
    yQ = (r + 15) / (PXMM * 1.13); Q = np.array([0.0, yQ, APEX_Z + 4.48])
    # the inside elevation whose exit point lies at the lid edge height -> outside elevation el_lim
    els = np.radians(np.linspace(-20, 80, 801)); ex = [exit_ray(Q, a) for a in els]; yy_ = np.array([p[1] for p, o in ex]); oo = [o for p, o in ex]
    k = np.searchsorted(yy_, L[1]);
    if k <= 0 or k >= len(els) or oo[k] is None: continue
    o = oo[k]; el_lim = float(np.degrees(np.arctan2(o[1], -o[2])))
    pts.append(dict(frame=f, gap=float(gap), el_lim=el_lim, tb=e["iris_top"] / e["iris_bot"], border_src="cotracker" if f in bkeys else "json"))
el = np.array([p["el_lim"] for p in pts]); tb = np.array([p["tb"] for p in pts])
def seg(u):   # visible fraction of a uniform disc below a straight edge at offset u (disc radii) above the centre
    u = np.clip(u, -1, 1); return (np.arccos(-u) + u * np.sqrt(1 - u * u)) / np.pi
def res(p): c0, c1, elc, al = p; return c0 + c1 * seg((el - elc) / al) - tb
fit = least_squares(res, [0.55, 0.4, 10, 10], bounds=([0, 0, -30, 0.5], [1.2, 1.2, 60, 60])); J = fit.jac; cov = np.linalg.inv(J.T @ J) * (fit.fun @ fit.fun) / max(len(tb) - 4, 1); sd = np.sqrt(np.diag(cov))
boot = []; rng = np.random.default_rng(1)
for _ in range(300):
    ii = rng.integers(0, len(tb), len(tb)); fb = least_squares(lambda p: (p[0] + p[1] * seg((el[ii] - p[2]) / p[3]) - tb[ii]), fit.x, bounds=([0, 0, -30, 0.5], [1.2, 1.2, 60, 60])); boot.append(fb.x)
boot = np.array(boot)
OUT["c_topbottom"] = dict(n=len(pts), c0=float(fit.x[0]), c1=float(fit.x[1]), el_centre_deg=float(fit.x[2]), alpha_deg=float(fit.x[3]), sd_jac=sd.tolist(),
                          boot_alpha_deg_q=np.percentile(boot[:, 3], [5, 50, 95]).tolist(), boot_elc_deg_q=np.percentile(boot[:, 2], [5, 50, 95]).tolist(), rms=float(np.sqrt(np.mean(fit.fun ** 2))), points=pts)
print("c", {k: v for k, v in OUT["c_topbottom"].items() if k != "points"}, flush=True)
json.dump(OUT, open(f"{D0}/extended_derive.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for gam, c in ((0.30, "C0"), (0.45, "C1")):
    a = np.degrees([r["alpha"] for r in RA[gam]]); ax[0].hist(a, bins=np.arange(0, 40, 1), alpha=0.5, color=c, label=f"gamma {gam}: median {np.median(a):.1f} deg (n {len(a)})")
ax[0].set_xlabel("alpha (deg) per streak cross-section"); ax[0].set_title("(a) penumbra of the real f531 streaks vs caster distance"); ax[0].legend(fontsize=8)
A = np.arange(0.5, 60, 0.5); gp = [enc(ba * flux / (np.pi * (RCm * np.radians(a) * PXMM) ** 2 + 2 * np.pi * 3.6 ** 2)) for a in A]
ax[1].semilogy(A, gp); ax[1].axhline(3, color="k", ls="--", label="single-frame limit 3 grey"); ax[1].axhline(lim_haze, color="r", ls=":", label=f"pupil uniformity {lim_haze:.1f} grey")
ax[1].set_xlabel("alpha (deg)"); ax[1].set_ylabel("predicted corneal-reflection grey (lower bound)"); ax[1].set_title(f"(b) glint of a disc source, b/a {ba:.3f}"); ax[1].legend(fontsize=8)
src = np.array([p["border_src"] == "cotracker" for p in pts]); ax[2].plot(el[~src], tb[~src], "k.", ms=4, label="real (json border)"); ax[2].plot(el[src], tb[src], "b.", ms=5, label="real (CoTracker border)")
ee = np.linspace(el.min() - 5, el.max() + 5, 300); ax[2].plot(ee, fit.x[0] + fit.x[1] * seg((ee - fit.x[2]) / fit.x[3]), "r-", label=f"disc occlusion fit: el_c {fit.x[2]:.1f}, alpha {fit.x[3]:.1f} deg")
ax[2].axvline(10, color="g", ls=":", label="CoTracker el +10"); ax[2].set_xlabel("outside elevation of the lid edge seen from the iris top (deg)"); ax[2].set_ylabel("iris top / bottom"); ax[2].set_title("(c) iris top/bottom vs lid"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{D0}/extended_derive.png", dpi=100)
