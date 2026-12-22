"""v6 SEQUENCE FIT (blink-85 reopening, L Scratch 90..103), one goggle-frame model fitted jointly to all frames:
  parameters: lid rotation phi_t per frame (about the globe's horizontal axis; prior = the border's lid angle, sd 2 deg; the
              reference frame's phi fixed), per-lash height scale s_l (3D lash = root A + s_l (defocus shape - A); s = 1 is the
              defocus solution, prior sd 1), ONE point light source L (az, el, log r in the goggle frame);
  eye pose per frame: gaze from pupil + glints (v5_epochs.pose_of) applied to the cornea when casting (input, cue 3 used as such);
  cues (residuals):
   (1) PARALLAX: every lash point, rotated to frame t and projected, must lie on a dark lash ridge of frame t (distance transform
       of the frame's lash map, sigma 3 px, soft-L1);
   (2) SHADOW SWEEP: every lid-borne shadow blob of frame t (connected components of the v6_seq_data mask, >= 12 px; centroid)
       must have a cast lash shadow (lash point -> away from L -> globe) nearby: soft-min distance over all lash points, sigma 5 px;
   (6) MOTION BLUR: in the moving frames, a lash point's cross-section broadens by the box length b = e |v_perp| (exposure e
       x the image speed across the lash); v from the model (d proj / d phi x phi rate), e calibrated on the lid border (border
       line blur vs its frame-to-frame displacement); measured b from the cross-section sigma vs the reference frame.
  Fits: A (1) | B (1)+(6) | C (2) alone (s = 1, phi = border) | D (1)+(2) | E (1)+(2)+(6); parameter sd from the Jacobian.
  Not implemented here: (4) occlusion order, (5) shading vs gap. usage: v6_seq_fit.py [focus=70]"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, lash_detect as LD, lash_depth as LDp, lash_v3_f531 as V3, v4_epochs as E4, blur as BL, coords as K
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4"; CLIP = "BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch"; KEY = f"v6_{CLIP}_89_103"
REF = 99; LASH_FR = list(range(90, 104)); SH_FR = list(range(93, 104)); FAST = [91, 92, 93, 94, 95]
FOCUS = float(sys.argv[1]) if len(sys.argv) > 1 else 70.0
Z = np.load(f"{OUT}/{KEY}_seq.npz"); INFO = json.load(open(f"{OUT}/{KEY}_seq.json")); FR = list(Z["frames"]); X = np.arange(1451.0)
def idx(t): return FR.index(t)
def theta(t): return INFO[str(t)]["theta"]
def gaze(t): return tuple(INFO[str(t)]["gaze"])

# ---------------- reference lashes (median of the steady frames 98..103) + defocus depth
def ref_lashes():
    G.DEFAULT_GAZE = gaze(REF); med = np.median([Z["gray"][idx(t)].astype(np.float32) for t in range(98, 104)], 0); gm = np.clip(med, 0, 255).astype(np.uint8)
    b = LD.BorderFn(X, Z["border"][idx(REF)]); p = tuple(INFO[str(REF)]["pupil"]); cal = json.load(open(f"{LDp.OUT}/calibration.json"))
    lashes, yl = V3.detect_all(gm, b, p); R = V3.depth_for(lashes, gm, b, cal, FOCUS)
    R = [r for r in R if r["l"]["rooted"] and r["n_good"] >= 0.5 * len(r["q"]) and r["q"][:, 0].mean() > p[0] - 100]   # nasal half + centre: where the shadows are
    return R, gm
# ---------------- data maps
DTL = {t: cv2.distanceTransform((~Z["lash"][idx(t)]).astype(np.uint8), cv2.DIST_L2, 3) for t in LASH_FR}
def blobs(t):
    m = Z["shadow"][idx(t)].astype(np.uint8); n, lab, st, cen = cv2.connectedComponentsWithStats(m); return np.array([cen[k] for k in range(1, n) if st[k, 4] >= 12])
BLOBS = {t: blobs(t) for t in SH_FR}
def sample(D, q):
    return map_coordinates(D, [np.clip(q[:, 1], 0, 1079), np.clip(q[:, 0], 0, 1450)], order=1, mode="nearest")

# ---------------- model
class Model:
    def __init__(s, R):
        s.R = R; s.A = np.array([r["l"]["A"] for r in R]); s.D = [r["P3"][1:] - r["P3"][0] for r in R]   # offsets from the root
        s.lid = np.concatenate([[i] * len(d) for i, d in enumerate(s.D)]); s.off = np.vstack(s.D); s.n = len(R)
        s.q_ref = np.vstack([r["q"] for r in R]); s.tan = np.vstack([np.gradient(r["q"], axis=0) for r in R]); s.tan /= np.linalg.norm(s.tan, axis=1, keepdims=True) + 1e-9
        s.tf = [t for t in LASH_FR if t != REF]
    def unpack(s, p):
        phi = dict(zip(s.tf, p[:len(s.tf)])); phi[REF] = theta(REF); sl = p[len(s.tf):len(s.tf) + s.n]; L = p[len(s.tf) + s.n:]; return phi, sl, L
    def points(s, sl, phi_t):
        P = s.A[s.lid] + sl[s.lid, None] * s.off; return G.rot_x(P, phi_t - theta(REF))
def Lpos(L): a, e, lr = L; return np.exp(lr) * E4.sdir(a, e)

def residuals(p, M, use, blur_data=None, expo=None, fixed=None):
    if fixed is not None: p = fixed(p)
    phi, sl, L = M.unpack(p); out = []
    out.append((np.array([phi[t] - theta(t) for t in M.tf])) / 2.0)          # lid-angle prior from the border
    out.append((sl - 1.0) / 1.0)                                              # height prior (defocus)
    for t in LASH_FR:
        P = M.points(sl, phi[t]); q, _ = G.proj(P)
        if use.get("lash"): d = sample(DTL[t], q); out.append(np.sqrt(2 * (np.sqrt(1 + (d / 3.0) ** 2) - 1)))   # soft-L1 as residual
        if use.get("shadow") and t in SH_FR and len(BLOBS[t]):
            G.DEFAULT_GAZE = gaze(t); Q = E4.cast_pt(P, Lpos(L)); ok = np.all(np.isfinite(Q), 1)
            if ok.sum() < 5: out.append(np.full(len(BLOBS[t]), 5.0)); continue
            qs, _ = G.proj(Q[ok]); dd = np.linalg.norm(BLOBS[t][:, None, :] - qs[None], axis=2); soft = -3.0 * np.log(np.exp(-(dd - dd.min(1, keepdims=True)) / 3.0).sum(1)) + dd.min(1)
            r_ = soft / 5.0; out.append(np.sqrt(2 * (np.sqrt(1 + r_ ** 2) - 1)))
        if use.get("blur") and t in FAST and blur_data is not None:
            dphi = (phi.get(t + 1, phi[t]) - phi.get(t - 1, phi[t])) / 2.0; Pa = M.points(sl, phi[t] - 0.5); Pb = M.points(sl, phi[t] + 0.5)
            v = (G.proj(Pb)[0] - G.proj(Pa)[0]) * dphi; nrm = np.c_[-M.tan[:, 1], M.tan[:, 0]]; vperp = np.abs((v * nrm).sum(1))
            bm, ok = blur_data[t]; bp = expo * vperp; r_ = np.where(ok, (bp - bm) / (3.0 + 0.3 * bm), 0.0); out.append(r_)
    return np.concatenate(out)

def exposure_calibration():
    """lid border: cross-section sigma (Gaussian dip) per frame at 15 columns vs the static reference; box length b =
    sqrt(12 (s_t^2 - s_ref^2)); border speed |v| from the borders of t-1, t+1; exposure fraction e = median(b / |v|)"""
    cx = INFO[str(REF)]["pupil"][0]; cols = np.linspace(cx + 100, cx + 450, 15); res = []; sref = []
    for t in (100, 101, 102, 103):
        g = Z["gray"][idx(t)].astype(np.float32); bt = Z["border"][idx(t)]
        for x in cols:
            pr = BL.lash_profile(g, np.array([x, np.interp(x, X, bt)]), np.array([1.0, np.gradient(bt)[int(x)]]) / np.hypot(1, np.gradient(bt)[int(x)]))
            if pr and pr["snr"] > 3: sref.append(pr["s"])
    s0 = float(np.median(sref))
    for t in FAST:
        g = Z["gray"][idx(t)].astype(np.float32); bt = Z["border"][idx(t)]; vb = (Z["border"][idx(t + 1)] - Z["border"][idx(t - 1)]) / 2.0
        for x in cols:
            sl_ = np.gradient(bt)[int(x)]; pr = BL.lash_profile(g, np.array([x, np.interp(x, X, bt)]), np.array([1.0, sl_]) / np.hypot(1, sl_), half=40)
            v = abs(vb[int(x)]) / np.hypot(1, sl_)   # speed across the border line
            if pr and pr["snr"] > 3 and v > 5: res.append((t, x, pr["s"], v, np.sqrt(12 * max(pr["s"] ** 2 - s0 ** 2, 0))))
    R = np.array(res); e = float(np.median(R[:, 4] / R[:, 3])) if len(R) else np.nan
    per = {int(t): dict(n=int((R[:, 0] == t).sum()), speed=float(np.median(R[R[:, 0] == t, 3])), blur_len=float(np.median(R[R[:, 0] == t, 4])), e=float(np.median(R[R[:, 0] == t, 4] / R[R[:, 0] == t, 3]))) for t in np.unique(R[:, 0])}
    return e, s0, per

def lash_blur_data(M, sl0, phi0):
    """measured box length per lash point in the fast frames: cross-section sigma at the model-predicted position (initial
    parameters) vs the same point's sigma in the reference frame; ok = both fits good"""
    gref = np.median([Z["gray"][idx(t)].astype(np.float32) for t in range(98, 104)], 0); sr = []
    for q, tg in zip(M.q_ref, M.tan):
        pr = BL.lash_profile(gref, q, tg); sr.append(pr["s"] if LDp.good_prof(pr) else np.nan)
    sr = np.array(sr); D = {}
    for t in FAST:
        g = Z["gray"][idx(t)].astype(np.float32); P = M.points(sl0, phi0[t]); q, _ = G.proj(P); bm = np.full(len(q), np.nan)
        for k in range(len(q)):
            if not np.isfinite(sr[k]): continue
            pr = BL.lash_profile(g, q[k], M.tan[k], half=30)
            if pr and pr["snr"] > 3 and pr["es"] < 0.5 * pr["s"]: bm[k] = np.sqrt(12 * max(pr["s"] ** 2 - sr[k] ** 2, 0))
        D[t] = (np.nan_to_num(bm), np.isfinite(bm))
    return D

def fit(M, p0, use, blur_data=None, expo=None, free=None):
    n = len(p0); free = np.ones(n, bool) if free is None else free; base = p0.copy()
    def fx(pf): p = base.copy(); p[free] = pf; return p
    r = least_squares(lambda pf: residuals(fx(pf), M, use, blur_data, expo), p0[free], method="trf", x_scale="jac", max_nfev=60, diff_step=1e-3)
    J = r.jac; dof = max(len(r.fun) - free.sum(), 1); s2 = 2 * r.cost / dof
    try: cov = np.linalg.pinv(J.T @ J) * s2; sd = np.sqrt(np.diag(cov))
    except Exception: sd = np.full(free.sum(), np.nan)
    p = fx(r.x); sdf = np.full(n, np.nan); sdf[free] = sd; return p, sdf, r

def main():
    R, gm = ref_lashes(); M = Model(R); print("reference lashes (rooted, nasal half)", M.n, "points", len(M.off), flush=True)
    phi_b = np.array([theta(t) for t in M.tf]); s0 = np.ones(M.n)
    # source start: coarse grid on the shadow cue alone (s = 1, phi = border)
    best = None
    for a in np.arange(-80, 81, 8.0):
        for e in np.arange(-40, 41, 8.0):
            for lr in np.log([35.0, 70.0, 150.0]):
                c = np.sum(residuals(np.r_[phi_b, s0, a, e, lr], M, dict(shadow=True)) ** 2)
                if best is None or c < best[0]: best = (c, a, e, lr)
    print("grid start source az %.0f el %.0f r %.0f" % (best[1], best[2], np.exp(best[3])), flush=True)
    p0 = np.r_[phi_b, s0, best[1], best[2], best[3]]; n = len(p0); nphi = len(M.tf)
    e, sref, per = exposure_calibration(); print("exposure fraction e = %.3f (border static sigma %.2f px)" % (e, sref), per, flush=True)
    BD = lash_blur_data(M, s0, dict(zip(M.tf, phi_b)) | {REF: theta(REF)})
    onlyL = np.zeros(n, bool); onlyL[-3:] = True; noL = np.ones(n, bool); noL[-3:] = False
    fits = {}
    fits["A_parallax"] = fit(M, p0, dict(lash=True), free=noL)
    fits["B_parallax+blur"] = fit(M, p0, dict(lash=True, blur=True), BD, e, free=noL)
    fits["C_shadow_only"] = fit(M, p0, dict(shadow=True), free=onlyL)
    # multi-start for the heights (a global s = 0.6 scored lower than the s = 1 start on the parallax cost)
    pA2 = p0.copy(); pA2[nphi:nphi + M.n] = 0.6; fA2 = fit(M, pA2, dict(lash=True), free=noL)
    if fA2[2].cost < fits["A_parallax"][2].cost: fits["A_parallax"] = fA2
    pB2 = p0.copy(); pB2[nphi:nphi + M.n] = 0.6; fB2 = fit(M, pB2, dict(lash=True, blur=True), BD, e, free=noL)
    if fB2[2].cost < fits["B_parallax+blur"][2].cost: fits["B_parallax+blur"] = fB2
    fits["D_parallax+shadow"] = fit(M, fits["A_parallax"][0].copy(), dict(lash=True, shadow=True))
    fits["E_all"] = fit(M, fits["D_parallax+shadow"][0].copy(), dict(lash=True, shadow=True, blur=True), BD, e)
    # bootstrap over lashes (resampled with replacement; full refit of the D model from the D solution): source spread
    global BOOT; BOOT = []; rng = np.random.default_rng(7); pD = fits["D_parallax+shadow"][0]
    for bi in range(12):
        pick = rng.choice(M.n, M.n, replace=True); Rb = [R[i] for i in pick]; Mb = Model(Rb); pb = np.r_[pD[:nphi], pD[nphi:nphi + M.n][pick], pD[-3:]]
        try: pr, _, _ = fit(Mb, pb, dict(lash=True, shadow=True)); BOOT.append([pr[-3], pr[-2], float(np.exp(pr[-1]))])
        except Exception as ex: print("boot fail", ex)
    print("bootstrap source az/el/r mean", np.mean(BOOT, 0).round(1), "sd", np.std(BOOT, 0).round(1), flush=True)
    rep = dict(focus=FOCUS, ref=REF, frames_lash=LASH_FR, frames_shadow=SH_FR, n_lashes=M.n, exposure_fraction=e, exposure_per_frame=per, border_theta={t: theta(t) for t in LASH_FR}, fits={})
    for k, (p, sd, r) in fits.items():
        phi, sl, L = M.unpack(p); _, ssd, Lsd = M.unpack(sd); Lp = Lpos(L)
        res_lash = {t: float(np.median(sample(DTL[t], G.proj(M.points(sl, phi[t]))[0]))) for t in LASH_FR}
        res_sh = {}
        for t in SH_FR:
            G.DEFAULT_GAZE = gaze(t); Q = E4.cast_pt(M.points(sl, phi[t]), Lp); ok = np.all(np.isfinite(Q), 1)
            if ok.sum() and len(BLOBS[t]): qs, _ = G.proj(Q[ok]); res_sh[t] = float(np.median(np.linalg.norm(BLOBS[t][:, None] - qs[None], axis=2).min(1)))
        rep["fits"][k] = dict(phi={t: float(phi[t]) for t in LASH_FR}, phi_sd={t: (float(sd[i]) if np.isfinite(sd[i]) else None) for i, t in enumerate(M.tf)},
                              s=sl.tolist(), s_sd=[None if not np.isfinite(v) else float(v) for v in ssd], source_az_el_r=[float(L[0]), float(L[1]), float(np.exp(L[2]))],
                              source_sd_az_el_logr=[None if not np.isfinite(v) else float(v) for v in Lsd], source_xyz_mm=Lp.tolist(), cost=float(r.cost), nres=len(r.fun),
                              median_lash_residual_px=res_lash, median_shadow_blob_residual_px=res_sh)
        print(k, "source az %.1f el %.1f r %.0f (sd %s)" % (L[0], L[1], np.exp(L[2]), np.round(Lsd, 2)), "| s median %.2f (sd med %.2f)" % (np.median(sl), np.nanmedian(ssd)), "| phi", {t: round(phi[t], 1) for t in (91, 93, 95)}, "| lash res", {t: round(v, 1) for t, v in res_lash.items() if t in (91, 93, 95, 99)}, "| shadow res", {t: round(v, 1) for t, v in res_sh.items() if t in (93, 95, 99)}, flush=True)
    rep["bootstrap_D_source_az_el_r"] = dict(values=BOOT, mean=np.mean(BOOT, 0).tolist(), sd=np.std(BOOT, 0).tolist())
    rep["lash_heights"] = []
    pE = fits["E_all"][0]; phiE, slE, LE = M.unpack(pE)
    for i, r in enumerate(R):
        P = r["P3"]; Ps = P[0] + slE[i] * (P - P[0]); fw = float(((Ps - Ps[0]) @ np.array([0, 0, -1.0])).max()); n_ = (P[0] / np.linalg.norm(P[0]))
        rep["lash_heights"].append(dict(lash=i, root_px=r["q"][0].tolist(), s=float(slE[i]), length_mm=float(np.linalg.norm(np.diff(Ps, axis=0), axis=1).sum()), max_height_above_globe_mm=float((np.linalg.norm(Ps, axis=1) - 12.0).max()), forward_reach_mm=fw))
    json.dump(rep, open(f"{OUT}/v6_seq_fit_focus{int(FOCUS)}.json", "w"), indent=1)
    export_pairs(M, pE); figure(M, R, fits, rep)

def export_pairs(M, p):
    phi, sl, L = M.unpack(p); Lp = Lpos(L); off = K.picture_offset(f"D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/{CLIP}.mp4"); pairs = {}
    for t in SH_FR:
        G.DEFAULT_GAZE = gaze(t); P = M.points(sl, phi[t]); q, _ = G.proj(P); Q = E4.cast_pt(P, Lp); ok = np.all(np.isfinite(Q), 1); B = BLOBS[t]
        if not len(B) or not ok.any(): continue
        qs, _ = G.proj(Q[ok]); dd = np.linalg.norm(B[:, None] - qs[None], axis=2); j = dd.argmin(1); good = dd.min(1) <= 8
        src = np.where(ok)[0][j[good]]; prs = [[float(q[k, 0]), float(q[k, 1]), float(B[b_, 0]), float(B[b_, 1]), int(M.lid[k])] for k, b_ in zip(src, np.where(good)[0])]
        pairs[str(t)] = prs
    full = {t: [K.pic_to_full([p_[:4]], off)[0] for p_ in v] for t, v in pairs.items()}; lashid = {t: [p_[4] for p_ in v] for t, v in pairs.items()}
    json.dump(dict(clip=CLIP, coords="full_frame_px", picture_offset_xy=list(off), frames="clip frame numbers", focus=FOCUS, source_az_el_r=[float(L[0]), float(L[1]), float(np.exp(L[2]))],
                   note="v6 sequence fit (blink-85 reopening): each lid-borne shadow blob paired with the lash point whose shadow, cast from the fitted source with the fitted lid rotation and lash heights, lands nearest (<= 8 px); [lx, ly, sx, sy]; lash_id = reference lash index (same colour in the picture)",
                   pairs=full, lash_id=lashid), open(f"{OUT}/suggested_pairs_{CLIP}_seq85_focus{int(FOCUS)}.json", "w"), indent=1)
    print("pairs", {t: len(v) for t, v in pairs.items()})

def figure(M, R, fits, rep):
    p = fits["E_all"][0]; phi, sl, L = M.unpack(p); Lp = Lpos(L); cols = plt.cm.tab20(np.linspace(0, 1, 20)); show = [91, 92, 93, 94, 95, 96, 97, 99, 101, 103]
    fig = plt.figure(figsize=(22, 13)); gsp = fig.add_gridspec(3, 6)
    for i, t in enumerate(show):
        ax = fig.add_subplot(gsp[i // 5, i % 5]); g = Z["gray"][idx(t)]; cx = int(INFO[str(t)]["pupil"][0]); x0, x1 = cx + 30, min(cx + 760, 1451); y0, y1 = 0, 620
        ax.imshow(g[y0:y1, x0:x1], cmap="gray", extent=[x0, x1, y1, y0]); ax.plot(X, Z["border"][idx(t)], "y--", lw=0.6)
        if t in SH_FR: yy, xx = np.where(Z["shadow"][idx(t)]); m = (xx >= x0) & (xx < x1) & (yy < y1); ax.plot(xx[m], yy[m], ",", color="r", alpha=0.4)
        G.DEFAULT_GAZE = gaze(t); P = M.points(sl, phi[t]); q, _ = G.proj(P); Q = E4.cast_pt(P, Lp)
        for l in range(M.n):
            k = M.lid == l; ax.plot(q[k, 0], q[k, 1], "-", color=cols[l % 20], lw=1.6)
            okk = k & np.all(np.isfinite(Q), 1)
            if okk.any() and t in SH_FR: qs, _ = G.proj(Q[okk]); ax.plot(qs[:, 0], qs[:, 1], ".", color=cols[l % 20], ms=2.5)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_title(f"f{t}  lid {phi[t]:.1f} deg (border {theta(t):.1f})", fontsize=8); ax.axis("off")
    ax = fig.add_subplot(gsp[2, 0:2]); ref = json.load(open(f"{OUT}/v5_intersection.json")) if os.path.exists(f"{OUT}/v5_intersection.json") else None
    if ref:
        A = np.array(ref["70.0"]["maps"]["SUM"]).max(2); ax.imshow(A.T, origin="lower", extent=[E4.AZ[0] - 1.5, E4.AZ[-1] + 1.5, E4.EL[0] - 1.5, E4.EL[-1] + 1.5], cmap="Greys", aspect="auto", alpha=0.7)
    for nm, Lr in G.LEDS_REF.items(): a_, e_ = np.degrees(np.arctan2(-Lr[0], -Lr[2])), np.degrees(np.arcsin(Lr[1] / np.linalg.norm(Lr))); ax.plot(a_, e_, "^" if "nasal" in nm else "v", color="b", ms=9); ax.annotate(nm + " (glint-fit rig LED)", (a_, e_), fontsize=7)
    ax.plot(0.08, 0, "s", color="k"); ax.annotate("camera", (0, 0), fontsize=7)
    mk = {"C_shadow_only": ("o", "orange"), "D_parallax+shadow": ("D", "green"), "E_all": ("*", "red")}
    for k, (m_, c_) in mk.items():
        f_ = rep["fits"][k]; a_, e_, r_ = f_["source_az_el_r"]; sd = f_["source_sd_az_el_logr"]; ax.errorbar(a_, e_, xerr=sd[0] or 0, yerr=sd[1] or 0, fmt=m_, color=c_, ms=10, label=f"{k}: az {a_:+.0f}+-{(sd[0] or 0):.0f}, el {e_:+.0f}+-{(sd[1] or 0):.0f}, r {r_:.0f} mm")
    ax.set_xlim(-90, 90); ax.set_ylim(-45, 45); ax.legend(fontsize=7); ax.set_xlabel("source azimuth about the globe centre (deg, + nasal)"); ax.set_ylabel("elevation (deg)")
    ax.set_title("solved source (goggle frame) over the v5 multi-epoch SUM map (grey, earlier ridges)", fontsize=9)
    ax = fig.add_subplot(gsp[2, 2:4]); ts = rep["frames_lash"]
    ax.plot(ts, [rep["border_theta"][t] for t in ts], "k.-", label="border lid angle")
    for k, c_ in (("A_parallax", "b"), ("E_all", "r")): ax.plot(ts, [rep["fits"][k]["phi"][t] for t in ts], ".-", color=c_, label=f"fitted lid rotation {k}")
    ax.set_xlabel("frame"); ax.set_ylabel("lid angle (deg)"); ax.legend(fontsize=7); ax.set_title(f"lid rotation; exposure fraction from border blur e = {rep['exposure_fraction']:.2f}", fontsize=9)
    ax = fig.add_subplot(gsp[2, 4:6]); x = np.arange(M.n)
    for k, c_, o in (("A_parallax", "b", -0.2), ("B_parallax+blur", "g", 0), ("E_all", "r", 0.2)):
        f_ = rep["fits"][k]; ax.errorbar(x + o, f_["s"], yerr=[v or 0 for v in f_["s_sd"]], fmt=".", color=c_, label=k)
    ax.axhline(1, color="k", lw=0.6, ls=":"); ax.set_xlabel("lash (reference f99, colour order as the frames)"); ax.set_ylabel("height scale s (1 = defocus depth)"); ax.legend(fontsize=7); ax.set_ylim(-1, 4)
    ax.set_title("per-lash height scale: parallax / +blur / all cues vs defocus (s = 1)", fontsize=9)
    fig.suptitle(f"Blink-85 reopening, L Scratch f90-103: one goggle-frame sequence fit (focus {FOCUS:.0f}); lashes and their cast shadows colour-matched; red px = lid-borne shadow mask", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_v6_seq85_fit_focus{int(FOCUS)}.png", dpi=90); plt.close(fig)

if __name__ == "__main__":
    main()
