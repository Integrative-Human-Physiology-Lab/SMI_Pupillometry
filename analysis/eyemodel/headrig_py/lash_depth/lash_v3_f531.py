"""v3 (2026-12-22): BN f531 - more complete lashes at the image-right (nasal) end + a geometric light-direction test against the
lid-borne scleral streaks (Unity agent: shadowq_f531_mask.npy, 1324 px that move with the lid).
 1 multi-frame accumulation: video frames 516..546 of the L Scratch clip (read sequentially; picture = video[:, 235:1686]),
   each registered to f531 by a translation (phase correlation on the log image of the nasal lash window x 820-1250, y 60-330;
   the late-opening lid motion is a translation, measured shifts <= 4 px, NCC after registration >= 0.99), median of the stack.
 2 lashes traced on the median with a lower ridge threshold (84th pct), fissure +-1.9 limbus radii, border = the lash job's 531
   contour (linear inside, end-slope outside); chains rooted within 45 px of the lash line, plus (nasal window x > 850) free
   chains rooted anywhere, flagged rooted=False.
 3 depth per point: the defocus pipeline (lash_depth.py stage C machinery) on the median image, focus 70 and 71 variants; smooth
   depth profile + stats (lash_smooth.py).
 4 geometric test, no rendering: for every lash point P and every streak point X (camera ray x globe), the light direction
   u = (P - X)/|P - X| that puts P's shadow on X. (a) pair vote: histogram of u over all pairs, divided by the same histogram for
   CONTROL points (non-streak sclera pixels in the same band, same count) -> enrichment map; (b) coverage: for each direction u on
   a grid, cast every lash point's shadow along -u onto the globe and score streak coverage (fraction of streak pixels within
   3 px of a cast shadow) minus control coverage. Peaks + bootstrap over lashes (200 draws) -> uncertainty.
 5 exports: BN_lashes_3d_for_job_v3.json (v2 entries + the new f531 lashes, frame 531, id f531v3_*), auto_pairs_f531_v3.json
   (GUI pair format, the lash->streak pairs implied by the coverage peak), pictures.
usage: lash_v3_f531.py"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, lash_detect as LD, blur as BL, lash_depth as LDp, lash_smooth as SM
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
V3VID = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4"
OUT = LDp.OUT; MF = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix"
VID = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4"
FRAMES = range(516, 547); X0V = 235; REG = (820, 1250, 60, 330)

def stack_median():
    cache = f"{OUT}/_scratch/f531_median_516_546.npy"
    if os.path.exists(cache): return np.load(cache)
    cap = cv2.VideoCapture(VID); V = {}; i = 0
    while i <= max(FRAMES):
        ok, im = cap.read()
        if not ok: break
        if i in FRAMES: V[i] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, X0V:X0V + G.W].astype(np.float32)
        i += 1
    Lg = lambda g: np.log(g + 12.0); x0, x1, y0, y1 = REG; R = Lg(V[531])[y0:y1, x0:x1]; win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F); S = []
    for f in FRAMES:
        (dx, dy), _ = cv2.phaseCorrelate(R, Lg(V[f])[y0:y1, x0:x1], win)
        S.append(cv2.warpAffine(V[f], np.float32([[1, 0, -dx], [0, 1, -dy]]), (G.W, G.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    med = np.median(S, 0).astype(np.float32); np.save(cache, med); return med

def border531():
    fr = [f for f in json.load(open(LDp.JOB_INPUT))["frames"] if f["frame"] == 531][0]; return LD.BorderFn(fr["lidX"], fr["lidY"])

def detect_all(gm, b, p):
    L1, yl, _, _ = LD.detect(gm, b, p, xr=1.9, pct=84, below=0.6)
    L2, _, _, _ = LD.detect(gm, b, p, xr=1.9, pct=84, below=0.6, root_tol=250)
    occ = np.zeros(gm.shape, np.uint8)
    for P_ in L1: cv2.polylines(occ, [P_.astype(np.int32)], False, 1, 7)
    extra = [P_ for P_ in L2 if P_[0][0] > 850 and occ[P_[:, 1].astype(int).clip(0, gm.shape[0] - 1), P_[:, 0].astype(int).clip(0, gm.shape[1] - 1)].mean() < 0.5]
    xs = np.arange(gm.shape[1]).astype(float)
    out = []
    for P_ in L1 + extra:
        P_ = P_[P_[:, 0] < 1300]
        if len(P_) < 25: continue
        x0 = int(np.clip(round(P_[0, 0]), 0, len(xs) - 1)); gap = float(abs(P_[0, 1] - yl[x0]))
        if not np.isfinite(gap): continue
        out.append((P_, x0, gap))
    return out, yl

def depth_for(lashes, gm, b, cal, focus):
    gf = gm.astype(np.float32); xs = np.arange(gm.shape[1]).astype(float); _, A, _ = LD.lash_line(b, xs); c2 = dict(cal); c2["focus_nominal"] = focus; DR = LDp.draws(c2)
    res = []
    for P_, x0, gap in lashes:
        sm, _ = LD.resample(P_, LDp.STEP); pts = []
        for k in range(len(sm)):
            t = sm[min(k + 1, len(sm) - 1)] - sm[max(k - 1, 0)]; t = t / (np.hypot(*t) + 1e-9); pts.append(dict(q=sm[k].tolist(), prof=BL.lash_profile(gf, sm[k], t)))
        rooted = gap <= LD.ROOT_TOL and np.all(np.isfinite(A[x0]))
        l = dict(points=pts, root_col=x0, root_gap_px=gap, A=A[x0].tolist(), rooted=bool(rooted))
        q, d, cosax, lb = LDp.lash_arrays(l); rl = LDp.root_lambda(l, d[0]) if rooted else None; sd0 = 0.3 + 0.02 * gap
        means = []
        for k_, cd in enumerate(DR):
            post = LDp.fb(LDp.emission_defocus(l, cosax, cd), q, lb, rl, sd0); means.append(post @ LDp.LAM)
            if k_ == 0: post0 = post
        means = np.array(means); m0 = post0 @ LDp.LAM; sdr = np.sqrt(np.maximum(post0 @ LDp.LAM ** 2 - m0 ** 2, 0)); sds = means[1:].std(0)
        st, P3, lam_s = SM.lash_v2(np.array(l["A"]) if rooted else None, q, m0, sdr, sds, nmc=60)
        st.pop("raw_points_lam", None); ngood = int(sum(LDp.good_prof(p_["prof"]) for p_ in pts))
        res.append(dict(l=l, q=q, lam=m0, sdr=sdr, sds=sds, lam_s=lam_s, P3=P3, stats=st, n_good=ngood))
    return res

# ---------------- geometric light-direction test
def streak_points():
    m = np.load(f"{MF}/shadowq_f531_mask.npy", allow_pickle=False); y, x = np.where(m)
    X, _ = G.globe_hit(x.astype(float), y.astype(float)); ok = np.all(np.isfinite(X), 1); return np.c_[x, y][ok], X[ok], m

def control_points(m, n, b, seed=1):
    """non-streak pixels on the globe in the same band: below the border, x/y range of the streaks dilated by 60 px, not streak"""
    y, x = np.where(m); yy, xx = np.mgrid[max(y.min() - 60, 0):y.max() + 60, max(x.min() - 60, 0):min(x.max() + 60, G.W)]
    ok = (~m[yy, xx]) & (yy > LD.bord(b, xx) + 8); c = np.c_[xx[ok], yy[ok]]; rng = np.random.default_rng(seed); c = c[rng.choice(len(c), min(n, len(c)), replace=False)]
    X, _ = G.globe_hit(c[:, 0].astype(float), c[:, 1].astype(float)); k = np.all(np.isfinite(X), 1); return c[k], X[k]

def dir_angles(u):
    """direction (toward the light) -> azimuth (deg, + = nasal = -x) and elevation (deg, + = up), about the -z (camera) axis"""
    return np.degrees(np.arctan2(-u[..., 0], -u[..., 2])), np.degrees(np.arctan2(u[..., 1], np.hypot(u[..., 0], u[..., 2])))

AZ = np.arange(-90, 90.01, 2.0); EL = np.arange(-60, 60.01, 2.0)
def pair_vote(Pl, Xs):
    u = Pl[None, :, :] - Xs[:, None, :]; u /= np.linalg.norm(u, axis=-1, keepdims=True); az, el = dir_angles(u.reshape(-1, 3))
    H, _, _ = np.histogram2d(az, el, bins=[np.r_[AZ - 1, AZ[-1] + 1], np.r_[EL - 1, EL[-1] + 1]]); return cv2.GaussianBlur(H, (0, 0), 1.5)

def cast(Pl, u):
    """shadow of points Pl on the globe (sclera U cornea, gaze 0) for light direction u: ray P - t u, first globe entry"""
    d = -u / np.linalg.norm(u); out = np.full((len(Pl), 3), np.nan)
    for c, r in ((np.zeros(3), G.SCL_R), (np.array([0, 0, G.COR_Z]), G.COR_R)):
        oc = Pl - c; bq = oc @ d; cc = (oc * oc).sum(1) - r * r; disc = bq * bq - cc; t = -bq - np.sqrt(np.maximum(disc, 0))
        hit = (disc > 0) & (t > 0); Q = Pl + t[:, None] * d
        better = hit & (~np.all(np.isfinite(out), 1) | (np.linalg.norm(Q - Pl, axis=1) < np.linalg.norm(out - Pl, axis=1)))
        out[better] = Q[better]
    return out

def shadow_raster(Pl, u, r=4):
    Q = cast(Pl, u); ok = np.all(np.isfinite(Q), 1); img = np.zeros((G.H, G.W), np.uint8)
    if ok.any():
        q, _ = G.proj(Q[ok]); qi = np.round(q).astype(int); inb = (qi[:, 0] >= 0) & (qi[:, 1] >= 0) & (qi[:, 0] < G.W) & (qi[:, 1] < G.H); img[qi[inb, 1], qi[inb, 0]] = 1
        img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return img > 0
def udir(a, e): return np.array([-np.sin(np.radians(a)) * np.cos(np.radians(e)), np.sin(np.radians(e)), -np.cos(np.radians(a)) * np.cos(np.radians(e))])
def coverage_map(Pl, mask, ctrl_mask, az=None, el=None):
    """for each light direction: fraction of STREAK pixels covered by the cast lash shadows (dilated 4 px) minus the fraction of
    CONTROL pixels (non-streak sclera in the same band) covered: > 0 = the shadows prefer the streaks"""
    az = AZ if az is None else az; el = EL if el is None else el; S = np.zeros((len(az), len(el))); Cc = np.zeros_like(S)
    ys, xs = np.where(mask); yc, xc = np.where(ctrl_mask)
    for i, a in enumerate(az):
        for j, e in enumerate(el):
            sh = shadow_raster(Pl, udir(a, e)); S[i, j] = sh[ys, xs].mean(); Cc[i, j] = sh[yc, xc].mean()
    return S, Cc

def main():
    med = stack_median(); gm = np.clip(med, 0, 255).astype(np.uint8); b = border531(); g1, _, _ = LDp.load(531); p = LD_pupil(g1)
    cal = json.load(open(f"{OUT}/calibration.json")); lashes, yl = detect_all(gm, b, p); print("v3 lashes", len(lashes), "rooted", sum(g <= LD.ROOT_TOL for _, _, g in lashes))
    R = {f: depth_for(lashes, gm, b, cal, f) for f in (70.0, 71.0)}
    sp, Xs, mask = streak_points(); cp, Xc = control_points(mask, len(sp), b)
    ctrl_mask = np.zeros_like(mask); ctrl_mask[cp[:, 1], cp[:, 0]] = True
    rng = np.random.default_rng(0); sub = rng.choice(len(Xs), min(300, len(Xs)), replace=False); subc = rng.choice(len(Xc), min(300, len(Xc)), replace=False)
    out = dict(n_lashes=len(lashes), streak_px=int(len(sp)), control_px=int(len(cp)), az_grid=AZ.tolist(), el_grid=EL.tolist(), focus={})
    LEDd = {}
    cen = Xs.mean(0)
    for nm, Lp in G.LEDS.items(): u = (Lp - cen) / np.linalg.norm(Lp - cen); LEDd[nm] = [float(v) for v in dir_angles(u)]
    out["rig_led_directions_from_streak_centroid_deg"] = LEDd
    for f, res in R.items():
        usable = [r for r in res if r["n_good"] >= 0.5 * len(r["q"])]
        Pl = np.vstack([r["P3"][1:] if r["l"]["rooted"] else r["P3"] for r in usable]); lid = np.concatenate([[i] * (len(r["P3"]) - (1 if r["l"]["rooted"] else 0)) for i, r in enumerate(usable)])
        Hs = pair_vote(Pl, Xs[sub]); Hc = pair_vote(Pl, Xc[subc]); enr = (Hs + 1) / (Hc + 1)
        S, Cc = coverage_map(Pl, mask, ctrl_mask); D = S - Cc
        i, j = np.unravel_index(np.argmax(D), D.shape); pk = (float(AZ[i]), float(EL[j]))
        # second peak: mask +-12 deg around the first
        D2 = D.copy(); ii, jj = np.meshgrid(AZ, EL, indexing="ij"); D2[(np.abs(ii - AZ[i]) < 12) & (np.abs(jj - EL[j]) < 12)] = -1; i2, j2 = np.unravel_index(np.argmax(D2), D2.shape)
        # bootstrap over lashes on a local grid around both peaks
        boots = []; la = np.arange(AZ[i] - 10, AZ[i] + 10.1, 2.0); le = np.arange(EL[j] - 10, EL[j] + 10.1, 2.0)
        for _ in range(40):
            pick = rng.choice(len(usable), len(usable), replace=True); Pb = np.vstack([Pl[lid == k] for k in pick])
            Sb, Cb = coverage_map(Pb, mask, ctrl_mask, la, le); ib, jb = np.unravel_index(np.argmax(Sb - Cb), Sb.shape); boots.append((la[ib], le[jb]))
        boots = np.array(boots)
        ei, ej = np.unravel_index(np.argmax(enr), enr.shape)
        out["focus"][str(f)] = dict(n_lashes_used=len(usable), n_points=int(len(Pl)), coverage_peak_az_el=pk, coverage_peak_score=float(D[i, j]), coverage_streak=float(S[i, j]), coverage_control=float(Cc[i, j]),
                                    coverage_second_peak_az_el=(float(AZ[i2]), float(EL[j2])), coverage_second_score=float(D[i2, j2]),
                                    bootstrap_sd_az_el=boots.std(0).tolist(), bootstrap_mean_az_el=boots.mean(0).tolist(),
                                    pair_vote_enrichment_peak_az_el=(float(AZ[ei]), float(EL[ej])), pair_vote_enrichment_max=float(enr.max()), coverage_map=D.round(4).tolist(), enrichment_map=enr.round(3).tolist())
        print("focus", f, "coverage peak", pk, "score %.3f (streak %.3f control %.3f)" % (D[i, j], S[i, j], Cc[i, j]), "boot sd", boots.std(0).round(1), "2nd", (AZ[i2], EL[j2]), "%.3f" % D[i2, j2], "| pair-vote enrichment peak", (AZ[ei], EL[ej]), "%.2f" % enr.max(), flush=True)
        R[f] = dict(res=res, usable=usable, Pl=Pl, lid=lid, D=D, enr=enr, pk=pk)
    out["rig_led_note"] = "directions (az + nasal, el + up) of the rig LEDs as seen from the streak centroid on the globe"
    json.dump(out, open(f"{OUT}/f531_v3_light_vote.json", "w"))
    exports(R, lashes, mask, sp, Xs, gm, b, yl, out)

_md = {}
def mask_dist(m):
    k = id(m)
    if k not in _md: _md[k] = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    return _md[k]
def LD_pupil(g):
    import lid_two_lines as LT; return LT.pupil(g)

def exports(R, lashes, mask, sp, Xs, gm, b, yl, out):
    f0 = 70.0; res = R[f0]["res"]; res71 = R[71.0]["res"]; pk = R[f0]["pk"]
    # job export v3 = v2 entries + new f531 lashes (focus 70; focus-71 polylines alongside)
    v2 = json.load(open(f"{OUT}/BN_lashes_3d_for_job.json")); new = []
    for k, (r, r71) in enumerate(zip(res, res71)):
        if not r["l"]["rooted"] and r["n_good"] < 0.5 * len(r["q"]): continue
        w = [p["prof"]["area_px"] * np.linalg.norm(G.C + lam * G.ray(*q) - G.C) / G.F for p, lam, q in zip(r["l"]["points"], r["lam_s"], r["q"]) if LDp.good_prof(p["prof"])]
        Pp = r["P3"]; cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pp, axis=0), axis=1))]
        if cum[-1] > SM.CAP_MM: kk = int(np.searchsorted(cum, SM.CAP_MM)); f_ = (SM.CAP_MM - cum[kk - 1]) / (cum[kk] - cum[kk - 1]); Pp = np.vstack([Pp[:kk], Pp[kk - 1] + f_ * (Pp[kk] - Pp[kk - 1])])
        new.append(dict(frame=531, id=f"f531v3_L{k:02d}", points=Pp.round(3).tolist(), points_focus71=r71["P3"].round(3).tolist(), rooted=r["l"]["rooted"], root_gap_px=round(r["l"]["root_gap_px"], 1),
                        px=[[round(float(a), 2) for a in q] for q in r["q"]], width_mm=float(np.median(w[:max(len(w) // 3, 1)])) if w else 0.06, width_tip=float(np.median(w[-max(len(w) // 3, 1):])) if w else 0.05,
                        transmit=0.0, length_mm=round(r["stats"]["length_mm"], 2), length_sd_mm=round(r["stats"]["length_sd_mm"], 2), length_implausible_capped=bool(r["stats"]["length_implausible"]),
                        arc_curl_deg=r["stats"].get("arc_curl_deg"), segment="nasal" if r["l"]["root_col"] > 566 + 1.3 * 391 / 3 else ("temporal" if r["l"]["root_col"] < 566 - 1.3 * 391 / 3 else "central"),
                        source="v3 multi-frame median 516-546, defocus focus 70 (points_focus71: focus 71)"))
    v3 = dict(space="rig", source=v2.get("source", "") + " | v3: + f531 median-stack lashes (lash_v3_f531.py)", lashes=v2["lashes"] + new)
    json.dump(v3, open(f"{OUT}/BN_lashes_3d_for_job_v3.json", "w")); print("v3 export:", len(v2["lashes"]), "v2 +", len(new), "new f531 lashes")
    # auto pairs at the coverage peak: each lash point whose cast shadow lands within 3 px of a streak pixel -> [lx, ly, sx, sy]
    u = udir(*pk); Dt = mask_dist(mask); pairs = []; per_lash = {}
    for k, r in enumerate(R[f0]["usable"]):
        Pl = r["P3"][1:] if r["l"]["rooted"] else r["P3"]; Q = cast(Pl, u); ok = np.all(np.isfinite(Q), 1)
        for qq, Qq, okk in zip(r["q"], Q, ok):
            if not okk: continue
            s, _ = G.proj(Qq); si = np.round(s).astype(int)
            if 0 <= si[0] < G.W and 0 <= si[1] < G.H and Dt[si[1], si[0]] <= 3: per_lash.setdefault(k, []).append([round(float(qq[0]), 1), round(float(qq[1]), 1), round(float(s[0]), 1), round(float(s[1]), 1)])
    for k, v in per_lash.items(): pairs += v[::max(len(v) // 4, 1)][:4]   # at most 4 pairs per lash, spread along it
    import coords as K; off = K.picture_offset(V3VID); pairs = K.pic_to_full(pairs, off)
    json.dump(dict(pairs={"531": pairs}, coords="full_frame_px", picture_offset_xy=list(off), video=V3VID, note=f"auto candidates (not clicked): lash points whose shadow cast along the coverage-peak light direction az {pk[0]:+.0f} el {pk[1]:+.0f} deg (focus 70 depths) lands within 3 px of a lid-borne streak pixel; [lx, ly, sx, sy] full-frame px of the clip",
                   n_lashes_contributing=len(per_lash)), open(f"{OUT}/auto_pairs_f531_v3.json", "w"), indent=1)
    print("auto pairs", len(pairs), "from", len(per_lash), "lashes")
    figs(R, res, mask, gm, b, yl, out, u, pairs)

def figs(R, res, mask, gm, b, yl, out, u, pairs):
    cmap = matplotlib.colormaps["turbo"]
    fig = plt.figure(figsize=(17, 11)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, :2]); ax.imshow(gm, cmap="gray", vmin=0, vmax=255)
    xs = np.arange(0, 1300, 2.0); ax.plot(xs, LD.bord(b, xs), "y--", lw=0.8); ax.plot(np.arange(len(yl)), yl, color="lime", lw=0.6, ls=":")
    yy, xx = np.where(mask); ax.plot(xx, yy, ",", color="red", alpha=0.6)
    for r in res:
        P3 = r["P3"]; fw = ((P3 - P3[0]) @ SM.FWD)[1:] if r["l"]["rooted"] else (P3 @ SM.FWD - (P3 @ SM.FWD).min()); q = r["q"]
        for k in range(len(q) - 1): ax.plot(q[k:k + 2, 0], q[k:k + 2, 1], color=cmap(np.clip(fw[k] / 10, 0, 1)), lw=2.2)
        ax.plot(*q[0], "o", ms=4, mfc="white" if r["l"]["rooted"] else "none", mec="k" if r["l"]["rooted"] else "w")
    for lx, ly, sx, sy in pairs: ax.plot([lx, sx], [ly, sy], color="yellow", lw=0.5, alpha=0.7)
    ax.set_xlim(700, 1300); ax.set_ylim(470, 0)
    ax.set_title(f"f531, median of 31 registered frames (516-546): {len(res)} lashes ({sum(r['l']['rooted'] for r in res)} rooted: filled dots; open = free nasal chains), colour = forward of root (mm, 0-10, focus 70); "
                 f"red = lid-borne streak px; yellow = auto pairs at the coverage peak", fontsize=8)
    sm_ = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 10)); fig.colorbar(sm_, ax=ax, shrink=0.6, pad=0.01).set_label("forward of root (mm)")
    for col, f in ((2, 70.0), (None, 71.0)):
        D = R[f]["D"]; enr = R[f]["enr"]
        if col == 2: axm = fig.add_subplot(gs[0, 2]); M = D; ttl = f"COVERAGE vote, focus {f:.0f}: streak px covered - control px covered"
        else: axm = fig.add_subplot(gs[1, 0]); M = R[71.0]["D"]; ttl = "COVERAGE vote, focus 71"
        im = axm.imshow(M.T, origin="lower", extent=[AZ[0] - 1, AZ[-1] + 1, EL[0] - 1, EL[-1] + 1], cmap="magma", aspect="auto"); fig.colorbar(im, ax=axm, shrink=0.8)
        fo = out["focus"][str(f)]; a, e = fo["coverage_peak_az_el"]; sd = fo["bootstrap_sd_az_el"]
        axm.plot(a, e, "c+", ms=14, mew=2); axm.add_patch(matplotlib.patches.Ellipse((a, e), 2 * sd[0] + 2, 2 * sd[1] + 2, fill=False, color="c"))
        for nm, (la, le) in out["rig_led_directions_from_streak_centroid_deg"].items(): axm.plot(la, le, "w^" if "nasal" in nm else "wv", ms=8); axm.annotate(nm.replace("LED_", "rig LED "), (la, le), color="w", fontsize=7, xytext=(3, 3), textcoords="offset points")
        axm.set_xlabel("light azimuth from the streaks (deg, + nasal / image-right)"); axm.set_ylabel("elevation (deg, + up)"); axm.set_title(ttl + f"\npeak az {a:+.0f} el {e:+.0f} (boot sd {sd[0]:.1f}, {sd[1]:.1f}); streak-control coverage {fo['coverage_peak_score']:.3f} ({fo['coverage_streak']:.2f} vs {fo['coverage_control']:.2f})", fontsize=8)
    axm = fig.add_subplot(gs[1, 1]); enr = R[70.0]["enr"]; im = axm.imshow(enr.T, origin="lower", extent=[AZ[0] - 1, AZ[-1] + 1, EL[0] - 1, EL[-1] + 1], cmap="viridis", aspect="auto", vmin=0, vmax=min(enr.max(), 4)); fig.colorbar(im, ax=axm, shrink=0.8)
    for nm, (la, le) in out["rig_led_directions_from_streak_centroid_deg"].items(): axm.plot(la, le, "w^" if "nasal" in nm else "wv", ms=8)
    fo = out["focus"]["70.0"]; axm.set_title(f"PAIR vote (all lash x streak point pairs), enrichment vs control points, focus 70\npeak az {fo['pair_vote_enrichment_peak_az_el'][0]:+.0f} el {fo['pair_vote_enrichment_peak_az_el'][1]:+.0f}, max {fo['pair_vote_enrichment_max']:.2f}", fontsize=8)
    axm.set_xlabel("azimuth (deg, + nasal)"); axm.set_ylabel("elevation (deg)")
    # side view of the new lashes
    axs = fig.add_subplot(gs[1, 2]); th = np.linspace(0, 2 * np.pi, 300); axs.plot(-12 * np.cos(th), 12 * np.sin(th), color="0.6", lw=1)
    for r in res:
        P3 = r["P3"]; axs.plot(-P3[:, 2], P3[:, 1], color="tab:red" if r["l"]["root_col"] > 850 else "tab:green", lw=1.2 if r["l"]["rooted"] else 0.7, ls="-" if r["l"]["rooted"] else "--")
    Xs = streak_points()[1]; axs.plot(-Xs[:, 2], Xs[:, 1], ",", color="k")
    a, e = out["focus"]["70.0"]["coverage_peak_az_el"]; cen = Xs.mean(0); ud = np.array([-np.sin(np.radians(a)) * np.cos(np.radians(e)), np.sin(np.radians(e)), -np.cos(np.radians(a)) * np.cos(np.radians(e))])
    axs.annotate("", xy=(-(cen + 10 * ud)[2], (cen + 10 * ud)[1]), xytext=(-cen[2], cen[1]), arrowprops=dict(arrowstyle="->", color="c", lw=2)); axs.text(-cen[2], cen[1] - 1.5, "to light (peak)", color="c", fontsize=7)
    axs.set_aspect("equal"); axs.set_xlim(4, 26); axs.set_ylim(-4, 10); axs.grid(alpha=0.3); axs.set_xlabel("forward (mm)"); axs.set_ylabel("up (mm)")
    axs.set_title("side view, true scale: v3 f531 lashes (red: root x > 850 nasal; dashed: free chains), streak points on the globe (black)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_f531_v3_lashes_and_light_vote.png", dpi=105); plt.close(fig)

if __name__ == "__main__":
    main()
