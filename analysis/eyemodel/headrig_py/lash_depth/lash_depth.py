"""Per-lash 3D depth for BN_070622 LEFT, L Scratch, from measured cues (CPU only). See ../README.md for the physics.

Stages (all results under LASH_MATCH/depth/):
  A  lashes per reference frame (lash_detect.py) + cross-section profile per point (blur.py)
  B  thin-lens calibration: sigma0 (in-focus floor), aperture D from the pupil-edge blur at the virtual-pupil depth, focus s
  C  depth along each lash ray: forward-backward over a depth grid, emission = defocus likelihood, prior = root on the
     lash line (anterior lid margin) + bounded lash slope; systematic error by re-running over calibration draws
  D  parallax: differential motion (lash point vs lash line) between the reference frame and slow reopening frames, modelled as
     rigid lid motion (rotation omega about the globe's horizontal axis + in-plane translation); omega = border rotation
     (strict model) vs omega fitted; agreement with defocus
  E  shadow pairs (GUI, if present): LED - lash point - shadow on the globe collinear
usage: lash_depth.py [stage ...]   (default: all)"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import geom_bn as G, lash_detect as LD, blur as BL, parallax as PX
import lid_two_lines as LT
FR = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/frames"; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth"
PAIRS_GUI = "D:/Komisaruk_Lab/Iris Study/GUI_RECORDS/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch/lash_shadow_pairs.json"
REFS = {1096: [1094, 1093], 1253: [1251, 1250], 795: [791, 790], 1564: [1560, 1559], 200: [], 480: [], 305: [], 313: [], 531: []}
JOB_INPUT = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix/input_raster.json"
R_LIMBUS = 391.0; Z_PUPIL_REAL_FROM_APEX = 4.48; N_AQ = 1.3375
LAM = np.arange(50.0, 80.0, 0.1)          # depth grid: distance along the camera ray, mm
STEP = 4.0                                 # px between lash samples

def load(i):
    if i == 531:   # not in the frames dir: the raw f531 picture + the job's border contour (two-line border) for 531
        g = cv2.cvtColor(cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png"), cv2.COLOR_BGR2GRAY)
        fr = [f for f in json.load(open(JOB_INPUT))["frames"] if f["frame"] == 531][0]; b = np.polyfit(fr["lidX"], fr["lidY"], 4); return g, b, LT.pupil(g)
    z = np.load(f"{FR}/f{i:05d}.npz", allow_pickle=False); g = z["gray"]
    b = np.load(f"{FR}/f{i:05d}_lidBorder.npy") if os.path.exists(f"{FR}/f{i:05d}_lidBorder.npy") else z["lid"]
    return g, b, LT.pupil(g)

def virtual_pupil_depth():
    """axial camera distance of the pupil's virtual image (paraxial single refracting surface, cornea R 7.89, n 1.3375)"""
    d = Z_PUPIL_REAL_FROM_APEX; dv = d / (N_AQ - d * (N_AQ - 1) / G.COR_R)
    apex = np.array([0, 0, G.COR_Z - G.COR_R]); _, za = G.proj(apex); return float(za + dv), float(dv)

# ---------------------------------------------------------------- A
def stage_A():
    res = {}
    for r in REFS:
        g, b, p = load(r); lashes, yl, _, _ = LD.detect(g, b, p); gf = g.astype(np.float32); xs = np.arange(g.shape[1]).astype(float)
        _, A, Pb = LD.lash_line(b, xs); L = []
        for P_ in lashes:
            sm, s = LD.resample(P_, STEP); pts = []
            for k in range(len(sm)):
                t = sm[min(k + 1, len(sm) - 1)] - sm[max(k - 1, 0)]; t = t / (np.hypot(*t) + 1e-9); pr = BL.lash_profile(gf, sm[k], t)
                pts.append(dict(q=sm[k].tolist(), t=t.tolist(), prof=pr))
            x0 = int(np.clip(round(sm[0, 0]), 0, len(xs) - 1)); gap = float(abs(sm[0, 1] - yl[x0]))
            L.append(dict(points=pts, root_col=x0, root_gap_px=gap, A=A[x0].tolist(), rooted=bool(gap <= LD.ROOT_TOL)))
        res[r] = dict(pupil=[float(v) for v in p], border=b.tolist(), lashes=L, lash_line=[float(v) for v in yl[::10]])
        print("A", r, len(L), "lashes", sum(len(l["points"]) for l in L), "points", flush=True)
    json.dump(res, open(f"{OUT}/_stageA.json", "w"))

# ---------------------------------------------------------------- B
def stage_B():
    A = json.load(open(f"{OUT}/_stageA.json")); sig = []
    for r in REFS:
        g, b, p = load(r); o = BL.pupil_edge_sigma(g, *p, border_coef=b); sig += [v[1] for v in o]
    sig = np.array(sig)
    # in-focus floor sigma0: lash points nearest the root (first 0.6 mm of projected length), where the lash crosses the
    # focal plane if focus ~ margin depth; lower decile of sqrt(s^2 - w^2/12); compared with skin-sparkle / eye-feature floors
    rest_root, rest_all = [], []
    for r in A:
        for l in A[r]["lashes"]:
            for k, pt in enumerate(l["points"]):
                pr = pt["prof"]
                if not good_prof(pr): continue
                w = np.clip(pr["area_px"], 1.5, 12); v = pr["s"] ** 2 - w * w / 12
                if v <= 0: continue
                rest_all.append(np.sqrt(v))
                if l["rooted"] and k * STEP <= 0.6 * 68.9: rest_root.append(np.sqrt(v))
    zp, dv = virtual_pupil_depth()
    cal = dict(pupil_sigma_rays=len(sig), pupil_sigma_median=float(np.median(sig)), pupil_sigma_q25=float(np.percentile(sig, 25)),
               pupil_sigma_q75=float(np.percentile(sig, 75)), z_pupil_virtual_mm=zp, pupil_virtual_depth_behind_apex_mm=dv,
               lash_rest_sigma_q10_root=float(np.percentile(rest_root, 10)) if rest_root else None, lash_rest_sigma_q10_all=float(np.percentile(rest_all, 10)),
               lash_rest_sigma_median_all=float(np.median(rest_all)), sparkle_floor_skin=[2.3, 2.8], eye_feature_floor=1.7,
               sigma0_nominal=1.7, sigma0_range=[1.3, 2.3], focus_nominal=70.0, focus_sd=1.0, z_pupil_sd=0.5, f_px=G.F)
    cal["D_nominal"] = aperture(cal["pupil_sigma_median"], cal["sigma0_nominal"], cal["focus_nominal"], zp)
    cal["D_from_q25"] = aperture(cal["pupil_sigma_q25"], cal["sigma0_nominal"], cal["focus_nominal"], zp)
    json.dump(cal, open(f"{OUT}/calibration.json", "w"), indent=1); print("B", json.dumps(cal, indent=0))

def aperture(sig_p, sig0, s, zp):
    c = 4 * np.sqrt(max(sig_p ** 2 - sig0 ** 2, 1e-6)); return float(c * zp * s / (G.F * abs(zp - s)))

def good_prof(pr):
    return pr is not None and pr["snr"] > 4 and np.isfinite(pr["es"]) and pr["es"] < 0.35 * pr["s"] and abs(pr["u0"]) < 3.5 and 1.0 < pr["s"] < 13.5

def draws(cal, n=24, seed=3):
    rng = np.random.default_rng(seed); out = [dict(s=cal["focus_nominal"], sig0=cal["sigma0_nominal"], zp=cal["z_pupil_virtual_mm"], sp=cal["pupil_sigma_median"])]
    for _ in range(n):
        out.append(dict(s=rng.normal(cal["focus_nominal"], cal["focus_sd"]), sig0=rng.uniform(*cal["sigma0_range"]), zp=rng.normal(cal["z_pupil_virtual_mm"], cal["z_pupil_sd"]),
                        sp=rng.uniform(cal["pupil_sigma_q25"], cal["pupil_sigma_q75"])))
    for d in out: d["D"] = aperture(d["sp"], d["sig0"], d["s"], d["zp"])
    return out

# ---------------------------------------------------------------- C
def lash_arrays(l):
    q = np.array([p["q"] for p in l["points"]]); d = G.ray(q[:, 0], q[:, 1]); cosax = d @ G.Fw
    lam_back = np.empty(len(q))
    for k in range(len(q)):   # back limit: anterior-margin sphere (r 12 + 1.36) + 0.5 mm slack
        oc = G.C; bq = d[k] @ oc; cc = oc @ oc - (G.SCL_R + G.THICK + 0.5) ** 2; disc = bq * bq - cc
        lam_back[k] = -bq - np.sqrt(disc) if disc > 0 else LAM[-1]
    return q, d, cosax, lam_back

def emission_defocus(l, cosax, cal_d):
    E = np.zeros((len(l["points"]), len(LAM)))
    for k, p in enumerate(l["points"]):
        pr = p["prof"]
        if not good_prof(pr): continue
        w = np.clip(pr["area_px"], 1.5, 12); meas = pr["s"] ** 2 - w * w / 12 - cal_d["sig0"] ** 2
        z = LAM * cosax[k]; pred = (G.thin_lens_coc(z, cal_d["s"], cal_d["D"]) / 4) ** 2
        var = (2 * pr["s"] * max(pr["es"], 0.15)) ** 2 + (w * w / 12 * 0.5) ** 2 + (0.1 * pr["s"] ** 2) ** 2
        E[k] = -0.5 * (meas - pred) ** 2 / var
    return E

def fb(E, q, lam_back, root_lam=None, root_sd=0.3):
    """forward-backward on the depth grid; returns posterior (K x M)"""
    K, M = E.shape; lat = np.r_[np.hypot(*np.diff(q, axis=0).T), 0] * 70.0 / G.F   # lateral mm per step (at ~70 mm)
    ok = LAM[None, :] <= lam_back[:, None]; E = np.where(ok, E, -1e9)
    prior0 = np.zeros(M) if root_lam is None else -0.5 * ((LAM - root_lam) / root_sd) ** 2
    la = np.empty((K, M)); la[0] = E[0] + prior0; la[0] -= la[0].max()
    dl = LAM[:, None] - LAM[None, :]
    for k in range(1, K):
        tau = 5.0 * max(lat[k - 1], 0.02); T = -0.5 * (dl / tau) ** 2
        m = la[k - 1][None, :] + T; mx = m.max(1); la[k] = E[k] + mx + np.log(np.exp(m - mx[:, None]).sum(1)); la[k] -= la[k].max()
    lb = np.zeros((K, M))
    for k in range(K - 2, -1, -1):
        tau = 5.0 * max(lat[k], 0.02); T = -0.5 * (dl / tau) ** 2
        m = (lb[k + 1] + E[k + 1])[None, :] + T.T; mx = m.max(1); lb[k] = mx + np.log(np.exp(m - mx[:, None]).sum(1)); lb[k] -= lb[k].max()
    post = la + lb; post = np.exp(post - post.max(1, keepdims=True)); post /= post.sum(1, keepdims=True); return post

def root_lambda(l, d0):
    A = np.array(l["A"]); return float((A - G.C) @ d0)

def stage_C():
    A = json.load(open(f"{OUT}/_stageA.json")); cal = json.load(open(f"{OUT}/calibration.json")); out = {}
    fo = os.environ.get("FOCUS_NOMINAL")   # sensitivity run: other nominal focus, written to _stageC_focus<f>.json
    if fo: cal["focus_nominal"] = float(fo)
    DR = draws(cal)
    for r in A:
        LL = []
        for l in A[r]["lashes"]:
            q, d, cosax, lb = lash_arrays(l); rl = root_lambda(l, d[0]) if l["rooted"] else None
            sd = 0.3 + 0.02 * l["root_gap_px"]
            means = []
            for k_, cd in enumerate(DR):
                E = emission_defocus(l, cosax, cd); post = fb(E, q, lb, rl, sd); means.append(post @ LAM)
                if k_ == 0: post0 = post
            means = np.array(means); m0 = post0 @ LAM; sd_rand = np.sqrt(np.maximum(post0 @ LAM ** 2 - m0 ** 2, 0)); sd_sys = means[1:].std(0)
            ngood = int(sum(good_prof(p["prof"]) for p in l["points"]))
            LL.append(dict(lam=m0.tolist(), lam_sd_rand=sd_rand.tolist(), lam_sd_sys=sd_sys.tolist(), lam_root=rl, n_good=ngood,
                           lam_map=LAM[post0.argmax(1)].tolist()))
        out[r] = LL; print("C", r, flush=True)
    json.dump(out, open(f"{OUT}/_stageC.json" if not fo else f"{OUT}/_stageC_focus{fo}.json", "w"))

# ---------------------------------------------------------------- D
def match(Lr, Lt, x, y, h, c0, sx, up, dn):
    T = Lr[y - h:y + h + 1, x - h:x + h + 1]; cx0, cy0 = int(round(x + c0[0])), int(round(y + c0[1]))
    y0 = max(cy0 - h - up, 0); x0 = cx0 - h - sx
    if x0 < 0 or cy0 + h + dn + 1 > Lt.shape[0] or cx0 + h + sx + 1 > Lt.shape[1] or y - h < 0 or x - h < 0 or T.shape != (2 * h + 1, 2 * h + 1): return None
    S = Lt[y0:cy0 + h + dn + 1, x0:cx0 + h + sx + 1]
    if S.shape[0] < 2 * h + 1: return None
    m = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED); _, mx, _, (i, j) = cv2.minMaxLoc(m); fi, fj = float(i), float(j)
    if 0 < j < m.shape[0] - 1: fj = j + 0.5 * (m[j - 1, i] - m[j + 1, i]) / (m[j - 1, i] - 2 * m[j, i] + m[j + 1, i] + 1e-9)
    if 0 < i < m.shape[1] - 1: fi = i + 0.5 * (m[j, i - 1] - m[j, i + 1]) / (m[j, i - 1] - 2 * m[j, i] + m[j, i + 1] + 1e-9)
    return (x0 + fi + h - x, y0 + fj + h - y, mx)

def motion_pred(P, q, omega, T3):
    """image displacement of 3D point(s) P (seen at q) under lid rotation omega (deg) + in-plane 3D translation T3 (mm)"""
    Q, _ = G.proj(G.rot_x(P, omega) + T3); return Q - q

def stage_D():
    A = json.load(open(f"{OUT}/_stageA.json")); C = json.load(open(f"{OUT}/_stageC.json")); out = {}
    for r, ts in REFS.items():
        if not ts: continue
        g, b, p = load(r); cx = p[0]; Lr = PX.logimg(g); xs = np.arange(g.shape[1]).astype(float); yl, Aa, _ = LD.lash_line(b, xs)
        res_r = {}
        for t in ts:
            gt, _, _ = load(t); Lt = PX.logimg(gt); dth = PX.theta(t, cx) - PX.theta(r, cx)
            gl = [match(Lr, Lt, x, int(yl[x]) - 50, 40, (0, 0), 40, 40, 220) for x in range(int(cx - 250), int(cx + 251), 50)]
            gl = np.array([v for v in gl if v and v[2] > 0.6]); c0 = np.median(gl[:, :2], 0)
            # lash-line row (10 px above the model lash line): reference motion per column
            rr = []
            for x in range(int(cx - 1.3 * R_LIMBUS), int(cx + 1.3 * R_LIMBUS) + 1, 20):
                if x < 20 or x >= g.shape[1] - 20: continue
                v = match(Lr, Lt, x, int(yl[x]) - 10, 16, c0, 14, 14, 14)
                if v and v[2] > 0.75: rr.append((x, v[0], v[1]))
            rr = np.array(rr)
            def root_motion(x): return np.array([np.interp(x, rr[:, 0], rr[:, 1]), np.interp(x, rr[:, 0], rr[:, 2])])
            # scatter of the root-row motion about a smooth (quadratic) trend = tracking noise per point
            pf = np.polyfit(rr[:, 0], rr[:, 2], 2); noise = float(1.4826 * np.median(np.abs(rr[:, 2] - np.polyval(pf, rr[:, 0]))))
            # in-plane translation T3 that, with rotation omega, reproduces the root-row motion at the lash-line depth
            lam_root_c = float(np.median([np.linalg.norm(Aa[int(x)] - G.C) for x in rr[:, 0]]))
            def T3_for(omega):
                Ts = []
                for x, mx_, my_ in rr:
                    qq = np.array([x, yl[int(x)] - 10]); P = G.C + lam_root_c * G.ray(*qq); base = motion_pred(P, qq, omega, np.zeros(3))
                    s_ = lam_root_c * 1.0 / G.F; dpx = np.array([mx_, my_]) - base
                    Ts.append(-dpx[0] * s_ * G.Rt - dpx[1] * s_ * G.Up)   # picture (right, down) = screen (-right, -up)
                return np.median(Ts, 0)
            pts = []
            for li, l in enumerate(A[str(r)]["lashes"]):
                lamC = np.array(C[str(r)][li]["lam"])
                for k, pt in enumerate(l["points"]):
                    q = np.array(pt["q"]); xi, yi = int(round(q[0])), int(round(q[1]))
                    if yi < 20: continue
                    m0 = root_motion(q[0]); v = match(Lr, Lt, xi, yi, 12, m0, 10, 10, 10)
                    if not v or v[2] < 0.75: continue
                    pts.append(dict(li=li, k=k, q=q.tolist(), d=float(v[1] - m0[1]), dx=float(v[0] - m0[0]), ncc=float(v[2]), lamC=float(lamC[k])))
            # predicted differential d(lam) for omega: point motion minus root-row motion at the same column
            def dpred(q, lam, omega, T3):
                qq = np.array(q); P = G.C + np.asarray(lam)[..., None] * G.ray(*qq); mp = motion_pred(P, qq, omega, T3)[..., 1]
                qr = np.array([qq[0], yl[int(qq[0])] - 10]); Pr = G.C + lam_root_c * G.ray(*qr); return mp - motion_pred(Pr, qr, omega, T3)[1]
            om_grid = np.linspace(-1.2 * abs(dth), 1.2 * abs(dth), 49) if dth != 0 else np.array([0.0]); sse = []
            for om in om_grid:
                T3 = T3_for(om); e = [pp["d"] - dpred(pp["q"], pp["lamC"], om, T3) for pp in pts]; sse.append(float(np.sum(np.square(e))))
            om_fit = float(om_grid[int(np.argmin(sse))])
            # parallax-only depth per point for omega = border (strict) and omega = fitted (defocus-scaled) and omega = 0 (pure translation)
            for name, om in (("strict", dth), ("fit", om_fit), ("translation", 0.0)):
                T3 = T3_for(om)
                for pp in pts:
                    dd = dpred(pp["q"], LAM, om, T3); sl = np.gradient(dd, LAM); j = int(np.argmin(np.abs(dd - pp["d"])))
                    pp[f"lam_{name}"] = float(LAM[j]); pp[f"lam_{name}_sd"] = float(noise / max(abs(sl[j]), 1e-3))
                    pp[f"dpred_C_{name}"] = float(dpred(pp["q"], pp["lamC"], om, T3))
            dC = np.array([pp["lamC"] for pp in pts]); dd = np.array([pp["d"] for pp in pts])
            rC = float(np.corrcoef([np.array(pp["lamC"]) - lam_root_c for pp in pts], dd)[0, 1]) if len(pts) > 3 else np.nan
            res_r[t] = dict(dtheta_border=dth, omega_fit=om_fit, omega_grid=om_grid.tolist(), sse=sse, global_shift=c0.tolist(), root_row_noise_px=noise,
                            lam_root_central=lam_root_c, n_points=len(pts), corr_d_vs_defocus_lam=rC, points=pts)
            print("D", r, t, "dth %.2f omega_fit %.2f noise %.2f px n %d corr(d, lam_defocus) %.2f" % (dth, om_fit, noise, len(pts), rC), flush=True)
        out[r] = res_r
    json.dump(out, open(f"{OUT}/_stageD.json", "w"))

# ---------------------------------------------------------------- E
def shadow_pair_depth(lx, ly, sx, sy):
    """lash point depth from one lash->shadow click pair: the shadow point S on the globe, each LED; the lash point is the point
    on the lash pixel's camera ray closest to the line LED->S; the LED with the smaller miss distance (and S beyond the lash
    point as seen from the LED) is taken. Returns dict or None."""
    S, _ = G.globe_hit(sx, sy); d = G.ray(lx, ly); best = None
    if not np.all(np.isfinite(S)): return None
    for nm, Lp in G.LEDS.items():
        u = S - Lp; u /= np.linalg.norm(u); w0 = G.C - Lp; a, b_, c = d @ d, d @ u, u @ u; dd_, e = d @ w0, u @ w0; den = a * c - b_ * b_
        tc = (b_ * e - c * dd_) / den; ul = (a * e - b_ * dd_) / den; P1 = G.C + tc * d; P2 = Lp + ul * u; miss = float(np.linalg.norm(P1 - P2))
        if ul <= 0 or ul >= np.linalg.norm(S - Lp): continue
        if best is None or miss < best["miss_mm"]: best = dict(led=nm, lam=float(tc), miss_mm=miss, P=((P1 + P2) / 2).tolist())
    if best is None: return None
    # click-error propagation: 2 px on each click
    ls = []
    for dl in ((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2)):
        S2, _ = G.globe_hit(sx + dl[2], sy + dl[3]); d2 = G.ray(lx + dl[0], ly + dl[1]); Lp = G.LEDS[best["led"]]; u = S2 - Lp; u /= np.linalg.norm(u)
        w0 = G.C - Lp; a, b_, c = d2 @ d2, d2 @ u, u @ u; dd_, e = d2 @ w0, u @ w0; ls.append((b_ * e - c * dd_) / (a * c - b_ * b_))
    best["lam_sd"] = float(np.sqrt(np.sum((np.array(ls) - best["lam"]) ** 2))); return best

def stage_E():
    if not os.path.exists(PAIRS_GUI): json.dump(dict(status="no GUI pairs file yet", path=PAIRS_GUI), open(f"{OUT}/shadow_pairs_depth.json", "w"), indent=1); print("E no pairs file"); return
    import coords as K
    J = json.load(open(PAIRS_GUI)); out = {}; off = K.picture_offset("D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4")
    for f, prs in J.get("pairs", {}).items():
        out[f] = []
        for lx, ly, sx, sy in K.full_to_pic(prs, off):   # GUI clicks are FULL-FRAME px; geometry is in picture px
            r = shadow_pair_depth(lx, ly, sx, sy); out[f].append(dict(click=[lx, ly, sx, sy], result=r))
    json.dump(out, open(f"{OUT}/shadow_pairs_depth.json", "w"), indent=1); print("E", {f: len(v) for f, v in out.items()})


# ---------------------------------------------------------------- S (check): marginal likelihood of the focus distance
def logZ(E, q, lam_back, root_lam, root_sd):
    K, M = E.shape; lat = np.r_[np.hypot(*np.diff(q, axis=0).T), 0] * 70.0 / G.F; ok = LAM[None, :] <= lam_back[:, None]; E = np.where(ok, E, -1e9)
    dl = LAM[:, None] - LAM[None, :]; prior0 = -0.5 * ((LAM - root_lam) / root_sd) ** 2 - np.log(root_sd * np.sqrt(2 * np.pi)) + np.log(0.1)
    a = E[0] + prior0; tot = 0.0
    for k in range(1, K):
        tau = 5.0 * max(lat[k - 1], 0.02); T = -0.5 * (dl / tau) ** 2; T = T - np.log(np.exp(T).sum(0, keepdims=True))   # normalised transition
        mx = a.max(); tot += mx; a = a - mx; m = a[None, :] + T; mm = m.max(1); a = E[k] + mm + np.log(np.exp(m - mm[:, None]).sum(1))
    mx = a.max(); return tot + mx + np.log(np.exp(a - mx).sum())
def stage_S():
    A = json.load(open(f"{OUT}/_stageA.json")); cal = json.load(open(f"{OUT}/calibration.json")); grid = np.arange(66.0, 74.01, 1.0); res = {}
    for sig0 in (1.3, 1.7, 2.3):
        ll = []
        for s in grid:
            cd = dict(s=s, sig0=sig0, zp=cal["z_pupil_virtual_mm"], sp=cal["pupil_sigma_median"]); cd["D"] = aperture(cd["sp"], sig0, s, cd["zp"]); tot = 0.0
            for r in A:
                for l in A[r]["lashes"]:
                    if not l["rooted"]: continue
                    q, d, cosax, lb = lash_arrays(l); E = emission_defocus(l, cosax, cd)
                    # emission as a normalised Gaussian density in sigma_b^2 space (constant terms cancel between s values)
                    tot += logZ(E, q, lb, root_lambda(l, d[0]), 0.3 + 0.02 * l["root_gap_px"])
            ll.append(float(tot))
        res[str(sig0)] = dict(grid=grid.tolist(), loglik=ll, best=float(grid[int(np.argmax(ll))])); print("S sigma0", sig0, "best focus", res[str(sig0)]["best"], "dLL", np.round(np.array(ll) - max(ll), 1).tolist(), flush=True)
    json.dump(res, open(f"{OUT}/focus_evidence.json", "w"), indent=1)

if __name__ == "__main__":
    st = sys.argv[1:] or list("ABCDE")
    for s in st: globals()["stage_" + s]()
