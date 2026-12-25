"""Review figures for montecarlo_v2 (CPU). Every picture: FULL-resolution camera pixels, nearest-neighbour zoom only, no smoothing of
the data; differences shown as 128 + 2 x (a - b) grey (stated on the panel). Every figure states its starting set and the method.
usage: mc2_figs.py step1 | step2"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA
REV = DA.OUT + "REVIEW/"; os.makedirs(REV, exist_ok=True)
FONT = cv2.FONT_HERSHEY_SIMPLEX
START = ("STARTING SET: the 88 detector v6.1 strands on f531 (LASH_MATCH/detector/BN_f531_lashes.json, class lash, curated edits excluded; "
         "detector = oriented ridge bank + NMS + hysteresis + linking, bundle 3D depths from fullrec) and the smooth lash model fitted to each (v1 robust fit)")
METHOD = ("RENDER: 3D tube meshes in the Unity rig geometry (nvdiffrast, 3x3 supersampling, thin-lens defocus focus 73 mm, aperture as stated + PSF 1.1 px); "
          "BACKGROUND: per-region smooth field (skin / eye from the 3D model), knots 20 px, fitted jointly per frame (cannot form a lash); full-res pixels")

def u8(a): return np.clip(np.nan_to_num(a, nan=0), 0, 255).astype(np.uint8)
def diff(a, b): return u8(128 + 2 * (np.nan_to_num(a) - np.nan_to_num(b)))
def zoom(a, k): return cv2.resize(a, (a.shape[1] * k, a.shape[0] * k), interpolation=cv2.INTER_NEAREST)
def bgr(a): return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a
def label(img, lines, h=None, scale=0.55, col=(255, 255, 255)):
    h = h or (22 * len(lines) + 8); bar = np.zeros((h, img.shape[1], 3), np.uint8)
    for i, t in enumerate(lines): cv2.putText(bar, t, (6, 18 + 22 * i), FONT, scale, col, 1, cv2.LINE_AA)
    return np.vstack([bar, img])
def hstack_pad(ims, gap=6):
    h = max(i.shape[0] for i in ims); out = []
    for i in ims: out += [np.vstack([i, np.zeros((h - i.shape[0], i.shape[1], 3), np.uint8)]), np.zeros((h, gap, 3), np.uint8)]
    return np.hstack(out[:-1])
def vstack_pad(ims, gap=6):
    w = max(i.shape[1] for i in ims); out = []
    for i in ims: out += [np.hstack([i, np.zeros((i.shape[0], w - i.shape[1], 3), np.uint8)]), np.zeros((gap, w, 3), np.uint8)]
    return np.vstack(out[:-1])
def wrap(t, n=190):
    out, cur = [], ""
    for w in t.split(" "):
        if len(cur) + len(w) + 1 > n: out.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    return out + [cur]


# ------------------------------------------------------------------------------------------------ step (i)
def step1():
    S = DA.OUT + "step1/"; J = json.load(open(S + "check.json")); ours = cv2.imread(S + "ours_f531.png", 0); role = np.load(S + "ours_role.npy")
    real, _ = DA.frame(DA.F531); uc = cv2.imread(J["unity_picture"]); uc = np.ascontiguousarray(uc[:, ::-1]); ug = cv2.cvtColor(uc, cv2.COLOR_BGR2GRAY)
    E = np.load(S + "lid_edge.npy"); roles = ["head", "margin", "sclera", "iris", "lashes_unity"]
    # lash-level check: Unity's measured lashes are tinted red; ours are the same exported tubes rasterised by nvdiffrast
    red = (uc[..., 2].astype(int) - uc[..., 1].astype(int) > 40) & (uc[..., 2] > 60); mine = role == roles.index("lashes_unity")
    dt_red = cv2.distanceTransform((~red).astype(np.uint8), cv2.DIST_L2, 5); dt_mine = cv2.distanceTransform((~mine).astype(np.uint8), cv2.DIST_L2, 5)
    lash = dict(unity_px=int(red.sum()), ours_px=int(mine.sum()), ours_within_2px_of_unity=float((dt_red[mine] <= 2).mean()) if mine.any() else 0,
                unity_within_2px_of_ours=float((dt_mine[red] <= 2).mean()) if red.any() else 0, median_dist_ours_to_unity=float(np.median(dt_red[mine])) if mine.any() else -1)
    J["lashes_unity_vs_ours"] = lash; json.dump(J, open(S + "check.json", "w"), indent=1)
    def mark(img, pts, col):
        o = bgr(u8(img)).copy()
        for p in pts: cv2.drawMarker(o, (int(round(p[0])), int(round(p[1]))), col, cv2.MARKER_CROSS, 14, 1)
        return o
    g = J["glints"]
    # A: full frame, half size for the overview (INTER_AREA only for this overview; zooms below are native x4 nearest)
    ov = []
    for nm, img in (("REAL f531 (raw 48686), nothing drawn", real), ("UNITY VirtualCam (22:00 render of this rig), mirrored to the picture", ug), ("OURS: nvdiffrast render of the EXPORT (Lambert LEDs, glint twins in the cornea mesh)", ours)):
        ov.append(label(cv2.resize(bgr(u8(img)), (726, 540), interpolation=cv2.INTER_AREA), [nm]))
    d = label(cv2.resize(bgr(diff(ours.astype(float), ug.astype(float))), (726, 540), interpolation=cv2.INTER_AREA), ["ours - Unity (128 + 2x): shading differs (no GI / SSS / textures in ours); geometry edges should vanish"])
    edges = bgr(u8(real)).copy()
    for row, col in ((E[1], (0, 255, 0)), (E[0], (0, 0, 255)), (E[2], (255, 255, 0))):
        pts = [(x, row[x]) for x in range(0, DA.W, 2) if np.isfinite(row[x])]
        for p in pts: cv2.circle(edges, (int(p[0]), int(round(p[1]))), 1, col, -1)
    edges = label(cv2.resize(edges, (726, 540), interpolation=cv2.INTER_AREA), ["lid edge on REAL: green = measured f531 border, red = ours (export), cyan = Unity step"])
    top = vstack_pad([hstack_pad(ov[:2]), hstack_pad([ov[2], d]), hstack_pad([edges, np.zeros_like(edges)])])
    zooms = []
    for key in "NMT":
        c = g["real"][key]; x0, y0 = int(c[0]) - 30, int(c[1]) - 22; sl = (slice(y0, y0 + 44), slice(x0, x0 + 60))
        for nm, img, col in (("real", real, (0, 255, 0)), ("unity", ug, (255, 255, 0)), ("ours", ours, (0, 0, 255))):
            o = mark(img[sl], [(g[n][key][0] - x0, g[n][key][1] - y0) for n in ("real", "unity", "ours") if n in g], col)
            zooms.append(label(zoom(o, 4), [f"{key} glint, {nm} (x4 nearest); + = detections"]))
    ge = J["glint_err_px"]; li = J["lid_edge"]; ir = J["iris"]
    txt = ["A (step i): EXPORT CHECK on f531. Export = MC2Export.cs, headless (-batchmode -nographics), saved scene SMI_Head_Rig_Anatomical.unity, 37 meshes, camera, LEDs",
           f"glints (same detector, glintdet.py), px: ours-Unity {ge.get('ours-unity')}, ours-real {ge.get('ours-real')}, Unity-real {ge.get('unity-real')}  (target < 3)",
           f"lid edge, median / p90 px over {li['n_cols']} columns: ours vs measured border {li['ours_vs_border_median_px']:.2f} / {li['ours_vs_border_p90_px']:.2f}; Unity vs ours {li.get('unity_vs_ours_median_px', float('nan')):.2f} / {li.get('unity_vs_ours_p90_px', float('nan')):.2f}; real step vs ours {li['real_vs_ours_median_px']:.2f} / {li['real_vs_ours_p90_px']:.2f}",
           f"iris / pupil edges along 29 downward rays, median |diff| px: {ir}; radii {J['iris_radius_median_px']}",
           "The 34 lashes drawn here are the OLD LashLightDemo measured lashes (thick, kinked tubes): export check ONLY, not a lash model, not a starting point.",
           f"Unity's 34 measured lashes (red in Unity) vs the same exported tubes in ours: {lash['ours_within_2px_of_unity'] * 100:.0f} % of our lash pixels within 2 px of Unity's, {lash['unity_within_2px_of_ours'] * 100:.0f} % of Unity's within 2 px of ours"]
    A = label(vstack_pad([top, hstack_pad(zooms[:3]), hstack_pad(zooms[3:6]), hstack_pad(zooms[6:9])]), txt)
    cv2.imwrite(REV + "A_step1_export_check.png", A)
    # D: lash-level overlay (native px, central band), Unity red vs ours
    sl = (slice(0, 420), slice(250, 1250)); o = bgr(u8(real[sl])).copy(); o[red[sl]] = (0, 0, 255); o[mine[sl] & red[sl]] = (0, 255, 255); o[mine[sl] & ~red[sl]] = (255, 255, 0)
    D = label(vstack_pad([label(bgr(u8(real[sl])), ["REAL f531 band, native px, nothing drawn"]), label(o, ["red = Unity's measured lashes only, cyan = ours only, yellow = both (the 34 LashLightDemo lashes, exported tubes)"])]),
              ["D (step i): per-lash geometry check of the export (no fitting): the same 3D lashes in Unity and in our renderer",
               "These 34 are the OLD LashLightDemo measured lashes (thick, kinked tubes): used ONLY to check that the export reproduces Unity's geometry; NOT a lash model and NOT a starting point"])
    cv2.imwrite(REV + "D_step1_lashes_unity_vs_ours.png", D); print(json.dumps(J, indent=1))


def near_metrics(z, J):
    """rms raw - model on NEAR-LASH pixels: the detector-strand footprint (T < 0.97 with the best look) dilated by 6 px, inside the band,
    sparkle excluded: one fixed mask for every model and frame (the whole-band rms is diluted by bare skin)"""
    near = cv2.dilate((np.nan_to_num(z["T_db"], nan=1) < 0.97).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    m = near & (z["mask"] > 0); out = {}
    for name, tr, ho in (("none", "p_none", "ho_none"), ("det_default", "p_dd", "ho_det_default"), ("det_best", "p_db", "ho_det_best"), ("model", "p_m", "ho_model")):
        out[name] = dict(train=[], held=[])
        for k in range(3):
            c0, c1 = J["tiles"][k][5]; mk = m[:, c0:c1]
            out[name]["train"].append(round(float(np.sqrt(np.mean((z["obs"][:, c0:c1] - z[tr][:, c0:c1])[mk] ** 2))), 3))
            out[name]["held"].append(round(float(np.mean([np.sqrt(np.mean((z["obs_ho"][j][:, c0:c1] - z[ho][j][:, c0:c1])[mk] ** 2)) for j in range(len(J["held"]))])), 3))
    out["n_px"] = [int(m[:, J["tiles"][k][5][0]:J["tiles"][k][5][1]].sum()) for k in range(3)]
    return out, m


# SANITY features (Valentin, 2026-12-24): HELD-OUT validation only. Read ONLY here, AFTER a fit, never by any fitting / sampling /
# birth-proposal / tuning code ("the model should LEARN it, not copy it"). A failure is diagnosed and fixed in its general cause.
SANITY = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/SANITY/sanity_features.json"
def along(img, P, r=1.0):
    """mean of img sampled on the polyline and +-r px along its normal"""
    P = np.asarray(P, float); d = np.gradient(P, axis=0); n = np.stack([-d[:, 1], d[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    pts = np.concatenate([P + o * n for o in np.linspace(-r, r, 3)]).astype(np.float32)
    return float(cv2.remap(np.nan_to_num(img).astype(np.float32), pts[:, 0][None], pts[:, 1][None], cv2.INTER_LINEAR)[0].mean())
def sanity_gate(z, tag):
    """PASS / FAIL per SANITY feature: fraction of its darkening (raw vs the no-lash prediction, along the curve) the model reproduces"""
    J = json.load(open(SANITY)); rows, res = [], []
    for F in J["features"]:
        if F.get("frame") != DA.F531: continue
        P = np.array(F["polyline_picture_px"]); dn = along(z["p_none"], P) - along(z["obs"], P); dm = along(z["p_m"], P) - along(z["obs"], P)
        frac = 1 - dm / dn if dn > 0 else float("nan"); ok = bool(frac >= 0.5) if F.get("must_be_reproduced") else None
        res.append(dict(id=F["id"], status=F.get("status"), darkening_vs_nolash_grey=round(dn, 2), left_unexplained_grey=round(dm, 2), reproduced_fraction=round(frac, 3), gate=("PASS" if ok else "FAIL") if ok is not None else "candidate"))
        c = P.mean(0); x0 = int(np.clip(c[0] - 60, 0, DA.W - 120)); y0 = int(np.clip(c[1] - 45, 0, z["obs"].shape[0] - 90)); sl = (slice(y0, y0 + 90), slice(x0, x0 + 120))
        ov = bgr(zoom(u8(z["obs"][sl]), 4)).copy(); q = np.round((P - [x0, y0]) * 4 + 2).astype(np.int32); cv2.polylines(ov, [q], False, (255, 0, 255), 1, cv2.LINE_AA)
        pans = [label(bgr(zoom(u8(z["obs"][sl]), 4)), ["RAW (nothing drawn)"]), label(ov, ["RAW + the feature (magenta)"]), label(bgr(zoom(u8(z["p_m"][sl]), 4)), ["MODEL render"]),
                label(bgr(zoom(diff(z["obs"][sl], z["p_m"][sl]), 4)), ["raw - model (128 + 2x)"])]
        col = (0, 255, 0) if ok else ((0, 0, 255) if ok is not None else (0, 200, 255))
        rows.append(label(hstack_pad(pans), [f"SANITY {F['id']} ({F.get('status')}): {res[-1]['gate']}  reproduced {frac * 100:.0f} % of its darkening ({dn:.1f} grey vs no lashes, {dm:.1f} left), crop x {x0} y {y0}, x4 nearest"], col=col))
    if rows: cv2.imwrite(REV + f"A_{tag}_SANITY.png", label(vstack_pad(rows), [f"A ({tag}) SANITY GATE: features Valentin can see by eye; every 'must be reproduced' feature must PASS (>= 50 % of its darkening reproduced)"] + wrap(START)))
    json.dump(res, open(REV + f"{tag}_sanity_gate.json", "w"), indent=1); return res
def sanity_candidates(z, tag, min_len=40, keep=8):
    """quick search: strong, isolated dark curves LEFT in raw - model (ridge filter on the residual, Hessian sigma 1.5 px), length >= 40 px,
    far (> 6 px) from every model lash; written as CANDIDATES for Valentin to confirm (not added to the gate)"""
    r = np.nan_to_num(z["p_m"] - z["obs"]) * (z["mask"] > 0)                            # > 0: raw darker than the model
    g = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 1.5); dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1)
    lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)                 # most negative curvature: a dark residual ridge
    ridge = (-lam > np.percentile(-lam[z["mask"] > 0], 98)) & (g > 3.0)
    lash_mask = np.zeros_like(ridge, np.uint8)
    for q in z["px_model"]: cv2.polylines(lash_mask, [np.round(q).astype(np.int32)], False, 1, 13)
    ridge &= lash_mask == 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(ridge.astype(np.uint8), 8); cands = []
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < min_len: continue
        ext = max(np.ptp(xs), np.ptp(ys))
        if ext < min_len * 0.8: continue
        strength = float(g[ys, xs].mean()); o = np.argsort(xs if np.ptp(xs) >= np.ptp(ys) else ys); P = np.stack([xs[o], ys[o]], 1).astype(float)
        P = P[np.linspace(0, len(P) - 1, min(30, len(P))).round().astype(int)]
        cands.append(dict(id=f"C{len(cands) + 1:02d}_{tag}", frame=DA.F531, frame_name="f531", polyline_picture_px=P.round(1).tolist(), residual_grey=round(strength, 2), extent_px=int(ext),
                          status="CANDIDATE (automatic: strong isolated dark curve left in raw - model; Valentin to confirm)", must_be_reproduced=False))
    J0 = json.load(open(SANITY)); conf = [np.array(f["polyline_picture_px"]) for f in J0["features"] if not str(f["id"]).startswith("C")]
    def near_conf(c):                                                  # review-side de-duplication only (the fit never sees these)
        P = np.array(c["polyline_picture_px"]); return any(np.median(np.min(np.linalg.norm(P[:, None] - Q[None], axis=-1), 1)) < 8 for Q in conf)
    cands = [c for c in cands if not near_conf(c)]
    import mc2_lidband as LB                                            # 2026-12-25 (Valentin): a curve hugging the lid margin / lid-lip shadow edge is the lid, not a lash
    cands = [c for c in cands if not LB.huggers([np.array(c["polyline_picture_px"], float)])[0]["hugger"]]
    cands = sorted(cands, key=lambda c: -c["residual_grey"] * c["extent_px"])[:keep]
    for i, c in enumerate(cands): c["id"] = f"C{i + 1:02d}_{tag}"
    json.dump(dict(note="automatic candidates (NOT in Valentin's sanity_features.json: never written there since 2026-12-25)", candidates=cands), open(DA.OUT + f"SANITY_candidates_{tag}.json", "w"), indent=1)
    ov = bgr(u8(z["obs"])).copy()
    for c in cands:
        q = np.round(np.array(c["polyline_picture_px"])).astype(np.int32); cv2.polylines(ov, [q], False, (0, 200, 255), 2); cv2.putText(ov, c["id"][:3], tuple(int(v) for v in q[0]), FONT, 0.5, (0, 200, 255), 1)
    cv2.imwrite(REV + f"SANITY_candidates_{tag}.png", label(vstack_pad([label(bgr(u8(z["obs"])), ["RAW f531 band, native px, nothing drawn"]), label(ov, ["orange = automatic candidates (residual dark curves after the model, away from model lashes): please confirm or reject"])]),
                                                         [f"SANITY candidates ({tag}): {len(cands)} found; Valentin's confirmed feature(s) are in A_{tag}_SANITY.png"]))
    return cands

# ------------------------------------------------------------------------------------------------ step (ii)
def step2(sub=""):
    d = DA.OUT + "step2/" + (sub + "/" if sub else ""); z = np.load(d + "fit1.npz"); J = json.load(open(d + "fit1.json")); res = J["results"]
    obs, mask = z["obs"], z["mask"]; Hb = obs.shape[0]
    l_grey = 14 + 241 * float(z["l_m"]) ** 0.45
    alone = u8(14 + 241 * (0.5 * z["T_m"] + float(z["l_m"]) * (1 - z["T_m"])) ** 0.45)
    b = DA.border531()
    # ---------------- A: per third, the densest 260 x 170 crop of the band, x2 nearest
    rows = []
    for k, nm in enumerate(DA.THIRD_NAMES):
        c0, c1 = J["tiles"][k][5]; best = None
        for x in range(c0, c1 - 260, 20):
            yb = int(np.nanmedian(b[x:x + 260])); y = max(0, min(Hb - 170, yb - 150))
            s = float(np.nansum((1 - z["T_m"][y:y + 170, x:x + 260])))
            if best is None or s > best[0]: best = (s, x, y)
        _, x, y = best; sl = (slice(y, y + 170), slice(x, x + 260))
        pan = [("RAW frame (nothing drawn)", u8(obs[sl])), ("lashes alone on flat grey", alone[sl]), ("full model render", u8(z["p_m"][sl])),
               ("raw - model (128 + 2x)", diff(obs[sl], z["p_m"][sl])), ("raw - detector baseline (best look)", diff(obs[sl], z["p_db"][sl])),
               ("raw - no lashes (to explain)", diff(obs[sl], z["p_none"][sl]))]
        ims = [label(bgr(zoom(p, 2)), [t]) for t, p in pan]
        r = res; tr = lambda m: r[m]["train"][k]; ho = lambda m: np.mean([h[k] for h in r[m]["held"]])
        ho = lambda m: np.mean([h[k] for h in r[m]["held"]]) if False else np.mean([h[k] for h in res[m]["held"]])
        rows.append(label(hstack_pad(ims), [f"{nm.upper()} crop x {x}-{x + 260}, y {y}-{y + 170} (picture px, x2 nearest). rms raw - model, f531 (train) | held-out 48683/48689 mean:",
                                             f"  model {tr('model'):.2f} | {ho('model'):.2f}    detector best look {tr('det_best'):.2f} | {ho('det_best'):.2f}    detector default look {tr('det_default'):.2f} | {ho('det_default'):.2f}    no lashes {tr('none'):.2f} | {ho('none'):.2f} grey"], col=(120, 255, 120)))
    NM, _ = near_metrics(z, J); json.dump(NM, open(REV + "step2_near_lash_rms.json", "w"), indent=1)
    head = ["A (step ii): f531 ALONE, single-view appearance check in the 3D renderer (scores only inside the lash band, sparkle / glints masked)"] + wrap(START) + wrap(METHOD)
    head += ["NEAR-LASH rms (detector footprint + 6 px, same pixels for all; train f531 | held-out mean), T / C / N: " + "   ".join(f"{m}: " + " / ".join(f"{a:.2f}|{b:.2f}" for a, b in zip(NM[m]["train"], NM[m]["held"])) for m in ("model", "det_best", "det_default", "none"))]
    head += [f"OPTICS: focus {J['optics']['focus']} mm, aperture {J['optics']['aperture']} mm (aperture chosen by the held-out frames among 1.0 / 2.0 / 3.2 mm: GLINT_SHAPE found it not established), camera PSF {J['optics']['psf']} px"]
    head += ["LED shadow channel OFF in this step (not yet validated: it darkened the whole band smoothly; fixed and checked against the real shadow in step iv)"]
    lk = res["det_best"]["look"]; mk = res["model"]["look"]
    head += [f"detector best shared look: width {lk['w']:.2f} mm, darkness {lk['rho']:.2f}, hair grey {lk['l_grey']:.0f};  model: median width {mk['w_med']:.3f} mm, median darkness {mk['rho_med']:.2f}, hair grey {mk['l_grey']:.1f}"]
    A = label(vstack_pad(rows), head); cv2.imwrite(REV + "A_step2_f531.png", A)
    # x4 nearest, the SHADER_RENDER crops (same regions as Valentin's SIDE_BY_SIDE_f531_zoom: comparable), nasal + temporal (+ central)
    CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; r4 = []
    for nm in ("nasal", "temporal", "central"):
        c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"]))
        pans = [("RAW (nothing drawn)", u8(obs[sl])), ("lashes alone", alone[sl]), ("MODEL render", u8(z["p_m"][sl])), ("raw - model (128 + 2x)", diff(obs[sl], z["p_m"][sl]))]
        r4.append(label(hstack_pad([label(bgr(zoom(p_, 4)), [t]) for t, p_ in pans]), [f"{nm.upper()} (SHADER_RENDER crop x {c['x0']} y {c['y0']}, {c['w']} x {c['h']} px), x4 nearest-neighbour"], col=(120, 255, 120)))
    cv2.imwrite(REV + "A_step2_x4.png", label(vstack_pad(r4), [f"A x4 (step ii, run {sub or 'step2'}): f531, optics focus {J['optics']['focus']} mm, aperture {J['optics']['aperture']} mm, PSF {J['optics']['psf']} px. The background is a smooth field by design (no skin texture): only the LASHES should match raw sharpness."] + wrap(START)))
    # ---------------- C: traces
    C = c_traces(J); cv2.imwrite(REV + "C_step2_traces.png", C)
    # ---------------- D: evidence map on raw (whole band, x1 native) + existence probability
    D = d_map(z, J); cv2.imwrite(REV + "D_step2_evidence.png", D)
    # ---------------- B: movie of the biggest changes
    b_movie(z, J)
    # ---------------- inventory
    E, tab = inventory(z, J); cv2.imwrite(REV + "E_step2_inventory.png", E); json.dump(tab, open(REV + "E_step2_inventory.json", "w"), indent=1)
    # darkening explained per third
    expl = {}
    for m, key in (("det_best", "p_db"), ("model", "p_m")):
        expl[m] = []
        for k in range(3):
            c0, c1 = J["tiles"][k][5]; mk_ = mask[:, c0:c1] > 0
            dark = np.clip(z["p_none"][:, c0:c1] - obs[:, c0:c1], 0, None)[mk_].sum(); un = np.clip(z[key][:, c0:c1] - obs[:, c0:c1], 0, None)[mk_].sum()
            expl[m].append(round(float(1 - un / max(dark, 1e-9)), 3))
    json.dump(expl, open(REV + "step2_darkening_explained.json", "w"), indent=1); print("darkening explained", expl)
    cands = sanity_candidates(z, "step2"); gate = sanity_gate(z, "step2"); print("sanity gate", gate, "candidates", len(cands))

def c_traces(J):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    tr = J["trace"]; its = [t["it"] for t in tr]; res = J["results"]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), dpi=110)
    cols = ["#1b7837", "#2166ac", "#b2182b"]
    for k, nm in enumerate(DA.THIRD_NAMES):
        a = ax[k]; a.plot(its, [t["train"][k] for t in tr], "-o", color=cols[k], ms=3, label="model, f531 (TRAINING)")
        for j, g in enumerate(J["held"]): a.plot(its, [t["held"][j][k] for t in tr], "--", color=cols[k], alpha=0.6, label=f"model, held-out {g} (lashes frozen, bg refit)")
        for m, ls, c in (("det_best", ":", "k"), ("det_default", "-.", "0.5"), ("none", "-", "0.75")):
            a.axhline(res[m]["train"][k], ls=ls, color=c, lw=1.2, label=f"{m} f531 {res[m]['train'][k]:.2f}")
            a.axhline(np.mean([h[k] for h in res[m]["held"]]), ls=ls, color=c, lw=0.6)
        a.set_title(f"{nm}: rms raw - model (grey) vs iteration"); a.set_xlabel("gradient iteration (3D renderer, Adam)"); a.legend(fontsize=7)
    fig.suptitle("C (step ii): training (f531) vs held-out (48683 / 48689, same lid pose) scores. Thin lines = held-out level of each baseline. " +
                 f"Start: 88 detector strands -> smooth 3D lashes. sigma_n {J['sigma_n']} grey, background knots {J['knot_px']} px", fontsize=9)
    fig.tight_layout(); p = REV + "_c.png"; fig.savefig(p); plt.close(fig); im = cv2.imread(p); os.remove(p); return im

def d_map(z, J):
    obs = z["obs"]; Hb = obs.shape[0]; ev = z["ev_ho"]; evt = z["ev_tr"]; px = z["px_model"]; N = len(ev)
    p_exist = 1 / (1 + np.exp(-np.clip(ev * 0.25, -30, 30)))                 # Bayes factor with composite-likelihood scale 1/4 px^2, prior odds 1
    base = bgr(u8(obs)); A1 = base.copy(); A2 = base.copy()
    plen0 = np.linalg.norm(np.diff(px, axis=1), axis=-1).sum(1).clip(min=5); order = np.argsort(ev / plen0); weak = order[:15]
    plen = np.linalg.norm(np.diff(px, axis=1), axis=-1).sum(1).clip(min=5); evl = ev / plen * 100            # support per 100 px of lash
    lo, hi = np.percentile(evl, 10), np.percentile(evl, 90)
    def col_ev(e):                                                    # red (<= 0) .. yellow (p10) .. green (>= p90), per 100 px
        e = evl[i_cur[0]]
        if e <= 0: return (0, 0, 255)
        t = np.clip((e - lo) / max(hi - lo, 1e-9), 0, 1); return (0, int(160 + 95 * t), int(255 * (1 - t)))
    i_cur = [0]
    for i in range(N):
        q = np.round(px[i]).astype(np.int32)
        i_cur[0] = i; cv2.polylines(A1, [q], False, col_ev(ev[i]), 1, cv2.LINE_AA)
        g = p_exist[i]; cv2.polylines(A2, [q], False, (0, int(255 * g), int(255 * (1 - g))), 1, cv2.LINE_AA)
    for r, i in enumerate(weak):
        q = np.round(px[i][-1]).astype(int); cv2.putText(A1, str(r + 1), (int(q[0]) + 2, int(q[1])), FONT, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    ls_ = z["len_sens"] if "len_sens" in z.files else np.zeros((N, 2)); Lm = z["marks"][:, 2]
    lines = [f"{r + 1:2d}. lash {z['ids'][i]}: held-out support {ev[i]:+.1f} ({ev[i] / plen0[i] * 100:+.1f} per 100 px), f531 support {evt[i]:+.1f}, length {Lm[i]:.1f} mm, data-loss change for -1 / +1 mm length {ls_[i, 0]:+.1f} / {ls_[i, 1]:+.1f}" for r, i in enumerate(weak)]
    dec = np.minimum(ls_[:, 0], ls_[:, 1]); prior_decided = np.where(dec < 2.0)[0]                 # < 2 loss units either way: the data barely care
    lines += ["", f"LENGTH: per-lash, data-decided. Lengths p10/50/90 {np.percentile(Lm, [10, 50, 90]).round(1).tolist()} mm (start {np.percentile(z['marks0'][:, 2], [10, 50, 90]).round(1).tolist()}).",
              f"Lashes whose length the data barely constrain (data-loss change < 2 for a 1 mm change either way): {len(prior_decided)} / {N}: " + ", ".join(str(z['ids'][i]) for i in prior_decided)]
    json.dump(dict(length_mm=Lm.round(2).tolist(), ids=[str(x) for x in z["ids"]], len_sens=ls_.round(2).tolist(), prior_decided=[str(z['ids'][i]) for i in prior_decided]), open(REV + "D_step2_lengths.json", "w"), indent=1)
    open(REV + "D_step2_weakest.txt", "w").write("\n".join(lines) + "\n")
    h = ["D (step ii): RAW f531 band, native pixels (top: nothing drawn)"]
    h2 = [f"EVIDENCE per lash = loss of the HELD-OUT frames (48683/48689) when it is removed (backgrounds fixed), per 100 px of lash: red = removing it improves the fit, yellow = weakest 10 %, green = strongest 10 %. Same lid pose: tests persistence against sensor noise, NOT lash vs crease / shadow (that needs other views). "
          f"{int((ev > 0).sum())} / {N} supported held-out, {int((evt > 0).sum())} / {N} on f531. Numbers = the 15 weakest (D_step2_weakest.txt). 1 px lines."]
    h3 = ["APPROXIMATE EXISTENCE PROBABILITY (not yet sampled): sigmoid(held-out support x 1/4, the composite-likelihood scale), prior odds 1. red = 0, green = 1"]
    return label(vstack_pad([label(base, h), label(A1, wrap(h2[0])), label(A2, h3)]), wrap(START))

def b_movie(z, J, nlash=12, k=4, box=90):
    obs = z["obs"]; px = z["snap_px"]; its = z["snap_its"]; ev = z["ev_ho"]; N = px.shape[1]
    move = np.abs(px[-1] - px[0]).max((1, 2)); kept = [i for i in np.argsort(-move) if ev[i] > 0][:nlash // 2]; rej = [i for i in np.argsort(ev) if ev[i] <= 0][:nlash // 2]
    frames = []; sheet = []
    for tag, sel in (("KEPT (held-out support > 0)", kept), ("REJECT CANDIDATE (held-out support <= 0: the data would remove it)", rej)):
        for i in sel:
            c = px[-1, i].mean(0); x0 = int(np.clip(c[0] - box, 0, obs.shape[1] - 2 * box)); y0 = int(np.clip(c[1] - box, 0, obs.shape[0] - 2 * box))
            sl = (slice(y0, y0 + 2 * box), slice(x0, x0 + 2 * box)); raw = bgr(zoom(u8(obs[sl]), k))
            res_ = bgr(zoom(diff(obs[sl], z["p_m"][sl]), k))
            for j, it in enumerate(its):
                ov = raw.copy()
                q0 = np.round((px[0, i] - [x0, y0]) * k).astype(np.int32); q = np.round((px[j, i] - [x0, y0]) * k).astype(np.int32)
                cv2.polylines(ov, [q0], False, (255, 160, 0), 1, cv2.LINE_AA); cv2.polylines(ov, [q], False, (0, 0, 255), 1, cv2.LINE_AA)
                fr = label(hstack_pad([label(raw, ["RAW (nothing drawn), x4 nearest"]), label(ov, [f"start (blue) vs iteration {it} (red)"]), label(res_, ["raw - final model (128 + 2x)"])]),
                           [f"B (step ii) lash {z['ids'][i]}: {tag}", f"held-out support {ev[i]:+.1f}, f531 support {z['ev_tr'][i]:+.1f}, moved {move[i]:.1f} px; crop x {x0} y {y0}"])
                frames.append(fr)
            sheet.append(frames[-1])
    h, w = max(f.shape[0] for f in frames), max(f.shape[1] for f in frames)
    vw = cv2.VideoWriter(REV + "B_step2_movie.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (w, h))
    for f in frames: vw.write(np.pad(f, ((0, h - f.shape[0]), (0, w - f.shape[1]), (0, 0))))
    vw.release()
    cv2.imwrite(REV + "B_step2_contact.png", vstack_pad([cv2.resize(s, (s.shape[1] // 2, s.shape[0] // 2), interpolation=cv2.INTER_AREA) for s in sheet]))

def inventory(z, J, cell=24):
    """the map of what the fill-in must explain: per 24 x 24 px cell of the lash band, residual darkening after the DETECTED lashes
    (model fitted to them) and oriented ridge energy of that residual (structure-tensor coherence x ridge strength) ->
    detected strand (cell crossed by a supported lash) / undetected clump (residual dark + oriented) / bare skin"""
    obs, mask = z["obs"], z["mask"] > 0; res = np.nan_to_num(z["p_m"] - obs)              # > 0: darker than the model
    r = np.clip(res, 0, None) * mask
    gx = cv2.Sobel(np.nan_to_num(obs).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(np.nan_to_num(obs).astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    J11 = cv2.GaussianBlur(gx * gx, (0, 0), 3); J22 = cv2.GaussianBlur(gy * gy, (0, 0), 3); J12 = cv2.GaussianBlur(gx * gy, (0, 0), 3)
    lam = np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2); coh = lam / (J11 + J22 + 1e-6)
    det_cells = np.zeros((obs.shape[0] // cell + 1, obs.shape[1] // cell + 1), bool)
    for i in range(len(z["ev_ho"])):
        if z["ev_ho"][i] <= 0: continue
        for q in z["px_model"][i]:
            yy, xx = int(q[1]) // cell, int(q[0]) // cell
            if 0 <= yy < det_cells.shape[0] and 0 <= xx < det_cells.shape[1]: det_cells[yy, xx] = True
    # one lash's darkening per cell: width 0.09 mm ~ 5 px x darkness 0.4 x background ~ 60 grey contrast ~ 24 grey x 5 px x 24 px rows
    per_lash = 0.4 * 60 * 5 * cell * 0.5
    over = bgr(u8(obs)); tab = {nm: dict(detected_cells=0, clump_cells=0, bare_cells=0, clump_lashes_est=0.0) for nm in DA.THIRD_NAMES}
    for yy in range(det_cells.shape[0]):
        for xx in range(det_cells.shape[1]):
            sl = (slice(yy * cell, (yy + 1) * cell), slice(xx * cell, (xx + 1) * cell)); m = mask[sl]
            if m.mean() < 0.5: continue
            nm = DA.THIRD_NAMES[int(DA.third_of_col(xx * cell + cell / 2))]
            dk = float(r[sl].sum()); co = float((coh[sl] * m).sum() / m.sum())
            if dk > 0.5 * per_lash and co > 0.35: cls, colr = "clump", (0, 140, 255); tab[nm]["clump_cells"] += 1; tab[nm]["clump_lashes_est"] += dk / per_lash   # dark, oriented residual LEFT after the fit: undetected lashes (even where a detected strand crosses)
            elif det_cells[yy, xx]: cls, colr = "detected", (0, 200, 0); tab[nm]["detected_cells"] += 1
            else: cls, colr = "bare", None; tab[nm]["bare_cells"] += 1
            if colr: cv2.rectangle(over, (xx * cell, yy * cell), ((xx + 1) * cell - 1, (yy + 1) * cell - 1), colr, 1)
    for nm in tab: tab[nm]["clump_lashes_est"] = round(tab[nm]["clump_lashes_est"], 1)
    t = [f"{nm}: detected-strand cells {v['detected_cells']}, UNDETECTED-CLUMP cells {v['clump_cells']} (~{v['clump_lashes_est']:.0f} lashes from the darkening), bare {v['bare_cells']}" for nm, v in tab.items()]
    E = label(vstack_pad([label(bgr(u8(obs)), ["RAW f531 band, native pixels, nothing drawn"]), label(over, ["INVENTORY, 24 px cells: ORANGE = undetected clump (dark, oriented residual left after the fitted detected lashes; also where a detected strand crosses); GREEN = explained by detected strands (held-out support); unmarked = bare skin"])]),
              ["E (step ii): LASH INVENTORY of f531 = the map of what the Monte Carlo fill-in must explain"] + wrap(START) + t +
              ["clump lash count = residual darkening / one lash's darkening (0.4 darkness x ~60 grey contrast x 5 px width per row x 24 rows x 0.5 overlap): a rough estimate"])
    return E, tab


# ------------------------------------------------------------------------------------------------ step (ii-c): clumps
def step2c(sub="main"):
    d = DA.OUT + f"step2c/{sub}/"; z = np.load(d + "clump.npz"); J = json.load(open(d + "clump.json")); res = J["results"]; moves = json.load(open(d + "moves.json"))
    obs = z["obs"]; mask = z["mask"] > 0; oz = np.load(DA.OUT + "orient/orient.npz"); th = oz[f"theta_{DA.F531}"][:obs.shape[0]]; cf = oz[f"conf_{DA.F531}"][:obs.shape[0]]
    alone = u8(14 + 241 * (0.5 * z["T_m"] + float(z["l_m"]) * (1 - z["T_m"])) ** 0.45)
    START2 = ("START: the 88 detector v6.1 strands (single lashes, smooth fits) + CLUMPS born by the model itself from the missed-lash map (ridge-filtered dark residual, "
              "grouped by proximity + the GH Gabor orientation field); Valentin's SANITY features are NOT used (held-out check only)")
    METH2 = ("RENDER: 3D tubes in the Unity rig (nvdiffrast), MEASURED optics 81.7 mm / 0.5 mm / PSF 1.06 px; BACKGROUND: lash-free from 31 OTHER frames (motion), "
             "lash-like leftovers -> local upper envelope; LOSS: photometric + Gaussian Haircut or_loss vs its Gabor orientation map; births / deaths of whole clumps on f531 only")
    origin = z["origin"]; px = z["px_model"]; isc = np.array([o.startswith("clump") for o in origin])
    def orient_panel(sl):
        """orientation field (GH map, confident pixels) as short ticks + the clump guides (orange) + single strands (cyan)"""
        o = bgr(zoom(u8(obs[sl]), 4)).copy(); y0, x0 = sl[0].start, sl[1].start; hh, ww = obs[sl].shape
        for yy in range(4, hh, 8):
            for xx in range(4, ww, 8):
                if not mask[y0 + yy, x0 + xx] or cf[y0 + yy, x0 + xx] > np.percentile(cf[mask], 40): continue
                a = th[y0 + yy, x0 + xx]; c = np.array([xx, yy]) * 4 + 2; e = 10 * np.array([np.cos(a), np.sin(a)])
                cv2.line(o, tuple((c - e).astype(int)), tuple((c + e).astype(int)), (120, 255, 120), 1, cv2.LINE_AA)
        for q in z["guides_px"]: cv2.polylines(o, [np.round((q - [x0, y0]) * 4 + 2).astype(np.int32)], False, (0, 160, 255), 2, cv2.LINE_AA)
        return o
    CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; rows = []
    for nm in ("temporal", "nasal", "central"):
        c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"]))
        pans = [label(bgr(zoom(u8(obs[sl]), 4)), ["RAW (nothing drawn)"]), label(orient_panel(sl), ["orientation field (GH Gabor map, green) + clump GUIDES (orange)"]),
                label(bgr(zoom(alone[sl], 4)), ["lashes alone (singles + clump children)"]), label(bgr(zoom(u8(z["p_m"][sl]), 4)), ["CLUMP MODEL render"]),
                label(bgr(zoom(diff(obs[sl], z["p_m"][sl]), 4)), ["raw - model (128 + 2x)"])]
        k = DA.THIRD_NAMES.index(nm)
        rows.append(label(hstack_pad(pans), [f"{nm.upper()} (SHADER crop x {c['x0']} y {c['y0']}), x4 nearest. rms f531 | held-out mean: model {res['model']['train'][k]:.2f} | {np.mean([h[k] for h in res['model']['held']]):.2f}   "
                                              f"detector best {res['det_best']['train'][k]:.2f} | {np.mean([h[k] for h in res['det_best']['held']]):.2f}   NO LASHES {res['none']['train'][k]:.2f} | {np.mean([h[k] for h in res['none']['held']]):.2f}"], col=(120, 255, 120)))
    ms = J["moves_summary"]
    head = ["A x4 (step ii-c): Valentin's CLUMP model on f531"] + wrap(START2) + wrap(METH2) + [
        f"clumps kept {J['n_clumps']}; lashes per third (T / C / N) {J['lashes_per_third']} (prior expectation {J['lambda_prior']}); births per third: " +
        "; ".join(f"{t}: proposed {v['proposed']}, accepted {v['accepted']}, deaths {v['deaths']}, rejected by data {v['rejected_by']['data']} / count prior {v['rejected_by']['count prior']} / shape {v['rejected_by']['shape prior']} / lift {v['rejected_by']['lift']}" for t, v in ms.items())]
    cv2.imwrite(REV + "A_step2c_x4.png", label(vstack_pad(rows), head))
    # missed-lash map AFTER the clump fit (what is still missing), per third
    r = np.nan_to_num(z["p_m"] - obs) * mask; g = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 1.5)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0); dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2); dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1); lam = 0.5 * (dxx + dyy) - np.sqrt(0.25 * (dxx - dyy) ** 2 + dxy ** 2)
    rz = np.nan_to_num(z["p_none"] - obs) * mask; gz = cv2.GaussianBlur(rz.astype(np.float32), (0, 0), 1.5)
    def comps(gg, ll, thr):
        rid = (-ll > thr) & (gg > 2.0) & mask; n, lab, st, cen = cv2.connectedComponentsWithStats(rid.astype(np.uint8), 8)
        keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 18]; return rid, lab, keep, cen
    dxx0 = cv2.Sobel(gz, cv2.CV_32F, 2, 0); dyy0 = cv2.Sobel(gz, cv2.CV_32F, 0, 2); dxy0 = cv2.Sobel(gz, cv2.CV_32F, 1, 1); lam0 = 0.5 * (dxx0 + dyy0) - np.sqrt(0.25 * (dxx0 - dyy0) ** 2 + dxy0 ** 2)
    thr = np.percentile(-lam0[mask], 96)                                   # ONE threshold (from the no-lash residual) for before / after
    rid0, lab0, k0, c0 = comps(gz, lam0, thr); rid1, lab1, k1, c1 = comps(g, lam, thr)
    cnt = lambda keep, cen: [int(sum(int((lab_ == k).sum()) for lab_ in [cen] for k in [] ))] if False else None
    def cnt(keep, cen, lab_): return [int(sum(int((lab_ == k).sum()) for k in keep if DA.third_of_col(cen[k][0]) == t)) for t in range(3)]   # missed RIDGE PIXELS (length), not components (fragmentation)
    n0, n1 = cnt(k0, c0, lab0), cnt(k1, c1, lab1)
    ov = bgr(u8(obs)).copy()
    for k in k1: ov[lab1 == k] = (0, 0, 255)
    cv2.imwrite(REV + "I_missed_lash_map_step2c.png", label(vstack_pad([label(bgr(u8(obs)), ["RAW f531 band, native px, nothing drawn"]), label(ov, ["RED = raw dark strands with NO model lash (ridge-filtered raw - model, >= 18 px)"])]),
                ["I (step ii-c): MISSED-LASH MAP after the clump fit (same ridge threshold as for the no-lash residual)",
                 f"missed dark-strand RIDGE PIXELS (~ length in px), per third T / C / N: no lashes {n0}, after the clump model {n1}"]))
    json.dump(dict(missed_before_no_lashes=dict(zip(DA.THIRD_NAMES, n0)), missed_after_clump_model=dict(zip(DA.THIRD_NAMES, n1)), moves_summary=ms), open(REV + "I_missed_lash_counts_step2c.json", "w"), indent=1)
    # births report (B for this step): the biggest accepted and rejected clump births, x4 raw with the proposal
    acc = sorted([m for m in moves if m["decision"] == "accept"], key=lambda m: -m["net"])[:6]; rej = sorted([m for m in moves if m["decision"] == "reject" and "net" in m], key=lambda m: -m["data_gain"])[:6]
    tiles_ = []
    for tag, lst in (("ACCEPTED", acc), ("REJECTED", rej)):
        for m in lst:
            P2 = np.array(m["polyline"]); cc = P2.mean(0); x0 = int(np.clip(cc[0] - 50, 0, DA.W - 100)); y0 = int(np.clip(cc[1] - 40, 0, obs.shape[0] - 80)); sl = (slice(y0, y0 + 80), slice(x0, x0 + 100))
            o = bgr(zoom(u8(obs[sl]), 4)).copy(); cv2.polylines(o, [np.round((P2 - [x0, y0]) * 4 + 2).astype(np.int32)], False, (0, 160, 255) if tag == "ACCEPTED" else (0, 0, 255), 1, cv2.LINE_AA)
            tiles_.append(label(hstack_pad([bgr(zoom(u8(obs[sl]), 4)), o, bgr(zoom(diff(obs[sl], z["p_m"][sl]), 4))]),
                                [f"{tag} clump birth ({m['third']}, round {m['round']}, N {m['N']}, {m.get('source')}): data gain {m['data_gain']:+.1f}, count prior {m['count_prior']:+.1f}, shape {m['shape_prior']:+.1f} -> net {m['net']:+.1f}" + (f"  reason: {m.get('reason')}" if tag == "REJECTED" else ""),
                                 "RAW | RAW + proposal (guide stroke from the residual) | raw - final model"]))
    if tiles_: cv2.imwrite(REV + "B_step2c_births.png", label(vstack_pad(tiles_), ["B (step ii-c): the biggest accepted and rejected CLUMP births, x4 nearest"] + wrap(START2)))
    # inventory + sanity with the clump model
    zz = dict(z); zz["ev_ho"] = np.ones(len(px)); E, tab = inventory(zz, dict(tiles=J["tiles"])); cv2.imwrite(REV + "E_step2c_inventory.png", E); json.dump(tab, open(REV + "E_step2c_inventory.json", "w"), indent=1)
    gate = sanity_gate(zz, "step2c"); cands = sanity_candidates(zz, "step2c"); NM, _ = near_metrics(dict(zz, p_dd=z["p_db"], ho_det_default=z["ho_det_best"]), J)
    json.dump(NM, open(REV + "step2c_near_lash_rms.json", "w"), indent=1); print("missed before/after", n0, n1, "sanity", gate, "near", NM)


# ------------------------------------------------------------------------------------------------ step (iii): closure -> f531 (Valentin)
def step3(sub="main"):
    d = DA.OUT + f"step3/{sub}/"; z = np.load(d + "closed.npz"); J = json.load(open(d + "closed.json")); S = J["stage_scores"]; l = float(z["l_m"])
    alone = lambda T: u8(14 + 241 * (0.5 * np.nan_to_num(T, nan=1) + l * (1 - np.nan_to_num(T, nan=1))) ** 0.45)
    co, cp, cT = z["closed_obs"], z["closed_pred"], z["closed_T"]; x0 = 560
    cm = z["closed_mask"] > 0 if "closed_mask" in z.files else np.ones(co.shape, bool)
    dC = np.where(cm, diff(co, cp), 128).astype(np.uint8)                 # residual shown ONLY where it is scored (2026-12-24: unmasked rows misread)
    r1 = hstack_pad([label(bgr(u8(co[:, x0:])), [f"RAW closed frame {int(z['ref'])} (C1, side view), nothing drawn"]), label(bgr(alone(cT[:, x0:])), ["reconstructed lashes alone"]),
                     label(bgr(u8(cp[:, x0:])), ["model render (closed pose)"]), label(bgr(dC[:, x0:]), ["raw - model (128 + 2x), scored mask only (grey = not scored)"])])
    fo = z["f531_obs"]
    def frow(T, pr, tag):
        return hstack_pad([label(bgr(u8(fo)), ["RAW f531, nothing drawn"]), label(bgr(alone(T)), [f"the SAME 3D lashes at f531: {tag}"]), label(bgr(u8(pr)), ["model render f531"]), label(bgr(diff(fo, pr)), ["raw - model (128 + 2x)"])])
    r2 = frow(z["f531_T_carried"], z["f531_pred_carried"], "carried RIGIDLY with the lid pose, NOT refitted")
    r3 = frow(z["f531_T"], z["f531_pred"], "after the JOINT refit (f531 + closed frames)")
    CR = json.load(open("D:/Komisaruk_Lab/Iris Study/SHADER_RENDER/crops.json"))["rows"]; zr = []
    for nm in ("temporal", "nasal"):
        c = CR[nm]; sl = (slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"]))
        zr.append(label(hstack_pad([label(bgr(zoom(u8(fo[sl]), 4)), ["RAW"]), label(bgr(zoom(alone(z["f531_T_carried"])[sl], 4)), ["carried from the closure (no refit)"]),
                                    label(bgr(zoom(alone(z["f531_T"])[sl], 4)), ["after the joint refit"]), label(bgr(zoom(u8(z["f531_pred"][sl]), 4)), ["render"]), label(bgr(zoom(diff(fo[sl], z["f531_pred"][sl]), 4)), ["raw - model"])]),
                        [f"{nm.upper()} SHADER crop, x4 nearest"], col=(120, 255, 120)))
    fmt = lambda v: " / ".join(f"{x:.2f}" for x in v) if isinstance(v, list) else f"{v:.2f}"
    rule = (f"RULE (calibrated on synthetic truth): single strands refined locally before the decision, accept if mean gain over the views > {J['tau']:.0f} per strand, lift gate {J['lift_gate_px']:.0f} px, clumps grown member by member, deaths per round"
            if "tau" in J else "RULE: old (unrefined clump births, gain / 4 + log 0.5 > 0)")
    head = ["STEP (iii), Valentin's directive: roots and 3D from the LONG CLOSURE (lashes side-on), carried RIGIDLY with the lid pose to f531 (lashes end-on, foreshortened), then refined jointly",
            "START: the closure agent's 16 closed-stack lashes (the trusted anchors) lifted in the closed view + births from the closed residual; f531 births judged on f531 AND the closed views; Valentin's strokes only as 2D direction hints",
            rule,
            "poses: closure agent cl7 o T_CO (tomo V19 refined), f531 = Rx(rx0) of the O lid frame; optics measured 81.7 / 0.5 / 1.06; closed background = closure agent V19 bgc (fitted jointly with its volume)",
            f"closed rms (train | held): no lashes {S['no_lashes_closed']['closed_train']:.2f} | {S['no_lashes_closed']['closed_held']:.2f};  closed fit {S['A_closed_fit']['closed_train']:.2f} | {S['A_closed_fit']['closed_held']:.2f};  after joint {S['C_joint_closed']['closed_train']:.2f} | {S['C_joint_closed']['closed_held']:.2f}",
            f"f531 rms T / C / N (f531 | held-out mean): no lashes {fmt(S['no_lashes_f531']['f531'])} | {fmt(list(np.mean(S['no_lashes_f531']['held'], 0)))};  carried {fmt(S['B_carried_to_f531']['f531'])} | {fmt(list(np.mean(S['B_carried_to_f531']['held'], 0)))};  joint {fmt(S['C_joint_f531']['f531'])} | {fmt(list(np.mean(S['C_joint_f531']['held'], 0)))}",
            f"clumps {J['n_clumps']}, strands {J['n_strands']}; births: {J['moves_summary']}; deaths {J.get('deaths', '-')}; anchors lifted {J['anchors']}"]
    if J.get("rootband"):
        rb = J["rootband"]; head.insert(2, f"fit5: closed views scored ONLY in a {rb['mm']} mm band ({rb['band_px']} px) around the posed root curve (closed tips are contact-deflected); free shapes from f531; "
                                           f"row 1 residual shown inside that band only; anchors: {J['anchors']} lifted, judged like every strand")
    sfx = "" if sub == "main" else f"_{sub}"
    cv2.imwrite(REV + f"M_step3_closure_to_f531{sfx}.png", label(vstack_pad([r1, r2, r3]), head)); cv2.imwrite(REV + f"M_step3_x4{sfx}.png", label(vstack_pad(zr), head[:3]))
    print(json.dumps(S, indent=1))

if __name__ == "__main__":
    {"step1": step1, "step2": step2, "step2c": step2c, "step3": step3}[sys.argv[1]](*sys.argv[2:])
