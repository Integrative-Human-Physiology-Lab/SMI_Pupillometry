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
METHOD = ("RENDER: 3D tube meshes in the Unity rig geometry (nvdiffrast, 3x3 supersampling, defocus 73 mm / 3.2 mm + PSF 1.1 px, LED shadow ratio); "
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
           f"Unity's 34 measured lashes (red in Unity) vs the same exported tubes in ours: {lash['ours_within_2px_of_unity'] * 100:.0f} % of our lash pixels within 2 px of Unity's, {lash['unity_within_2px_of_ours'] * 100:.0f} % of Unity's within 2 px of ours"]
    A = label(vstack_pad([top, hstack_pad(zooms[:3]), hstack_pad(zooms[3:6]), hstack_pad(zooms[6:9])]), txt)
    cv2.imwrite(REV + "A_step1_export_check.png", A)
    # D: lash-level overlay (native px, central band), Unity red vs ours
    sl = (slice(150, 480), slice(300, 1150)); o = bgr(u8(real[sl])).copy(); o[red[sl]] = (0, 0, 255); o[mine[sl] & red[sl]] = (0, 255, 255); o[mine[sl] & ~red[sl]] = (255, 255, 0)
    D = label(vstack_pad([label(bgr(u8(real[sl])), ["REAL f531 band, native px, nothing drawn"]), label(o, ["red = Unity's measured lashes only, cyan = ours only, yellow = both (the 34 LashLightDemo lashes, exported tubes)"])]),
              ["D (step i): per-lash geometry check of the export (no fitting): the same 3D lashes in Unity and in our renderer"])
    cv2.imwrite(REV + "D_step1_lashes_unity_vs_ours.png", D); print(json.dumps(J, indent=1))

# ------------------------------------------------------------------------------------------------ step (ii)
def step2():
    z = np.load(DA.OUT + "step2/fit1.npz"); J = json.load(open(DA.OUT + "step2/fit1.json")); res = J["results"]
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
        rows.append(label(hstack_pad(ims), [f"{nm.upper()} crop x {x}-{x + 260}, y {y}-{y + 170} (picture px, x2 nearest). rms raw - model, f531 (train) | held-out 48683/48689 mean:",
                                             f"  model {tr('model'):.2f} | {ho('model'):.2f}    detector best look {tr('det_best'):.2f} | {ho('det_best'):.2f}    detector default look {tr('det_default'):.2f} | {ho('det_default'):.2f}    no lashes {tr('none'):.2f} | {ho('none'):.2f} grey"], col=(120, 255, 120)))
    head = ["A (step ii): f531 ALONE, single-view appearance check in the 3D renderer (scores only inside the lash band, sparkle / glints masked)"] + wrap(START) + wrap(METHOD)
    lk = res["det_best"]["look"]; mk = res["model"]["look"]
    head += [f"detector best shared look: width {lk['w']:.2f} mm, darkness {lk['rho']:.2f}, hair grey {lk['l_grey']:.0f};  model: median width {mk['w_med']:.3f} mm, median darkness {mk['rho_med']:.2f}, hair grey {mk['l_grey']:.1f}"]
    A = label(vstack_pad(rows), head); cv2.imwrite(REV + "A_step2_f531.png", A)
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
    order = np.argsort(ev); weak = order[:15]
    def col_ev(e): t = np.clip(e / 40.0, -1, 1); return (0, int(255 * min(1, 1 + t)), int(255 * min(1, 1 - t))) if True else None
    for i in range(N):
        q = np.round(px[i]).astype(np.int32)
        cv2.polylines(A1, [q], False, col_ev(ev[i]), 1, cv2.LINE_AA)
        g = p_exist[i]; cv2.polylines(A2, [q], False, (0, int(255 * g), int(255 * (1 - g))), 1, cv2.LINE_AA)
    for r, i in enumerate(weak):
        q = np.round(px[i][-1]).astype(int); cv2.putText(A1, str(r + 1), (int(q[0]) + 2, int(q[1])), FONT, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    lines = [f"{r + 1:2d}. lash {z['ids'][i]}: held-out support {ev[i]:+.1f}, f531 support {evt[i]:+.1f}, p(exists) {p_exist[i]:.2f}" for r, i in enumerate(weak)]
    open(REV + "D_step2_weakest.txt", "w").write("\n".join(lines) + "\n")
    h = ["D (step ii): RAW f531 band, native pixels (top: nothing drawn)"]
    h2 = [f"EVIDENCE per lash = loss of the HELD-OUT frames (48683/48689) when it is removed (backgrounds fixed): green = supported, red = removing it improves the fit. "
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
            if det_cells[yy, xx]: cls, colr = "detected", (0, 200, 0); tab[nm]["detected_cells"] += 1
            elif dk > 0.5 * per_lash and co > 0.35: cls, colr = "clump", (0, 140, 255); tab[nm]["clump_cells"] += 1; tab[nm]["clump_lashes_est"] += dk / per_lash
            else: cls, colr = "bare", None; tab[nm]["bare_cells"] += 1
            if colr: cv2.rectangle(over, (xx * cell, yy * cell), ((xx + 1) * cell - 1, (yy + 1) * cell - 1), colr, 1)
    for nm in tab: tab[nm]["clump_lashes_est"] = round(tab[nm]["clump_lashes_est"], 1)
    t = [f"{nm}: detected-strand cells {v['detected_cells']}, UNDETECTED-CLUMP cells {v['clump_cells']} (~{v['clump_lashes_est']:.0f} lashes from the darkening), bare {v['bare_cells']}" for nm, v in tab.items()]
    E = label(vstack_pad([label(bgr(u8(obs)), ["RAW f531 band, native pixels, nothing drawn"]), label(over, ["INVENTORY, 24 px cells: GREEN = crossed by a detected strand with held-out support; ORANGE = undetected clump (dark residual after the detected lashes + oriented ridge texture); unmarked = bare skin"])]),
              ["E (step ii): LASH INVENTORY of f531 = the map of what the Monte Carlo fill-in must explain"] + wrap(START) + t +
              ["clump lash count = residual darkening / one lash's darkening (0.4 darkness x ~60 grey contrast x 5 px width per row x 24 rows x 0.5 overlap): a rough estimate"])
    return E, tab

if __name__ == "__main__":
    {"step1": step1, "step2": step2}[sys.argv[1]]()
