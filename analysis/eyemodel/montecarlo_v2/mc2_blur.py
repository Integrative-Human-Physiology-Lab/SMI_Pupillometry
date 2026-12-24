"""MEASURE the blur of f531 (raw 48686) vs depth instead of assuming optics (coordinator / Valentin 2026-12-24: "why so much blur?").
CPU only. Depths: camera-axis depth (mm) from the EXPORTED Unity geometry (step1/ours_depth.npy: the occluder G-buffer) or analytic.
Features, each converted to a Gaussian blur sigma (px, total = camera PSF + defocus):
  pupil edge  radial profiles through the lower pupil edge, erf fit; depth = the pupil's virtual image through the cornea
              (apex depth + 3.05 mm, Gullstrand; apex from the export's eye pose). Upper bound (pigment ruff): NOT fitted
  lid edge    the lid-margin -> sclera step along the lower edge of the exported lid (head proxy + margin strip), central columns,
              erf fit; depth = G-buffer depth there. Upper bound (a rounded margin + meniscus are not a step).
  sparkles    isolated, unsaturated specular spots on the lid skin (white top-hat peaks), 2D Gaussian fit; depth = G-buffer depth
              of the head proxy at the spot. Upper bound (a spot has its own size): the LOWER envelope per depth bin is used.
  lashes      cross-sections of the fitted step-(ii) lashes, root half (near the margin), profile = box(width w) * Gaussian(sigma), w and
              sigma both free; depth = the lash's own 3D depth (data-fitted). Sharpest 30 % per depth bin.
  glints      GLINT_SHAPE: camera PSF sigma0 1.0-1.2 px at the glints' virtual images (73.0-73.3 mm), "M is never defocused".
Thin lens fit to the lower envelope: sigma^2 = s0^2 + (A F |z - s| / (z s) / 4)^2, F 4764.1 px.
Outputs: montecarlo_v2/blur/blur.json, REVIEW/G_blur_vs_depth.png."""
import os, sys, json, numpy as np, cv2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA, mc2_scene as SC
from scipy.optimize import least_squares
from scipy.special import erf
OUT = DA.OUT + "blur/"; os.makedirs(OUT, exist_ok=True); F = 4764.1

def erf_fit(r, v):
    """v(r) = a + b * 0.5 (1 + erf((r - r0) / (sqrt2 sigma))): returns sigma, r0, contrast, rms"""
    def f(p): return p[0] + p[1] * 0.5 * (1 + erf((r - p[2]) / (np.sqrt(2) * abs(p[3]) + 1e-6))) - v
    p0 = [v[:3].mean(), v[-3:].mean() - v[:3].mean(), r[np.argmax(np.abs(np.gradient(v)))], 1.5]
    s = least_squares(f, p0, bounds=([-50, -300, r.min(), 0.2], [300, 300, r.max(), 15])); return abs(s.x[3]), s.x[2], s.x[1], float(np.sqrt(np.mean(s.fun ** 2)))

def box_gauss_fit(x, v):
    """lash cross profile: v = bg - c * [box(w) * G(sigma)](x - x0) (+ slope): returns sigma, w, contrast, rms"""
    def model(p):
        bg, c, x0, w, sg, sl = p; a = (x - x0); g = np.sqrt(2) * sg
        return bg + sl * a - c * 0.5 * (erf((a + w / 2) / g) - erf((a - w / 2) / g))
    p0 = [np.median(v[[0, 1, -2, -1]]), np.median(v[[0, 1, -2, -1]]) - v.min(), x[np.argmin(v)], 4.0, 1.5, 0.0]
    s = least_squares(lambda p: model(p) - v, p0, bounds=([0, 0, x.min(), 0.5, 0.3, -5], [300, 200, x.max(), 20, 10, 5])); return s.x[4], s.x[3], s.x[1], float(np.sqrt(np.mean(s.fun ** 2)))

def sample(img, pts): return cv2.remap(img, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)

def main():
    raw, _ = DA.frame(DA.F531); raw = raw.astype(np.float32); depth = np.load(DA.OUT + "step1/ours_depth.npy"); role = np.load(DA.OUT + "step1/ours_role.npy")
    sc = SC.Scene(); cam = sc.cam; eye = np.array(sc.js["eye"]["pos"]); fwd = np.array(sc.js["eye"]["forward"])
    apex = eye - 13.85 * fwd; z_apex = float((apex - cam.pos) @ cam.fwd); z_pupil = z_apex + 3.05
    pts = []
    # ---------------- pupil edge (lower half: no lid), 2 deg steps
    cx, cy = DA.CX531_PIC, 507.85; r = np.arange(200, 300, 0.25)
    rows = []
    for a in np.radians(np.arange(30, 151, 2)):
        P = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], -1)[None]; v = sample(raw, P)[0]
        if v.min() > 60: continue
        sg, r0, c, e = erf_fit(r, v)
        if c > 20 and e < 4 and 0.3 < sg < 10: rows.append((sg, r0))
    pp = np.array(rows); pts.append(dict(feature="pupil edge (virtual image through the cornea)", depth_mm=z_pupil, sigma_px=float(np.median(pp[:, 0])), sigma_p25=float(np.percentile(pp[:, 0], 25)), n=len(pp), kind="edge"))
    # ---------------- lid edge (exported lid lower edge), central columns
    E = np.load(DA.OUT + "step1/lid_edge.npy")[0]; rows = []
    for x in range(int(DA.CX531_PIC - 350), int(DA.CX531_PIC + 350), 6):
        if not np.isfinite(E[x]): continue
        y = np.arange(E[x] - 12, E[x] + 12, 0.25); v = sample(raw, np.stack([np.full_like(y, x), y], -1)[None])[0]
        sg, r0, c, e = erf_fit(y, v)
        if abs(c) > 15 and e < 4 and 0.3 < sg < 10: rows.append((sg, float(depth[int(round(r0)) - 3, x])))
    ll = np.array(rows); pts.append(dict(feature="lid-margin edge (upper bound: rounded margin + meniscus)", depth_mm=float(np.median(ll[:, 1])), sigma_px=float(np.median(ll[:, 0])), sigma_p25=float(np.percentile(ll[:, 0], 25)), n=len(ll), kind="edge"))
    # ---------------- skin sparkles: isolated unsaturated top-hat peaks on the head proxy (lash band rows)
    g8 = np.clip(raw, 0, 255).astype(np.uint8); th = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(np.float32)
    mx = cv2.dilate(th, np.ones((9, 9), np.uint8)); cand = np.argwhere((th == mx) & (th > 25) & (raw < 225) & (role == 0)); spark = []
    yy, xx = np.mgrid[-5:6, -5:6]
    for y, x in cand:
        if y < 6 or x < 6 or y > DA.H - 7 or x > DA.W - 7: continue
        w = th[y - 5:y + 6, x - 5:x + 6]
        if (w > 0.5 * th[y, x]).sum() > 30: continue                                   # not compact
        def f(p): return (p[0] * np.exp(-((xx - p[1]) ** 2 + (yy - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - w).ravel()
        s = least_squares(f, [float(th[y, x]), 0, 0, 1.2, 0], bounds=([0, -2, -2, 0.3, -20], [300, 2, 2, 6, 50]))
        if np.sqrt(np.mean(s.fun ** 2)) < 0.12 * th[y, x]: spark.append((s.x[3], float(depth[y, x]), int(x), int(y)))
    sp = np.array(spark)
    # ---------------- lash cross-sections (step ii fitted lashes, root half)
    fz = np.load(DA.OUT + "step2/aper_3.2/fit1.npz"); px = fz["px_model"]; zmap = fz["zmap"]
    import torch; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "montecarlo")); import mc_geom as MG
    A = MG.anchors(); RL = MG.RootLine(A)
    with torch.no_grad(): P3, _ = MG.lash_curves(RL, torch.tensor(fz["marks"], dtype=torch.float32))
    zl = ((P3.numpy() - cam.pos) @ cam.fwd)
    lash = []
    for i in range(len(px)):
        for j in range(2, 11, 2):                                                     # root half
            a, b = px[i, j - 1], px[i, j + 1]; t = (b - a) / (np.linalg.norm(b - a) + 1e-9); n = np.array([-t[1], t[0]]); c = px[i, j]
            xs = np.arange(-9, 9.01, 0.25); P = (c[None] + xs[:, None] * n[None])[None]
            if P.min() < 2 or P[..., 0].max() > DA.W - 3 or P[..., 1].max() > DA.H - 3: continue
            v = sample(raw, P)[0]; sg, w, con, e = box_gauss_fit(xs, v)
            if con > 12 and e < 3.5 and 0.35 < sg < 9 and 1.0 < w < 15: lash.append((sg, float(zl[i, j]), w, con))
    la = np.array(lash)
    # ---------------- lower envelopes per depth bin
    def envelope(arr, q):
        out = []
        for z0 in np.arange(58, 76, 1.5):
            m = (arr[:, 1] >= z0) & (arr[:, 1] < z0 + 1.5)
            if m.sum() >= 5: out.append((z0 + 0.75, float(np.percentile(arr[m, 0], q)), int(m.sum())))
        return out
    env_sp = envelope(sp, 10) if len(sp) else []; env_la = envelope(la, 30) if len(la) else []
    for z, s_, n in env_sp: pts.append(dict(feature="skin sparkle, 10th pct (upper bound)", depth_mm=z, sigma_px=s_, n=n, kind="point"))
    for z, s_, n in env_la: pts.append(dict(feature="lash cross-section, 30th pct (sharpest)", depth_mm=z, sigma_px=s_, n=n, kind="line"))
    pts.append(dict(feature="glints (GLINT_SHAPE: camera PSF, M never defocused)", depth_mm=73.15, sigma_px=1.1, n=0, kind="point"))
    # ---------------- thin-lens fit (sparkles + lashes + pupil + glint; lid edge only as an upper bound)
    # fit on the point-like / line features only; the pupil edge (pigment ruff, behind the refracting cornea) and the lid edge (rounded
    # margin + meniscus) are not sharp physical steps: upper bounds, shown but not fitted; lash bins need >= 10 sections
    D = np.array([[p["depth_mm"], p["sigma_px"]] for p in pts if p["kind"] != "edge" and (p["kind"] != "line" or p["n"] >= 10)])
    def res_(q):
        s0, s, A_ = q; pred = np.sqrt(s0 ** 2 + (A_ * F * np.abs(D[:, 0] - s) / (D[:, 0] * s) / 4) ** 2); return pred - D[:, 1]
    # all three free is degenerate over 66-73 mm (PSF -> 0.6 bound, focus -> 90 mm): the camera PSF is FIXED at the glints' 1.1 px
    # (GLINT_SHAPE) and focus + aperture are fitted; the free fit is kept in the json for the record
    free = None
    for s_init in (62, 66, 70, 74):
        r_ = least_squares(res_, [1.1, s_init, 1.0], bounds=([0.6, 50, 0.0], [2.5, 90, 8]), loss="soft_l1", f_scale=0.3)
        if free is None or r_.cost < free.cost: free = r_
    res2 = lambda q: res_([1.1, q[0], q[1]]); best = None
    for s_init in (60, 64, 68, 72, 76):
        r_ = least_squares(res2, [s_init, 1.0], bounds=([50, 0.0], [90, 8]), loss="soft_l1", f_scale=0.3)
        if best is None or r_.cost < best.cost: best = r_
    s0 = 1.1; sf, Af = best.x
    # profile: aperture upper bound at the best focus (95 %: cost doubles)
    prof = [(A_, float(np.sum(res2([sf, A_]) ** 2))) for A_ in np.linspace(0, 3.2, 33)]
    out = dict(points=pts, fit=dict(psf_sigma_px=float(s0), psf_fixed_from="GLINT_SHAPE glints", focus_mm=float(sf), aperture_mm=float(Af), rms_px=float(np.sqrt(np.mean(best.fun ** 2)))),
               free_fit_degenerate=dict(psf=float(free.x[0]), focus=float(free.x[1]), aperture=float(free.x[2])), aperture_profile_at_best_focus=[[round(a_, 2), round(c_, 3)] for a_, c_ in prof],
               apex_depth_mm=z_apex, n_sparkles=len(sp), n_lash_sections=len(la), assumed_before=dict(focus_mm=73.0, aperture_mm=3.2, psf=1.1))
    def sig(z, s, A_, s0_): return np.sqrt(s0_ ** 2 + (A_ * F * np.abs(z - s) / (z * s) / 4) ** 2)
    out["sigma_at_depth"] = {f"{z:.0f} mm": dict(measured_fit=round(float(sig(z, sf, Af, s0)), 2), assumed_73_3p2=round(float(sig(z, 73, 3.2, 1.1)), 2)) for z in (60, 62, 64, 66, 68, 70, 72, 74)}
    json.dump(out, open(OUT + "blur.json", "w"), indent=1); np.savez(OUT + "blur_points.npz", sparkles=sp, lashes=la, pupil=pp, lid=ll)
    # ---------------- figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), dpi=110)
    if len(sp): ax[0].scatter(sp[:, 1], sp[:, 0], s=6, c="0.6", label=f"skin sparkles (n {len(sp)}, upper bounds)")
    if len(la): ax[0].scatter(la[:, 1], la[:, 0], s=6, c="tab:green", alpha=0.5, label=f"lash cross-sections, root half (n {len(la)})")
    for p in pts:
        mk = {"edge": "s", "point": "^", "line": "o"}[p["kind"]]; ax[0].scatter([p["depth_mm"]], [p["sigma_px"]], marker=mk, s=60, edgecolor="k", zorder=5)
        ax[0].annotate(p["feature"].split(" (")[0].split(",")[0], (p["depth_mm"], p["sigma_px"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    zz = np.linspace(56, 78, 200); ax[0].plot(zz, sig(zz, sf, Af, s0), "r-", label=f"thin lens fit: focus {sf:.1f} mm, aperture {Af:.2f} mm, PSF {s0:.2f} px")
    ax[0].plot(zz, sig(zz, 73, 3.2, 1.1), "b--", label="ASSUMED before: focus 73 mm, aperture 3.2 mm, PSF 1.1 px")
    ax[0].set_xlabel("camera-axis depth (mm; Unity-rig export)"); ax[0].set_ylabel("Gaussian blur sigma (px)"); ax[0].set_ylim(0, 8); ax[0].legend(fontsize=7)
    ax[0].set_title("G: blur MEASURED on f531 vs depth")
    tab = [["depth", "measured fit", "assumed 73 / 3.2"]] + [[k, f"{v['measured_fit']:.2f}", f"{v['assumed_73_3p2']:.2f}"] for k, v in out["sigma_at_depth"].items()]
    ax[1].axis("off"); t = ax[1].table(cellText=tab, loc="upper center"); t.scale(1, 1.4)
    ax[1].text(0, 0.15, "\n".join(f"{p['feature']}: depth {p['depth_mm']:.1f} mm, sigma {p['sigma_px']:.2f} px (n {p['n']})" for p in pts if p["kind"] != "point" or "glint" in p["feature"])[:1500], fontsize=7, transform=ax[1].transAxes)
    fig.tight_layout(); fig.savefig(DA.OUT + "REVIEW/G_blur_vs_depth.png"); print(json.dumps(out["fit"]), json.dumps(out["sigma_at_depth"]))
    for p in pts: print(p)

if __name__ == "__main__": main()
