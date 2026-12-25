"""CHECK FIRST (coordinator 2026-12-25, Valentin: "the 3D model should sort it out"): how well do the forward model's OWN lid / eye structures
match the raw frame, before they can be used as a fixed physical layer? On f531 and the held-out f531-pose frame 48689: the renderer's
G-buffer (exported Unity scene, f531 pose) gives per pixel the visible role (head skin / lid-margin strip / sclera / iris / pupil backdrop);
its role BOUNDARIES (lid margin = the lower edge of the margin strip over the globe; limbus; pupil edge) are drawn on the raw frame at x4,
next to the checked f531 border (fullrec) and the LashNet v3da pupil fit. The lid-lip shadow is NOT rendered by this renderer (it exists as
SHADER_RENDER/UNITY_PORTS/04 HLSL + the numpy mirror sr_lidband_check.py on the iris plane): marked as missing.
-> REVIEW/PHYSICS_check_<g>.png, REVIEW/physics_check.json (per column offsets of the rendered margin vs the checked border; pupil radius)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_gpu; mc2_gpu.acquire("physics layer check")
import numpy as np, torch, cv2
import mc2_scene as SC, mc2_render as RD, mc2_data as DA
from mc2_figs import u8, bgr, label, hstack_pad, vstack_pad, zoom, REV
scene = SC.Scene(); R = RD.Renderer(scene); v = RD.View(scene.cam, 0, 0, SC.W, 640, ss=1)
with torch.no_grad(): gb = R.gbuffer(v)
role = gb["role"].cpu().numpy(); names = R.occ_roles; print("roles", names, flush=True)
b = DA.border531(); xs = np.arange(SC.W)
# rendered lid margin = per column the lowest row whose role is a lid role (head / margin) above the globe (sclera / iris)
lid_ids = [names.index(r) for r in ("head", "margin") if r in names]; eye_ids = [names.index(r) for r in ("sclera", "iris") if r in names]
ym = np.full(SC.W, np.nan)
for x in xs:
    col = role[:, x]; lid = np.isin(col, lid_ids); eye = np.isin(col, eye_ids)
    ys = np.nonzero(lid[:-1] & eye[1:])[0]
    if len(ys): ym[x] = ys[np.argmin(np.abs(ys - b[x]))] + 0.5
off = ym - b; ok = np.isfinite(off)
# pupil: the rendered pupil backdrop / iris inner edge vs LashNet's pupil fit
ln = np.load(DA.OUT + "lashnet/v3da_20261224_2108/g48686_lash.npz"); pc = np.asarray(ln["pupil_c"], float).ravel()[:2]; pr = float(np.nanmedian(ln["r_raw"]))
iris = role == names.index("iris") if "iris" in names else np.zeros_like(role, bool)
edge = cv2.morphologyEx(iris.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
ey, ex = np.nonzero(edge); rr = np.hypot(ex - pc[0], ey - pc[1]); inner = rr < pr * 1.5
r_model = float(np.median(rr[inner])) if inner.any() else float("nan")
res = dict(roles=names, margin_vs_checked_border_px=dict(median=round(float(np.nanmedian(off)), 2), p10=round(float(np.nanpercentile(off, 10)), 2), p90=round(float(np.nanpercentile(off, 90)), 2), columns=int(ok.sum())),
           iris_inner_edge_radius_px=dict(rendered=round(r_model, 1), lashnet_pupil_fit_on_raw=round(pr, 1), note="the scene has no separate pupil role: the rendered iris edge found is the LIMBUS; the rasterised pupil is unrefracted (step (i): 25 px too small)"), lid_lip_shadow="NOT rendered by mc2_render (UNITY_PORTS/04 + sr_lidband_check.py exist; not in this image model)")
print(json.dumps(res), flush=True)
crops = [(nm, x0, int(b[x0 + 100] - 50), 200, 100) for nm, x0 in (("temporal margin", 150), ("central margin", 500), ("nasal margin", 1000))] + \
        [("pupil edge (right)", int(pc[0] + pr - 100), int(pc[1] - 60), 200, 120)]
for g in (DA.F531, DA.HELD[1]):
    im, _ = DA.frame(g); rows = []
    for nm, x0, y0, w, h in crops:
        sl = (slice(y0, y0 + h), slice(x0, x0 + w)); raw = bgr(zoom(u8(im[sl]), 4)); ov = raw.copy()
        def draw(yv, col):
            pts = np.stack([(xs - x0) * 4 + 2, (yv - y0) * 4 + 2], 1); m = np.isfinite(yv) & (xs >= x0) & (xs < x0 + w)
            if m.sum() > 1: cv2.polylines(ov, [pts[m].round().astype(np.int32)], False, col, 1, cv2.LINE_AA)
        draw(b, (255, 255, 0)); draw(ym, (0, 0, 255))
        e2 = edge[sl]; ov[np.kron(e2, np.ones((4, 4), bool)).astype(bool)] = (0, 255, 0)
        t = np.linspace(0, 2 * np.pi, 400); cv2.polylines(ov, [np.stack([(pc[0] + pr * np.cos(t) - x0) * 4, (pc[1] + pr * np.sin(t) - y0) * 4], 1).round().astype(np.int32)], True, (255, 0, 255), 1, cv2.LINE_AA)
        rows.append(label(hstack_pad([label(raw, [f"RAW g{g} {nm}"]), label(ov, ["cyan = checked border; red = RENDERED lid margin (G-buffer); green = rendered iris edges (limbus / pupil, unrefracted); magenta = LashNet pupil fit"])]), [f"{nm}: crop x {x0} y {y0}, x4 nearest"], col=(120, 255, 120)))
    cv2.imwrite(REV + f"PHYSICS_check_g{g}.png", label(vstack_pad(rows), [f"PHYSICS LAYER CHECK g{g} (f531 pose): rendered margin - checked border median {res['margin_vs_checked_border_px']['median']} px (p10 {res['margin_vs_checked_border_px']['p10']}, p90 {res['margin_vs_checked_border_px']['p90']}); no pupil role in the G-buffer (rendered iris edge = limbus); LashNet pupil fit r {res['iris_inner_edge_radius_px']['lashnet_pupil_fit_on_raw']} px; lid-lip shadow NOT rendered"]))
json.dump(res, open(REV + "physics_check.json", "w"), indent=1)
