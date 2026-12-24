"""Valentin's "nice shadow" (G_start, his purple outline; located on f531 by template matching: shadow/nice_shadow_location.json, picture
x ~940-1098, y ~311-462, on the sclera just below the nasal lid margin). Is it a CAST SHADOW (which light, which lashes), lid-margin
shading, out-of-focus lashes seen directly, or a reflection? Evidence (CPU):
  1. eye-fixed or not: f531 minus the eye-registered motion stack (31 frames at other lid angles; mc2_bgstack) in the patch
  2. motion with the lid: for every stack frame, the patch pattern's displacement (phase correlation of frame - stack vs f531 - stack,
     in the patch) against the lid-angle change d; compared with the PREDICTED displacement per degree of
       (a) the lashes themselves seen directly (points of the fitted 3D lashes that project into the patch, rotated with the lid),
       (b) their SHADOW on the globe from each refit LED (LED -> lash point ray, first hit on the sclera sphere r 12 / cornea r 7.8),
          rotated with the lid (lashes move, the LED and globe stay)
  3. softness: edge width of the patch's streaks vs the penumbra each hypothesis predicts (LED radius 0.5 mm; caster-receiver distance)
Output: REVIEW/L_nice_shadow.png (raw | f531 - stack | the same for 4 other lid angles), shadow/nice_shadow_evidence.json."""
import os, sys, json, numpy as np, cv2
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA, mc2_scene as SC
OUT = DA.OUT + "shadow/"; REV = DA.OUT + "REVIEW/"
def rot_x(P, deg, c):
    a = np.radians(deg); Q = P - c; y, z = Q[..., 1], Q[..., 2]; u, v = -z, y
    return np.stack([Q[..., 0], u * np.sin(a) + v * np.cos(a), -(u * np.cos(a) - v * np.sin(a))], -1) + c
def sphere_hit(o, d, c, r):
    oc = o - c; b = (oc * d).sum(-1); cc = (oc * oc).sum(-1) - r * r; disc = b * b - cc; t = -b - np.sqrt(np.clip(disc, 0, None)); return np.where((disc > 0) & (t > 0), t, np.nan)
def main():
    loc = json.load(open(OUT + "nice_shadow_location.json")); hull = np.array(loc["outline_picture_px"], np.float32)
    x0, y0 = int(hull[:, 0].min()), int(hull[:, 1].min()); x1, y1 = int(hull[:, 0].max()), int(hull[:, 1].max())
    pm = np.zeros((DA.H, DA.W), np.uint8); cv2.fillPoly(pm, [hull.astype(np.int32)], 1); pm = pm > 0
    bz = np.load(DA.OUT + "bg/bg_motion.npz"); B = bz["B_stack"]; H1 = B.shape[0]
    f531, _ = DA.frame(DA.F531); d531 = (f531[:H1] - B)
    sc = SC.Scene(); cam = sc.cam; eyec = np.array(sc.js["eye"]["pos"]); fwd = np.array(sc.js["eye"]["forward"])
    phi = np.load(DA.LM + "closure/lid_phi.npy"); phi0 = float(phi[DA.F531]); J = json.load(open(DA.FR + "bgstack_frames.json"))
    # 1. eye-fixed? the patch in f531 - stack (if it were an eye-fixed feature, the stack would contain it and the difference would vanish)
    dpatch = float(np.median(d531[pm[:H1]])); dark_frac = float((d531[pm[:H1]] < -4).mean())
    # 2. displacement per frame
    sl = (slice(y0 - 20, y1 + 20), slice(x0 - 20, x1 + 20)); ref = cv2.GaussianBlur(d531[sl].astype(np.float32), (0, 0), 2); win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    meas = []
    for g in J["frames"]:
        try: im, _ = DA.frame(g)
        except FileNotFoundError: continue
        dg = cv2.GaussianBlur((im[:H1] - B)[sl].astype(np.float32), (0, 0), 2); (tx, ty), resp = cv2.phaseCorrelate(ref * win, dg * win)
        meas.append(dict(g=int(g), dphi=float(phi[g] - phi0), dx=float(tx), dy=float(ty), resp=float(resp)))
    M = np.array([[m["dphi"], m["dx"], m["dy"], m["resp"]] for m in meas]); ok = M[:, 3] > 0.05
    slope = np.polyfit(M[ok, 0], M[ok, 2], 1)[0] if ok.sum() >= 4 else float("nan"); slope_x = np.polyfit(M[ok, 0], M[ok, 1], 1)[0] if ok.sum() >= 4 else float("nan")
    # predictions from the fitted 3D lashes (step ii-c clump model)
    zc = np.load(DA.OUT + "step2c/main/clump.npz"); P = zc["P3"].reshape(-1, 3); q, _ = cam.proj(P)
    leds = [L for L in sc.leds() if L["kind"] == "led"]; pred = {}
    def disp(Pa, Pb): qa, _ = cam.proj(Pa); qb, _ = cam.proj(Pb); return np.nanmedian(qb - qa, axis=0)
    inpatch_direct = pm[np.clip(q[:, 1].round().astype(int), 0, DA.H - 1), np.clip(q[:, 0].round().astype(int), 0, DA.W - 1)] & (q[:, 0] >= 0) & (q[:, 0] < DA.W)
    Pd = P[inpatch_direct]; pred["direct lashes"] = dict(n_points=int(len(Pd)), px_per_deg=(disp(Pd, rot_x(Pd, 1.0, eyec)).round(2).tolist() if len(Pd) else None))
    corneac = eyec - 5.96 * fwd
    for L in leds:
        def shadow_of(PP):
            d = PP - L["pos"]; d = d / np.linalg.norm(d, axis=-1, keepdims=True); t_s = sphere_hit(L["pos"][None], d, eyec[None], 12.0); t_c = sphere_hit(L["pos"][None], d, corneac[None], 7.8)
            t = np.fmin(np.where(np.isfinite(t_s), t_s, np.inf), np.where(np.isfinite(t_c), t_c, np.inf)); t[~np.isfinite(t)] = np.nan
            tl = np.linalg.norm(PP - L["pos"], axis=-1); t[t < tl] = np.nan                       # the hit must lie BEYOND the lash (shadow side)
            return L["pos"][None] + d * t[:, None], tl, t
        S, tl, t = shadow_of(P); qs, _ = cam.proj(S); fin = np.isfinite(qs).all(1)
        inp = np.zeros(len(P), bool); qi = np.round(qs[fin]).astype(int); okk = (qi[:, 0] >= 0) & (qi[:, 0] < DA.W) & (qi[:, 1] >= 0) & (qi[:, 1] < DA.H)
        idx = np.where(fin)[0][okk]; inp[idx] = pm[qi[okk, 1], qi[okk, 0]]
        if inp.sum() == 0: pred[L["name"]] = dict(n_points=0, note="no shadow of the fitted lashes falls in the patch"); continue
        S1, _, _ = shadow_of(rot_x(P[inp], 1.0, eyec)); d1 = disp(S[inp], S1)
        gap = (t - tl)[inp]; pen = 2 * L["radius"] * gap / tl[inp] * cam.F / np.median(((S[inp] - cam.pos) @ cam.fwd))      # penumbra width (px)
        pred[L["name"]] = dict(n_points=int(inp.sum()), px_per_deg=np.round(d1, 2).tolist(), caster_to_receiver_mm=float(np.median(gap)), penumbra_px=float(np.median(pen)))
    # 3. softness of the streaks: the edge width (10-90 %) across the dominant orientation in f531 - stack
    g = cv2.GaussianBlur(d531.astype(np.float32), (0, 0), 1.0); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    gm = np.hypot(gx, gy)[pm[:H1]]; contrast = float(np.percentile(d531[pm[:H1]], 90) - np.percentile(d531[pm[:H1]], 10)); edge_w = float(contrast / max(np.percentile(gm, 90) / 8.0, 1e-3))
    ev = dict(location=dict(x=[x0, x1], y=[y0, y1]), f531_minus_stack_median_grey=dpatch, dark_fraction=dark_frac, displacement_measured=dict(dy_px_per_deg=float(slope), dx_px_per_deg=float(slope_x), frames=meas),
              predicted=pred, streak_edge_width_px_approx=edge_w, patch_contrast_grey=contrast)
    json.dump(ev, open(OUT + "nice_shadow_evidence.json", "w"), indent=1); print(json.dumps({k: v for k, v in ev.items() if k != "displacement_measured"}, indent=1)); print("measured dy/deg %.2f dx/deg %.2f (n %d)" % (slope, slope_x, ok.sum()))
    # figure: raw crops + (frame - stack) for f531 and 4 frames at other lid angles
    order = sorted(meas, key=lambda m: m["dphi"]); pick = [order[0], order[len(order) // 3], order[2 * len(order) // 3], order[-1]]
    u8 = lambda a: np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8); Z = lambda a: cv2.resize(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    rows = [np.hstack([Z(u8(f531[sl])), Z(u8(128 + 3 * d531[sl]))])]
    for m in pick:
        im, _ = DA.frame(m["g"]); rows.append(np.hstack([Z(u8(im[sl])), Z(u8(128 + 3 * (im[:H1] - B)[sl]))]))
    labels = ["f531 (lid 0 deg rel.)"] + [f"g{m['g']} (lid {m['dphi']:+.1f} deg rel.)" for m in pick]
    out = []
    for r_, t_ in zip(rows, labels):
        bar = np.zeros((26, r_.shape[1], 3), np.uint8); cv2.putText(bar, t_ + ": RAW | frame - motion stack (128 + 3x)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1); out += [bar, r_]
    head = np.zeros((80, out[1].shape[1], 3), np.uint8)
    for i, t_ in enumerate(["L: Valentin's 'nice shadow' (his outline from G_start, matched to f531), x2 nearest",
                            f"measured motion of the pattern: {slope:+.2f} px (y) / {slope_x:+.2f} px (x) per degree of lid rotation",
                            "predicted per degree: " + "; ".join(f"{k}: {v.get('px_per_deg')}" for k, v in pred.items())[:150]]):
        cv2.putText(head, t_, (6, 20 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(REV + "L_nice_shadow.png", np.vstack([head] + out))
if __name__ == "__main__": main()
