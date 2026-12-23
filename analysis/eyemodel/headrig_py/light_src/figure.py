"""The picture for Valentin: per frame REAL vs MODEL, zoomed on the image-right sclera under the border, true scale x1.5, both
camera-encoded (model grey = 14 + M^gamma). MODEL = the glint LEDs as they are + the CoTracker source at r 364 mm, both weights by
least squares in linear light over the visible globe + lid skin ("eye" region). Outlines (BOTH panels): RED = where the SOURCE's lash
shadows fall at r 364 mm (source alone, full / no-lash < 0.7, lash silhouettes excluded: geometry, independent of the fitted
intensity), ORANGE = the same at r 150 mm; GREEN = real shadows (circle: Valentin's confirmed clump f93/95/98; dots: CoTracker
shadow-class tracks; contour: shadow_qualify lid-borne streak mask f305/f531); CYAN = measured border. Table: predictions vs real.
usage: figure.py gamma"""
import sys, os, json, numpy as np, cv2
GAM = float(sys.argv[1]); sys.argv = [sys.argv[0], str(GAM)]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze.py")).read().split("# ---------------- band profile")[0])
R2 = json.load(open(f"{D}/result_g{GAM:.2f}.json")); RK = "eye_r364"
def lab(im, t, y=22, s=0.6, c=(0, 255, 255)): cv2.putText(im, t, (6, y), 0, s, (0, 0, 0), 2, cv2.LINE_AA); cv2.putText(im, t, (6, y), 0, s, c, 1, cv2.LINE_AA)
def outl(m, minA=20): cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); return [c for c in cs if cv2.contourArea(c) > minA]
rows = []
for f in FRAMES:
    d = DATA[f]; Mf, Mn = composite(d, RK)
    xm = int(min(d["cx"] + 420, 1300)); x0, x1 = max(0, xm - 330), min(1451, xm + 300); yb = int(d["b"][xm]); y0, y1 = max(0, yb - 110), min(1080, yb + 240)
    R = np.clip(d["g"], 0, 255).astype(np.uint8); Mg = np.clip(enc(Mf), 0, 255).astype(np.uint8)
    c364, c150 = outl(d["shadow_src_r364"]), outl(d["shadow_src_r150"]); q = None
    if os.path.exists(f"{SQ}/shadowq_f{f}_mask.npy"): q = outl(cv2.dilate(np.load(f"{SQ}/shadowq_f{f}_mask.npy").astype(np.uint8), np.ones((5, 5), np.uint8)))
    P = cot_shadows(f); pan = []
    for k, im in enumerate((R, Mg)):
        c = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        for x in range(x0, x1, 2): cv2.circle(c, (x, int(d["b"][x])), 1, (255, 255, 0), -1)
        for p in P: cv2.circle(c, (int(p[0]), int(p[1])), 1, (0, 200, 0), -1)
        if q is not None: cv2.drawContours(c, q, -1, (0, 220, 0), 1)
        if f in CLUMP: cv2.circle(c, CLUMP[f], 22, (0, 255, 0), 2)
        cv2.drawContours(c, c150, -1, (0, 165, 255), 1); cv2.drawContours(c, c364, -1, (0, 0, 255), 2)
        c = cv2.resize(c[y0:y1, x0:x1], None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        lab(c, f"f{f} " + ("REAL" if k == 0 else f"MODEL: glint LEDs + source r 364 mm (LS weights), gamma {GAM:.2f}"))
        if k == 1:
            e = R2["shadows"]["src_r364"][str(f)]; e1 = R2["shadows"]["src_r150"][str(f)]
            if "clump_dist_to_shadow_px" in e:
                lab(c, f"clump -> nearest source shadow: r364 {e['clump_dist_to_shadow_px']:.0f} px, r150 {e1['clump_dist_to_shadow_px']:.0f} px; real clump dip {e['real_clump_dip_linear']*100:.0f}% (linear)", y=44, s=0.5, c=(255, 255, 255))
            elif e.get("streak_within_6px") is not None:
                lab(c, f"streak px within 6 px of a source shadow: r364 {e['streak_within_6px']:.2f} vs control {e['control_within_6px']:.2f}; r150 {e1['streak_within_6px']:.2f} vs {e1['control_within_6px']:.2f}", y=44, s=0.5, c=(255, 255, 255))
        pan.append(c)
    rows.append(np.hstack([pan[0], np.full((pan[0].shape[0], 6, 3), 255, np.uint8), pan[1]]))
Wd = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 6), (0, Wd - r.shape[1]), (0, 0)), constant_values=255) for r in rows]; top = np.vstack(rows)
F_ = R2["fits"]; L = []
L.append(f"LEAST SQUARES, linear light (gamma {GAM:.2f}, black 14), one LED weight a + one source weight b for all 5 frames. Source weight as irradiance at the eye relative to the NASAL glint LED (b/a):")
for reg, nm in (("globe_", "visible globe band"), ("eye_", "globe band + lid skin")):
    L.append(f"   {nm:22s} " + "   ".join(f"r{k.split('_r')[1]}: b/a {F_[k]['b_over_a']:.3f} (unconstrained {F_[k]['unconstrained_b_over_a']:+.3f}), R2 {F_[k]['R2_all']:.3f}" for k in F_ if k.startswith(reg)) + (f"   | LED only R2 {F_['LED_only']['R2_all']:.3f}" if reg == "globe_" else ""))
L.append("SOURCE LASH SHADOWS (source alone < 0.7, silhouettes out)   clump f93/95/98: distance clump -> nearest source shadow (px) | nearest shadow blob offset (dx,dy)    streaks f305/f531: share within 6 px vs control")
for k in ("src_r150", "src_r364", "src_r1000", "LED"):
    s = R2["shadows"][k]; t = "  ".join(f"f{f}: {s[str(f)]['clump_dist_to_shadow_px']:.0f}px" + (f" ({s[str(f)]['nearest_blob_offset_px'][0]:+.0f},{s[str(f)]['nearest_blob_offset_px'][1]:+.0f})" if 'nearest_blob_offset_px' in s[str(f)] else "") for f in (93, 95, 98))
    t += "   " + "  ".join(f"f{f}: {s[str(f)]['streak_within_6px']:.2f} vs {s[str(f)]['control_within_6px']:.2f}" for f in (305, 531))
    t += "   CoTracker shadow tracks within 10 px: " + " ".join(f"f{f} {s[str(f)].get('cotracker_within_10px', float('nan')):.2f} (ctl {s[str(f)].get('control_S_within_10px', float('nan')):.2f})" for f in (93, 95, 98))
    L.append(f"  {k:9s} {t}")
L.append("IRIS TOP/BOTTOM (feyn per-angle code; model = 14 + M^gamma, no refit)   gap px | real | LED only | LS eye r150/364/1000 | source ALONE r364")
for f in FRAMES:
    e = R2["feyn"][str(f)]; L.append(f"  f{f}: gap {e['real']['gap']:.0f} | real {e['real']['top_bot']:.2f} | LED {e['LED_only']['top_bot']:.2f} | " + "/".join(f"{e[k]['top_bot']:.2f}" for k in ("eye_r150", "eye_r364", "eye_r1000")) + f" | alone {e['srconly_r364']['top_bot']:.2f}")
L.append("  real curve (edge_vs_gap_fixedborder): 0.95 gap>90, 0.77 60-90, 0.70 40-60, 0.56-0.59 0-40")
L.append("DARK BAND under the border (image-right sclera, linear, relative to 100-120 px below):  mean at 4-12 px | 20-32 px")
for f in FRAMES:
    b = R2["band"][str(f)]; dd = np.array(b["d_px"])
    def v(k, lo, hi): z = np.array(b[k], float); return np.nanmean(z[(dd >= lo) & (dd <= hi)])
    L.append(f"  f{f}: real {v('real', 4, 12):.2f}|{v('real', 20, 32):.2f}   LED {v('LED_only', 4, 12):.2f}|{v('LED_only', 20, 32):.2f}   LS eye r364 {v('eye_r364', 4, 12):.2f}|{v('eye_r364', 20, 32):.2f}   source alone r364 {v('srconly_r364', 4, 12):.2f}|{v('srconly_r364', 20, 32):.2f}")
L.append("IRIS FAN (log grey per 0.1 limbus r; x nasal+, y down+; fan atlas BN070622_L +0.008, +0.025)")
for f in FRAMES:
    e = R2["fan"][str(f)]; L.append(f"  f{f}: real {e['real'][0]:+.3f},{e['real'][1]:+.3f}   LED {e['LED_only'][0]:+.3f},{e['LED_only'][1]:+.3f}   LS eye r364 {e['eye_r364'][0]:+.3f},{e['eye_r364'][1]:+.3f}   source alone r364 {e['srconly_r364'][0]:+.3f},{e['srconly_r364'][1]:+.3f}")
L.append("SOURCE GLINT (mirror point on the cornea; predicted peak = b/a x real nasal-LED glint flux (lower bound, saturated) / blur sigma 3.6 px; grey over local background)")
for f in FRAMES:
    e = R2["glint"][str(f)]; t = f"  f{f}: at ({e['r364_px'][0]:.0f},{e['r364_px'][1]:.0f}) {'in the pupil' if e['r364_inside_pupil'] else 'on the iris'}: predicted >= " + "/".join(f"{e[f'eye_r{r}']['predicted_peak_over_bg_grey_lowerbound']:.0f}" for r in (150, 364, 1000)) + f" (LS eye r150/364/1000)   real {e['r364_real_peak_over_bg_grey']:+.0f} (sd {e['r364_real_sd_grey']:.1f})"
    if "r364_median31_peak_over_bg_grey" in e: t += f"   31-frame median {e['r364_median31_peak_over_bg_grey']:+.1f} (sd {e['r364_median31_sd_grey']:.1f})"
    L.append(t)
T = np.full((19 * len(L) + 16, top.shape[1], 3), 255, np.uint8)
for i, t in enumerate(L): cv2.putText(T, t, (8, 20 + 19 * i), 0, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
leg = np.full((30, top.shape[1], 3), 255, np.uint8); cv2.putText(leg, "RED = source lash shadows at r 364 mm (source alone < 0.7)   ORANGE = same at r 150 mm   GREEN = real shadows (circle: Valentin's clump; dots: CoTracker shadow tracks; contour: lid-borne streaks)   CYAN = border", (8, 20), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
out = f"{D}/LIGHT_SOURCE_TEST_g{GAM:.2f}.png"; cv2.imwrite(out, np.vstack([leg, top, T])); print("wrote", out)
