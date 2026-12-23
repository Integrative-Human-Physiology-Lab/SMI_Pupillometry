"""Picture for Valentin, EXTENDED source (2026-12-22): per frame REAL | MODEL (glint LEDs + area source alpha 18 deg at 364 mm, both
weights by least squares in linear light, globe band + lid skin) | the area source's OWN lash-shadow dip map 1 - full/no-lash (0..10 %,
lash silhouettes grey) with the POINT source's shadows (r 364, < 0.7) in red for comparison. GREEN = real shadows (Valentin's clump,
streak mask), CYAN = border. Table: least squares, shadow dips (real vs predicted), iris top/bottom, dark band, fan, glint.
usage: RUN=ext figure_ext.py gamma"""
import sys, os, json, numpy as np, cv2
GAM = float(sys.argv[1]); sys.argv = [sys.argv[0], str(GAM)]; os.environ["RUN"] = "ext"
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze.py")).read().split("# ---------------- band profile")[0])
R2 = json.load(open(f"{D}/result_ext_g{GAM:.2f}.json")); MK = "a18r364"; RK = f"eye_{MK}"; iM = LAB.index(MK); iP = LAB.index("pt364")
def lab(im, t, y=22, s=0.55, c=(0, 255, 255)): cv2.putText(im, t, (6, y), 0, s, (0, 0, 0), 2, cv2.LINE_AA); cv2.putText(im, t, (6, y), 0, s, c, 1, cv2.LINE_AA)
def outl(m, minA=20): cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); return [c for c in cs if cv2.contourArea(c) > minA]
rows = []
for f in FRAMES:
    d = DATA[f]; Mf, Mn = composite(d, RK); xm = int(min(d["cx"] + 420, 1300)); x0, x1 = max(0, xm - 330), min(1451, xm + 300); yb = int(d["b"][xm]); y0, y1 = max(0, yb - 110), min(1080, yb + 240)
    dip = 1 - d["src"][iM] / np.maximum(d["src_nl"][iM], 1e-12); dmap = cv2.applyColorMap(np.clip(dip / 0.10 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO); dmap[d["sil"]] = 128
    cP = outl(d[f"shadow_src_pt364"]); q = outl(cv2.dilate(np.load(f"{SQ}/shadowq_f{f}_mask.npy").astype(np.uint8), np.ones((5, 5), np.uint8))) if os.path.exists(f"{SQ}/shadowq_f{f}_mask.npy") else []
    pans = []
    for k, c in enumerate((cv2.cvtColor(np.clip(d["g"], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), cv2.cvtColor(np.clip(enc(Mf), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), dmap.copy())):
        for x in range(x0, x1, 2): cv2.circle(c, (x, int(d["b"][x])), 1, (255, 255, 0), -1)
        cv2.drawContours(c, q, -1, (0, 220, 0), 1)
        if f in CLUMP: cv2.circle(c, CLUMP[f], 22, (0, 255, 0), 2)
        if k == 2: cv2.drawContours(c, cP, -1, (0, 0, 255), 1)
        c = cv2.resize(c[y0:y1, x0:x1], None, fx=1.0, fy=1.0); lab(c, f"f{f} " + ("REAL" if k == 0 else f"MODEL: LEDs + area alpha 18 r 364 (LS), g {GAM:.2f}" if k == 1 else "area source alone: shadow dip 0-10% (red: POINT r364)"))
        e = R2["shadows"][f"src_{MK}"][str(f)]
        if k == 2 and "clump_dip_source_alone_r9" in e: lab(c, f"clump dip: real {e['real_clump_dip_linear']*100:.1f}%, area alone {e['clump_dip_source_alone_r9']*100:.1f}%, LS model {e['clump_dip_composite_r9']*100:.2f}%", y=44, c=(255, 255, 255))
        if k == 2 and e.get("streak_mean_dip") is not None: lab(c, f"streak px dip: area alone {e['streak_mean_dip']*100:.1f}% vs control {e['control_mean_dip']*100:.1f}%", y=44, c=(255, 255, 255))
        pans.append(c)
    rows.append(np.hstack([pans[0], np.full((pans[0].shape[0], 4, 3), 255, np.uint8), pans[1], np.full((pans[0].shape[0], 4, 3), 255, np.uint8), pans[2]]))
Wd = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 4), (0, Wd - r.shape[1]), (0, 0)), constant_values=255) for r in rows]; top = np.vstack(rows)
F_ = R2["fits"]; L = [f"LEAST SQUARES (linear light, gamma {GAM:.2f}, black 14; LED weight a, source weight b; all 5 frames): b/a in render units (area 1 nit, point 345 cd x (r/33)^2) | R2"]
for reg in ("globe", "eye"): L.append(f"   {reg:5s}: " + "   ".join(f"{lb} b/a {F_[f'{reg}_{lb}']['b_over_a']:.3f} (uncons. {F_[f'{reg}_{lb}']['unconstrained_b_over_a']:+.3f}) R2 {F_[f'{reg}_{lb}']['R2_all']:.3f}" for lb in LAB) + (f"   LED only R2 {F_['LED_only']['R2_all']:.3f}" if reg == "globe" else ""))
L.append("LASH-SHADOW DIP (linear; 1 - full/no-lash):  clump f93/95/98: real | source alone | LS model        streaks f305/f531: source-alone dip on streak px vs control        hp corr source-alone vs real (S region) f305/93/95/98/531")
for lb in LAB:
    s = R2["shadows"][f"src_{lb}"]
    L.append(f"  {lb:8s} " + "  ".join(f"f{f}: {s[str(f)]['real_clump_dip_linear']*100:.1f}|{s[str(f)]['clump_dip_source_alone_r9']*100:.1f}|{s[str(f)]['clump_dip_composite_r9']*100:.2f}%" for f in (93, 95, 98)) + "    " +
             "  ".join(f"f{f}: {s[str(f)]['streak_mean_dip']*100:.1f}% vs {s[str(f)]['control_mean_dip']*100:.1f}%" for f in (305, 531)) + "    " + " ".join(f"{s[str(f)]['hp_corr_S_source_alone_vs_real']:+.2f}" for f in FRAMES))
L.append("IRIS TOP/BOTTOM (feyn code; model = 14 + M^gamma, no refit): gap | real | LED only | LS eye " + "/".join(LAB) + " | source alone " + "/".join(LAB))
for f in FRAMES:
    e = R2["feyn"][str(f)]; L.append(f"  f{f}: gap {e['real']['gap']:.0f} | real {e['real']['top_bot']:.2f} | LED {e['LED_only']['top_bot']:.2f} | " + "/".join(f"{e['eye_' + lb]['top_bot']:.2f}" for lb in LAB) + " | " + "/".join(f"{e['srconly_' + lb]['top_bot']:.2f}" for lb in LAB))
L.append("DARK BAND under the border (linear, rel. to 100-120 px): mean 4-12 px | 20-32 px:  real | LED | LS eye a18r364 | source alone " + "/".join(LAB))
for f in FRAMES:
    b = R2["band"][str(f)]; dd = np.array(b["d_px"]); v = lambda k, lo, hi: np.nanmean(np.array(b[k], float)[(dd >= lo) & (dd <= hi)])
    L.append(f"  f{f}: real {v('real', 4, 12):.2f}|{v('real', 20, 32):.2f}  LED {v('LED_only', 4, 12):.2f}|{v('LED_only', 20, 32):.2f}  LS {v(RK, 4, 12):.2f}|{v(RK, 20, 32):.2f}  alone " + "  ".join(f"{v('srconly_' + lb, 4, 12):.2f}|{v('srconly_' + lb, 20, 32):.2f}" for lb in LAB))
L.append("IRIS FAN (log grey per 0.1 limbus r; x nasal+, y down+; atlas BN +0.008,+0.025): real | LED | LS eye a18r364 | source alone " + "/".join(LAB))
for f in FRAMES:
    e = R2["fan"][str(f)]; L.append(f"  f{f}: real {e['real'][0]:+.3f},{e['real'][1]:+.3f}  LED {e['LED_only'][0]:+.3f},{e['LED_only'][1]:+.3f}  LS {e[RK][0]:+.3f},{e[RK][1]:+.3f}  alone " + "  ".join(f"{e['srconly_' + lb][0]:+.3f},{e['srconly_' + lb][1]:+.3f}" for lb in LAB))
L.append("CORNEAL REFLECTION of the source (centre at the mirror point; disc radius (R/2) alpha; flux = LS irradiance ratio x real nasal-LED glint flux, a lower bound): predicted grey over background vs real")
for f in FRAMES:
    e = R2["glint"][str(f)]; L.append(f"  f{f}: centre ({e['pt364_px'][0]:.0f},{e['pt364_px'][1]:.0f}) in the pupil   predicted >= " + "  ".join(f"{lb} {e['eye_' + lb]['predicted_peak_over_bg_grey_lowerbound']:.1f} (E/E_LED {e['eye_' + lb]['irradiance_rel_nasal_led']:.3f})" for lb in LAB) + f"   real {e['pt364_real_peak_over_bg_grey']:+.0f} (sd {e['pt364_real_sd_grey']:.1f})")
X_ = json.load(open(f"{D}/extended_derive.json"))
L.append(f"SIZE FROM THE DATA (extended_derive.py): (a) penumbra of the real streaks alpha {X_['a_penumbra_g0.3']['alpha_deg_median']:.1f}-{X_['a_penumbra_g0.45']['alpha_deg_median']:.1f} deg  (b) glint bound alpha >= {X_['b_glint']['alpha_min_deg_pupil_uniformity']:.0f} deg  (c) iris top/bottom vs lid alpha {X_['c_topbottom']['alpha_deg']:.0f} deg (90%: {X_['c_topbottom']['boot_alpha_deg_q'][0]:.0f}-{X_['c_topbottom']['boot_alpha_deg_q'][2]:.0f}), centre el {X_['c_topbottom']['el_centre_deg']:.1f}")
T = np.full((19 * len(L) + 16, top.shape[1], 3), 255, np.uint8)
for i, t in enumerate(L): cv2.putText(T, t, (8, 20 + 19 * i), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
out = f"{D}/EXTENDED_SOURCE_TEST_g{GAM:.2f}.png"; cv2.imwrite(out, np.vstack([top, T])); print("wrote", out)
