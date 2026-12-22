"""v9: one rigid CASTER (the curled lash clump above Valentin's confirmed shadow clump) + one point light, blink-85 reopening.
FULL-FRAME px in all inputs / outputs (picture px = full - 235 internally).
 shadow track (Valentin-confirmed): f91 (1300,470) f92 (1291,384) f93 (1284,344) f94 (1281,322) f95 (1279,302) f96 (1279,292)
   f97 (1279,288) f98 (1276,285) f99-103 (1276,283).
 caster track: template (110 x 100 px, band-pass sigma 2 - sigma 30, highlights > 200 masked to the local median) on the lash
   cluster directly above the shadow in f99, centred at full (1280,175); matched in f91-f100 within +-45 px of the position
   predicted by rigidly rotating a point on that pixel's ray (66 mm) with the lid (v6 parallax-fitted rotation per frame).
 model: caster centroid C (3D, lid frame at f99) moves with the lid: C_t = Rx(phi_t - phi_99) C; image = proj(C_t);
   shadow = first globe hit of the ray from the light L through C_t. Fit C (3) + L (az, el, log r) to both tracks over f91-100
   (sigma 5 px caster, 8 px shadow); sd from the Jacobian; profile over the light direction; check vs the v4 ridge
   el = -0.30 az + 10 (focus 70). Sensitivity: caster template shifted +-40 px in x.
usage: v9_clump.py [focus=70]"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FOCUS = sys.argv[1] if len(sys.argv) > 1 else "70"; sys.argv = [sys.argv[0], FOCUS]
import geom_bn as G, v6_seq_fit as F, v4_epochs as E4
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = F.OUT; Z = F.Z; idx = F.idx; OFF = 235; X = F.X
FIT = json.load(open(f"{OUT}/v6_seq_fit_focus{FOCUS}.json")); PHI = {int(t): v for t, v in FIT["fits"]["A_parallax"]["phi"].items()}; REF = 99
SH = {91: (1300, 470), 92: (1291, 384), 93: (1284, 344), 94: (1281, 322), 95: (1279, 302), 96: (1279, 292), 97: (1279, 288), 98: (1276, 285), 99: (1276, 283), 100: (1276, 283)}
FR = list(range(91, 101))
def bp(t):
    g = Z["gray"][idx(t)].astype(np.float32); med = cv2.medianBlur(np.clip(g, 0, 255).astype(np.uint8), 21).astype(np.float32); g = np.where(g > 200, med, g)
    return cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 30)
def track_caster(c_full=(1280, 175), w=110, h=100):
    c = np.array([c_full[0] - OFF, c_full[1]], float); B = bp(REF); T = B[int(c[1]) - h // 2:int(c[1]) + h // 2, int(c[0]) - w // 2:int(c[0]) + w // 2]; d0 = G.ray(*c); pos = {}; ncc = {}
    for t in FR:
        P = G.rot_x(G.C + 66.0 * d0, PHI[t] - F.theta(REF)); pr, _ = G.proj(P); Bt = bp(t); sr = 45
        x0, y0 = int(pr[0]) - w // 2 - sr, int(pr[1]) - h // 2 - sr; S = Bt[max(y0, 0):y0 + h + 2 * sr, x0:x0 + w + 2 * sr]
        if y0 < 0 or S.shape != (h + 2 * sr, w + 2 * sr): continue
        r = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED); _, mx, _, (i, j) = cv2.minMaxLoc(r); pos[t] = np.array([x0 + i + w // 2, y0 + j + h // 2], float); ncc[t] = float(mx)
    return pos, ncc
def model(p, t):
    C = p[:3]; a, e, lr = p[3:]; L = np.exp(lr) * E4.sdir(a, e); Ct = G.rot_x(C, PHI[t] - F.theta(REF)); q, _ = G.proj(Ct); G.DEFAULT_GAZE = F.gaze(t)
    S = E4.cast_pt(Ct[None], L)[0]; s = G.proj(S)[0] if np.all(np.isfinite(S)) else np.array([np.nan, np.nan]); return q, s
def resid(p, ct, sh=SH, frames=FR):
    out = []
    for t in frames:
        q, s = model(p, t)
        if t in ct: out += list((q - ct[t]) / 5.0)
        out += list((s - (np.array(sh[t]) - [OFF, 0])) / 8.0) if np.all(np.isfinite(s)) else [10.0, 10.0]
    return np.array(out)
def solve(ct):
    best = None
    for lam in (60.0, 63.0, 66.0, 69.0):
        C0 = G.rot_x(G.C + lam * G.ray(*ct[REF]), 0.0)
        for a in np.arange(-80, 81, 10.0):
            for e in np.arange(-40, 41, 10.0):
                for r_ in (50.0, 100.0, 300.0):
                    p0 = np.r_[C0, a, e, np.log(r_)]; c = np.sum(resid(p0, ct) ** 2)
                    if best is None or c < best[0]: best = (c, p0)
    r = least_squares(resid, best[1], args=(ct,), x_scale="jac", diff_step=1e-4, max_nfev=400)
    J = r.jac; s2 = 2 * r.cost / max(len(r.fun) - 6, 1); cov = np.linalg.pinv(J.T @ J) * s2; return r.x, np.sqrt(np.diag(cov)), r
def main():
    res = {}
    for dx in (0, -40, 40):
        ct, ncc = track_caster((1280 + dx, 175)); p, sd, r = solve(ct)
        per = {t: dict(caster_px=float(np.linalg.norm(model(p, t)[0] - ct[t])) if t in ct else None, shadow_px=float(np.linalg.norm(model(p, t)[1] - (np.array(SH[t]) - [OFF, 0])))) for t in FR}
        a, e, lr = p[3:]; ridge = -0.30 * a + 10.0; Cn = p[:3]
        res[str(dx)] = dict(caster_template_full=[1280 + dx, 175], caster_track_full={t: [float(v[0] + OFF), float(v[1])] for t, v in ct.items()}, caster_ncc=ncc,
                            caster_xyz_mm=Cn.tolist(), caster_sd_mm=sd[:3].tolist(), caster_height_above_globe_mm=float(np.linalg.norm(Cn) - 12.0), caster_forward_of_globe_centre_mm=float(-Cn[2]),
                            light_az=float(a), light_el=float(e), light_r_mm=float(np.exp(lr)), light_sd_az_el_logr=sd[3:].tolist(), light_xyz_mm=(np.exp(lr) * E4.sdir(a, e)).tolist(),
                            ridge_el_at_az=ridge, el_minus_ridge=float(e - ridge), residual_px=per, rms_caster_px=float(np.sqrt(np.nanmean([v["caster_px"] ** 2 for v in per.values() if v["caster_px"] is not None]))),
                            rms_shadow_px=float(np.sqrt(np.nanmean([v["shadow_px"] ** 2 for v in per.values()]))))
        print("caster dx %+d: light az %.1f+-%.1f el %.1f+-%.1f r %.0f (logr sd %.2f) | ridge el %.1f (diff %+.1f) | caster xyz %s mm, %.1f mm above globe | rms caster %.1f shadow %.1f px" % (
            dx, a, sd[3], e, sd[4], np.exp(lr), sd[5], ridge, e - ridge, np.round(Cn, 2), np.linalg.norm(Cn) - 12, res[str(dx)]["rms_caster_px"], res[str(dx)]["rms_shadow_px"]), flush=True)
        if dx == 0: P0, CT0 = p, ct
    # profile over the light direction (caster re-fitted for each direction, distance free)
    AZ = np.arange(-80, 81, 5.0); EL = np.arange(-40, 41, 5.0); prof = np.zeros((len(AZ), len(EL)))
    for i, a in enumerate(AZ):
        for j, e in enumerate(EL):
            f = lambda q: resid(np.r_[q[:3], a, e, q[3]], CT0); rr = least_squares(f, np.r_[P0[:3], P0[5]], x_scale="jac", diff_step=1e-4, max_nfev=60); prof[i, j] = 2 * rr.cost
    res["profile"] = dict(az=AZ.tolist(), el=EL.tolist(), chi2=prof.tolist(), min=float(prof.min()))
    json.dump(res, open(f"{OUT}/v9_clump_focus{FOCUS}.json", "w"), indent=1); figure(P0, CT0, res, AZ, EL, prof)
def figure(p, ct, res, AZ, EL, prof):
    fig = plt.figure(figsize=(20, 10)); gsp = fig.add_gridspec(2, 4); cl = cv2.createCLAHE(3.0, (8, 8))
    for i, t in enumerate((91, 93, 95, 98)):
        ax = fig.add_subplot(gsp[0, i]); x0, x1, y0, y1 = 900, 1250, 60, 560; g = cl.apply(Z["gray"][idx(t)][y0:y1, x0:x1]); ax.imshow(g, cmap="gray", extent=[x0 + OFF, x1 + OFF, y1, y0])
        ax.plot(X + OFF, Z["border"][idx(t)], "y--", lw=0.7)
        if t in ct: c = ct[t]; ax.add_patch(plt.Rectangle((c[0] + OFF - 55, c[1] - 50), 110, 100, fill=False, ec="lime", lw=2))
        s = SH[t]; ax.add_patch(plt.Rectangle((s[0] - 55, s[1] - 55), 110, 110, fill=False, ec="red", lw=2))
        q, sm = model(p, t); ax.plot(sm[0] + OFF, sm[1], "r+", ms=18, mew=3); ax.plot(q[0] + OFF, q[1], "g+", ms=14, mew=2)
        ax.set_xlim(x0 + OFF, x1 + OFF); ax.set_ylim(y1, y0); ax.set_title(f"f{t}  green box = caster track, red box = shadow (Valentin), + = model", fontsize=8); ax.set_xlabel("FULL-FRAME x (px)"); ax.set_ylabel("y (px)")
    ax = fig.add_subplot(gsp[1, 0:2]); th = np.linspace(0, 2 * np.pi, 300); ax.plot(-12 * np.cos(th), 12 * np.sin(th), color="0.6"); a_ = np.linspace(-0.75, 0.75, 100); ax.plot(-(G.COR_Z - G.COR_R * np.cos(a_)), G.COR_R * np.sin(a_), color="0.3")
    r0 = res["0"]; C = np.array(r0["caster_xyz_mm"]); L = np.array(r0["light_xyz_mm"])
    for t in (91, 95, 99):
        Ct = G.rot_x(C, PHI[t] - F.theta(REF)); G.DEFAULT_GAZE = F.gaze(t); S = E4.cast_pt(Ct[None], L)[0]
        ax.plot(-Ct[2], Ct[1], "o", color="green", ms=7); ax.annotate(f"caster f{t}", (-Ct[2], Ct[1]), fontsize=7)
        if np.all(np.isfinite(S)): ax.plot([-Ct[2], -S[2]], [Ct[1], S[1]], "r:"); ax.plot(-S[2], S[1], "rs", ms=5)
    d = (L - C) / np.linalg.norm(L - C); ax.annotate("", xy=(-(C + 12 * d)[2], (C + 12 * d)[1]), xytext=(-C[2], C[1]), arrowprops=dict(arrowstyle="->", color="m", lw=2)); ax.text(-(C + 12 * d)[2], (C + 12 * d)[1], " to the light", color="m")
    ax.set_aspect("equal"); ax.set_xlim(-2, 26); ax.set_ylim(-6, 13); ax.grid(alpha=0.3); ax.set_xlabel("forward, toward the camera (mm)"); ax.set_ylabel("up (mm)")
    ax.set_title(f"caster (rigid clump) 3D: {r0['caster_height_above_globe_mm']:.1f} mm above the globe; TRUE SCALE side view, red: its shadow on the globe", fontsize=9)
    ax = fig.add_subplot(gsp[1, 2:4]); d2 = np.array(prof) - np.min(prof); im = ax.imshow(np.log10(d2.T + 1), origin="lower", extent=[AZ[0] - 2.5, AZ[-1] + 2.5, EL[0] - 2.5, EL[-1] + 2.5], cmap="viridis_r", aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("log10 (delta chi2 + 1), caster + distance refitted"); ax.contour(AZ, EL, d2.T, levels=[2.3, 6.2], colors=["w", "w"], linewidths=[1.5, 0.8])
    aa = np.linspace(-90, 90, 10); ax.plot(aa, -0.30 * aa + 10, "c--", label="v4 common ridge (focus 70)")
    for nm, Lr in G.LEDS_REF.items():
        a1, e1 = np.degrees(np.arctan2(-Lr[0], -Lr[2])), np.degrees(np.arcsin(Lr[1] / np.linalg.norm(Lr))); ax.plot(a1, e1, "^" if "nasal" in nm else "v", color="r", ms=9); ax.annotate(nm.replace("LED_", "rig LED "), (a1, e1), fontsize=7, color="w")
    ax.plot(0, 0, "ws"); ax.annotate("camera", (0, 0), color="w", fontsize=7)
    for k, mk in (("0", "*"), ("-40", "x"), ("40", "x")):
        rr_ = res[k]; ax.plot(rr_["light_az"], rr_["light_el"], mk, color="m", ms=14 if k == "0" else 9, label=f"caster template dx {k}: az {rr_['light_az']:+.0f}, el {rr_['light_el']:+.0f}")
    ax.set_xlim(-80, 80); ax.set_ylim(-40, 40); ax.legend(fontsize=7); ax.set_xlabel("light azimuth about the globe centre (deg, + nasal)"); ax.set_ylabel("elevation (deg)")
    ax.set_title("light on the goggle map (white contours: 1 and 2 sigma, 2 parameters)", fontsize=9)
    fig.suptitle(f"Blink-85 reopening: one rigid lash clump (caster) + one point light fitted to the caster track and Valentin's shadow track, f91-100 (focus {FOCUS}); FULL-FRAME px", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_v9_clump_focus{FOCUS}.png", dpi=95); plt.close(fig)
if __name__ == "__main__":
    main()
