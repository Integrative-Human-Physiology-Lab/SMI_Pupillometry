"""v11 JOINT fit over several eye-picked shadow clumps (FULL-FRAME px everywhere): one goggle-fixed point light (az, el, log r)
shared by all clumps; per clump a rigid caster (3D centroid in its blink's reference lid pose); per blink a lid rotation per frame
(prior: the tracked-border lid angle, sd 3 deg; blink 85: the v6 parallax-fitted angles, sd 1 deg); per-frame gaze (pupil +
glints) on the cornea. Residuals: caster image track (sd 5 px) and shadow track (sd 8 px; shadow = caster centroid projected
from the light onto the globe).
 shadows: blink 85 = Valentin's clump; blink 1086 a/b and blink 315 a (b separately, low confidence) = the coordinator's picks.
 casters: the lash band directly above each shadow, tracked as a whole with the coordinator's tracker (highlights inpainted,
 high-pass sigma 30, Gaussian 2.5, 100 px template with a rolling update, search +-50 x / +-90 y), seeded in a steady frame at
 the shadow's x, 50 px above the lid border; blink 85 reuses the v9 caster track.
Fits: ALL (85 + 1086a + 1086b + 315a), leave-one-clump-out, each clump alone (direction only), + 315b separately; profile over
the light direction and the distance. usage: v11_joint.py"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, v4_epochs as E4, v6_seq_data as SD
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/v4"; OFF = 235; CLIP = "BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch"
M = np.load(f"{OUT}/_clip_LScratch_u8.npy", mmap_mode="r")
SEQ = {85: "89_103", 1086: "1088_1104", 315: "320_336"}
def seq(blink):
    k = f"v6_{CLIP}_{SEQ[blink]}"; return np.load(f"{OUT}/{k}_seq.npz"), json.load(open(f"{OUT}/{k}_seq.json"))
def prep(g):
    m = (g > np.percentile(g, 99)).astype(np.uint8); m = cv2.dilate(m, np.ones((9, 9), np.uint8)); g = cv2.inpaint(g, m, 7, cv2.INPAINT_TELEA).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 30); return cv2.GaussianBlur(hp, (0, 0), 2.5)
def track(f0, seed_full, fa, fb, h=50):
    """the coordinator's clumptrack.py logic on picture frames (full-frame px in and out)"""
    P = {k: prep(np.array(M[k])) for k in range(fa, fb + 1)}; cx, cy = int(seed_full[0] - OFF), int(seed_full[1]); tr = {f0: (cx, cy, 1.0)}
    for rng in (range(f0 + 1, fb + 1), range(f0 - 1, fa - 1, -1)):
        tpl = P[f0][cy - h:cy + h, cx - h:cx + h].copy(); px, py = cx, cy
        for k in rng:
            x0, y0 = px - h - 50, py - h - 90; reg = P[k][max(0, y0):py + h + 90, max(0, x0):px + h + 50]
            r = cv2.matchTemplate(reg, tpl, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(r)
            px, py = max(0, x0) + ml[0] + h, max(0, y0) + ml[1] + h; tr[k] = (px, py, round(float(mv), 2))
            nt = P[k][py - h:py + h, px - h:px + h]
            if nt.shape == tpl.shape: tpl = 0.6 * tpl + 0.4 * nt
    return {k: (v[0] + OFF, v[1], v[2]) for k, v in sorted(tr.items())}
class Clump:
    def __init__(s, name, blink, shadow, frames, ref, caster=None, caster_seed_frame=None):
        s.name, s.blink, s.ref = name, blink, ref; s.Z, s.I = seq(blink); fr = list(s.Z["frames"]); s.frames = [t for t in frames if t in fr]
        s.sh = {t: np.array(shadow[t], float) - [OFF, 0] for t in s.frames if t in shadow}
        if caster is None:
            f0 = caster_seed_frame; x = shadow[f0][0]; b = float(s.Z["border"][fr.index(f0)][int(x - OFF)]); seed = (x, b - 50)
            tr = track(f0, seed, min(s.frames), max(s.frames)); caster = {t: tr[t][:2] for t in s.frames if t in tr and tr[t][2] >= 0.5}; s.caster_ncc = {t: tr[t][2] for t in tr}; s.caster_seed = seed
        s.ca = {t: np.array(caster[t], float) - [OFF, 0] for t in s.frames if t in caster}
        s.theta = {t: s.I[str(t)]["theta"] for t in s.frames}; s.gaze = {t: tuple(s.I[str(t)]["gaze"]) for t in s.frames}
def build():
    v9 = json.load(open(f"{OUT}/v9_clump_focus70.json"))["0"]; v6 = json.load(open(f"{OUT}/v6_seq_fit_focus70.json"))["fits"]["A_parallax"]["phi"]
    sh85 = {91: (1300, 470), 92: (1291, 384), 93: (1284, 344), 94: (1281, 322), 95: (1279, 302), 96: (1279, 292), 97: (1279, 288), 98: (1276, 285), 99: (1276, 283), 100: (1276, 283)}
    c85 = Clump("B85", 85, sh85, range(91, 101), 99, caster={int(t): v for t, v in v9["caster_track_full"].items()}); c85.theta = {t: float(v6[str(t)]) for t in c85.frames}; c85.theta_sd = 1.0
    T = json.load(open("C:/Users/sider/.claude/jobs/84386611/tmp/b1086_track.json"))
    sa = {int(k): v[:2] for k, v in T["0"].items() if v[2] >= 0.6}; sb = {int(k): v[:2] for k, v in T["1"].items() if v[2] >= 0.6}
    ca = Clump("C1086a", 1086, sa, range(1091, 1104), 1103, caster_seed_frame=1094); cb = Clump("C1086b", 1086, sb, range(1091, 1104), 1103, caster_seed_frame=1094)
    T3 = json.load(open("C:/Users/sider/.claude/jobs/84386611/tmp/b315_track.json")); keys = list(T3.keys())
    s3a = {int(k): v[:2] for k, v in T3[keys[0]].items() if v[2] >= 0.6}; s3b = {int(k): v[:2] for k, v in T3[keys[1]].items() if v[2] >= 0.6} if len(keys) > 1 else {}
    c3a = Clump("C315a", 315, s3a, range(323, 335), 334, caster_seed_frame=329)
    c3b = Clump("C315b", 315, s3b, range(323, 335), 334, caster_seed_frame=329) if s3b else None
    for c in (ca, cb): c.theta_sd = 3.0
    for c in (c3a,) + ((c3b,) if c3b else ()): c.theta_sd = 10.0   # blink 315: the border is unreliable on its temporal half (wrong curvature); weak prior, rotation from the caster track
    return [c85, ca, cb, c3a], c3b
def unpack(p, cl, blinks):
    L = p[:3]; i = 3; C = {}
    for c in cl: C[c.name] = p[i:i + 3]; i += 3
    PHI = {}
    for b in blinks:
        c0 = [c for c in cl if c.blink == b][0]; fr = [t for t in c0.frames if t != c0.ref]
        PHI[b] = dict(zip(fr, p[i:i + len(fr)])); PHI[b][c0.ref] = c0.theta[c0.ref]; i += len(fr)
    return L, C, PHI
def model(c, C, phi, L, t):
    Ct = G.rot_x(C, phi - c.theta[c.ref]); q, _ = G.proj(Ct); G.DEFAULT_GAZE = c.gaze[t]; S = E4.cast_pt(Ct[None], L)[0]
    return q, (G.proj(S)[0] if np.all(np.isfinite(S)) else np.array([np.nan, np.nan]))
def resid(p, cl, blinks, fixed_dir=None):
    L, C, PHI = unpack(p, cl, blinks); a, e, lr = L if fixed_dir is None else (fixed_dir[0], fixed_dir[1], L[2]); Lp = np.exp(lr) * E4.sdir(a, e); out = []
    for b in blinks:
        c0 = [c for c in cl if c.blink == b][0]; out += [(PHI[b][t] - c0.theta[t]) / c0.theta_sd for t in c0.frames if t != c0.ref]
    for c in cl:
        for t in c.frames:
            q, s = model(c, C[c.name], PHI[c.blink][t], Lp, t)
            if t in c.ca: out += list((q - c.ca[t]) / 5.0)
            if t in c.sh: out += list((s - c.sh[t]) / 8.0) if np.all(np.isfinite(s)) else [10.0, 10.0]
    return np.array(out)
def p0_for(cl, blinks, L0):
    p = list(L0)
    for c in cl:
        t = c.ref if c.ref in c.ca else max(c.ca); C0 = G.C + 66.0 * G.ray(*c.ca[t]); p += list(G.rot_x(C0, c.theta[c.ref] - c.theta[t]))
    for b in blinks:
        c0 = [c for c in cl if c.blink == b][0]; p += [c0.theta[t] for t in c0.frames if t != c0.ref]
    return np.array(p, float)
def fit(cl, L0=None):
    blinks = sorted(set(c.blink for c in cl)); best = None
    starts = [L0] if L0 is not None else [(a, e, np.log(r_)) for a in (-40, -10, 10, 40) for e in (-10, 10, 25) for r_ in (60.0, 150.0, 400.0)]
    for L in starts:
        p0 = p0_for(cl, blinks, L)
        try: r = least_squares(resid, p0, args=(cl, blinks), x_scale="jac", diff_step=1e-4, max_nfev=300)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    J = best.jac; s2 = 2 * best.cost / max(len(best.fun) - len(best.x), 1); sd = np.sqrt(np.diag(np.linalg.pinv(J.T @ J) * s2)); return best, sd, blinks
def report(r, sd, cl, blinks, tag):
    L, C, PHI = unpack(r.x, cl, blinks); Lp = np.exp(L[2]) * E4.sdir(L[0], L[1]); res = {}
    for c in cl:
        per = {}
        for t in c.frames:
            q, s = model(c, C[c.name], PHI[c.blink][t], Lp, t)
            per[t] = dict(caster=float(np.linalg.norm(q - c.ca[t])) if t in c.ca else None, shadow=float(np.linalg.norm(s - c.sh[t])) if t in c.sh and np.all(np.isfinite(s)) else None)
        res[c.name] = dict(caster_xyz=C[c.name].tolist(), caster_above_globe_mm=float(np.linalg.norm(C[c.name]) - 12), rms_caster=float(np.sqrt(np.nanmean([v["caster"] ** 2 for v in per.values() if v["caster"] is not None]))),
                           rms_shadow=float(np.sqrt(np.nanmean([v["shadow"] ** 2 for v in per.values() if v["shadow"] is not None]))), per_frame=per)
    out = dict(tag=tag, light_az=float(L[0]), light_el=float(L[1]), light_r_mm=float(np.exp(L[2])), sd_az=float(sd[0]), sd_el=float(sd[1]), sd_logr=float(sd[2]), light_xyz=Lp.tolist(), ridge_el=float(-0.30 * L[0] + 10), clumps=res,
               phi={b: {int(t): float(v) for t, v in PHI[b].items()} for b in blinks}, cost=float(r.cost), n_res=len(r.fun))
    print(tag, "light az %.1f+-%.1f el %.1f+-%.1f r %.0f mm (log sd %.2f) | ridge el %.1f |" % (L[0], sd[0], L[1], sd[1], np.exp(L[2]), sd[2], -0.30 * L[0] + 10), {k: (round(v["rms_caster"], 1), round(v["rms_shadow"], 1)) for k, v in res.items()}, flush=True)
    return out
def main():
    cl, c3b = build()
    for c in cl + ([c3b] if c3b else []): print(c.name, "frames", c.frames, "caster track", {t: [round(v[0] + OFF), round(v[1])] for t, v in c.ca.items()}, flush=True)
    R = {}
    r, sd, bl = fit(cl); R["ALL"] = report(r, sd, cl, bl, "ALL (85 + 1086a + 1086b + 315a)"); Lall = r.x[:3]
    for drop in cl:
        sub = [c for c in cl if c is not drop]; r2, sd2, bl2 = fit(sub, Lall); R[f"without_{drop.name}"] = report(r2, sd2, sub, bl2, f"without {drop.name}")
    for c in cl:
        r2, sd2, bl2 = fit([c]); R[f"only_{c.name}"] = report(r2, sd2, [c], bl2, f"only {c.name}")
    if c3b:
        r2, sd2, bl2 = fit([c3b]); R["only_C315b_lowconf"] = report(r2, sd2, [c3b], bl2, "only C315b (low confidence)")
        r3, sd3, bl3 = fit(cl + [c3b], Lall); R["ALL_plus_C315b"] = report(r3, sd3, cl + [c3b], bl3, "ALL + C315b")
    # profile: direction (distance + casters + lid refitted) and distance (direction refitted)
    AZ = np.arange(-40, 41, 5.0); EL = np.arange(-10, 36, 5.0); prof = np.full((len(AZ), len(EL)), np.nan); blinks = bl; base = r.x.copy()
    for i, a in enumerate(AZ):
        for j, e in enumerate(EL):
            f = lambda q: resid(np.r_[a, e, q], cl, blinks); rr = least_squares(f, base[2:], x_scale="jac", diff_step=1e-4, max_nfev=40); prof[i, j] = 2 * rr.cost
    RS = np.exp(np.linspace(np.log(30), np.log(1000), 15)); prof_r = []
    for r_ in RS:
        f = lambda q: resid(np.r_[q[:2], np.log(r_), q[2:]], cl, blinks); rr = least_squares(f, np.r_[base[:2], base[3:]], x_scale="jac", diff_step=1e-4, max_nfev=60); prof_r.append(2 * rr.cost)
    R["profile_dir"] = dict(az=AZ.tolist(), el=EL.tolist(), chi2=prof.tolist()); R["profile_r"] = dict(r=RS.tolist(), chi2=prof_r)
    json.dump(R, open(f"{OUT}/v11_joint.json", "w"), indent=1, default=float); figure(cl, R, r, bl)
def figure(cl, R, r, bl):
    L, C, PHI = unpack(r.x, cl, bl); Lp = np.exp(L[2]) * E4.sdir(L[0], L[1]); cla = cv2.createCLAHE(3.0, (8, 8))
    fig = plt.figure(figsize=(22, 11)); gsp = fig.add_gridspec(2, 4)
    for k, c in enumerate(cl):
        t = sorted(c.sh)[len(c.sh) // 3]; ax = fig.add_subplot(gsp[0, k]); g = cla.apply(np.array(M[t])); x0 = int(c.sh[t][0]) - 260; y0 = max(int(c.sh[t][1]) - 300, 0)
        ax.imshow(g[y0:y0 + 420, x0:x0 + 450], cmap="gray", extent=[x0 + OFF, x0 + 450 + OFF, y0 + 420, y0]); ax.plot(np.arange(1451) + OFF, c.Z["border"][list(c.Z["frames"]).index(t)], "y--", lw=0.7)
        for tt in sorted(c.sh): ax.plot(c.sh[tt][0] + OFF, c.sh[tt][1], "r.", ms=4)
        for tt in sorted(c.ca): ax.plot(c.ca[tt][0] + OFF, c.ca[tt][1], "g.", ms=4)
        if t in c.ca: ax.add_patch(plt.Rectangle((c.ca[t][0] + OFF - 50, c.ca[t][1] - 50), 100, 100, fill=False, ec="lime", lw=2))
        ax.add_patch(plt.Rectangle((c.sh[t][0] + OFF - 50, c.sh[t][1] - 50), 100, 100, fill=False, ec="red", lw=2))
        q, s = model(c, C[c.name], PHI[c.blink][t], Lp, t); ax.plot(s[0] + OFF, s[1], "r+", ms=18, mew=3); ax.plot(q[0] + OFF, q[1], "g+", ms=14, mew=2)
        cr = R["ALL"]["clumps"][c.name]; ax.set_title(f"{c.name} f{t}: caster rms {cr['rms_caster']:.1f}, shadow rms {cr['rms_shadow']:.1f} px (dots = tracks)", fontsize=8); ax.set_xlabel("FULL-FRAME x (px)")
    ax = fig.add_subplot(gsp[1, 0:2]); P = R["profile_dir"]; A = np.array(P["chi2"]); d = A - np.nanmin(A)
    im = ax.imshow(np.log10(d.T + 1), origin="lower", extent=[P["az"][0] - 2.5, P["az"][-1] + 2.5, P["el"][0] - 2.5, P["el"][-1] + 2.5], cmap="viridis_r", aspect="auto"); fig.colorbar(im, ax=ax, shrink=0.8).set_label("log10(delta chi2 + 1)")
    ax.contour(P["az"], P["el"], d.T, levels=[2.3, 6.2], colors="w", linewidths=[1.5, 0.8]); aa = np.linspace(-40, 40, 5); ax.plot(aa, -0.30 * aa + 10, "c--", label="v4 ridge (focus 70)")
    cols = {"only_B85": "r", "only_C1086a": "orange", "only_C1086b": "yellow", "only_C315a": "m"}
    for k_, c_ in cols.items():
        if k_ in R: ax.plot(R[k_]["light_az"], R[k_]["light_el"], "o", color=c_, ms=8, label=f"{k_}: az {R[k_]['light_az']:+.0f} el {R[k_]['light_el']:+.0f}")
    A_ = R["ALL"]; ax.errorbar(A_["light_az"], A_["light_el"], xerr=A_["sd_az"], yerr=A_["sd_el"], fmt="*", color="w", ms=16, label=f"ALL: az {A_['light_az']:+.1f} el {A_['light_el']:+.1f}")
    for k_ in [k for k in R if k.startswith("without_")]: ax.plot(R[k_]["light_az"], R[k_]["light_el"], "w.", ms=6)
    ax.plot(0, 0, "ks", ms=8); ax.annotate("camera", (0, 0), color="w", fontsize=8); ax.set_xlim(-42, 42); ax.set_ylim(-12, 37); ax.legend(fontsize=7, loc="lower left")
    ax.set_xlabel("light azimuth about the globe centre (deg, + nasal)"); ax.set_ylabel("elevation (deg)"); ax.set_title("light direction: joint fit (white contours 1 / 2 sigma), single clumps (dots), leave-one-out (small white)", fontsize=9)
    ax = fig.add_subplot(gsp[1, 2]); pr = R["profile_r"]; ax.semilogx(pr["r"], np.array(pr["chi2"]) - min(pr["chi2"]), "k.-"); ax.axhline(1, color="r", ls=":"); ax.axhline(4, color="r", ls=":")
    ax.set_xlabel("light distance from the globe centre (mm)"); ax.set_ylabel("delta chi2 (direction, casters, lid refitted)"); ax.set_title(f"distance profile: best {A_['light_r_mm']:.0f} mm", fontsize=9); ax.set_ylim(0, 30)
    ax = fig.add_subplot(gsp[1, 3]); th = np.linspace(0, 2 * np.pi, 300); ax.plot(-12 * np.cos(th), 12 * np.sin(th), color="0.6")
    for c in cl: Cc = C[c.name]; ax.plot(-Cc[2], Cc[1], "o", ms=7, label=f"{c.name} caster ({np.linalg.norm(Cc) - 12:.1f} mm above globe)")
    d_ = Lp / np.linalg.norm(Lp); ax.annotate("", xy=(-(d_ * 22)[2], (d_ * 22)[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="m", lw=2)); ax.text(-(d_ * 22)[2], (d_ * 22)[1], " light", color="m")
    ax.set_aspect("equal"); ax.set_xlim(-2, 24); ax.set_ylim(-5, 12); ax.grid(alpha=0.3); ax.legend(fontsize=6); ax.set_xlabel("forward (mm)"); ax.set_ylabel("up (mm)"); ax.set_title("casters in 3D (side view, true scale)", fontsize=9)
    fig.suptitle("Joint fit: one goggle-fixed point light + one rigid caster per eye-picked shadow clump (blinks 85, 1086, 315), lid rotation per frame; FULL-FRAME px", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_v11_joint.png", dpi=90); plt.close(fig)
if __name__ == "__main__":
    main()
