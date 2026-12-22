"""v8: blink-85 reopening with the coordinator's EYE-PICKED shadow seeds (full-frame px, +-10 px; picture = full - 235):
  S1 soft dark loop patch below the lash line (shadow of a curled lash cluster): f92 (1240,365) f94 (1210,320) f96 (1220,290) f98 (1230,290)
  S2 fainter near-vertical soft streaks: f92 x 1320-1360, y 400-450, followed in f93-96.
 1 tracking (frames 90-100): band-pass image (Gaussian 2 px minus Gaussian 25 px of the grey); S1 = template (61 px) from f96
   matched in every frame, search +-25 px about the seed track interpolated over frames (S2: seed in f92, frame-to-frame with
   the lid border's displacement at that column as the predictor); refined position = template-match maximum, NCC recorded.
 2 casters: reference lashes (f99 pose, defocus 3D at focus 70, the v6 parallax-fitted lid rotation per frame). S1 cluster =
   rooted lashes whose body lies above S1 (picture x 915-1065); S2 = the single lash, or pair of neighbouring lashes, whose
   cast-shadow track fits best.
 3 source: grid over L (az, el, r), cost = sum over S1/S2 and frames of |centroid of the cluster's cast shadow points that land
   on the sclera below the border - tracked position|^2 / 8 px^2; S1 shape check = NCC between the cast-shadow raster of the
   cluster (blurred 6 px) and the band-passed patch in f96; LS refinement of L + the cluster lashes' height scales (with their
   own parallax residuals and the defocus prior); leave-one-frame-out spread. usage: v8_seeded.py [focus=70]"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FOCUS = sys.argv[1] if len(sys.argv) > 1 else "70"; sys.argv = [sys.argv[0], FOCUS]
import geom_bn as G, v6_seq_fit as F, v4_epochs as E4, coords as K
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = F.OUT; Z = F.Z; X = F.X; idx = F.idx; OFF = 235
FIT = json.load(open(f"{OUT}/v6_seq_fit_focus{FOCUS}.json")); PHI = {int(t): v for t, v in FIT["fits"]["A_parallax"]["phi"].items()}
FR = list(range(91, 101)); REF = 99
S1_SEED = {92: (1240, 365), 94: (1210, 320), 96: (1220, 290), 98: (1230, 290)}; S2_SEED = {92: (1340, 425)}
def bp(t): g = Z["gray"][idx(t)].astype(np.float32); return cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 25)
def interp_seed(seed, t):
    ks = sorted(seed); xs = np.interp(t, ks, [seed[k][0] for k in ks]); ys = np.interp(t, ks, [seed[k][1] for k in ks]); return np.array([xs - OFF, ys])
def match(t, tmpl, c, h=30, sr=25):
    B = bp(t); x0, y0 = int(c[0]) - h - sr, int(c[1]) - h - sr; S = B[y0:y0 + 2 * (h + sr) + 1, x0:x0 + 2 * (h + sr) + 1]
    if S.shape != (2 * (h + sr) + 1,) * 2: return None, 0.0
    r = cv2.matchTemplate(S, tmpl, cv2.TM_CCOEFF_NORMED); _, mx, _, (i, j) = cv2.minMaxLoc(r); return np.array([x0 + i + h, y0 + j + h], float), float(mx)
def track_S1():
    h = 30; c96 = interp_seed(S1_SEED, 96); B = bp(96); tmpl = B[int(c96[1]) - h:int(c96[1]) + h + 1, int(c96[0]) - h:int(c96[0]) + h + 1]; pos = {}; ncc = {}
    for t in FR:
        p, m = match(t, tmpl, interp_seed(S1_SEED, t))
        if p is not None and m > 0.3: pos[t] = p; ncc[t] = m
    return pos, ncc
def track_S2(s1):
    """S2 from its f92 seed, frame to frame; predictor = S1's displacement (same lid; the border displacement at S2's column
    over-predicts on the fast frames and sent the template onto the margin), search +-20 px, NCC >= 0.25, f93-96 (brief)"""
    h = 25; p = interp_seed(S2_SEED, 92); B = bp(92); tmpl = B[int(p[1]) - h:int(p[1]) + h + 1, int(p[0]) - h:int(p[0]) + h + 1]; pos = {92: p}; ncc = {92: 1.0}
    for t in range(93, 97):
        d = (s1[t] - s1[t - 1]) if (t in s1 and t - 1 in s1) else np.zeros(2); q, m = match(t, tmpl, p + d, h=h, sr=20)
        if q is None or m < 0.25: break
        pos[t] = q; ncc[t] = m; p = q; Bt = bp(t); tmpl = Bt[int(p[1]) - h:int(p[1]) + h + 1, int(p[0]) - h:int(p[0]) + h + 1]
    return pos, ncc
def lash_pts(r, s, t):
    A = r["P3"][0]; P0 = A + s * (r["P3"][1:] - A); return G.rot_x(P0, PHI[t] - F.theta(REF))
def cast_centroid(rs, ss, L, t, near=None):
    G.DEFAULT_GAZE = F.gaze(t); P = np.vstack([lash_pts(r, s, t) for r, s in zip(rs, ss)]); Q = E4.cast_pt(P, L); ok = np.all(np.isfinite(Q), 1)
    if not ok.any(): return None, None
    q, _ = G.proj(Q[ok]); below = q[:, 1] > np.interp(q[:, 0], X, Z["border"][idx(t)]) + 5; q = q[below]
    if near is not None and len(q): q = q[np.linalg.norm(q - near, axis=1) < 80]
    return (q.mean(0) if len(q) >= 3 else None), q
def cost_track(rs, ss, L, trk):
    e = []
    for t, p in trk.items():
        c, _ = cast_centroid(rs, ss, L, t, near=p); e.append(np.linalg.norm(c - p) if c is not None else 80.0)
    return np.array(e)
def main():
    s1, n1 = track_S1(); s2, n2 = track_S2(s1)
    print("S1 track", {t: (np.round(p + [OFF, 0], 0).tolist(), round(n1[t], 2)) for t, p in s1.items()}); print("S2 track", {t: (np.round(p + [OFF, 0], 0).tolist(), round(n2[t], 2)) for t, p in s2.items()}, flush=True)
    R, _ = F.ref_lashes(); xm = [r["q"][:, 0].mean() for r in R]; C1 = [i for i, x in enumerate(xm) if 900 <= x <= 1080]
    print("reference lashes", len(R), "S1 cluster (picture x 915-1065):", C1, flush=True)
    grid = []; best = None
    for a in np.arange(-90, 91, 4.0):
        for e in np.arange(-44, 45, 4.0):
            for r_ in (35.0, 50.0, 70.0, 100.0, 150.0, 300.0, 1000.0):
                L = r_ * E4.sdir(a, e); c1 = cost_track([R[i] for i in C1], np.ones(len(C1)), L, s1); E1 = np.sum(np.minimum(c1, 80) ** 2) / 64
                best2 = (np.inf, None)
                for j in range(len(R)):
                    c2 = cost_track([R[j]], [1.0], L, s2); E2 = np.sum(np.minimum(c2, 80) ** 2) / 64
                    if E2 < best2[0]: best2 = (E2, j)
                tot = E1 + best2[0]; grid.append((a, e, r_, E1, best2[0], best2[1]))
                if best is None or tot < best[0]: best = (tot, a, e, r_, best2[1], E1, best2[0])
    print("grid best az %.0f el %.0f r %.0f  S1 cost %.1f S2 cost %.1f (S2 caster lash %d)" % (best[1], best[2], best[3], best[5], best[6], best[4]), flush=True)
    C2 = [best[4]]; cl = sorted(set(C1 + C2))
    def resid(p):
        a, e, lr = p[:3]; ss = dict(zip(cl, p[3:])); L = np.exp(lr) * E4.sdir(a, e); out = []
        out += list(cost_track([R[i] for i in C1], [ss[i] for i in C1], L, s1) / 8.0); out += list(cost_track([R[i] for i in C2], [ss[i] for i in C2], L, s2) / 8.0)
        for i in cl:
            for t in FR:
                q, _ = G.proj(lash_pts(R[i], ss[i], t)); out += list(F.sample(F.DTL[t], q) / 3.0)
            out.append((ss[i] - 1.0) / 0.5)
        return np.array(out)
    p0 = np.r_[best[1], best[2], np.log(best[3]), np.ones(len(cl))]; rr = least_squares(resid, p0, x_scale="jac", diff_step=1e-3, max_nfev=150)
    J = rr.jac; s2v = 2 * rr.cost / max(len(rr.fun) - len(p0), 1); sd = np.sqrt(np.diag(np.linalg.pinv(J.T @ J) * s2v)); a, e, lr = rr.x[:3]; Lsol = np.exp(lr) * E4.sdir(a, e); ss = dict(zip(cl, rr.x[3:]))
    print("LS source az %.1f+-%.1f el %.1f+-%.1f r %.0f (log sd %.2f) heights" % (a, sd[0], e, sd[1], np.exp(lr), sd[2]), {i: round(v, 2) for i, v in ss.items()}, flush=True)
    G_ = np.array([(g[0], g[1], g[2], g[3] + g[4]) for g in grid]); loo = []
    for drop in sorted(set(s1) | set(s2)):
        b2 = None
        for a_ in np.arange(-90, 91, 8.0):
            for e_ in np.arange(-44, 45, 8.0):
                for r_ in (50.0, 150.0, 1000.0):
                    L = r_ * E4.sdir(a_, e_); t1 = {t: p for t, p in s1.items() if t != drop}; t2 = {t: p for t, p in s2.items() if t != drop}
                    c = np.sum(np.minimum(cost_track([R[i] for i in C1], [ss[i] for i in C1], L, t1), 80) ** 2) + np.sum(np.minimum(cost_track([R[i] for i in C2], [ss[i] for i in C2], L, t2), 80) ** 2)
                    if b2 is None or c < b2[0]: b2 = (c, a_, e_, r_)
        loo.append((drop, b2[1], b2[2], b2[3])); print("leave out frame", drop, "-> az %.0f el %.0f r %.0f" % b2[1:], flush=True)
    res1 = cost_track([R[i] for i in C1], [ss[i] for i in C1], Lsol, s1); res2 = cost_track([R[i] for i in C2], [ss[i] for i in C2], Lsol, s2)
    rep = dict(focus=FOCUS, seeds_full_frame=dict(S1=S1_SEED, S2=S2_SEED), S1_track_full=[[t, float(p[0] + OFF), float(p[1]), n1[t]] for t, p in s1.items()], S2_track_full=[[t, float(p[0] + OFF), float(p[1]), n2[t]] for t, p in s2.items()],
               S1_lashes=C1, S2_lashes=C2, grid_best=dict(az=best[1], el=best[2], r=best[3]), source=dict(az=float(a), el=float(e), r=float(np.exp(lr)), sd_az=float(sd[0]), sd_el=float(sd[1]), sd_logr=float(sd[2]), xyz_mm=Lsol.tolist()),
               heights={int(i): float(v) for i, v in ss.items()}, residual_px_S1=dict(zip(map(int, s1), res1.round(1).tolist())), residual_px_S2=dict(zip(map(int, s2), res2.round(1).tolist())),
               leave_one_frame_out=loo, grid=[list(map(float, g)) for g in G_])
    json.dump(rep, open(f"{OUT}/v8_seeded_focus{FOCUS}.json", "w"), indent=1)
    # GUI pairs (full frame): shadow track point + the cast-weighted caster point (the lash point whose cast lands nearest)
    pairs = {}
    for name, trk, cls in (("S1", s1, C1), ("S2", s2, C2)):
        for t, p in trk.items():
            G.DEFAULT_GAZE = F.gaze(t); best_ = None
            for i in cls:
                P = lash_pts(R[i], ss[i], t); Q = E4.cast_pt(P, Lsol); ok = np.all(np.isfinite(Q), 1)
                if not ok.any(): continue
                q, _ = G.proj(Q[ok]); k = np.argmin(np.linalg.norm(q - p, axis=1)); lp, _ = G.proj(P[ok][k])
                if best_ is None or np.linalg.norm(q[k] - p) < best_[0]: best_ = (np.linalg.norm(q[k] - p), lp)
            if best_: pairs.setdefault(str(t), []).append(K.pic_to_full([[best_[1][0], best_[1][1], p[0], p[1]]], (OFF, 0))[0])
    json.dump(dict(clip=F.CLIP, coords="full_frame_px", picture_offset_xy=[OFF, 0], note=f"v8: eye-picked shadows S1/S2 (tracked) and their casting lash point under the solved source (focus {FOCUS})", pairs=pairs),
              open(f"{OUT}/suggested_pairs_{F.CLIP}_v8_seeded_focus{FOCUS}.json", "w"), indent=1)
    figure(R, s1, s2, C1, C2, ss, Lsol, rep)
def figure(R, s1, s2, C1, C2, ss, Lsol, rep):
    show = [92, 93, 94, 95, 96, 98, 100]; fig = plt.figure(figsize=(24, 12.5)); gsp = fig.add_gridspec(3, 7, height_ratios=[1, 1, 1.15]); cl = cv2.createCLAHE(3.0, (8, 8))
    colS = {"S1": "#e6194b", "S2": "#00b5ff"}
    for i, t in enumerate(show):
        for row, use_model in ((0, False), (1, True)):
            ax = fig.add_subplot(gsp[row, i]); x0, x1, y0, y1 = 815, 1415, 150, 650 - 120; g = cl.apply(Z["gray"][idx(t)][y0:y1, x0:x1])
            ax.imshow(g, cmap="gray", extent=[x0 + OFF, x1 + OFF, y1, y0]); ax.plot(X + OFF, Z["border"][idx(t)], "y--", lw=0.6)
            for name, trk, cls in (("S1", s1, C1), ("S2", s2, C2)):
                c = colS[name]
                for j in cls:
                    q, _ = G.proj(lash_pts(R[j], ss[j], t)); ax.plot(q[:, 0] + OFF, q[:, 1], "-", color=c, lw=1.8)
                if t in trk: p = trk[t]; ax.plot(p[0] + OFF, p[1], "s", mfc="none", mec=c, ms=16, mew=2)
                if use_model:
                    G.DEFAULT_GAZE = F.gaze(t); P = np.vstack([lash_pts(R[j], ss[j], t) for j in cls]); Q = E4.cast_pt(P, Lsol); ok = np.all(np.isfinite(Q), 1)
                    if ok.any(): q, _ = G.proj(Q[ok]); ax.plot(q[:, 0] + OFF, q[:, 1], ".", color=c, ms=2.5, alpha=0.8)
            ax.set_xlim(x0 + OFF, x1 + OFF); ax.set_ylim(y1, y0); ax.set_title(f"f{t} lid {PHI[t]:.1f} deg" + (" + model shadows (dots)" if use_model else ""), fontsize=8)
            ax.tick_params(labelsize=6)
    ax = fig.add_subplot(gsp[2, 0:3]); th = np.linspace(0, 2 * np.pi, 300); ax.plot(-12 * np.cos(th), 12 * np.sin(th), color="0.6", label="globe r 12 mm")
    a_ = np.linspace(-0.75, 0.75, 100); ax.plot(-(G.COR_Z - G.COR_R * np.cos(a_)), G.COR_R * np.sin(a_), color="0.3", label="cornea")
    for name, cls in (("S1", C1), ("S2", C2)):
        for j in cls:
            P = lash_pts(R[j], ss[j], REF); ax.plot(-P[:, 2], P[:, 1], "-", color=colS[name], lw=1.8); ax.plot(-R[j]["P3"][0][2], R[j]["P3"][0][1], "o", color=colS[name], ms=4)
        ax.plot([], [], color=colS[name], label=f"{name} casting lash(es) {cls}, heights s " + ", ".join(f"{ss[j]:.2f}" for j in cls))
    d = Lsol / np.linalg.norm(Lsol); ax.annotate("", xy=(-(d * 24)[2], (d * 24)[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="m", lw=2)); ax.text(-(d * 24)[2], (d * 24)[1], " to the light", color="m", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-2, 26); ax.set_ylim(-6, 13); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower left"); ax.set_xlabel("forward, toward the camera (mm)"); ax.set_ylabel("up (mm)")
    ax.set_title("recreated casting lashes (f99 pose, defocus x fitted height), TRUE SCALE side view", fontsize=9)
    ax = fig.add_subplot(gsp[2, 3:6]); g_ = np.array(rep["grid"]); M = {}
    for a1, e1, r1, c in g_: M[(a1, e1)] = min(M.get((a1, e1), np.inf), c)
    k_ = np.array([[a1, e1, v] for (a1, e1), v in M.items()]); sc = ax.scatter(k_[:, 0], k_[:, 1], c=np.log10(k_[:, 2] + 1), cmap="viridis_r", s=22, marker="s"); fig.colorbar(sc, ax=ax, shrink=0.8).set_label("log10 track cost (best r)")
    for nm, Lr in G.LEDS_REF.items():
        aa, ee = np.degrees(np.arctan2(-Lr[0], -Lr[2])), np.degrees(np.arcsin(Lr[1] / np.linalg.norm(Lr))); ax.plot(aa, ee, "^" if "nasal" in nm else "v", color="r", ms=9); ax.annotate(nm.replace("LED_", "rig LED ") + " (glint fit)", (aa, ee), fontsize=7)
    ax.plot(0, 0, "ks"); ax.annotate("camera", (0, 0), fontsize=7)
    S = rep["source"]; ax.errorbar(S["az"], S["el"], xerr=S["sd_az"], yerr=S["sd_el"], fmt="*", color="m", ms=16, label=f"solved: az {S['az']:+.0f}, el {S['el']:+.0f}, r {S['r']:.0f} mm")
    lo = np.array([x[1:3] for x in rep["leave_one_frame_out"]]); ax.plot(lo[:, 0], lo[:, 1], "m.", ms=6, label="leave one frame out")
    ax.set_xlim(-90, 90); ax.set_ylim(-45, 45); ax.legend(fontsize=7); ax.set_xlabel("light azimuth about the globe centre (deg, + nasal)"); ax.set_ylabel("elevation (deg)"); ax.set_title("where the light sits (goggle frame), from S1 + S2 only", fontsize=9)
    ax = fig.add_subplot(gsp[2, 6]); ax.axis("off"); txt = [f"S1 residual px: {rep['residual_px_S1']}", f"S2 residual px: {rep['residual_px_S2']}", f"focus {FOCUS}", "coords: FULL-FRAME px", "top row: frames + tracked shadow (square)", "  + casting lashes (same colour)", "middle: + model shadows (dots)"]
    ax.text(0, 1, "\n".join(txt), va="top", fontsize=8, wrap=True)
    fig.suptitle("Blink-85 reopening: eye-picked shadows S1 (red) and S2 (blue), their casting lashes, the lashes in 3D and the light solved from them", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_v8_seeded_focus{FOCUS}.png", dpi=90); plt.close(fig)
if __name__ == "__main__":
    main()
