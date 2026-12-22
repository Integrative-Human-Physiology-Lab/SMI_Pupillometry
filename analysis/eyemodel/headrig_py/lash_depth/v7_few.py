"""v7 'start small' (Valentin): blink-85 reopening, L Scratch, image-right of the iris. A few clear shadows, tracked; their casting
lashes; those lashes recreated in 3D; the light solved from just these pairs.
 1 shadows: in f99 (steady, sharp) the lid-borne shadow mask (v6_seq_data) closed by 5 px; components scored by area x
   elongation x darkness; the 4 best, >= 40 px apart.
 2 tracking: each shadow's high-pass patch (41 px) matched frame to frame from f99 back to f91 and forward to f103, search
   centred on the previous position + the lid border's displacement at that column (the shadow is lid-borne), +-15 px; kept
   while NCC >= 0.5. Per frame: position, NCC, and the cross-section blur (Gaussian sigma across the streak's axis).
 3 lashes: the reference f99 lashes with defocus 3D (focus 70), moved to every frame by the lid rotation of the v6 parallax
   fit (lash residual 1-3 px on these frames). Casting lash and the casting point along it: for a source position L, every
   lash point's shadow per frame (cast onto the globe); the pair (lash l, point k) whose shadow TRACK best follows the shadow's
   track over all its frames.
 4 joint solve: grid over L (az, el, r), score = sum over the shadows of the best pair's mean track distance; refine L and the
   paired lashes' height scales s by least squares on the track positions (+ the lashes' own parallax residuals and the
   defocus prior s = 1, sd 0.5); parameter sd from the Jacobian; leave-one-shadow-out spread.
 5 checks: model shadow speed vs tracked frame-to-frame displacement; blur: measured shadow blur length vs exposure x speed.
usage: v7_few.py"""
import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, v6_seq_fit as F, v4_epochs as E4, blur as BL, coords as K
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = F.OUT; Z = F.Z; INFO = F.INFO; X = F.X; idx = F.idx
FIT = json.load(open(f"{OUT}/v6_seq_fit_focus70.json")); PHI = {int(t): v for t, v in FIT["fits"]["A_parallax"]["phi"].items()}; EXPO = FIT["exposure_fraction"]
TRK = list(range(91, 104)); REF = 99; COLS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4"]
def hp(g): g = g.astype(np.float32); return g - cv2.GaussianBlur(g, (0, 0), 4)
def pick_shadows(n=4):
    m = Z["shadow"][idx(REF)].astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); H = hp(Z["gray"][idx(REF)])
    k, lab, st, cen = cv2.connectedComponentsWithStats(m); cand = []
    for i in range(1, k):
        if st[i, 4] < 60: continue
        ys, xs = np.where(lab == i); c = np.c_[xs, ys] - cen[i]; w, v = np.linalg.eigh(np.cov(c.T)); el = np.sqrt(w[1] / max(w[0], 1e-3))
        dark = -H[ys, xs].mean(); cand.append((st[i, 4] * min(el, 6) * dark, cen[i], v[:, 1], np.sqrt(w[1]) * 4))
    cand.sort(key=lambda t: -t[0]); out = []
    for c in cand:
        if all(np.hypot(*(c[1] - o[1])) >= 40 for o in out): out.append(c)
        if len(out) == n: break
    return [dict(c0=o[1], axis=o[2], length=float(o[3])) for o in out]
def track(sh):
    pos = {REF: sh["c0"].copy()}; ncc = {REF: 1.0}; h = 20
    for direction in (-1, 1):
        t = REF; p = sh["c0"].copy(); T = hp(Z["gray"][idx(REF)])
        while True:
            u = t + direction
            if u not in TRK: break
            x = int(round(p[0])); db = Z["border"][idx(u)][x] - Z["border"][idx(t)][x]; c = p + [0, db]
            Hu = hp(Z["gray"][idx(u)]); tmpl = T[int(p[1]) - h:int(p[1]) + h + 1, int(p[0]) - h:int(p[0]) + h + 1]
            y0, x0 = int(c[1]) - h - 15, int(c[0]) - h - 15; S = Hu[y0:y0 + 2 * h + 31, x0:x0 + 2 * h + 31]
            if tmpl.shape != (2 * h + 1, 2 * h + 1) or S.shape != (2 * h + 31, 2 * h + 31): break
            r = cv2.matchTemplate(S, tmpl, cv2.TM_CCOEFF_NORMED); _, mx, _, (i, j) = cv2.minMaxLoc(r)
            if mx < 0.5: break
            p = np.array([x0 + i + h, y0 + j + h], float); pos[u] = p; ncc[u] = float(mx); T = Hu; t = u
    blur_ = {}
    for t, p in pos.items():
        g = Z["gray"][idx(t)].astype(np.float32); pr = BL.lash_profile(g, p, sh["axis"], half=25)
        blur_[t] = float(pr["s"]) if pr and pr["snr"] > 2 else None
    return dict(pos={t: pos[t].tolist() for t in sorted(pos)}, ncc=ncc, sigma_across=blur_)
def lash_models():
    R, _ = F.ref_lashes(); return R
def cast_track(R, L, sl=None):
    """per lash l, per point k: predicted shadow pixel per tracking frame (dict t -> array (npts, 2), nan where no hit)"""
    out = []
    for i, r in enumerate(R):
        A = r["P3"][0]; off = r["P3"][1:] - A; s_ = 1.0 if sl is None else sl[i]; P0 = A + s_ * off; T = {}
        for t in TRK:
            G.DEFAULT_GAZE = F.gaze(t); P = G.rot_x(P0, PHI[t] - F.theta(REF)); Q = E4.cast_pt(P, L); q = np.full((len(P), 2), np.nan); ok = np.all(np.isfinite(Q), 1)
            if ok.any(): q[ok] = G.proj(Q[ok])[0]
            T[t] = q
        out.append(T)
    return out
def match_score(trk, CT):
    """best (lash, point) for one shadow track: mean distance over the tracked frames"""
    ts = [t for t in trk["pos"] if t in TRK]; P = np.array([trk["pos"][t] for t in ts]); best = (np.inf, None, None)
    for l, T in enumerate(CT):
        D = np.array([np.linalg.norm(T[t] - P[i], axis=1) for i, t in enumerate(ts)])   # frames x points
        m = np.nanmean(D, 0) if np.isfinite(D).any() else None
        if m is None or not np.isfinite(m).any(): continue
        k = int(np.nanargmin(m))
        if m[k] < best[0]: best = (float(m[k]), l, k)
    return best
def main():
    S = pick_shadows(4); TR = [track(s) for s in S]
    for i, (s, t) in enumerate(zip(S, TR)): print("shadow", i, "at f99", np.round(s["c0"], 0), "tracked frames", list(t["pos"].keys()), "ncc min %.2f" % min(t["ncc"].values()), flush=True)
    R = lash_models(); print("candidate lashes", len(R), flush=True)
    best = None; grid = []
    for a in np.arange(-90, 91, 4.0):
        for e in np.arange(-44, 45, 4.0):
            for r_ in (35.0, 50.0, 70.0, 100.0, 150.0, 300.0, 1000.0):
                L = r_ * E4.sdir(a, e); CT = cast_track(R, L); sc = [match_score(t, CT) for t in TR]; tot = float(np.sum([m[0] for m in sc]))
                grid.append((a, e, r_, tot))
                if best is None or tot < best[0]: best = (tot, a, e, r_, sc)
    grid = np.array(grid); print("grid best az %.0f el %.0f r %.0f mean track error %.1f px" % (best[1], best[2], best[3], best[0] / len(TR)), [b[1:] for b in best[4]], flush=True)
    pairs = [(m[1], m[2]) for m in best[4]]; lashes = sorted(set(p[0] for p in pairs))
    # LS refinement: L (az, el, log r) + s for the paired lashes
    def resid(p):
        a, e, lr = p[:3]; sl = np.ones(len(R)); sl[lashes] = p[3:]; L = np.exp(lr) * E4.sdir(a, e); CT = cast_track([R[l] for l in lashes], L, sl[lashes]); out = []
        for (l, k), trk in zip(pairs, TR):
            T = CT[lashes.index(l)]
            for t, pp in trk["pos"].items():
                q = T[t][k]; out.extend(((q - pp) / 4.0).tolist() if np.all(np.isfinite(q)) else [5.0, 5.0])
        for j, l in enumerate(lashes):   # the lash's own parallax (positions on lash ridges of every frame) and the defocus prior
            r = R[l]; A = r["P3"][0]; P0 = A + p[3 + j] * (r["P3"][1:] - A)
            for t in TRK:
                q, _ = G.proj(G.rot_x(P0, PHI[t] - F.theta(REF))); d = F.sample(F.DTL[t], q) if t in F.DTL else np.zeros(len(q)); out.extend((d / 3.0).tolist())
            out.append((p[3 + j] - 1.0) / 0.5)
        return np.array(out)
    p0 = np.r_[best[1], best[2], np.log(best[3]), np.ones(len(lashes))]; rr = least_squares(resid, p0, x_scale="jac", diff_step=1e-3, max_nfev=200)
    J = rr.jac; s2 = 2 * rr.cost / max(len(rr.fun) - len(p0), 1); sd = np.sqrt(np.diag(np.linalg.pinv(J.T @ J) * s2))
    a, e, lr = rr.x[:3]; Lsol = np.exp(lr) * E4.sdir(a, e); sl = np.ones(len(R)); sl[lashes] = rr.x[3:]
    print("LS source az %.1f+-%.1f el %.1f+-%.1f r %.0f (log sd %.2f); heights s" % (a, sd[0], e, sd[1], np.exp(lr), sd[2]), dict(zip(lashes, np.round(rr.x[3:], 2))), "sd", np.round(sd[3:], 2), flush=True)
    # leave-one-shadow-out: grid argmin with the other shadows (pairings re-chosen), from the stored grid scores
    loo = []
    for drop in range(len(TR)):
        bb = None
        for a_ in np.arange(-90, 91, 8.0):
            for e_ in np.arange(-44, 45, 8.0):
                for r_ in (50.0, 150.0, 1000.0):
                    CT_ = cast_track(R, r_ * E4.sdir(a_, e_)); tot = sum(match_score(t, CT_)[0] for i_, t in enumerate(TR) if i_ != drop)
                    if bb is None or tot < bb[0]: bb = (tot, a_, e_, r_)
        loo.append(bb[1:]); print("leave out shadow", drop, "-> az %.0f el %.0f r %.0f" % bb[1:], flush=True)
    # self-checks: model vs tracked displacement and blur
    CT = cast_track(R, Lsol, sl); checks = []
    for si, ((l, k), trk) in enumerate(zip(pairs, TR)):
        ts = sorted(trk["pos"]); T = CT[l]
        for t0, t1 in zip(ts[:-1], ts[1:]):
            dm = np.linalg.norm(np.array(trk["pos"][t1]) - trk["pos"][t0]); dp = np.linalg.norm(T[t1][k] - T[t0][k]) if np.all(np.isfinite(T[t1][k])) and np.all(np.isfinite(T[t0][k])) else np.nan
            sa, sb = trk["sigma_across"].get(t0), trk["sigma_across"].get(REF)
            bm = float(np.sqrt(12 * max(sa ** 2 - sb ** 2, 0))) if sa and sb else None
            checks.append(dict(shadow=si, t0=t0, t1=t1, tracked_disp=float(dm), model_disp=float(dp), blur_len_measured=bm, blur_len_pred=float(EXPO * dm)))
    rep = dict(shadows=[dict(f99_px=s["c0"].tolist(), axis=s["axis"].tolist(), track=t) for s, t in zip(S, TR)], pairs=[dict(shadow=i, lash=int(l), point=int(k)) for i, (l, k) in enumerate(pairs)],
               grid_best=dict(az=best[1], el=best[2], r=best[3], mean_track_err_px=best[0] / len(TR)), ls=dict(az=float(a), el=float(e), r=float(np.exp(lr)), sd_az=float(sd[0]), sd_el=float(sd[1]), sd_logr=float(sd[2]), xyz_mm=Lsol.tolist(),
               heights=dict(zip(map(int, lashes), rr.x[3:].tolist())), heights_sd=dict(zip(map(int, lashes), sd[3:].tolist())), cost=float(rr.cost)), checks=checks, leave_one_shadow_out=[list(map(float, x)) for x in loo], exposure_fraction=EXPO)
    # grid marginal (min over r) for the map
    A2 = {}
    for a_, e_, r_, tot in grid: A2[(a_, e_)] = min(A2.get((a_, e_), np.inf), tot / len(TR))
    rep["grid_map"] = [[a_, e_, v] for (a_, e_), v in A2.items()]
    json.dump(rep, open(f"{OUT}/v7_few_shadows.json", "w"), indent=1)
    off = K.picture_offset(f"D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/{F.CLIP}.mp4"); pf = {}
    for (l, k), trk in zip(pairs, TR):
        T = CT[l]
        for t, pp in trk["pos"].items():
            r = R[l]; A = r["P3"][0]; P0 = A + sl[l] * (r["P3"][1:] - A); q, _ = G.proj(G.rot_x(P0, PHI[t] - F.theta(REF)))
            pf.setdefault(str(t), []).append(K.pic_to_full([[q[k][0], q[k][1], pp[0], pp[1]]], off)[0])
    json.dump(dict(clip=F.CLIP, coords="full_frame_px", picture_offset_xy=list(off), note="v7 few-shadow pairs: tracked shadow (sx, sy) and the casting point of its matched lash (lx, ly) in the same frame", pairs=pf),
              open(f"{OUT}/suggested_pairs_{F.CLIP}_v7_few.json", "w"), indent=1)
    figure(S, TR, R, pairs, sl, Lsol, rep, CT)
def figure(S, TR, R, pairs, sl, Lsol, rep, CT):
    show = [91, 93, 94, 95, 97, 99, 101, 103]; fig = plt.figure(figsize=(22, 12)); gsp = fig.add_gridspec(3, 4)
    for i, t in enumerate(show):
        ax = fig.add_subplot(gsp[i // 4, i % 4]); g = Z["gray"][idx(t)]; x0, x1, y0, y1 = 760, 1300, 60, 480
        ax.imshow(g[y0:y1, x0:x1], cmap="gray", extent=[x0, x1, y1, y0], vmin=0, vmax=255); ax.plot(X, Z["border"][idx(t)], "y--", lw=0.6)
        for c, ((l, k), trk) in enumerate(zip(pairs, TR)):
            r = R[l]; A = r["P3"][0]; P0 = A + sl[l] * (r["P3"][1:] - A); q, _ = G.proj(G.rot_x(P0, PHI[t] - F.theta(REF)))
            ax.plot(q[:, 0], q[:, 1], "-", color=COLS[c], lw=2); ax.plot(q[k, 0], q[k, 1], "o", mfc="none", mec=COLS[c], ms=8, mew=1.5)
            if t in trk["pos"]:
                p = trk["pos"][t]; ax.plot(p[0], p[1], "s", mfc="none", mec=COLS[c], ms=12, mew=2)
                ax.plot([q[k, 0], p[0]], [q[k, 1], p[1]], ":", color=COLS[c], lw=1)
            m = CT[l][t][k]
            if np.all(np.isfinite(m)): ax.plot(m[0], m[1], "x", color=COLS[c], ms=8, mew=2)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_title(f"f{t} (lid {PHI[t]:.1f} deg)  square = tracked shadow, x = model shadow, o = casting point", fontsize=8); ax.axis("off")
    ax = fig.add_subplot(gsp[2, 0:2]); th = np.linspace(0, 2 * np.pi, 300); ax.plot(-12 * np.cos(th), 12 * np.sin(th), color="0.6")
    a_ = np.linspace(-0.75, 0.75, 100); ax.plot(-(G.COR_Z - G.COR_R * np.cos(a_)), G.COR_R * np.sin(a_), color="0.3")
    for c, (l, k) in enumerate(pairs):
        r = R[l]; A = r["P3"][0]; P0 = A + sl[l] * (r["P3"][1:] - A); P = G.rot_x(P0, 0); ax.plot(-P[:, 2], P[:, 1], "-", color=COLS[c], lw=2, label=f"shadow {c} <- lash {l} (height scale s {sl[l]:.2f})")
        ax.plot(-P[k, 2], P[k, 1], "o", color=COLS[c]); G.DEFAULT_GAZE = F.gaze(REF); Q = E4.cast_pt(P[k:k + 1], Lsol)
        if np.all(np.isfinite(Q)): ax.plot([-P[k, 2], -Q[0, 2]], [P[k, 1], Q[0, 1]], ":", color=COLS[c]); ax.plot(-Q[0, 2], Q[0, 1], "s", mfc="none", mec=COLS[c])
    d = Lsol / np.linalg.norm(Lsol); ax.annotate("", xy=(-(d * 25)[2], (d * 25)[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="k")); ax.text(-(d * 25)[2], (d * 25)[1], "to light", fontsize=8)
    ax.set_aspect("equal"); ax.set_xlim(-2, 26); ax.set_ylim(-6, 14); ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_xlabel("forward, toward the camera (mm)"); ax.set_ylabel("up (mm)")
    ax.set_title("recreated lashes (f99 pose), TRUE SCALE side view; dotted: casting point -> its shadow on the globe", fontsize=9)
    ax = fig.add_subplot(gsp[2, 2:4]); gm = np.array(rep["grid_map"]); sc = ax.scatter(gm[:, 0], gm[:, 1], c=np.minimum(gm[:, 2], 40), cmap="viridis_r", s=18, marker="s"); fig.colorbar(sc, ax=ax, shrink=0.8).set_label("mean shadow-track error (px), best r")
    for nm, Lr in G.LEDS_REF.items():
        aa, ee = np.degrees(np.arctan2(-Lr[0], -Lr[2])), np.degrees(np.arcsin(Lr[1] / np.linalg.norm(Lr))); ax.plot(aa, ee, "^" if "nasal" in nm else "v", color="r", ms=9); ax.annotate(nm + " (rig, glint fit)", (aa, ee), fontsize=7)
    ax.plot(0, 0, "ks"); ax.annotate("camera", (0, 0), fontsize=7); L = rep["ls"]; ax.errorbar(L["az"], L["el"], xerr=L["sd_az"], yerr=L["sd_el"], fmt="*", color="m", ms=14, label=f"solved: az {L['az']:+.0f}, el {L['el']:+.0f}, r {L['r']:.0f} mm")
    v6 = FIT["fits"]["E_all"]["source_az_el_r"]; ax.plot(v6[0], v6[1], "D", color="orange", label=f"v6 full sequence fit: az {v6[0]:+.0f}, el {v6[1]:+.0f}")
    ax.set_xlim(-90, 90); ax.set_ylim(-45, 45); ax.legend(fontsize=7); ax.set_xlabel("light azimuth about the globe centre (deg, + nasal)"); ax.set_ylabel("elevation (deg)")
    ax.set_title("where the light sits (goggle frame): score map over source directions from just these shadows", fontsize=9)
    fig.suptitle("Blink-85 reopening (L Scratch f91-103): 4 clear shadows tracked, their casting lashes (same colour), lashes recreated in 3D, light solved from these pairs", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_v7_few_shadows.png", dpi=95); plt.close(fig)
if __name__ == "__main__":
    main()
