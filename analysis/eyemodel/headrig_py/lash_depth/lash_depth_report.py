"""Deliverables from lash_depth.py stages A-E: per-lash 3D polylines (json), per-segment statistics (ABC priors), pictures.
usage: lash_depth_report.py"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_bn as G, lash_depth as LDp, lash_smooth as SM
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = LDp.OUT; R = LDp.R_LIMBUS; PXMM = 68.9
A = json.load(open(f"{OUT}/_stageA.json")); C = json.load(open(f"{OUT}/_stageC.json")); D = json.load(open(f"{OUT}/_stageD.json"))
cal = json.load(open(f"{OUT}/calibration.json")); FE = json.load(open(f"{OUT}/focus_evidence.json")) if os.path.exists(f"{OUT}/focus_evidence.json") else None
SP = json.load(open(f"{OUT}/shadow_pairs_depth.json")) if os.path.exists(f"{OUT}/shadow_pairs_depth.json") else {}
NASAL = -np.array([1.0, 0, 0])   # LEFT eye, mirrored video: nasal = image-right = world -x (geom_bn: picture x = W-1-screen x)
UP, FWD = np.array([0, 1.0, 0]), np.array([0, 0, -1.0])

def segment(x_root, cx):
    s = (x_root - cx) / (1.3 * R); return "temporal" if s < -1 / 3 else ("nasal" if s > 1 / 3 else "central")

def sag(v):   # sagittal angle of a direction: 0 = straight UP in the frontal plane, 90 = straight FORWARD (toward the camera)
    return float(np.degrees(np.arctan2(v @ FWD, v @ UP)))

def lash_3d(r, li):
    l = A[r]["lashes"][li]; c = C[r][li]; q = np.array([p["q"] for p in l["points"]]); d = G.ray(q[:, 0], q[:, 1])
    lam = np.array(c["lam"]); sd_def = np.hypot(c["lam_sd_rand"], c["lam_sd_sys"])
    # parallax per point (fitted omega; strict omega) where tracked; fusion by inverse variance with the defocus estimate
    plx = {}
    for t, v in D.get(r, {}).items():
        for pp in v["points"]:
            if pp["li"] == li: plx.setdefault(pp["k"], []).append((pp["lam_fit"], pp["lam_fit_sd"], pp["lam_strict"], pp["lam_strict_sd"], int(t)))
    pts = []; lam_comb = lam.copy(); sd_comb = sd_def.copy()
    for k in range(len(q)):
        e = dict(px=[round(float(v), 2) for v in q[k]], lam_defocus=round(float(lam[k]), 3), sd_defocus_random=round(float(c["lam_sd_rand"][k]), 3), sd_defocus_systematic=round(float(c["lam_sd_sys"][k]), 3))
        prof = l["points"][k]["prof"]; e["blur_sigma_px"] = round(prof["s"], 3) if prof else None; e["width_px"] = round(prof["area_px"], 3) if prof else None; e["profile_ok"] = bool(LDp.good_prof(prof))
        if k in plx:
            e["parallax"] = [dict(frame=t, lam_fitted_omega=round(a, 3), sd_fitted_omega=round(b, 3), lam_border_omega=round(c_, 3), sd_border_omega=round(dd, 3)) for a, b, c_, dd, t in plx[k]]
            w = 1 / sd_def[k] ** 2; m = lam[k] * w
            for a, b, _, _, _ in plx[k]:
                if np.isfinite(b) and b > 0: w += 1 / b ** 2; m += a / b ** 2
            lam_comb[k] = m / w; sd_comb[k] = 1 / np.sqrt(w)
        e["lam_combined"] = round(float(lam_comb[k]), 3); e["sd_combined"] = round(float(sd_comb[k]), 3)
        P = G.C + lam_comb[k] * d[k]; e["xyz_mm"] = [round(float(v), 3) for v in P]; pts.append(e)
    P3 = np.array([p["xyz_mm"] for p in pts])
    if l["rooted"]: P3 = np.vstack([np.array(l["A"])[None], P3])   # root on the lash line (anterior margin edge)
    return l, c, pts, P3

def stats_of(P3):
    seg = np.diff(P3, axis=0); L = float(np.linalg.norm(seg, axis=1).sum()); cum = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    if L < 0.3: return None
    def dir_at(a, b):
        i0 = np.searchsorted(cum, a); i1 = min(np.searchsorted(cum, b), len(P3) - 1); v = P3[i1] - P3[min(i0, i1 - 1)] if i1 > 0 else seg[0]; return v / (np.linalg.norm(v) + 1e-9)
    t0 = dir_at(0, min(1.0, L / 2)); t1 = dir_at(max(L - min(1.0, L / 2), 0), L); ch = P3[-1] - P3[0]
    ang0, ang1 = sag(t0), sag(t1)
    return dict(length_mm=L, takeoff_sag_deg=ang0, tip_sag_deg=ang1, curl_deg=ang1 - ang0, curl_deg_per_mm=(ang1 - ang0) / max(L, 1e-3),
                yaw_deg=float(np.degrees(np.arctan2(ch @ NASAL, np.hypot(ch @ UP, ch @ FWD)))), forward_reach_mm=float((P3 - P3[0]) @ FWD @ np.ones(1) if False else ((P3 - P3[0]) @ FWD).max()),
                up_reach_mm=float(((P3 - P3[0]) @ UP).max()))

def main():
    lashes_out = {}; rows = []
    for r in A:
        cx = A[r]["pupil"][0]; LL = []
        for li in range(len(A[r]["lashes"])):
            l, c, pts, P3raw = lash_3d(r, li); sg = segment(l["root_col"], cx)
            q = np.array([p["px"] for p in pts]); lam = np.array([p["lam_combined"] for p in pts]); sdr = np.array([p["sd_defocus_random"] for p in pts]); sds = np.array([p["sd_defocus_systematic"] for p in pts])
            st, P3, lam_s = SM.lash_v2(np.array(l["A"]) if l["rooted"] else None, q, lam, sdr, sds)
            for p, v in zip(pts, lam_s): p["lam_smoothed"] = round(float(v), 3)
            st.pop("raw_points_lam", None)
            LL.append(dict(id=f"f{r}_L{li:02d}", segment=sg, rooted=l["rooted"], root_gap_px=round(l["root_gap_px"], 1), root_xyz_mm=[round(v, 3) for v in l["A"]],
                           polyline_xyz_mm=[[round(float(v), 3) for v in p] for p in P3], polyline_raw_xyz_mm=[[round(float(v), 3) for v in p] for p in P3raw], points=pts, stats=st))
            if st and l["rooted"] and sum(p["profile_ok"] for p in pts) >= 0.6 * len(pts): rows.append(dict(frame=int(r), segment=sg, **st))
        lashes_out[r] = dict(pupil_px=A[r]["pupil"], lashes=LL)
    meta = dict(subject="BN_070622", eye="LEFT", clip="L Scratch", units="mm, eye frame: origin = globe centre, +y up, -z toward the camera, nasal = -x",
                camera=dict(C=G.C.tolist(), fwd=G.Fw.tolist(), up=G.Up.tolist(), right=G.Rt.tolist(), f_px=G.F, picture=[G.W, G.H], note="picture x mirrored: px = W-1-screen x"),
                lam="distance along the camera ray through the lash pixel (mm)", calibration=cal, focus_evidence=FE,
                fields=dict(lam_defocus="posterior mean, defocus + root-on-lash-line prior", sd_defocus_random="posterior sd (blur measurement)",
                            sd_defocus_systematic="sd over 24 calibration draws (focus 70+-1 mm, sigma0 1.3-2.3 px, pupil-edge sigma q25-q75, virtual pupil depth +-0.5 mm)",
                            parallax="per slow reopening frame: parallax-only depth with the fitted lid rotation and with the border rotation (strict model)",
                            lam_combined="inverse-variance fusion of defocus and parallax (fitted omega)", polyline_xyz_mm="root (anterior margin point A) + combined points"))
    json.dump(dict(meta=meta, frames=lashes_out), open(f"{OUT}/BN_lashes_3d.json", "w"))
    # ---- per-segment statistics (ABC priors)
    S = {}
    keys = ("length_mm", "length_capped_mm", "length_sd_mm", "takeoff_sag_deg", "tip_sag_deg", "arc_curl_deg", "arc_curv_deg_per_mm", "arc_radius_mm", "yaw_deg", "forward_reach_mm", "up_reach_mm")
    for sg in ("temporal", "central", "nasal", "all"):
        rr = [x for x in rows if sg == "all" or x["segment"] == sg]
        if not rr: continue
        S[sg] = dict(n_lashes=len(rr), n_frames=len({x["frame"] for x in rr}), n_implausible_gt_cap=int(sum(x["length_implausible"] for x in rr)), n_with_arc=int(sum("arc_curl_deg" in x for x in rr)))
        for k in keys:
            v = np.array([x.get(k, np.nan) for x in rr], float); v = v[np.isfinite(v)]
            if not len(v): continue
            S[sg][k] = dict(median=float(np.median(v)), q10=float(np.percentile(v, 10)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), q90=float(np.percentile(v, 90)), mean=float(v.mean()), sd=float(v.std()), values=[round(float(a), 3) for a in v])
    # density: rooted lashes per mm of lash line, per segment and frame (3D length of the anterior margin curve in the segment)
    for sg in ("temporal", "central", "nasal"):
        dens = []
        for r in A:
            cx = A[r]["pupil"][0]; b = np.array(A[r]["border"]); lo, hi = {"temporal": (-1, -1 / 3), "central": (-1 / 3, 1 / 3), "nasal": (1 / 3, 1)}[sg]
            xs = np.linspace(cx + lo * 1.3 * R, cx + hi * 1.3 * R, 60); xs = xs[(xs > 0) & (xs < 1290)]
            _, Am, _ = LDp.LD.lash_line(b, xs); ok = np.all(np.isfinite(Am), 1); Lmm = float(np.linalg.norm(np.diff(Am[ok], axis=0), axis=1).sum())
            n = sum(1 for l in A[r]["lashes"] if l["rooted"] and segment(l["root_col"], cx) == sg)
            if Lmm > 1: dens.append(n / Lmm)
        if sg in S: S[sg]["density_detected_per_mm"] = dict(per_frame=[round(v, 3) for v in dens], median=float(np.median(dens)) if dens else None,
                                                          note="detected rooted lashes per mm of anterior lid margin: a LOWER bound (merged / blurred / out-of-focus lashes are missed)")
    S["note"] = ("v2 (2026-12-22): pooled over the 9 reference frames (1096, 1253, 795, 1564, 200, 480, 305, 313, 531); the SAME physical lashes recur "
                 "across frames, so n counts detections, not independent lashes. Geometry from the SMOOTHED depth profile (lash_smooth.py: depth along the "
                 "rays = weighted polynomial in projected arc length) - v1 summed the per-point depth zig-zag into the length. length_capped_mm caps at 14 mm "
                 "(n_implausible_gt_cap flagged); length_sd_mm = Monte Carlo (random + calibration). Angles: sagittal, 0 = straight up in the frontal plane, "
                 "90 = straight toward the camera, take-off measured 0.5-1.5 mm from the root. arc_curl_deg: ONE arc (parabola) fitted in the SAGITTAL plane (forward, up) "
                 "to the lash beyond its first 0.5 mm, tangent turning over the fitted span, + = turns UPWARD; arc_curv_deg_per_mm its curvature at mid-span. yaw: + nasal. "
                 "Length = root (anterior margin) to the last DETECTED point: a lower bound where the blurred tip is lost.")
    json.dump(S, open(f"{OUT}/BN_lash_segment_stats.json", "w"), indent=1)
    print(json.dumps({sg: {k: (round(S[sg][k]["median"], 2), round(S[sg][k]["q25"], 2), round(S[sg][k]["q75"], 2)) for k in keys if k in S[sg]} | {"n": S[sg]["n_lashes"]} for sg in S if sg != "note"}, indent=0))
    for sg in ("temporal", "central", "nasal"):
        if sg in S: print(sg, "density", S[sg].get("density_detected_per_mm"))
    export_job(lashes_out); overlay_test(lashes_out)
    figs(lashes_out, S)

def figs(L, S):
    cmap = matplotlib.colormaps["turbo"]; d = LDp.FR
    # (1) real frames, lashes coloured by forward distance from the root (mm), true positions
    fig, axs = plt.subplots(2, 1, figsize=(13, 13.5))
    for ax, r in zip(axs, ("1096", "1253")):
        g = np.load(f"{d}/f{int(r):05d}.npz", allow_pickle=False)["gray"]; ax.imshow(g, cmap="gray", vmin=0, vmax=255)
        for l in L[r]["lashes"]:
            P3 = np.array(l["polyline_xyz_mm"]); q = np.array([p["px"] for p in l["points"]]); fw = ((P3 - P3[0]) @ FWD)[1:] if l["rooted"] else (P3 @ FWD - (P3 @ FWD).min())
            for k in range(len(q) - 1): ax.plot(q[k:k + 2, 0], q[k:k + 2, 1], color=cmap(np.clip(fw[k] / 10, 0, 1)), lw=2.6)
            ax.plot(*q[0], "o", ms=4, mfc="white" if l["rooted"] else "0.5", mec="k", mew=0.5)
        xs = np.arange(0, g.shape[1], 4.0); yl, _, _ = LDp.LD.lash_line(np.array(A[r]["border"]), xs); ax.plot(xs, np.polyval(A[r]["border"], xs), color="yellow", lw=0.8, ls="--"); ax.plot(xs, yl, color="lime", lw=0.8, ls=":")
        ax.set_xlim(220, 1200); ax.set_ylim(480, 0); ax.set_title(f"f{r}: detected lashes coloured by recovered distance FORWARD of the root (toward the camera), defocus + root on the lash line;  "
                                                                  "white dot = root on the model lash line (green dotted), yellow dashed = lid border", fontsize=9)
        ax.set_xlabel("picture x (px)"); ax.set_ylabel("picture y (px)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 10)); cb = fig.colorbar(sm, ax=axs, shrink=0.5, pad=0.01); cb.set_label("forward of root (mm)")
    fig.savefig(f"{OUT}/BN_lashes_depth_on_frame.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    # (2) side (sagittal) view + front view, true scale, f1096 lashes over the globe / cornea / lid margin
    fig, axs = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]; th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(-12 * np.cos(th), 12 * np.sin(th), color="0.6", lw=1, label="globe (sclera r 12 mm)")
    cz = G.COR_Z; a = np.linspace(-0.75, 0.75, 200); ax.plot(-(cz - G.COR_R * np.cos(a)), G.COR_R * np.sin(a), color="0.3", lw=1.2, label="cornea (r 7.89 mm)")
    r = "1096"; b = np.array(A[r]["border"]); xs = np.linspace(A[r]["pupil"][0] - 1.2 * R, A[r]["pupil"][0] + 1.2 * R, 40); _, Am, Pm = LDp.LD.lash_line(b, xs)
    ok = np.all(np.isfinite(Am), 1); ax.plot(-Pm[ok, 2], Pm[ok, 1], "o", color="tab:brown", ms=2.5, label="lid border on the globe (posterior margin)"); ax.plot(-Am[ok, 2], Am[ok, 1], "o", color="tab:olive", ms=2.5, label="lash line A = border + 1.36 mm (roots)")
    colors = dict(temporal="tab:blue", central="tab:green", nasal="tab:red")
    for l in L[r]["lashes"]:
        if not l["rooted"]: continue
        P3 = np.array(l["polyline_xyz_mm"]); sd = np.r_[0, [p["sd_combined"] for p in l["points"]]]; ax.plot(-P3[:, 2], P3[:, 1], color=colors[l["segment"]], lw=1.4, alpha=0.9)
        dr = (P3 - G.C) / np.linalg.norm(P3 - G.C, axis=1, keepdims=True); lo = P3 - dr * sd[:, None]; hi = P3 + dr * sd[:, None]
        ax.plot(-lo[:, 2], lo[:, 1], color=colors[l["segment"]], lw=0.4, alpha=0.4); ax.plot(-hi[:, 2], hi[:, 1], color=colors[l["segment"]], lw=0.4, alpha=0.4)
    for sg, cl in colors.items(): ax.plot([], [], color=cl, label=f"{sg} lashes (thin: +-1 sd along the ray)")
    ax.annotate("camera (69 mm from apex) ->", xy=(25.5, -4.5), fontsize=8, ha="right")
    ax.set_aspect("equal"); ax.set_xlim(-2, 26); ax.set_ylim(-6, 12); ax.grid(alpha=0.3); ax.set_xlabel("forward, toward the camera (mm, from the globe centre)"); ax.set_ylabel("up (mm)")
    ax.set_title("f1096 side view (sagittal projection), TRUE SCALE", fontsize=10); ax.legend(fontsize=7, loc="lower left")
    ax = axs[1]
    ax.plot(12 * np.cos(th), 12 * np.sin(th), color="0.6", lw=1); ax.plot(6.12 * np.cos(th), 6.12 * np.sin(th), color="0.3", lw=0.8, ls=":")
    ax.plot(Pm[ok] @ NASAL, Pm[ok, 1], "o", color="tab:brown", ms=2.5); ax.plot(Am[ok] @ NASAL, Am[ok, 1], "o", color="tab:olive", ms=2.5)
    for l in L[r]["lashes"]:
        if not l["rooted"]: continue
        P3 = np.array(l["polyline_xyz_mm"]); fw = (P3 - P3[0]) @ FWD
        for k in range(len(P3) - 1): ax.plot(P3[k:k + 2] @ NASAL, P3[k:k + 2, 1], color=cmap(np.clip(fw[k] / 10, 0, 1)), lw=1.6)
    ax.set_aspect("equal"); ax.set_xlim(-14, 14); ax.set_ylim(-4, 13); ax.grid(alpha=0.3); ax.set_xlabel("nasal (+) / temporal (-) (mm)"); ax.set_ylabel("up (mm)")
    ax.set_title("f1096 front view (camera side), colour = forward of root (mm, same scale as the frame picture); dotted: limbus", fontsize=10)
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 10)), ax=ax, shrink=0.7).set_label("forward of root (mm)")
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_lashes_side_view.png", dpi=120); plt.close(fig)
    # (3) cue agreement: parallax differential vs defocus depth, per slow frame
    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5), sharey=True); axs = axs.ravel(); k_ = 0
    for r in D:
        for t, v in D[r].items():
            ax = axs[k_]; k_ += 1; P_ = v["points"]; lr = v["lam_root_central"]; fw = np.array([lr - p["lamC"] for p in P_]); dd = np.array([p["d"] for p in P_]); ok = np.array([p["ncc"] for p in P_]) > 0.85
            ax.plot(fw[ok], dd[ok], ".", ms=2, color="0.5", alpha=0.5, label="lash points (NCC > 0.85)")
            bins = np.arange(-1, 11, 1.0); mid = []; med = []; ps = []; pt = []
            for a_, b_ in zip(bins[:-1], bins[1:]):
                m = ok & (fw >= a_) & (fw < b_)
                if m.sum() > 5: mid.append((a_ + b_) / 2); med.append(np.median(dd[m])); ps.append(np.median([P_[i]["dpred_C_strict"] for i in np.where(m)[0]])); pt.append(np.median([P_[i]["dpred_C_translation"] for i in np.where(m)[0]]))
            ax.plot(mid, med, "ko-", label="measured (bin median)"); ax.plot(mid, ps, "r--", label=f"rigid ROTATION by the border's {v['dtheta_border']:+.2f} deg")
            ax.plot(mid, pt, "b:", label="pure lid TRANSLATION"); ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"f{r} -> f{t}: lid border dtheta {v['dtheta_border']:+.2f} deg, shift ({v['global_shift'][0]:+.0f},{v['global_shift'][1]:+.0f}) px\nbest omega {v['omega_fit']:+.2f} deg; tracking noise {v['root_row_noise_px']:.1f} px", fontsize=8)
            ax.set_ylim(-12, 32); ax.grid(alpha=0.3)
            if k_ > 4: ax.set_xlabel("defocus depth: forward of root (mm)")
            if k_ in (1, 5): ax.set_ylabel("differential motion vs lash line (px, +down)")
            if k_ == 1: ax.legend(fontsize=7)
    fig.suptitle("Parallax check: motion of each lash point relative to the lash line between the reference frame and a slow reopening frame, against its defocus depth", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_cue_agreement_parallax.png", dpi=110); plt.close(fig)
    # (4) calibration: pupil-edge and lash blur, thin-lens curve
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    sig_l = [p["prof"]["s"] for r in A for l in A[r]["lashes"] for p in l["points"] if LDp.good_prof(p["prof"])]
    axs[0].hist(sig_l, bins=np.arange(0, 14, 0.5), color="tab:red", alpha=0.6, density=True, label=f"lash cross-section sigma (n {len(sig_l)}), median {np.median(sig_l):.1f}")
    axs[0].axvline(cal["pupil_sigma_median"], color="k", label=f"pupil edge sigma median {cal['pupil_sigma_median']:.2f} (IQR {cal['pupil_sigma_q25']:.1f}-{cal['pupil_sigma_q75']:.1f})")
    axs[0].axvspan(*cal["sigma0_range"], color="0.85", label="in-focus floor sigma0 1.3-2.3 (eye features / skin sparkles)")
    axs[0].set_xlabel("Gaussian sigma (px)"); axs[0].legend(fontsize=7); axs[0].set_title("measured blur (all 6 reference frames)", fontsize=10)
    z = np.linspace(58, 78, 300); cd = LDp.draws(cal)[0]
    axs[1].plot(z, LDp.G.thin_lens_coc(z, cd["s"], cd["D"]) / 4, "k", label=f"thin lens: focus {cd['s']:.0f} mm, aperture D {cd['D']:.2f} mm (from the pupil edge)")
    for dd_ in LDp.draws(cal)[1:12]: axs[1].plot(z, LDp.G.thin_lens_coc(z, dd_["s"], dd_["D"]) / 4, color="0.7", lw=0.6)
    axs[1].plot(cal["z_pupil_virtual_mm"], np.sqrt(cal["pupil_sigma_median"] ** 2 - cd["sig0"] ** 2), "bs", label="pupil edge (virtual pupil depth)")
    zl, sl = [], []
    for r in A:
        for li, l in enumerate(A[r]["lashes"]):
            q = np.array([p["q"] for p in l["points"]]); dr = G.ray(q[:, 0], q[:, 1]); lam = np.array(C[r][li]["lam"])
            for k, p in enumerate(l["points"]):
                pr = p["prof"]
                if LDp.good_prof(pr): w = np.clip(pr["area_px"], 1.5, 12); v = pr["s"] ** 2 - w * w / 12 - cd["sig0"] ** 2; zl.append(lam[k] * (dr[k] @ G.Fw)); sl.append(np.sqrt(max(v, 0)))
    axs[1].plot(zl, sl, ".", ms=1.5, color="tab:red", alpha=0.3, label="lash points at their recovered depth")
    axs[1].axvline(G.proj(np.array([0, 0, G.COR_Z - G.COR_R]))[1], color="tab:green", ls=":", label="corneal apex")
    axs[1].set_xlabel("axial distance from the camera (mm)"); axs[1].set_ylabel("defocus sigma = c/4 (px)"); axs[1].set_ylim(0, 10); axs[1].legend(fontsize=7); axs[1].set_title("thin-lens blur vs depth (grey: calibration draws)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/BN_defocus_calibration.png", dpi=110); plt.close(fig)

def export_job(L):
    """lash3d_to_job.py input: rig frame (= geom_bn frame, eye centre origin, mm), polyline root -> last point, per reference frame.
    width = measured cross-section AREA (blur-invariant projected width of an opaque hair) converted to mm at the point's depth:
    root = median over the first third of the good points, tip = over the last third; transmit 0 (the area method assumes an opaque hair)."""
    out = []
    for r, fr in L.items():
        for l in fr["lashes"]:
            if not l["rooted"] or len(l["polyline_xyz_mm"]) < 3: continue
            w = [(p["width_px"] * np.linalg.norm(np.array(p["xyz_mm"]) - G.C) / G.F) for p in l["points"] if p["profile_ok"] and p["width_px"]]
            Pp = np.array(l["polyline_xyz_mm"]); cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pp, axis=0), axis=1))]
            if cum[-1] > SM.CAP_MM:   # implausible length: cut at the cap (flagged)
                k = int(np.searchsorted(cum, SM.CAP_MM)); f_ = (SM.CAP_MM - cum[k - 1]) / (cum[k] - cum[k - 1]); Pp = np.vstack([Pp[:k], Pp[k - 1] + f_ * (Pp[k] - Pp[k - 1])])
            out.append(dict(frame=int(r), id=l["id"], points=Pp.round(3).tolist(), length_mm=round(l["stats"]["length_mm"], 2), length_sd_mm=round(l["stats"]["length_sd_mm"], 2),
                            length_implausible_capped=bool(l["stats"]["length_implausible"]), arc_curl_deg=l["stats"].get("arc_curl_deg"), width_mm=float(np.median(w[:max(len(w) // 3, 1)])) if w else 0.09, width_tip=float(np.median(w[-max(len(w) // 3, 1):])) if w else 0.05, transmit=0.0,
                            segment=l["segment"]))
    json.dump(dict(space="rig", source="LASH_MATCH/depth/lash_depth.py (defocus + root on lash line; camera = margin_fix/raster render camera)", lashes=out), open(f"{OUT}/BN_lashes_3d_for_job.json", "w"))
    print("job export:", len(out), "lashes")

def overlay_test(L):
    """project the exported rig-frame polylines with the job's render camera (geom_bn) onto the real f305 / f313 / f531 and draw them over the
    detected strands; report the max reprojection distance of the exported points from the measured strand pixels"""
    J = json.load(open(f"{OUT}/BN_lashes_3d_for_job.json")); tiles = []; rep = {}
    for r in ("305", "313", "531"):
        g, _, _ = LDp.load(int(r)); im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); raw = im.copy(); errs = []
        for l in J["lashes"]:
            if str(l["frame"]) != r: continue
            P3 = np.array(l["points"]); q, _ = G.proj(P3)
            meas = np.array([p["px"] for p in [x for x in L[r]["lashes"] if x["id"] == l["id"]][0]["points"]])
            errs += list(np.linalg.norm(q[1:] - meas, axis=1))
            cv2.polylines(im, [np.round(q).astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA); cv2.circle(im, tuple(np.round(q[0]).astype(int)), 4, (0, 255, 255), -1)
        rep[r] = dict(n_points=len(errs), max_px=float(np.max(errs)) if errs else None, median_px=float(np.median(errs)) if errs else None)
        a = raw[0:470, 250:1150]; b = im[0:470, 250:1150]; t = np.hstack([a, np.zeros((a.shape[0], 8, 3), np.uint8), b])
        cv2.putText(t, f"f{r} real | exported 3D lashes projected with the job render camera (red), roots yellow; reprojection median {rep[r]['median_px']:.2f} px", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2); tiles.append(t)
    cv2.imwrite(f"{OUT}/BN_lashes_job_camera_overlay.png", np.vstack(tiles)); json.dump(rep, open(f"{OUT}/job_camera_overlay_test.json", "w"), indent=1); print("overlay test", rep)

if __name__ == "__main__":
    main()
