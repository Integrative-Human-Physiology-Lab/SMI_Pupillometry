"""GLINT_SHAPE all-subject summary: for every recording with gs01/02/03/05 outputs, the same measurements as BN_070622 LEFT:
glint shape (saturated ellipse and deconvolved source image, ratios, angles), the PSF-wing test (minor-axis edge width, grey 252 -> 140, T vs N, expected ratio =
the source-magnification ratio if the softness were the source's), source size in mm, M sharpness (unsaturated core), keratometry
(sphere vs aspheric, held-out), tear film (PRESPEC primary + secondaries; BLINKS events where available, else the calib lid flag),
exposure (saturated-extent method). Writes ALL_SUBJECTS.json and prints a markdown table.
Usage: python gs12_allsubjects.py [rid ...]"""
import sys, os, json, glob, numpy as np
import gs_optics as o, gs08_cornea as gc, gs09_tearfilm as tf
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit"); import rrmodel as rr, rig
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/"; C = D + "crops/"
BL = {"BN_070622_L": "BN_070622_LEFT_V0215_20780207_165810", "BN_071622_L": "BN_071622_LEFT_V0215_20780217_122251", "BN_071622_R": "BN_071622_RIGHT_REC_0001",
      "CL_060122_L": "CL_06012022_LEFT_V0215_20780203_171829", "CL_060122a_R": "CL_06012022_RIGHT_REC_0003", "CL_060122b_R": "CL_06012022_RIGHT_REC_0004",
      "DB_070922_L": "DB_070922_LEFT_V0215_20780210_132450"}

def summary(rid):
    out = dict(rid=rid)
    z = np.load(C + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); fps = float(z["fps"]); c = lambda k: M[:, cols.index(k)]
    t = c("g") / fps; lens = 477.1 if rid == "BN_070622_L" else 0.0; okt = t > lens
    P = np.load(C + rid + "_profile.npz"); nm = list(P["names"]); mn = list(P["mnames"])
    col = lambda A, k: A[:, nm.index(k)]
    out["frames"] = int(len(M)); out["pair_frac"] = float(np.isfinite(c("t_x")).mean())
    for g in ("T", "N"):
        A = P[g]; a, b = col(A, "L252_a"), col(A, "L252_b"); s = okt & np.isfinite(a)
        out[g + "_sat_axes"] = [float(np.nanmedian(a[s])), float(np.nanmedian(b[s]))]; out[g + "_sat_ratio"] = float(np.nanmedian(b[s] / a[s]))
        out[g + "_sat_angle"] = float(np.nanmedian(col(A, "L252_ang")[s]))
        out[g + "_edge_w"] = [float(np.nanmedian((col(A, "L140_a") - a)[s])), float(np.nanmedian((col(A, "L140_b") - b)[s]))]
    f = np.load(C + rid + "_fit.npz"); FI = list(f["fields"]); fi = f["idx"]
    for g in ("T", "N"):
        F = f[g]; s = (F[:, FI.index("ok")] == 1) & (F[:, FI.index("rms")] < 12) & (fi / fps > lens)
        if s.sum() < 20: continue
        A_, B_ = F[s, 2], F[s, 3]; ph = np.degrees(F[s, 4]) % 180; mj, mi = np.maximum(A_, B_), np.minimum(A_, B_)
        # horizontal-ish / vertical-ish semi-axes in the image
        h = np.where(np.abs(np.cos(F[s, 4])) > 0.7071, A_, B_); v = np.where(np.abs(np.cos(F[s, 4])) > 0.7071, B_, A_)
        out[g + "_fit"] = dict(n=int(s.sum()), h=float(np.median(h)), v=float(np.median(v)), ratio=float(np.median(mi / mj)), major_angle=float(np.median(np.where(A_ >= B_, ph, (ph + 90) % 180))),
                               c=float(np.median(F[s, 5])), lphi=float(np.median(F[s, 6])), rms=float(np.median(F[s, 7])))
    # geometry at the median pose: Jacobian, source size in mm, round-source ratio
    p = np.load(C + rid + "_pose.npz"); rr.MAG = float(p["m"]); rr.ROLL = float(p["roll"])
    gz = np.median(p["gaze"], 0)[None]; T = np.median(p["T"], 0)[None]; A, ex, ey, ez = o.frames(gz, T); sph = (rig.COR_R, rig.COR_R, 0.0)
    for g, L in (("T", p["Lt"]), ("N", p["Ln"])):
        J, _, S, _ = o.jacobian(L, sph, A, ex, ey, ez); J = J[0] * rr.MAG; sv = np.abs(np.diag(J))
        Cr = J @ J.T; ev = np.linalg.eigvalsh(Cr); out[g + "_round_source_ratio"] = float(np.sqrt(ev[0] / ev[1])); out[g + "_px_per_mm_hv"] = sv.tolist()
        if g + "_fit" in out: out[g + "_source_mm_semi_hv"] = [out[g + "_fit"]["h"] / sv[0], out[g + "_fit"]["v"] / sv[1]]
    if "T_px_per_mm_hv" in out and "N_px_per_mm_hv" in out:
        out["wing_test"] = dict(edge_ratio_T_over_N=float(out["T_edge_w"][1] / out["N_edge_w"][1]), magnification_ratio=float(np.mean(out["T_px_per_mm_hv"]) / np.mean(out["N_px_per_mm_hv"])))
    # medium glint core (linear second moments, still frames)
    tx, ty = c("t_x"), c("t_y"); n = len(M); vv = np.full(n, np.nan); vv[1:-1] = np.hypot(tx[2:] - tx[:-2], ty[2:] - ty[:-2]) / 2
    PM = P["M"]; cxx, cyy = PM[:, mn.index("m_cxx")], PM[:, mn.index("m_cyy")]
    s = okt & (vv < 0.5) & (c("m_tophat") > 100) & (c("blink") == 0) & (cxx < 6) & (cyy < 9)
    out["M_core_sigma_hv"] = [float(np.sqrt(np.median(cxx[s]))), float(np.sqrt(np.median(cyy[s])))] if s.sum() > 100 else None; out["M_n"] = int(s.sum())
    # exposure feasibility: clean uniform both-glint motion frames by speed (gs06 selection)
    def vel(x, y):
        q = np.c_[x, y]; d1 = q[1:-1] - q[:-2]; d2 = q[2:] - q[1:-1]; v_ = np.full((n, 2), np.nan); v_[1:-1] = (d1 + d2) / 2
        s1, s2 = np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1); ca = (d1 * d2).sum(1) / np.maximum(s1 * s2, 1e-9)
        u = np.zeros(n, bool); u[1:-1] = (np.abs(s1 - s2) <= 0.5 * np.maximum(s1, s2)) & (ca > np.cos(np.radians(20))); return v_, u
    vT, uT = vel(tx, ty); vN, _ = vel(c("n_x"), c("n_y")); sp = np.linalg.norm(vT, axis=1)
    nb = np.convolve((c("blink") != 0).astype(float), np.ones(7), "same") > 0; tog = np.linalg.norm(vN - vT, axis=1) < 0.5 * sp
    clean = uT & tog & ~nb
    out["fast_clean_frames"] = {"3-10": int((clean & (sp >= 3) & (sp < 10)).sum()), ">=10": int((clean & (sp >= 10) & (sp < 45)).sum())}
    # keratometry
    try:
        gc.MIN_N = 10 if rid == "BN_070622_L" else 5   # sparser fits (every 48th frame) in the 20-min subsets
        res, B, fits = gc.run(rid, 7.89)
        out["cornea"] = dict(n_frames=res["n_frames"], bins=res["n_bins_train"] + res["n_bins_held"], Q=res["fits"][1]["cor"][2], Q_se=res["fits"][1]["se"][6],
                             corr_sphere=res["fits"][0]["held_ratio_corr"], corr_aspheric=res["fits"][1]["held_ratio_corr"],
                             held_rms=dict(baseline=res["baseline_held_rms"], sphere=res["fits"][0]["held_rms"], aspheric=res["fits"][1]["held_rms"]))
    except Exception as e:
        out["cornea"] = dict(error=str(e)[:200])
    # tear film
    try:
        bj = D.replace("GLINT_SHAPE/", "BLINKS/out/") + BL[rid] + ".json" if rid in BL else "calib"
        r = tf.run(rid, bj, lens)
        out["tear"] = dict(source="BLINKS" if bj != "calib" else "calib lid flag", n_ibi=int(len(r["ibis"])),
                           ibi_median_s=float(np.median(np.diff(r["ibis"], axis=1)) / fps) if len(r["ibis"]) else None,
                           **{k: dict(km=v["km"], frac=float(1 - v["cens"].mean()) if len(v["cens"]) else None, d6=float(np.nanmean(v["med"][16:24])) if len(v["med"]) > 23 else None,
                                      d6_ci=[float(np.nanmean(v["lo"][16:24])), float(np.nanmean(v["hi"][16:24]))] if len(v["med"]) > 23 else None) for k, v in r["res"].items() if k in ("T_hf", "N_hf", "T_rough", "M_strehl")})
    except Exception as e:
        out["tear"] = dict(error=str(e)[:200])
    return out

if __name__ == "__main__":
    ids = sys.argv[1:] or sorted(os.path.basename(f)[:-8] for f in glob.glob(C + "*_fit.npz"))
    allp = D + "ALL_SUBJECTS.json"; A = json.load(open(allp)) if os.path.exists(allp) else {}
    for rid in ids:
        try:
            S = summary(rid); print(rid, "ok", flush=True)
        except Exception as e:
            print(rid, "FAILED", e, flush=True); continue
        A = json.load(open(allp)) if os.path.exists(allp) else {}   # re-read just before writing (two batch workers share the file)
        A[rid] = S; json.dump(A, open(allp, "w"), indent=1)
