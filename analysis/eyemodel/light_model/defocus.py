"""Defocus test: are the measurable 'shadow' streaks lashes seen DIRECTLY out of focus, or cast shadows on the sclera? (repo .venv, CPU)
(1) Blur kernel vs depth: thin lens c = D f_px |z - s| / (z s), sigma^2 = sigma0^2 + w^2/12 + (c/4)^2 (LASH_MATCH/depth calibration:
    s = 70 mm (rig; 71 = the depth job's evidence peak), D = 4.49 mm from the pupil-edge blur at the virtual pupil depth, sigma0 1.7 px,
    opaque lash width w). CHECKED here on features at known depth: the lid-borne lash tracks at the steady frame (depth = the lid
    fit's lam0 along the ray) - measured sigma vs predicted.
(2) Per measurable streak (penumbra.py fits, SNR > 2): predicted sigma and dip AREA (contrast x sigma x sqrt(2 pi), blur-invariant)
    (a) direct-view lash at the depth implied by its motion (oracle delta of fair_lights.oracle_delta on its own frames): area = the
        opaque lash area (the lash tracks' own measured areas);
    (b) cast shadow on the sclera: sigma at the sclera depth (+ the shadow's width magnification m), area = f x m x lash area, with
        f = the source's share of the irradiance. The cornea bounds f << 0.01 for a compact source (T7 / T8 / light_src).
(3) H3 with the depth from DEFOCUS (not motion): each held-out track's depth = the thin-lens inversion (front branch) of the
    streak's sigma measured along its strand (median of fits at 0, +-8, +-16 px along the streak) at the STEADY frame only;
    the lash body is then moved with the lid. Scored on the frozen fair set (clean: no non-steady frame used).
(4) Do the measurable streaks coincide with detector lashes (f531 strands mapped by fullrec/lashid affines), and where (thirds)?
Writes ../defocus.json, ../defocus_rows.npy."""
import sys, json, pickle, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/code")
import fair_lights as FL, penumbra as PN
FM, G = FL.FM, FL.G; OUT = FL.OUT; D = FL.D; OFF = 235
CAL = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/calibration.json")); DAP, S0, FPX = CAL["D_nominal"], CAL["sigma0_nominal"], CAL["f_px"]
def coc(z, s): return DAP * FPX * np.abs(z - s) / (z * s)
def sig_pred(z, s, w): return np.sqrt(S0 ** 2 + w ** 2 / 12 + (coc(z, s) / 4) ** 2)
def z_from_sigma(sig, s, w):
    c = 4 * np.sqrt(np.maximum(sig ** 2 - S0 ** 2 - w ** 2 / 12, 0)); return DAP * FPX * s / (c * s + DAP * FPX)   # front branch (z < s)
def area(c, s_): return c * s_ * np.sqrt(2 * np.pi)
def strand_sigma(Lg, x, y):
    n, coh = PN.orient(Lg, x, y); t = np.array([-n[1], n[0]]); out = []
    for o in (0, -8, 8, -16, 16):
        xx, yy = x + o * t[0], y + o * t[1]
        if not (30 < xx < 1420 and 30 < yy < 1050): continue
        f = PN.fit_dip(PN.profile(Lg, xx, yy, n))
        if f["snr"] > 2 and abs(f["mu"]) < 6 and f["sigma"] < 19.5: out.append(f)
    return out, n
def detector_strands():
    d = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector/BN_f531_lashes.json")); S = []
    for key in ("lashes", "lash_shadows", "lash_unrooted"):
        for L in d.get(key, []):
            p = L.get("points_picture_px"); p = json.loads(p) if isinstance(p, str) else p
            if p: S.append((key, L.get("cls"), np.array(p, float)))
    return S
def main():
    rows = list(np.load(OUT + "_scratch/penumbra_rows.npy", allow_pickle=True)); lrows = list(np.load(OUT + "_scratch/penumbra_lrows.npy", allow_pickle=True))
    sel = [r for r in rows if r["snr"] > 2 and abs(r["mu"]) < 6 and r["sigma"] < 19.5 and r["coherence"] > 0.3 and np.isfinite(r["g_px_per_rad"])]
    lash_area = np.array([area(r["contrast"], r["sigma"]) for r in lrows if r["snr"] > 4 and abs(r["mu"]) < 6 and r["sigma"] < 19.5 and r["coherence"] > 0.3]); W = float(np.median(lash_area))
    print("streaks", len(sel), "| lash opaque-equivalent width (median dip area of lid-borne lash tracks) %.1f px" % W, flush=True)
    STR = detector_strands(); out = dict(calibration=dict(D_mm=DAP, sigma0_px=S0, f_px=FPX, lash_width_px=W), lash_check={}, streaks=[])
    byr = {}
    for r in sel: byr.setdefault(r["rid"], []).append(r)
    lchk = []; per = []
    acc = set(json.load(open(f"{D}/borders_checked.json"))["accepted"]); Lmap = {}
    for rid in sorted({r["rid"] for r in lrows}):
        R = FM.Reo(rid)
        if R.s.shape[1] == 0 and rid not in byr: continue
        R.set(); il = R.il; img = np.load(f"{D}/windows/{rid}.npy", mmap_mode="r")[il]; Lg = PN.lin(img)
        # (1) lash tracks at known depth: measured sigma vs thin lens
        for lr in [x for x in lrows if x["rid"] == rid and x["snr"] > 4 and abs(x["mu"]) < 6 and x["sigma"] < 19.5 and x["coherence"] > 0.3]:
            k = lr["k"]; z = float(R.lam0[k] * (R.dk[k] @ G.Fw)); lchk.append((z, lr["sigma"], area(lr["contrast"], lr["sigma"])))
        # strands mapped into this reopening
        try: A = np.load(f"{D}/lashid/{rid}.npz", allow_pickle=True)["affine"]
        except Exception: A = None
        for r in byr.get(rid, []):
            j = r["j"]; s0 = R.s[il, j]; d = G.ray(s0[0] - OFF, s0[1]); Pg, _ = G.globe_hit(s0[0] - OFF, s0[1]); lg = float((Pg - G.C) @ d); cz = float(d @ G.Fw)
            fr = np.where(R.sval[:, j])[0]; fr = fr[fr != il]
            dl = FL.oracle_delta(R, j, fr)[0] if len(fr) >= 3 else np.nan
            za = (lg - dl) * cz if np.isfinite(dl) else np.nan; zb = lg * cz
            # shadow width magnification m: BA anchor caster, displaced 1 px across the streak at fixed depth
            L = FL.LOO.get(rid, FL.LFULL); P3 = [R.caster3d(R.lam0 + o) for o in FL.OFFS]; Pp = np.stack([R.shadow_of(P, L) for P in P3])
            dd = np.linalg.norm(Pp[:, il] - s0, axis=-1); dd = np.where(np.isfinite(dd) & R.cand[j][None], dd, np.inf); oi, kk = np.unravel_index(np.argmin(dd), dd.shape)
            n, _ = PN.orient(Lg, s0[0] - OFF, s0[1]); m = np.nan
            if np.isfinite(dd[oi, kk]) and dd[oi, kk] <= 15:
                lam = R.lam0[kk] + FL.OFFS[oi]; ci = R.c[il, kk]; Pa = G.C + G.ray(ci[0] - OFF, ci[1]) * lam; Pb = G.C + G.ray(ci[0] - OFF + n[0], ci[1] + n[1]) * lam
                from bundle import cast
                Sa, Sb = cast(np.stack([Pa, Pb]), L - R.eyeT, R.gT[il]);
                if np.all(np.isfinite(Sa)) and np.all(np.isfinite(Sb)): m = float(abs((G.proj(Sb)[0] - G.proj(Sa)[0]) @ n))
            near = None
            if A is not None:
                best = (np.inf, None)
                for key, cls, p in STR:
                    q = p @ A[:, :2].T + A[:, 2]; dmin = float(np.min(np.linalg.norm(q - (s0 - [OFF, 0]), axis=1)))
                    if dmin < best[0]: best = (dmin, (key, cls))
                near = dict(dist_px=best[0], kind=best[1])
            ar = area(r["contrast"], r["sigma"])
            rec = dict(rid=rid, j=int(j), x=float(s0[0]), y=float(s0[1]), sigma=r["sigma"], contrast=r["contrast"], area=ar, snr=r["snr"], delta_motion_mm=float(dl), z_direct_mm=float(za), z_sclera_mm=float(zb), m_shadow=m,
                       sigma_direct_70=float(sig_pred(za, 70, W)) if np.isfinite(za) else None, sigma_direct_71=float(sig_pred(za, 71, W)) if np.isfinite(za) else None,
                       sigma_shadow_70=float(sig_pred(zb, 70, (m if np.isfinite(m) else 1) * W)), sigma_shadow_71=float(sig_pred(zb, 71, (m if np.isfinite(m) else 1) * W)),
                       implied_f_if_shadow=float(ar / ((m if np.isfinite(m) else 1) * W)), z_from_defocus_70=float(z_from_sigma(r["sigma"], 70, W)), detector=near,
                       third=("temporal" if s0[0] - OFF < 1451 / 3 else "nasal" if s0[0] - OFF > 2 * 1451 / 3 else "central"))
            out["streaks"].append(rec)
        print(rid, "streaks", len(byr.get(rid, [])), flush=True)
    lchk = np.array(lchk)
    for s in (70, 71):
        pr = sig_pred(lchk[:, 0], s, W); out["lash_check"][str(s)] = dict(n=len(lchk), z_mm_p10_50_90=np.percentile(lchk[:, 0], [10, 50, 90]).tolist(), measured_sigma_median=float(np.median(lchk[:, 1])),
                                                                         predicted_sigma_median=float(np.median(pr)), median_abs_err=float(np.median(np.abs(lchk[:, 1] - pr))), corr=float(np.corrcoef(lchk[:, 1], pr)[0, 1]))
    S = out["streaks"]; f = lambda k: np.array([np.nan if s[k] is None else s[k] for s in S], float)
    sg, a70, b70, a71, b71 = f("sigma"), f("sigma_direct_70"), f("sigma_shadow_70"), f("sigma_direct_71"), f("sigma_shadow_71"); ar = f("area"); fimp = f("implied_f_if_shadow")
    ok = np.isfinite(a70)
    out["summary"] = dict(n=len(S), sigma_measured_median=float(np.median(sg)), area_measured_median=float(np.median(ar)), lash_area_median=W,
        direct_sigma_pred_median_70=float(np.nanmedian(a70)), shadow_sigma_pred_median_70=float(np.median(b70)), direct_sigma_pred_median_71=float(np.nanmedian(a71)), shadow_sigma_pred_median_71=float(np.median(b71)),
        abs_err_direct_70=float(np.median(np.abs(sg[ok] - a70[ok]))), abs_err_shadow_70=float(np.median(np.abs(sg - b70))), abs_err_direct_71=float(np.median(np.abs(sg[ok] - a71[ok]))), abs_err_shadow_71=float(np.median(np.abs(sg - b71))),
        corr_measured_vs_direct_70=float(np.corrcoef(sg[ok], a70[ok])[0, 1]), share_direct_closer_70=float(np.mean(np.abs(sg[ok] - a70[ok]) < np.abs(sg[ok] - b70[ok]))),
        implied_f_if_shadow_p10_50_90=np.nanpercentile(fimp, [10, 50, 90]).tolist(), m_shadow_p10_50_90=np.nanpercentile(f("m_shadow"), [10, 50, 90]).tolist(),
        on_detector_strand_within_8px=float(np.mean([s["detector"] is not None and s["detector"]["dist_px"] < 8 for s in S])),
        detector_kind_within_8px={k: int(sum(1 for s in S if s["detector"] and s["detector"]["dist_px"] < 8 and s["detector"]["kind"][0] == k)) for k in ("lashes", "lash_shadows", "lash_unrooted")},
        thirds={t: int(sum(s["third"] == t for s in S)) for t in ("temporal", "central", "nasal")},
        thirds_not_on_detector={t: int(sum(s["third"] == t and not (s["detector"] and s["detector"]["dist_px"] < 8) for s in S)) for t in ("temporal", "central", "nasal")})
    print(json.dumps(out["summary"], indent=1), json.dumps(out["lash_check"], indent=1), flush=True)
    json.dump(out, open(OUT + "defocus.json", "w"), indent=1)
def score_defocus_depth(focus=70.0):
    """(3): held-out tracks, depth from the steady-frame strand defocus only; scored on the frozen fair set"""
    lrows = list(np.load(OUT + "_scratch/penumbra_lrows.npy", allow_pickle=True))
    W = float(np.median([area(r["contrast"], r["sigma"]) for r in lrows if r["snr"] > 4 and abs(r["mu"]) < 6 and r["sigma"] < 19.5 and r["coherence"] > 0.3]))
    hk = {}
    for k in FL.KEYS: hk.setdefault(k[0], []).append(k)
    E = {}; EBA = {}; meas = 0; ntr = 0; PRED = {}; ba = pickle.load(open(OUT + "fair_lights_pred.pkl", "rb"))["pred"]
    for rid, ks in hk.items():
        R = FM.Reo(rid); R.set(); il = R.il; Lg = PN.lin(np.load(f"{D}/windows/{rid}.npy", mmap_mode="r")[il]); tr = sorted({k[1] for k in ks}); dls = {}
        for j in tr:
            s0 = R.s[il, j]; fits, _ = strand_sigma(Lg, s0[0] - OFF, s0[1]); ntr += 1
            if not fits: continue
            meas += 1; sg = float(np.median([f_["sigma"] for f_ in fits])); d = G.ray(s0[0] - OFF, s0[1]); Pg, _ = G.globe_hit(s0[0] - OFF, s0[1]); lg = float((Pg - G.C) @ d)
            z = z_from_sigma(sg, focus, W); dls[j] = float(np.clip(lg - z / float(d @ G.Fw), 0, 15))
        fb = float(np.median(list(dls.values()))) if dls else 0.0
        for j in tr:
            p = FL.direct_track(R, j, np.array([dls.get(j, fb)]))[0]; PRED[(rid, j)] = (p, j in dls)
            for (_, _, t) in [k for k in ks if k[1] == j]:
                if np.isfinite(p[t]).all(): E[(rid, j, t)] = (float(np.linalg.norm(p[t] - R.s[t, j])), j in dls)
                pb = ba.get(("BA fit-set light (LOO for L Scratch), -9.0/+13.9", rid, j))
                if pb is not None and np.isfinite(pb[t]).all(): EBA[(rid, j, t)] = float(np.linalg.norm(pb[t] - R.s[t, j]))
        print(rid, "measured", len(dls), "/", len(tr), flush=True)
    BA = json.load(open(OUT + "fair_lights.json"))
    res = {}
    P = pickle.load(open(OUT + "fair_lights_pred.pkl", "rb"))["pred"]
    for lab, cond in (("all", lambda v: True), ("depth measured", lambda v: v[1]), ("fallback", lambda v: not v[1])):
        ks = [k for k in FL.KEYS if k in E and cond(E[k])]
        if not ks: continue
        v = np.array([E[k][0] for k in ks]); mv = np.array([FL.BASE[k][3] >= 15 for k in ks])
        bb = [k for k in ks if k in EBA]
        res[lab] = dict(n=len(ks), coverage=len(ks) / len(FL.KEYS), median=float(np.median(v)), p90=float(np.percentile(v, 90)), moving15_median=float(np.median(v[mv])) if mv.any() else None,
                        globe_same=float(np.median([FL.BASE[k][1] for k in ks])), lid_same=float(np.median([FL.BASE[k][2] for k in ks])),
                        BA_same_points=dict(n=len(bb), BA=float(np.median([EBA[k] for k in bb])) if bb else None, this=float(np.median([E[k][0] for k in bb])) if bb else None))
    res["tracks_with_measured_defocus"] = meas; res["tracks"] = ntr
    pickle.dump({k: v for k, v in PRED.items()}, open(OUT + f"_scratch/defocus_pred_{int(focus)}.pkl", "wb")); return res, E
if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        out = json.load(open(OUT + "defocus.json")); ba_pts = None
        for s in (70.0, 71.0):
            r, E = score_defocus_depth(s); out["fair_defocus_depth_%d" % s] = r; print(s, json.dumps(r, indent=1), flush=True)
            pickle.dump(E, open(OUT + f"_scratch/defocus_E_{int(s)}.pkl", "wb"))
        json.dump(out, open(OUT + "defocus.json", "w"), indent=1)
    else:
        main()
