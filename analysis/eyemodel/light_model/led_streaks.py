"""Follow-up on the measurable streaks (repo .venv, CPU; fullrec / detector READ-ONLY). The cornea bound (f << 1 %) covers only sources
the cornea does not reflect; the two rig LEDs ARE reflected (the glints), so an LED shadow may carry a large share of the light.
(1) LED share of the sclera irradiance at each streak: E_i = I_i max(n.l_i, 0) / d_i^2 (point LEDs, equal intensity; and the
    intensity ratio from the glint areas as a variant), LEDs of PROPOSED rig directions at r = 25 / 60 / 150 mm (directions from the
    glint-fit distance profile; 150 uses the 120 mm directions). The darkening test is redone with f_max = that share.
(2) H1 on the measurable streaks: the 3D lash model (fullrec lash3d_r3_model.npz, f531 reference pose) cast by each LED (and the BA
    light as positive control) onto the globe at f531; each reopening's streaks mapped to f531 by the inverse of fullrec/lashid's
    lash-band affine; overlap = share of streaks within 8 px of a predicted lash-shadow polyline, vs 300 random shifts (30-150 px).
(3) Persistence / motion per streak:
    - coincidence with the detector's lash_shadow strands (8 px) -> that strand's hour-long persistence (found_again over the raw
      lid-registered blocks), whether it was rooted at the margin, and the detector's lid-vs-globe motion verdict (d6);
    - cross-blink recurrence: streaks of OTHER reopenings within 12 px in f531 coordinates, vs random shifts;
    - own-track motion over its reopening (all frames, a FIT of each model): lid-rigid at the sclera, direct-view lash at the best
      depth, BA light shadow, nasal-LED shadow and temporal-LED shadow (own lash tracks as casters, depth -10..+10 mm, best caster).
Writes ../led_streaks.json."""
import sys, json, numpy as np
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/code")
import fair_lights as FL
from bundle import cast, sdir
FM, G = FL.FM, FL.G; OUT = FL.OUT; D = FL.D; OFF = 235
DF = json.load(open(OUT + "defocus.json")); STK = DF["streaks"]; W = DF["calibration"]["lash_width_px"]
prof = {p["r_mm"]: p for p in json.load(open(OUT + "led_refit.json"))["distance_profile"]}
LEDS = {r: dict(temporal=r * sdir(*prof[rr]["temporal_azel"]), nasal=r * sdir(*prof[rr]["nasal_azel"])) for r, rr in ((25, 25), (60, 60), (150, 120))}
GL = np.load(OUT + "glints.npz")["rows"]; I_RATIO = float(np.nanmedian(GL[:, 9] / GL[:, 8]))   # nasal / temporal saturated glint area (crude intensity proxy)
DET = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector/BN_f531_lashes.json"))
def P_(s): return np.array(json.loads(s) if isinstance(s, str) else s, float)
def ev(s):
    import ast
    try: return ast.literal_eval(s) if isinstance(s, str) else s
    except Exception: return s
SH = [(L["id"], P_(L["points_picture_px"]), L) for L in DET["lash_shadows"]]
WIDE = np.arange(-10.0, 10.01, 1.0)
def main():
    out = dict(intensity_ratio_nasal_over_temporal_from_glint_area=I_RATIO, streaks=[])
    byr = {}
    for s in STK: byr.setdefault(s["rid"], []).append(s)
    # ---------- (2) lash3d shadows at f531
    Z = np.load(f"{D}/lash3d_r3_model.npz", allow_pickle=True); Q = Z["Q_ref_mm"]; st = Z["strand"]; pt = Z["point"]
    G.set_eye_translation(Z["ref_eyeT"]); G.DEFAULT_GAZE = (0.0, 0.0)
    def shadow_polys(L):
        polys = []
        for sid in np.unique(st):
            m = np.where(st == sid)[0]; m = m[np.argsort(pt[m])]; S = cast(Q[m], L - Z["ref_eyeT"], np.zeros(3)); ok = np.all(np.isfinite(S), 1)
            if ok.sum() >= 2: polys.append(G.proj(S[ok])[0])
        return polys
    def dist_to_polys(pts, polys):
        d = np.full(len(pts), np.inf)
        for P in polys:
            a, b = P[:-1], P[1:]; ab = b - a; L2 = np.maximum((ab ** 2).sum(1), 1e-9)
            for i, q in enumerate(pts):
                t = np.clip(((q - a) * ab).sum(1) / L2, 0, 1); d[i] = min(d[i], float(np.min(np.linalg.norm(a + t[:, None] * ab - q, axis=1))))
        return d
    f531 = {}
    for rid, ss in byr.items():
        A = np.load(f"{D}/lashid/{rid}.npz", allow_pickle=True)["affine"]; M = np.vstack([A, [0, 0, 1]]); Mi = np.linalg.inv(M)
        for s in ss: q = Mi @ np.r_[s["x"] - OFF, s["y"], 1.0]; f531[(rid, s["j"])] = q[:2]
    keys = list(f531); pts = np.array([f531[k] for k in keys]); nas = np.array([next(s for s in byr[k[0]] if s["j"] == k[1])["third"] == "nasal" for k in keys])
    rng = np.random.default_rng(0); shifts = [rng.uniform(30, 150) * np.array([np.cos(a), np.sin(a)]) for a in rng.uniform(0, 2 * np.pi, 300)]
    out["lash3d_overlap"] = {}
    lights = {"BA fit-set light (control)": FL.LFULL} | {f"nasal LED r {r}": LEDS[r]["nasal"] for r in LEDS} | {f"temporal LED r {r}": LEDS[r]["temporal"] for r in LEDS}
    for name, L in lights.items():
        polys = shadow_polys(L); res = {}
        if not polys: out["lash3d_overlap"][name] = dict(n_shadow_strands=0); print(name, "no shadow on the globe", flush=True); continue
        for lab, m in (("nasal", nas), ("temporal+central", ~nas)):
            if not m.any(): continue
            d0 = dist_to_polys(pts[m], polys); ov = float(np.mean(d0 < 8)); null = [float(np.mean(dist_to_polys(pts[m] + sh, polys) < 8)) for sh in shifts[:60]]
            res[lab] = dict(n=int(m.sum()), overlap_8px=ov, null_mean=float(np.mean(null)), null_p95=float(np.percentile(null, 95)), p=float(np.mean(np.array(null) >= ov)))
        allp = np.concatenate(polys); res["n_shadow_strands"] = len(polys); res["shadow_px_bbox"] = [float(allp[:, 0].min()), float(allp[:, 0].max()), float(allp[:, 1].min()), float(allp[:, 1].max())]
        out["lash3d_overlap"][name] = res; print(name, res, flush=True)
    # ---------- (1) + (3)
    for rid, ss in byr.items():
        R = FM.Reo(rid); R.set(); il = R.il; P3w = [R.caster3d(R.lam0 + o) for o in WIDE]
        preds = {"BA": np.stack([R.shadow_of(P, FL.LOO.get(rid, FL.LFULL)) for P in P3w])}
        for side in ("nasal", "temporal"): preds[side] = np.stack([R.shadow_of(P, LEDS[60][side]) for P in P3w])
        for s in ss:
            j = s["j"]; s0 = R.s[il, j]; Pg, n = G.globe_hit(s0[0] - OFF, s0[1]); Sx = Pg - R.gT[il]; nn = Sx / np.linalg.norm(Sx); rec = dict(rid=rid, j=j, third=s["third"], area=s["area"], implied_f_m1=s["area"] / W)
            for r in LEDS:
                E = {}
                for side in ("nasal", "temporal"):
                    Lp = LEDS[r][side] - R.eyeT; v = Lp - Pg; d = np.linalg.norm(v); E[side] = max(float(nn @ (v / d)), 0.0) / d ** 2
                tot = E["nasal"] + E["temporal"]; tot2 = I_RATIO * E["nasal"] + E["temporal"]
                rec[f"f_nasal_r{r}"] = E["nasal"] / tot if tot > 0 else 0.0; rec[f"f_temporal_r{r}"] = E["temporal"] / tot if tot > 0 else 0.0
                rec[f"f_nasal_r{r}_glintratio"] = I_RATIO * E["nasal"] / tot2 if tot2 > 0 else 0.0
            # detector coincidence
            q = np.array([s["x"] - OFF, s["y"]]); A = np.load(f"{D}/lashid/{rid}.npz", allow_pickle=True)["affine"]; best = (np.inf, None)
            for sid, P, L in SH:
                dm = float(np.min(np.linalg.norm(P @ A[:, :2].T + A[:, 2] - q, axis=1)))
                if dm < best[0]: best = (dm, L)
            if best[0] < 8:
                L = best[1]; pers = ev(L.get("persistence")); mot = ev(L.get("motion"))
                rec["detector"] = dict(id=L["id"], dist_px=best[0], found_again=pers.get("found_again") if isinstance(pers, dict) else None, support_raw_blocks=L.get("support_raw_blocks"),
                                       rooted=L.get("rooted"), reason=L.get("reason"), motion_verdict=mot.get("verdict") if isinstance(mot, dict) else None,
                                       motion_lid=mot.get("lid") if isinstance(mot, dict) else None, motion_globe=mot.get("globe") if isinstance(mot, dict) else None)
            # cross-blink recurrence in f531 coordinates
            p0 = f531[(rid, j)]; oth = np.array([f531[k] for k in keys if k[0] != rid]); rec["other_reopenings_within_12px"] = int(len({k[0] for k in keys if k[0] != rid and np.linalg.norm(f531[k] - p0) < 12}))
            rec["recurrence_null_mean"] = float(np.mean([len({k[0] for k in keys if k[0] != rid and np.linalg.norm(f531[k] - p0 - sh) < 12}) for sh in shifts[:40]]))
            # own-track motion fits
            fr = np.where(R.sval[:, j])[0]; fr = fr[fr != il]
            if len(fr) >= 3:
                E_ = {}; dl, pdir = FL.oracle_delta(R, j, fr); E_["direct (best depth)"] = float(np.nanmedian(np.linalg.norm(pdir[fr] - R.s[fr, j], axis=1)))
                E_["lid-rigid at sclera"] = float(np.nanmedian(np.linalg.norm(FL.direct_track(R, j, np.array([0.0]))[0][fr] - R.s[fr, j], axis=1)))
                for k_, Pp in preds.items():
                    dd = np.linalg.norm(Pp[:, il] - s0, axis=-1); dd = np.where(np.isfinite(dd) & R.cand[j][None], dd, np.inf); oi, kk = np.unravel_index(np.argmin(dd), dd.shape)
                    if dd[oi, kk] > 15: E_[k_ + " shadow"] = None; continue
                    po = Pp[oi, :, kk] + (s0 - Pp[oi, il, kk]); e = np.linalg.norm(po[fr] - R.s[fr, j], axis=1); E_[k_ + " shadow"] = float(np.nanmedian(e)) if np.isfinite(e).any() else None
                E_["observed_max_motion_px"] = float(np.nanmax(np.linalg.norm(R.s[fr, j] - s0, axis=1))); rec["motion_fit_px"] = E_
            out["streaks"].append(rec)
        print(rid, len(ss), flush=True)
    S = out["streaks"]; summ = {}
    for cls in ("nasal", "temporal"):
        c = [s for s in S if s["third"] == cls] if cls == "nasal" else [s for s in S if s["third"] != "nasal"]
        if not c: continue
        g = lambda k: np.array([s[k] for s in c], float); imp = g("implied_f_m1"); dd = {}
        for r in LEDS:
            fn, ft = g(f"f_nasal_r{r}"), g(f"f_temporal_r{r}"); fl = np.maximum(fn, ft)
            dd[str(r)] = dict(f_nasal_median=float(np.median(fn)), f_temporal_median=float(np.median(ft)), f_nasal_glintratio_median=float(np.median(g(f"f_nasal_r{r}_glintratio"))),
                              share_streaks_darkening_allowed_by_an_LED=float(np.mean(imp <= fl)))
        mf = [s["motion_fit_px"] for s in c if "motion_fit_px" in s]; mk = ["lid-rigid at sclera", "direct (best depth)", "BA shadow", "nasal shadow", "temporal shadow"]
        motion = {k: dict(n=int(sum(m.get(k) is not None for m in mf)), median=float(np.median([m[k] for m in mf if m.get(k) is not None])) if any(m.get(k) is not None for m in mf) else None) for k in mk}
        wins = {k: 0 for k in mk}
        for m in mf:
            v = {k: m[k] for k in mk if m.get(k) is not None}; wins[min(v, key=v.get)] += 1
        det = [s["detector"] for s in c if "detector" in s]
        summ[cls] = dict(n=len(c), implied_f_median=float(np.median(imp)), led_share=dd, motion_fit_median_px=motion, best_model_counts=wins, observed_max_motion_median=float(np.median([m["observed_max_motion_px"] for m in mf])),
                         detector_coincident=len(det), detector_found_again_median=float(np.median([d_["found_again"] for d_ in det if d_["found_again"] is not None])) if det else None,
                         detector_rooted=sum(str(d_["rooted"]) == "True" for d_ in det), detector_motion_verdicts={v: sum(d_["motion_verdict"] == v for d_ in det) for v in ("lid", "globe", "undetermined")},
                         recurrence_other_reopenings_median=float(np.median(g("other_reopenings_within_12px"))), recurrence_null_median=float(np.median(g("recurrence_null_mean"))))
    out["summary"] = summ; print(json.dumps(summ, indent=1), flush=True); json.dump(out, open(OUT + "led_streaks.json", "w"), indent=1)
if __name__ == "__main__":
    main()
