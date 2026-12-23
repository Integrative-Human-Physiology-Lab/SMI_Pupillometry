"""H4: is the shadow light's direction a product of biased geometry? (repo .venv, CPU; fullrec + fr_distance imported READ-ONLY)
(a) EYE POSE: re-derive each reopening's steady eye translation with the PROPOSED rig (light_model/PROPOSED_RIG_LEDS.json, exact
    glint model, current camera aim, gaze 0 at the L Scratch reference) from the steady frame's limbus + glints (pose/<id>.json);
    frames without a calibrated limbus: T from both glints at fullrec's gaze. Per-frame globe motion relative to the steady frame
    (gT) is kept. Then refit the light exactly as fullrec/fr_distance (fit set = train + L Scratch; same cost) and score it on the
    frozen fair point set with leave-one-reopening-out lights for the L Scratch reopenings.
(b) LASH DEPTH: the LEDs (proposed rig, at several glint-consistent distances) with the caster depth free over -10..+10 mm along
    the observed lash ray (fullrec: -4..+4), anchored on the frozen set: the share of held-out shadow tracks they can produce.
Writes ../h4.json."""
import sys, json, pickle, time, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec/code"); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/code")
import fr_model as FM, fr_distance as FD, geom_bn as G, rig
from bundle import sdir, az_el
D = FM.D; OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_model/"; OFFS = FM.DLAM[::2]
RIGP = json.load(open(OUT + "PROPOSED_RIG_LEDS.json")); LT = np.array(RIGP["LED_temporal"]["pos_mm"]); LN = np.array(RIGP["LED_nasal"]["pos_mm"])
FS = pickle.load(open(f"{D}/fair_pointset.pkl", "rb")); KEYS = FS["keys"]; BASE = FS["errors"]["L Scratch fit (-1.0, +8.5)"]
DF = json.load(open(f"{D}/distance_fit.json"))
def solve_T(lim, gt, gn, gaze0):
    """steady pose with the proposed rig: (gaze, T) from limbus + 2 glints, or T from the glints at a given gaze"""
    from scipy.optimize import least_squares
    def r_full(q):
        g_, T = q[:2], np.r_[q[2:], 0.0]; out = [rig.glint_px(g_, T, LT) - gt, rig.glint_px(g_, T, LN) - gn]
        if lim is not None: out.append(rig.limbus_px(g_, T) - lim)
        return np.concatenate(out)
    if lim is not None: o = least_squares(r_full, np.r_[gaze0, 0, 0]); return o.x[:2], np.r_[o.x[2:], 0.0], "limbus+glints"
    o = least_squares(lambda q: r_full(np.r_[gaze0, q]), [0.0, 0.0]); return np.array(gaze0), np.r_[o.x, 0.0], "glints@fullrec gaze"
def corrected_eyeT(R):
    PJ = json.load(open(f"{D}/pose/{R.id}.json"))["frames"]; f = PJ[str(R.frames[R.il])]
    if not f.get("glints_full") or len(f["glints_full"]) != 2: return None, "no glints"
    gt, gn = np.array(f["glints_full"][0]) - [235, 0], np.array(f["glints_full"][1]) - [235, 0]; lim = np.array(f["limbus_full"][:2]) - [235, 0] if f.get("limbus_full") else None
    gz, T, src = solve_T(lim, gt, gn, np.array(f.get("gaze", [0, 0]), float)); return T, src
def load(ids, fix):
    RS = []
    for i in ids:
        R = FM.Reo(i)
        if R.s.shape[1] == 0: continue
        R.eyeT_old = R.eyeT.copy()
        if fix:
            T, src = corrected_eyeT(R); R.eyeT_src = src
            if T is not None: R.eyeT = T
        keep = R.cand.any(0); R.set(); R.P3 = [R.caster3d(R.lam0 + o)[:, keep] for o in OFFS]; R.candk = R.cand[:, keep]; R.P3all = [R.caster3d(R.lam0 + o) for o in OFFS]; RS.append(R)
    return RS
def score(RS_ho, light_of):
    E = {}
    for R in RS_ho:
        R.set(); L = light_of(R); Pp = np.stack([R.shadow_of(P, L) for P in R.P3all]); s0 = R.s[R.il]
        for (rid, j, t) in [k for k in KEYS if k[0] == R.id]:
            dd = np.linalg.norm(Pp[:, R.il] - s0[j], axis=-1); dd = np.where(np.isfinite(dd) & R.cand[j][None], dd, np.inf); oi, kk = np.unravel_index(np.argmin(dd), dd.shape)
            if dd[oi, kk] > 15: continue
            po = Pp[oi, :, kk] + (s0[j] - Pp[oi, R.il, kk])
            if np.all(np.isfinite(po[t])): E[(rid, j, t)] = float(np.linalg.norm(po[t] - R.s[t, j]))
    return E
def summ(E, ref=None):
    ks = [k for k in KEYS if k in E]; v = np.array([E[k] for k in ks]); mv = np.array([BASE[k][3] >= 15 for k in ks])
    out = dict(coverage=len(ks) / len(KEYS), median=float(np.median(v)), p90=float(np.percentile(v, 90)), moving15_median=float(np.median(v[mv])),
               globe_same=float(np.median([BASE[k][1] for k in ks])), lid_same=float(np.median([BASE[k][2] for k in ks])))
    if ref is not None:
        c = [k for k in ks if k in ref]; out["vs_ref_same_points"] = dict(n=len(c), this=float(np.median([E[k] for k in c])), ref=float(np.median([ref[k] for k in c])))
    return out
def main():
    t0 = time.time(); acc = set(json.load(open(f"{D}/borders_checked.json"))["accepted"]); res = {}
    fitset = [i for i in FM.REO if i in acc and (FM.REO[i]["split"] == "train" or i.startswith("LS"))]; ho_ids = sorted({k[0] for k in KEYS})
    RS = load(fitset, True); res["eyeT_change_mm"] = {R.id: dict(old=np.round(R.eyeT_old, 3).tolist(), new=np.round(R.eyeT, 3).tolist(), src=R.eyeT_src, change=float(np.linalg.norm(R.eyeT - R.eyeT_old))) for R in RS}
    ch = [v["change"] for v in res["eyeT_change_mm"].values()]; print("fit set eyeT change mm: median %.2f max %.2f (%.0f s)" % (np.median(ch), np.max(ch), time.time() - t0), flush=True)
    a0, e0, r0 = DF["light"]["az"], DF["light"]["el"], DF["light"]["r_mm"]
    L, c = FD.fit(RS, [(a0, e0, r0)], maxfev=60); res["light_corrected_pose"] = dict(zip(("az", "el", "r_mm"), az_el(L))) | dict(cost=c, xyz=L.tolist())
    res["light_reference_fr_distance"] = dict(az=a0, el=e0, r_mm=r0, cost_on_corrected_geometry=FD.total(RS, np.array(DF["light"]["xyz"])))
    print("corrected-pose light az %.1f el %.1f r %.0f cost %.1f (fr_distance light on this geometry: cost %.1f) %.0f s" % (*az_el(L), c, res["light_reference_fr_distance"]["cost_on_corrected_geometry"], time.time() - t0), flush=True)
    loo = {}
    for R in RS:
        if not R.id.startswith("LS"): continue
        Lk, _ = FD.fit([x for x in RS if x is not R], [az_el(L)], maxfev=40); loo[R.id] = Lk; print("  LOO", R.id, np.round(az_el(Lk), 1), flush=True)
    res["loo"] = {k: dict(zip(("az", "el", "r_mm"), az_el(v))) for k, v in loo.items()}
    HO = load(ho_ids, True); HO0 = load(ho_ids, False)
    E_fix = score(HO, lambda R: loo.get(R.id, L)); LOO0 = {k: np.array(v["xyz"]) for k, v in DF["loo"].items()}; E_ref = score(HO0, lambda R: LOO0.get(R.id, np.array(DF["light"]["xyz"])))
    res["fair_corrected_pose"] = summ(E_fix, E_ref); res["fair_reference_fullrec_pose"] = summ(E_ref)
    print("FAIR corrected pose:", res["fair_corrected_pose"], "\nFAIR reference:", res["fair_reference_fullrec_pose"], flush=True)
    # (b) LEDs with free caster depth -10..+10 mm, along the glint-consistent distance family
    prof = json.load(open(OUT + "led_refit.json"))["distance_profile"]; res["led_free_depth"] = {}
    WIDE = np.arange(-10.0, 10.01, 1.0)
    for R in HO0: R.P3w = [R.caster3d(R.lam0 + o) for o in WIDE]
    for p in prof:
        if p["r_mm"] not in (25, 35, 60, 120, 300): continue
        Ls = [p["r_mm"] * sdir(*p["temporal_azel"]), p["r_mm"] * sdir(*p["nasal_azel"])]; E = {}
        for R in HO0:
            R.set(); Pp = np.concatenate([np.stack([R.shadow_of(P, Lx) for P in R.P3w]) for Lx in Ls]); s0 = R.s[R.il]
            for (rid, j, t) in [k for k in KEYS if k[0] == R.id]:
                dd = np.linalg.norm(Pp[:, R.il] - s0[j], axis=-1); dd = np.where(np.isfinite(dd) & R.cand[j][None], dd, np.inf); oi, kk = np.unravel_index(np.argmin(dd), dd.shape)
                if dd[oi, kk] > 15: continue
                po = Pp[oi, :, kk] + (s0[j] - Pp[oi, R.il, kk])
                if np.all(np.isfinite(po[t])): E[(rid, j, t)] = float(np.linalg.norm(po[t] - R.s[t, j]))
        res["led_free_depth"][str(p["r_mm"])] = summ(E) if E else dict(coverage=0.0); print("  LEDs r %s, depth +-10:" % p["r_mm"], res["led_free_depth"][str(p["r_mm"])], flush=True)
    json.dump(res, open(OUT + "h4.json", "w"), indent=1); print("done %.0f s" % (time.time() - t0), flush=True)
if __name__ == "__main__":
    main()
