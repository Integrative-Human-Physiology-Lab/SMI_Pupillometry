"""SANITY GATE on the CURRENT models (coordinator 2026-12-25, Valentin's sanity check), CPU. Same gate as mc2_figs.sanity_gate (step 2c:
REVIEW/A_step2c_SANITY.png): per feature of LASH_MATCH/SANITY/sanity_features.json (Valentin's held-out features, never read by any fit), the
fraction of its darkening the model reproduces along the curve (+-1 px), PASS >= 50 % for 'must be reproduced' features.
Two references for the darkening (both reported; the gate uses (a), as step 2c did):
  (a) the COMMON no-lash fit of step 2c (step2c/main/clump.npz p_none): darkening = p_none - raw, left = model - raw;
  (b) the model's OWN background with its lashes removed: B = (dec(pred) - l (1 - T)) / T inverted exactly from the saved render and lash
      transmission (pred = enc(B T + l (1 - T))): this isolates what the LASHES explain from what the background absorbs.
usage: mc2_sanity_current.py [name=path ...]   (closed.npz with f531_pred / f531_T, or joint.npz with pred / T)"""
import os, sys, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc2_data as DA
from mc2_figs import SANITY, along, u8, diff, zoom, bgr, label, hstack_pad, vstack_pad, REV
BLACK, SPAN, GAM = 14.0, 241.0, 0.45
def dec(g): return np.clip((np.asarray(g, np.float64) - BLACK) / SPAN, 1e-4, None) ** (1 / GAM)
def enc(Y): return BLACK + SPAN * np.clip(Y, 1e-6, None) ** GAM
models = [a.split("=", 1) for a in sys.argv[1:]] or [["ens2_s2 (v2 best)", DA.OUT + "step4/ens2_s2/joint.npz"], ["fit3f", DA.OUT + "step3/fit3f/closed.npz"],
                                                     ["fit5", DA.OUT + "step3/fit5/closed.npz"]]
if not sys.argv[1:] and os.path.exists(DA.OUT + "step3/fit6/closed.npz"): models.append(["fit6", DA.OUT + "step3/fit6/closed.npz"])
ref = np.load(DA.OUT + "step2c/main/clump.npz"); obs = ref["obs"]; p_none = ref["p_none"]
M = {}
for nm, p in models:
    z = np.load(p); pred = z["f531_pred"] if "f531_pred" in z.files else z["pred"]; T = z["f531_T"] if "f531_T" in z.files else z["T"]; l = float(z["l_m"])
    o2 = z["f531_obs"] if "f531_obs" in z.files else z["obs"]; dobs = float(np.nanmax(np.abs(np.nan_to_num(o2) - obs) * (np.isfinite(o2))))
    Tc = np.clip(np.nan_to_num(T, nan=1.0), 1e-3, 1); Bown = enc((dec(np.nan_to_num(pred)) - l * (1 - Tc)) / Tc)
    pxk = "px_f531" if "px_f531" in z.files else ("px" if "px" in z.files else None)
    M[nm] = dict(pred=np.nan_to_num(pred), own=Bown, T=Tc, n=int(len(z["P3"])), obs_check=dobs, path=p, px=None if pxk is None else z[pxk])
J = json.load(open(SANITY)); rows, res = [], []
SIDE = DA.OUT + "SANITY_review_sidecar.json"                                          # Valentin's rejections (lid margin / lid shadow), 2026-12-25
if os.path.exists(SIDE):
    rej = {r["id"]: r["status"] for r in json.load(open(SIDE))["rejected"]}; J["features"] = [f for f in J["features"] if f["id"] not in rej]
    if os.environ.get("SANITY_CANDS"): J["features"] += json.load(open(os.environ["SANITY_CANDS"]))["candidates"]
for F in J["features"]:
    if F.get("frame") != DA.F531: continue
    P = np.array(F["polyline_picture_px"]); dn = along(p_none, P) - along(obs, P); must = bool(F.get("must_be_reproduced"))
    # STRENGTHENED (coordinator 2026-12-25): (i) the reference background with the FEATURE REMOVED (Telea inpainting across a 13 px tube in
    # the common no-lash fit), so a background that leaks the hair cannot pass; (ii) SINGLE-STRAND coverage: the best single strand's share
    # of the feature's points within 3 px of its f531 projection, PASS >= 80 %. Gate = both (darkening >= 50 % vs the clean reference AND
    # single-strand coverage >= 80 %)
    hm = np.zeros(obs.shape, np.uint8); cv2.polylines(hm, [np.round(P).astype(np.int32)], False, 1, 13); c0 = P.min(0).astype(int) - 40; c1 = P.max(0).astype(int) + 40
    sl2 = (slice(max(0, c0[1]), c1[1]), slice(max(0, c0[0]), c1[0])); pn_clean = p_none.copy(); cc_ = np.clip(p_none[sl2], 0, 255).astype(np.uint8)
    pn_clean[sl2] = cv2.inpaint(cc_, hm[sl2], 6, cv2.INPAINT_TELEA).astype(np.float32) + (p_none[sl2] - cc_); dn_clean = along(pn_clean, P) - along(obs, P)
    def ss_cov(px):
        if px is None: return float("nan"), -1
        best = (0.0, -1)
        for i, q in enumerate(px):
            q = np.asarray(q, float); Q = np.concatenate([np.linspace(q[k], q[k + 1], 8) for k in range(len(q) - 1)])
            if np.min(np.linalg.norm(Q - P.mean(0), axis=1)) > 150: continue
            cv_ = float((np.min(np.linalg.norm(P[:, None] - Q[None], axis=-1), 1) <= 3).mean()); best = max(best, (cv_, i))
        return best
    c = P.mean(0); x0 = int(np.clip(c[0] - 60, 0, DA.W - 120)); y0 = int(np.clip(c[1] - 45, 0, obs.shape[0] - 90)); sl = (slice(y0, y0 + 90), slice(x0, x0 + 120))
    ov = bgr(zoom(u8(obs[sl]), 4)).copy(); q = np.round((P - [x0, y0]) * 4 + 2).astype(np.int32); cv2.polylines(ov, [q], False, (255, 0, 255), 1, cv2.LINE_AA)
    pans = [label(bgr(zoom(u8(obs[sl]), 4)), ["RAW f531 (nothing drawn)"]), label(ov, ["RAW + the feature (magenta)"])]
    r = dict(id=F["id"], status=F.get("status"), must_be_reproduced=must, darkening_vs_common_nolash_grey=round(dn, 2), darkening_vs_feature_removed_reference_grey=round(dn_clean, 2), models={})
    for nm, m in M.items():
        dm = along(m["pred"], P) - along(obs, P); frac = 1 - dm / dn if dn > 0 else float("nan")
        dno = along(m["own"], P) - along(obs, P); frac_own = 1 - dm / dno if dno > 0 else float("nan")
        gate = ("PASS" if frac >= 0.5 else "FAIL") if must else "candidate"
        frac_clean = 1 - dm / dn_clean if dn_clean > 0 else float("nan"); scv, sid = ss_cov(m["px"])
        gate = ("PASS" if (frac_clean >= 0.5 and scv >= 0.8) else "FAIL") if must else "candidate"
        r["models"][nm] = dict(left_unexplained_grey=round(dm, 2), reproduced_fraction=round(frac, 3), gate=gate, reproduced_vs_feature_removed_reference=round(frac_clean, 3),
                               single_strand_coverage=round(scv, 3), best_strand=int(sid), gate_old=("PASS" if frac >= 0.5 else "FAIL") if must else "candidate",
                               own_background_darkening_grey=round(dno, 2), reproduced_fraction_vs_own_background=round(frac_own, 3), lash_cover_along_feature=round(float(1 - along(m["T"], P)), 3))
        col = (0, 255, 0) if gate == "PASS" else ((0, 0, 255) if gate == "FAIL" else (0, 200, 255))
        pans += [label(bgr(zoom(u8(m["pred"][sl]), 4)), [f"{nm} render ({m['n']} strands)", f"{gate if must else 'cand.'}: {frac_clean * 100:.0f} % vs clean ref, 1-strand {scv * 100:.0f} % (old {frac * 100:.0f} %)"], col=col),
                 label(bgr(zoom(diff(obs[sl], m["pred"][sl]), 4)), [f"raw - {nm} (128 + 2x)"])]
    res.append(r)
    rows.append(label(hstack_pad(pans), [f"SANITY {F['id']} ({F.get('status')}): darkening {dn:.1f} grey vs the common no-lash fit; crop x {x0} y {y0} 120 x 90 px, x4 nearest; "
                                         + " | ".join(f"{nm} {r['models'][nm]['gate']} {r['models'][nm]['reproduced_fraction'] * 100:.0f} %" for nm in M)], col=(255, 255, 255)))
head = ["SANITY GATE on the CURRENT models (Valentin's held-out features, LASH_MATCH/SANITY/sanity_features.json, never used in any fit): per feature RAW | RAW + feature | per model: render, raw - render",
        "GATE (strengthened 2026-12-25): PASS = >= 50 % of the darkening vs the common no-lash fit WITH THE FEATURE INPAINTED OUT AND >= 80 % of the feature within 3 px of ONE strand; old % in brackets. % = fraction of the feature's darkening (vs the common step-2c no-lash fit, along the curve +-1 px) the model reproduces; PASS >= 50 % for features Valentin CONFIRMED; 'own bg' = the same against the model's own background with its lashes removed",
        "models: " + "; ".join(f"{nm} = {m['path']}" for nm, m in M.items()) + ("" if ("fit6" in M or sys.argv[1:]) else "; fit6: no saved state yet (saves at the end of its run)")]
OUTN = os.environ.get("SANITY_OUT", "SANITY_gate_current")
cv2.imwrite(REV + OUTN + ".png", label(vstack_pad(rows), head))
json.dump(dict(features=res, reference="step2c/main/clump.npz p_none (common no-lash fit)", models={nm: m["path"] for nm, m in M.items()},
               obs_identity_check_max_abs_grey={nm: m["obs_check"] for nm, m in M.items()}), open(REV + OUTN + ".json", "w"), indent=1)
for r in res: print(r["id"], r["must_be_reproduced"], r["darkening_vs_common_nolash_grey"], {nm: (v["gate"], v["reproduced_fraction"], v["reproduced_fraction_vs_own_background"], v["lash_cover_along_feature"]) for nm, v in r["models"].items()})
print({nm: m["obs_check"] for nm, m in M.items()})
