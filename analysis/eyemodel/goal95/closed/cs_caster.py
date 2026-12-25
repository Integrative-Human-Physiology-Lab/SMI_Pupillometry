"""Caster file for the physics job (CPU): every strand as a 3D polyline in rig mm. usage: cs_caster.py TAG OUT"""
import os; os.environ["CL_CPU"] = "1"
import sys; TAG, OUTN = sys.argv[1:3]; sys.argv = sys.argv[:1]
from cs_eval import *
M = load_model(TAG); export_mm(M, "tmp_caster"); d = dict(np.load(OUT95 + "strands3d_tmp_caster.npz", allow_pickle=True)); os.remove(OUT95 + "strands3d_tmp_caster.npz")
out = dict(note="Closed-state strands of BN_070622 LEFT, closure C1, fitted with NO shadow term (tag %s). *_pts_eye_mm (S, 21, 3): eye frame (geom_bn, globe centre origin, mm), root first, at the CLOSED REFERENCE pose (frame 63000); "
  "upper strands move with the lid: X_t = R_t X + t_t (cl7 pose C1_closedM.npz: rx, rz deg, tx, ty mm about the globe centre); lower strands are camera-fixed. upper_pts_lidO_mm = upper strands in the open-lid frame O. *_width_sigma_mm (S, 20): Gaussian sigma of the profile per segment "
  "(a cylinder of diameter d has sigma ~ d/4 to d/3.5). *_absorb (S, 20): peak optical depth per segment (transmission = exp(-a)); segments with a < 0.05 are invisible (hidden root extensions): treat as non-casting or as unknown. *_dark (S): True = dark strand, False = strand brighter than its background (lit lash OR skin gap: do not cast shadows with them without checking). "
  "HEIGHTS ARE NOT MEASURED: upper ones follow the assumed prior (height_prior_test.json); lower ones have no prior and can be impossible (> 10 mm): do not cast shadows with lower_pts before fixing them." % TAG)
for nl, S in (("upper", M.up), ("lower", M.lo)):
    for k in ("pts_eye_mm", "width_sigma_mm", "absorb", "radiance"): out[f"{nl}_{k}"] = d[f"{nl}_{k}"].astype(np.float32)
    out[f"{nl}_dark"] = (S.lr.mean(1) < -4).cpu().numpy(); h = S.h.cpu().numpy(); out[f"{nl}_height_mm"] = h; print(nl, len(h), "dark", int(out[f"{nl}_dark"].sum()), "height root/mid/tip median", np.median(h, 0).round(2), "p10-90 tip", np.percentile(h[:, 2], [10, 90]).round(2))
out["upper_pts_lidO_mm"] = d["upper_pts_lidO_mm"].astype(np.float32); np.savez_compressed(OUT95 + OUTN, **out); print("saved", OUT95 + OUTN)
