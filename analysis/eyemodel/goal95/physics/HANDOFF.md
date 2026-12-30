# goal95/physics - handoff

Code: repo analysis/eyemodel/goal95_physics (branch integrated-analysis, local commits). Status per part:

| Part | Status |
|---|---|
| Lid contact line (f531) | usable at f531; tracker ~26 px high at wide-open lids in at least one held-out frame |
| Refracted pupil / iris | usable (explains the 25 px) |
| Lid shadow of the solved broad light | NOT validated on single frames: worse than no lid shadow in 23 of 24 held-out frames |
| Lash shadows, any light | NOT validated; keep off. Preregistered whole-shading test 2026-12-25: FAIL (p 0.90), see PREREG_light_direction.md, dir_real.json |
| PatchShadowLoss | runs, gradients reach P, w, rho; held-out correlation of ens2_s2 lashes 0.057; NOT validated, keep off |
| Background that cannot hold a lash | runs; does not remove contour-huggers (see below) |

## Use
    from px_module import PhysLayer, Background
    torch.set_grad_enabled(True)          # importing our helpers can leave gradients off
    lay = PhysLayer.f531()                # lay.role (0 lid 1 sclera 2 iris 3 pupil), lay.logE
    bg = Background(lay, x0, y0, w, h)    # picture px = raw x - 235; add bg.penalty() to the loss
The lid shadow is OFF by default: Background(..., lid_shadow=True) turns it on.
PhysLayer(pose, xs, ys, pupil): pupil is (centre, radius) in mm on the iris plane; convert px circles with px_targets.pupmm.

## Contour-huggers and pupil/iris strands (hugger_test.json), share still wanted by the picture
plain -> edges -> physics: huggers 36 / 36 / 36 %, pupil-iris strands 43 / 20 / 20 %, the rest 62 / 59 / 61 %.
The gain comes from the correct edges, not from the lid shadow.

## Unity (not opened)
unity/*.json + unity/TOGGLES.json, loader = MC2Export "lashes" format. Lash heights in these files are a prior, not a result: label them so.

## Data for others
closing_3d_sets.json, closing_3d_sets_unweighted.json, light_tally.json, streaks_f531.json, streak_items_for_raters.json, full_synth.json, FRAMES_DECLARED.json

## Lid-riding shading layer (px_ride.py, px_ride_fit.py; rules PREREG_lid_riding_shading.md)
Status: usable for BN_070622 LEFT, lid 30 px or more above the pupil top. No lash or light in it: measured shading only.
    import px_ride_fit as F; Z, st = F.load(); fit = np.load(F.DAT + "ride_fit.npz"); b = fit["B"][fit["fold"][t]]      # t = held-out stretch
    S = F.smap(Z, k, b)                          # log light at sample k minus the same eye with the reference (wide open) lid
    im2 = F.correct(im, S, pupil_grey_level)
Use it for the INTENSITY outline. Do not apply it to the gradient outline (no gain, slight harm).
Only the part of the shading that changes with the lid is known; a constant shadow stays in the eye texture.
Results: ride_test1.json, ride_test2.json, ride_test3.json, ride_methods_agree_exploratory.json, REVIEW/14a_lid_riding_shading_edge.png

## Fine shadow map, pipeline check, second person (2026-12-25)
Rules and results: PREREG_ride_pipeline_and_replication.md, PREREG_fine_shadow_map.md. Code px_ride2/pipe/count.py, px_fine*.py.
- The batch pipeline lets escaped intensity points through at low lid gap (ride_pipe.json).
- Open-lid fine shadow map is real (data/fine_halves.npz "rigid_real"; grid GX, GD in px_fine_test.py). Closing-lid map provisional.
- Visible lashes do not explain either map (fine_lash_real.json, fine_lash_anchor.json).
- shadow_only/INVALID_eye_texture_not_registered: do not use. local_contrast/: usable, eye texture not removed.
- Disclosure: the head of LID_COVARIATE/near_lid_exclusion.txt (onset statistics) was printed by mistake; used nowhere.

## PARKED 2026-12-25 at Valentin's request (focus on 3D reconstruction)
- PIPELINE_NOTE.md for Valentin and Barry: not written. Numbers ready in ride_pipe.json, ride_low_lid_counts.json, ride_test2*.json; BN_070622 L: escapes common below 60 px (0.9 mm), present to 80 px (1.2 mm), 4 % at 80-120 px; gradient small throughout. No onset statistics belong in it.
- Which casters the OPEN map needs (lash parts above the picture, lid edge, other LED): not started. Map ready: data/fine_halves.npz "rigid_real". Whether the clump may be carried to the open lid: not tested.
- Video work: stopped. local_contrast/ is the last valid output; shadow_only/INVALID_* is not usable.
Still active: 3D clump shadow on the CLOSING lid, PREREG_clump_shadow.md, px_clump.py (power, then only if >= 70 % the real map).

## Clump shadow test: PARKED (2026-12-25)
Input heights withdrawn; test stopped before any real score. Arc A alone is not detectable at 2-8 % (arcA_power.json, px_arcA.py). Resume when the clump is linked across lid positions; compare frame by frame (px_arcA.py), not through the one-law map (px_clump.py).
Per-frame lid height for others (picture px = raw x - 235; lid row at picture x = 0, 4, ..., 1448; `g` = frame):
- data/ride_prep.npz: `g`, `lid` (915 x 363) = true lid line, lid open, frames 18384-61956; `gap` = lid gap.
- data/fine_prep_close.npz: `g`, `C` (columns 1 and 4 = lid shift x, y in px against frame 50009), 163 closing frames. Its `lid` is a line just BELOW the lash tips, not the lid margin.
