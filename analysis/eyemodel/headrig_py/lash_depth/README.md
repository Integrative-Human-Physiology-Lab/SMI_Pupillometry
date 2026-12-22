# LASH_MATCH/depth: 3D eyelash depth for BN_070622, left eye, L Scratch (CPU only)

Code: `code/` (also in the repo under `analysis/eyemodel/headrig_py/lash_depth/`). Run it with the repo `.venv`:
`lash_depth.py A B C D E S`, then `lash_depth_report.py`.

## Result in one paragraph

Defocus says the upper lashes are long and point mostly toward the camera. The median detected lash is **6.5 mm** long
in 3D (IQR 4.8-7.8 mm, v2). It reaches 5.5 mm forward of its root on the lash line. Nasal lashes reach furthest (6.4 mm)
and temporal lashes least (4.1 mm). The old seeded lashes, which came out about 1 mm long, were far too short.
Most of the uncertainty is systematic and comes from the focus distance. Each mm of focus shifts the lash depths by about
2.5-3 mm (see "Sensitivity" below).

The parallax cue, as specified (rigid lid rotation measured from the border), is **contradicted by the data**. During the
slow reopening frames the whole lash complex moves as one image translation, to within about 1 px. This happens at every
defocus depth, in 4 blinks (8 frame pairs). So the blink motion carries almost no depth information, and it cannot confirm
the defocus depths. It cannot refute them either, because the fitted lid rotation is close to 0.

The third cue, the GUI shadow pairs, has no file yet. `stage_E` will use it when it appears.

## v2 (2026-12-22 follow-up)

The v1 outputs are kept as `*_v1`.

- **Lengths over 18 mm in v1** (18 of 163, up to 29 mm). The tips were not chained across crossing lashes: the maximum
  image turn was under 40 deg on all of them except one. The depth grid did not run off either: the minimum depth was 60 mm
  against a grid edge of 50. The cause was the per-point depth **zig-zagging along the view ray**. On those lashes the sum
  of |d lam| was about 3x the net depth change, and v1's 3D arc length counted every zig-zag.
  - v2 models the depth along the rays as a **smooth** function of projected arc length. It is a weighted polynomial of
    degree 2 (1 when there are fewer than 8 points). Length, take-off and curl are taken from that curve (`lash_smooth.py`).
  - Per-lash `length_sd_mm` comes from Monte Carlo: the fit-residual noise per point, plus the calibration spread as a
    common scaling of the forward offsets. Its median is 3.0 mm.
  - Lengths over 14 mm are flagged `length_implausible` and capped. Three remain (14.1, 14.9 and 18.2 mm, all nasal,
    sd 5-6 mm); the job export cuts their polylines at 14 mm.
  - The new distribution is in the table below and in `BN_lash_stats_v2.png`.
- **Width.** The v1 README said 6 px (about 0.085 mm). That came from an early f1096 sample with a looser filter. Over all
  2992 good points the dip area is **4.3 px median (IQR 2.8-6.1)**, about 0.058 mm at the lash depth. The job export gives
  0.056 mm at the root and 0.055 mm at the tip.
  - The area equals the width only for an opaque hair. In general it measures width x (1 - NIR transmission).
  - Anatomical lash diameters are 0.08-0.12 mm, which implies either about 30-50 % NIR transmission or a sample dominated
    by the thinner distal parts.
  - The two cannot be separated here, so `transmit` stays 0 with the opaque-equivalent width.
- **Curl.** There is one arc per lash, fitted in the **sagittal plane** (forward, up) to the smoothed lash beyond its first
  0.5 mm (`arc_curl_deg`, `arc_curv_deg_per_mm`, `arc_curl_sd_deg`).
  - A free 3D circle was tried first and is ill-posed: the lashes run almost along the view rays, so the best-fit plane is
    undefined and the circle fitted the in-image wiggles.
  - Result: the curl is **not resolved**. The median is about 0 (temporal -10, central +8, nasal +3 deg), the IQR is about
    +-15-20 deg, and the per-lash Monte Carlo sd is about 13 deg.
  - The image constrains only about 0.5 mm of upward travel against 5 mm forward. For the Unity population, use the
    anatomical upward curl as the prior, with this measurement as an upper bound on how strong it can be.

## Files

| file | content |
|---|---|
| `BN_lashes_3d.json` | Per reference frame (1096, 1253, 795, 1564, 200, 480, 305, 313, 531), per lash: picture px, the rig-frame 3D polyline (root = anterior-margin point A, then the detected points), and per point `lam_defocus` with `sd_defocus_random` and `sd_defocus_systematic`, the parallax depth (fitted and border rotation) with its sd, and `lam_combined`/`sd_combined`. Also the blur sigma, the width and the profile-ok flag. |
| `BN_lashes_3d_for_job.json` | **Input for `lash3d_to_job.py`** (checked: it reads all 192 rooted lashes, in the rig space, root first, none reversed). Each lash also has `frame`, `width_mm`, `width_tip`, `transmit` 0 and `sd_along_ray_mm`. |
| `BN_lash_stats_v2.png` | Length (v2 vs v1), sagittal curl and take-off distributions per segment. |
| `BN_lash_segment_stats.json` | ABC priors per temporal / central / nasal segment: length, take-off, tip angle, curl, curl per mm, yaw, forward reach, up reach and density. Each has the median, quartiles, deciles and all values. |
| `BN_lashes_depth_on_frame.png` | Real f1096 and f1253 with the lashes coloured by recovered forward distance from the root. |
| `BN_lashes_side_view.png` | f1096 lashes over the globe, cornea, lid border and lash line, sagittal and front views, **true scale**. Thin lines are +-1 sd along the ray. |
| `BN_lashes_job_camera_overlay.png`, `job_camera_overlay_test.json` | The exported 3D lashes projected with the **lash job's render camera** onto the real f305 / f313 / f531. They land on the strands (reprojection median 0.03 px). |
| `BN_cue_agreement_parallax.png` | The parallax test (see below). |
| `BN_defocus_calibration.png`, `calibration.json` | Measured blur, the thin-lens curve and the calibration draws. |
| `focus_evidence.json`, `focus_sensitivity.json` | Marginal likelihood of the focus distance, and the statistics at focus 70 vs 71 mm. |
| `shadow_pairs_depth.json` | GUI lash-to-shadow pairs (status "no file yet"). |

## Geometry

- The camera is the **lash job's render camera** from `UNITY_RENDERS/lash3d/BN/margin_fix/raster/frames.json`. The job aims
  at the first frame's pupil blob. That camera is 0.4 deg (about 30 px) off my first convention, so everything was rerun with it.
- The camera sits 69.15 mm from the corneal apex (goggleShiftMm 3) and f = 4764 px.
- Rig frame: the globe centre is the origin, +y is up, and -z points to the camera. For this left eye, nasal is -x.
- Globe: sclera sphere r 12 united with a cornea sphere r 7.89 at z -5.96, as in `LidMarginStrip.cs`.
- Measured lid border: it agrees with the job's strip border to within 0.3 px (2-3 px at f531).
- Root: the lash line A = border back-projected onto the globe + 1.36 mm along the outward normal. A lash's root depth is
  the point on its first pixel's ray that is closest to A. A lash counts as rooted when its first pixel is within 45 px of
  the projected lash line.
- Lashes per frame: ridges as in `strands3.py` v8 (log image, Sato sigma 1-8). Each junction-free piece is walked end to
  end and chained from the lash line (gap 20 px or less, turn 45 deg or less). Pieces running along the border are dropped.

## Cue 1: defocus (thin lens, calibrated, not tuned)

1. **Blur per lash point.** Take the cross-section on the linear grey image (5 rows along the lash). Fit
   B0 + B1 u - a exp(-u^2/2s^2) to it.
   - The dip's **area** a s sqrt(2 pi)/B is unchanged by blur. For an opaque hair it is the projected width. The measured
     median is 4.3 px, about 0.058 mm: the opaque-equivalent width (see v2 above).
   - The second moment gives s^2 = sigma0^2 + w^2/12 + (c/4)^2. Here c is the blur-disc diameter, and a uniform disc has
     sigma = c/4.
2. **Thin lens.** c = D f_px |z - s| / (z s), with z the axial distance, s the focus and D the aperture diameter.
3. **Calibration.**
   - Focus s = 70 mm (rig) +- 1 mm.
   - In-focus floor sigma0 = 1.7 px (range 1.3-2.3). This is the lower envelope of eye features and skin sparkles.
   - Aperture D from the **pupil-edge blur at the virtual pupil depth**. Pupil-edge sigma has a median of 3.59 px over 476
     rays in 9 frames (IQR 2.5-4.9). The virtual pupil sits 73.03 mm from the camera: the real pupil is 4.48 mm behind the
     apex, and paraxial refraction (cornea R 7.89, n 1.3375) puts its image 3.91 mm behind the apex.
   - Result: **D = 4.49 mm** (about f/2.7 for a 12 mm M12 lens). Using the pupil-edge lower quartile instead gives 2.5 mm.
4. **Which side of focus.** The lashes are 1.7x blurrier than the pupil edge (median 6.1 vs 3.6 px). Skin sparkles at the
   same image height are at about 2.5 px. Lashes cannot lie behind the lid skin, and the lid / skin near the roots is close
   to the focus. So the blur puts the lashes in front of the focal plane. The forward-backward pass handles the two-branch
   ambiguity explicitly: both branches are in the likelihood, and the root anchor decides.
5. **Depth along each ray.** The forward-backward pass runs over a 0.1 mm depth grid with these inputs:
   - the emission is the Gaussian defocus likelihood in sigma^2;
   - the first point has the prior N(root depth, 0.3 mm + 0.02 mm per px of root gap);
   - the step prior has sd = 5 x the lateral step, which allows lashes that point almost at the camera;
   - the back limit is the anterior-margin sphere + 0.5 mm.
6. **Errors.** The random error is the posterior sd, about 0.25 mm. The systematic error is the spread over 24 calibration
   draws of focus, sigma0, pupil-edge sigma (IQR) and virtual pupil depth (+-0.5 mm). It is **2-3.5 mm at the tips**.

**Sensitivity.** The marginal likelihood of the focus over all rooted lashes peaks at **71 mm**, at every sigma0. The
values from 72 mm upward are invalid because D diverges as s approaches the pupil depth. At focus 71 the numbers become:

| statistic | focus 70 mm | focus 71 mm |
|---|---|---|
| length (median), v2 | 6.5 mm | 4.2 mm (IQR 3.1-5.6) |
| forward reach (median), v2 | 5.5 mm | 2.9 mm (IQR 2.0-4.4) |

Lashes are long and forward in both cases. Their absolute scale is only as good as the focus distance.

## Cue 2: parallax during blinks (tested; not identifiable on these frames)

**Model.** The lid moves rigidly: it rotates about the globe's horizontal axis by the border's rotation dtheta (measured
by back-projecting the border onto the globe), plus an in-plane translation. That translation is fixed by the motion of
the lash-line row at its known depth.

**Measurement.** Take each lash point's motion relative to the lash line, using 25 px patches and sub-pixel NCC (0.75 or
better). Do this between the reference frame and the slow reopening frames: 1096 to 1094/1093, 1253 to 1251/1250, 795 to
791/790 and 1564 to 1560/1559. The border rotation over these pairs is -0.5 to -2.5 deg.

**Result.** `BN_cue_agreement_parallax.png` shows the binned differential motion. It is 0 +- 1 px at every defocus depth
from 0 to 7 mm, in all 8 pairs:
- correlation with defocus depth: -0.22 to +0.08;
- rigid rotation by the border angle, with the defocus depths, predicts +5 to +24 px at 4-7 mm. **Rejected.**
- pure translation predicts +2 to +4 px, from the magnification difference;
- the best-fit lid rotation is **+0.02 to +0.54 deg**: small, and opposite in sign to the border.

In the full-frame red/cyan check of 1096 vs 1093 (`_scratch/flicker_1093_1092.png`), a single shift of (9, 27) px aligns
every lash from root to tip.

**Interpretation.** In the late, slow opening the upper lid with its lashes **translates**. The border's apparent rotation
of up to 2.5 deg is the posterior margin sliding over the corneal bulge, not a rotation of the lash-bearing tissue.
A translation moves points at all depths alike, so the parallax depth is ill-conditioned. Its sd is many mm and carries
almost no weight in `lam_combined`.

The data are equally consistent with "lashes in the image plane and the lid rotating with the border". That reading is
excluded by the blur (lashes twice as blurred as co-located skin) and by anatomy (8-12 mm lashes that project to only
2-3 mm). The fast frames (lid moving 60-120 px per frame: 1092, 1249, 789, 1558) have tens of px of vertical motion blur,
so they cannot be used.

## Cue 3: root on the lash line

This is the anchor prior above. Rooted lashes: 192 over the 9 frames.

## ABC priors (`BN_lash_segment_stats.json`, focus 70)

Angles are sagittal: 0 = straight up in the frontal plane, 90 = straight at the camera. In v2 the curl is the sagittal
arc fit, and **+ means the lash turns UPWARD** (in v1 a negative curl meant upward). Lengths are at focus 70 mm.

| segment | n | length mm, v2 median (IQR) [v1] | over 14 mm | forward reach mm | take-off deg | sagittal curl deg, median (IQR) | yaw deg (+ nasal) | density per mm (lower bound) |
|---|---|---|---|---|---|---|---|---|
| temporal | 11 | 5.8 (4.6-6.4) [7.2] | 0 | 4.1 | 85 | -10 (-15..+4), n 6 | +13 | 0.35 |
| central | 82 | 5.9 (4.7-6.9) [7.0] | 0 | 5.1 | 91 | +8 (-13..+30), n 69 | 0 | 1.5 |
| nasal | 70 | 7.4 (5.7-8.7) [9.6] | 3 | 6.4 | 91 | +3 (-14..+15), n 55 | -12 | 1.2 |
| all | 163 | 6.5 (4.8-7.8) [8.2] | 3 | 5.5 | 91 | +5 (-15..+23), n 130 | -7 | |

The **n** counts detections over 9 frames, so the same lashes recur.

## Open problems

1. **The focus distance dominates the absolute depth.** It is 70 (rig) or 71 (evidence), and 1 mm of focus changes the
   lengths by 2 mm. A checkerboard or known-depth target at the goggle focus would fix this.
2. **The take-off and curl are weak.**
   - Lash bases are crowded, which inflates the blur near the root, so the depth jumps forward within the first 0.5 mm.
   - The per-point depth is noisy (sd 0.25 mm random), so the curl is noisy.
   - The upward curl of real lashes is mostly hidden, because the image constrains only the projected 1.5-2 mm.
3. **Detection.**
   - Recall is low: 16-26 lashes per frame against an anatomical 90-160.
   - Detection is biased toward sharp lash parts. The blurred tips are lost, so the lengths are lower bounds.
   - Some chains jump across crossing lashes (nasal, f313).
   - The hanging nasal lashes below the border are taken as lashes. They might be shadows.
4. **Parallax** needs a phase where the lid tissue really rotates, without motion blur (a higher frame rate or a shorter
   exposure). Otherwise only the shadow pairs give an independent depth.
5. **Width.** The opaque-hair assumption is used, so `transmit` is 0. If the lashes transmit NIR, the widths are
   underestimates.
