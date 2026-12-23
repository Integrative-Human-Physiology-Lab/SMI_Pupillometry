# LASH_MATCH/light_model: what casts BN's "lash shadows"? Four hypotheses tested, plus the rig LED refit (2026-12-23)

BN_070622 LEFT. All image coordinates are FULL-FRAME px (picture x = full x - 235). Lights use the geom_bn / bundle convention:
az + nasal, el + up, about the globe centre in the goggle frame. Code: `code/` (repo .venv, CPU only, at most 3 of my processes;
no GPU used). Everything in fullrec, cotracker, T7, T8, the shared rig (geom_bn, lash_multiframe_geom.json), Unity and
UNITY_VIEW2 was read only. The raw video was decoded once, sequentially, read-only.

## The question

The pin-motion bundle (BA) light (az -1..-9, el +8..+14) predicts held-out lash shadows best. But:
- the cornea shows no reflection in that direction (T7, T8);
- scleral shading points 26 deg nasal (T8 Karaoglu);
- there is no glint from it in any subject.

## Verdict

1. **The BA "light" is not a physical source.**
   - **H2 is rejected by the penumbra test.** The measurable streaks do not get wider as the caster-receiver distance grows. A
     source large enough to hide from the cornea (alpha >= 25 deg) would smear them over 90-260 px; measured widths are 2-19 px.
   - **A compact source at that direction is excluded by the cornea.** The streaks are deep (median 27 % in linear light), so such
     a source would supply >= ~10-30 % of the sclera irradiance there. Its glint would then be roughly 10-25 x the sclera radiance
     (T8's 94 f estimate) and saturated, but there is none.
   - **So no single source, compact or extended, explains the shadows and the cornea together.**
2. **H1 (the real rig LEDs) is rejected as the caster.** The refitted LEDs sit at eye level, ~45 deg to each side. They can produce
   only 25 % of the held-out shadow tracks, the nasal LED only; the temporal LED produces 0 %. On those tracks they do no better
   than the trivial predictors.
   - **The LEDs do explain the glints** (1.8 px held-out) and the nasal-bright scleral shading (Karaoglu's +26 deg nasal light).
3. **H4 (biased geometry) is rejected.** The proposed rig changes the steady eye translation by a median of 0.75 mm. Refitting the
   light moves it by only 1 deg (-9.0/+13.9 -> -9.5/+12.9), and the fair test does not change (5.63 vs 5.62 px).
   - Even with the caster depth freed to +-10 mm, the LEDs reach only 42-44 % of the tracks.
4. **H3 is the only hypothesis that is not contradicted, but it is not proven.**
   - **Specular reflection is rejected** (29 % coverage, 6.7 px).
   - **Direct view fits the motion as well as the BA light.** Model: the "shadow" is a lid-borne point about 5 mm in front of the
     sclera (a defocused lash seen directly). With one depth per track it predicts the held-out motion as well as the BA light:
     5.36 vs 5.62 px median, 5.7 vs 5.4 on moving shadows.
     - Motion alone therefore cannot tell a cast shadow from a lid-borne point floating in front of the sclera.
     - A light near the camera direction, ~10 deg up and >= 150 mm away, is the cast-shadow geometry that mimics that parallax.
       That is why the BA lands there, and why its distance is flat from 150 mm out (fullrec distance step).
   - **Against direct view:**
     - the implied 3D points sit at a median of 0.9 mm above eye level, 21 % of them below it, while the lash model's strands are
       100 % above (median 4 mm);
     - by eye, the steady-frame streaks under the border are soft grey bands, not the sharp dark lines of the lashes hanging just
       above them (FAIR_TEST pictures).
   - So I cannot claim they are lashes seen directly. What I can claim is that the fair test does not identify a light.

**Bottom line**
- The BA direction is an **effective kinematic direction**, not a lamp.
- The fair held-out number (5.0-5.6 px) measures how well "a lid-borne thing at about 5 mm parallax" predicts the motion. It does
  not show that a light sits at az -9, el +14.
- **Physical status of the streaks:** soft, deep and sharp-edged, with no visible source. It is still open. Candidates are listed
  under 'What would settle it'.
- The coordinator's note (distance >= 150 mm, "consistent with a room or extended source through the goggle opening") is answered
  by the penumbra test (H2 rejected). Also, the opening is covered by the hot mirror, which REFLECTS IR, so near-IR room light does
  not reach the eye from straight ahead.

## Table (frozen fair point set: 2185 held-out point-frames, 454 shadow tracks; anchored at the steady frame only)

Columns:
- **coverage:** the share of the frozen point-frames the hypothesis can anchor, within 15 px.
- **median / P90:** px on its covered points.
- **moving:** the median on points that move >= 15 px.
- **baselines same pts:** globe-fixed / lid-rigid on exactly those points.
- **BA same pts:** BA fit-set light vs this hypothesis on the shared points.

| hypothesis | coverage | median / P90 | moving >= 15 px | baselines same pts (globe / lid) | BA vs this, same pts | corneal | shading | penumbra | distance profile (fr_distance) |
|---|---|---|---|---|---|---|---|---|---|
| **BA fit-set light** -9.0/+13.9/200 mm (LOO light for the L Scratch reopenings) | 98 % | **5.62 / 18.1** | 5.39 | 7.90 / 7.60 | - | **FAIL**: no glint; a compact source supplying >= 10 % of the irradiance would saturate | **FAIL**: predicts a bright temporal sclera (T8) | OK if compact (alpha <= ~1-4 deg) | best 170-250 mm, < 130 mm worse |
| BA clip light -1.0/+8.5/150 [fitted on L Scratch, leaks on 45 % of the points] | 100 % | 5.01 / 20.0 | 4.89 | 7.76 / 7.57 | 5.62 / 5.05 | FAIL | FAIL | as BA | - |
| BA train-only (fullrec, -5.6/+11.0/103) | 100 % | 6.34 / 18.2 | 6.04 | 7.76 / 7.57 | 5.62 / 6.38 | FAIL | FAIL | as BA | - |
| **H1** refit LEDs, either (proposed rig) | **25 %** | 5.63 / 16.7 | 6.34 | **5.02 / 5.32** | 6.26 / 5.63 | **OK** (they ARE the glints, 1.8 px held-out) | **OK** (nasal LED, the Karaoglu side) | not tested (n/a at 25 %) | LEDs at 33-88 mm: inside the disfavoured < 130 mm range |
| H1 refit temporal LED alone | 0 % | - | - | - | - | OK | - | - | - |
| H1 shared-rig LEDs (old) | 1 % | 6.0 / 11.9 | 6.4 | 2.0 / 4.5 | 5.12 / 6.02 | glints 51 px off | - | - | - |
| H1 + H4 lash depth free +-10 mm, LEDs at r 35 / 60 / 120 / 300 mm | 39 / 42 / 43 / 44 % | 6.3 / 5.3 / 5.2 / 5.3 | 6.3 / 5.3 / 5.1 / 5.2 | 5.8-6.1 / 5.6-6.0 | - | OK | OK | - | - |
| **H2** disc alpha 10 deg on the BA direction | 97 % | 5.56 / 21.6 | 5.35 | 8.06 / 7.66 | 5.62 / 5.56 | OK only if dim | FAIL | **FAIL**: predicts 9-27 px extra width per streak, no trend seen | - |
| H2 disc alpha 25 deg on the BA direction | 70 % | 6.09 / 18.9 | 6.09 | 7.02 / 6.59 | **4.50 / 6.14** | OK | FAIL | **FAIL**: predicts 90-260 px wide shadows | - |
| H2 disc alpha 25 deg on the goggle axis (0, 0) | 40 % | 6.53 / 22.0 | 6.9 | 6.35 / 6.46 | 4.74 / 6.53 | OK | - | FAIL | - |
| H2 disc alpha 40 deg, upper field (0, +25) | 52 % | 6.12 / 18.7 | 6.08 | 6.18 / 5.98 | 4.55 / 6.12 | OK | - | FAIL | - |
| **H3** specular reflection of lashes in the scleral tear film | 29 % | 6.68 / 20.6 | 7.88 | 5.73 / 5.87 | 5.61 / 6.68 | OK | OK | n/a | n/a |
| **H3** direct view, depth from neighbouring tracks (leave-track-out; transductive) | 100 % | **5.36 / 21.3** | 5.69 | 7.78 / 7.57 | 5.62 / ~5.36 | **OK** (no source needed) | **OK** (shading by the LEDs) | OK (no penumbra expected) | n/a (mimics a far light near the camera direction) |
| H3 direct view, depth from a TRAIN prior by x bin (only 143 train tracks) | 100 % | 13.2 / 31.5 | 13.9 | 7.76 / 7.57 | 5.62 / 13.77 | OK | OK | OK | - |
| **H4** BA refit with the corrected eye pose (proposed rig), LOO | 98 % | 5.63 / 17.9 | 5.28 | 7.92 / 7.60 | 5.62 / 5.63 | FAIL (light still -9.5/+12.9) | FAIL | as BA | - |
| capacity (FIT on own frames, not prediction): BA light, best caster + depth | 100 % | 4.69 / 12.7 | 4.60 | | | | | | |
| capacity: direct view, best single depth | 100 % | 4.97 / 20.9 | 5.35 | | | | | | |

Reading notes:
- **Low-coverage rows win against the BA only on points that hardly move.** Example: H2 alpha 25 has the BA at 4.50 px vs itself at
  6.14 px on the same points. The baselines are 5-6 px on those points. Coverage is the discriminating number there.
- **"Transductive":** H3 leave-track-out takes each track's depth from the oracle depths of OTHER held-out tracks within 80 px in the
  same reopening. It uses their motion, never the track's own non-steady frames. The train-prior variant is clean but starved:
  only 143 train shadow tracks, and empty x bins.

## Rig LED refit (`code/glint_collect.py`, `code/led_refit.py`, `PROPOSED_RIG_LEDS.json`, `led_refit.json`, `GLINTS_HELDOUT.png`)

**Data**
- 2568 frames over the whole recording: every 12th frame with a v6 limbus and no blink, both glints found.
- Split by alternate 5-minute blocks: 1222 train, 1346 held-out.

**Model**
- Current geom_bn camera aim, unchanged.
- Cornea: sphere r 7.89 mm, centre 5.96 mm in front of the globe centre.
- **Exact specular glint:** the point whose normal bisects the directions to the camera and to the LED. This replaces fullrec/pose's
  distant-source rule (glint = cornea centre).
- Per-frame eye pose: gaze (2) + T x/y (2).

**No circularity**
- **Criterion = the test itself.** In each frame the pose is solved from the limbus centre + ONE glint (4 equations, 4 unknowns),
  and the OTHER glint is predicted, in both directions. A glint never enters its own pose.
- **Frame convention.** The goggle frame is defined by gaze 0 at the L Scratch reference (raw 48685 = clip f530); T is solved there
  from the limbus. Without this anchor, a common rotation of both LEDs is absorbed by a common gaze offset.
- **Why the first attempt failed** (`_scratch/led_refit_joint_v0.json`). A joint fit with every pose free ran the LEDs to 17 mm
  (inside the eye cup), while its held-out error got worse.

**Result** (held-out frames; "from the other glint" = from the limbus + the other glint)

| LEDs | temporal az / el / r | nasal az / el / r | nasal from the other glint | temporal from the other glint | glints at the reference (gaze 0) |
|---|---|---|---|---|---|
| shared rig (old aim) | -47.1 / -6.5 / 33 mm | +44.9 / -1.5 / 33 mm | 51.5 px (P90 54.7) | 50.8 px (P90 54.3) | 18 / 45 px |
| **proposed** | **-44.9 / -4.1 / 33 mm** | **+45.2 / +1.1 / 88 mm** | **1.84 px (P90 3.8)** | **1.77 px (P90 3.6)** | 0.9 / 1.2 px |

- **Distance is not identified by the glints.**
  - With both LEDs at a common r from 25 to 300 mm, the directions refit and the held-out error stays at 2.1-2.3 px.
  - The gaze range in this recording is small: the glint-limbus offset spans about 22 px.
  - What IS fixed is the direction seen from the cornea: the LEDs sit at eye level (el -4..+2) and about +-45 deg.
  - The "inferred at eye level" statement in the goggle README is therefore now measured, within this frame convention.
- **Convention sensitivity:** moving the reference gaze by +-2 deg moves the LED azimuths and elevations by about 1-2.5 deg (and
  the nasal distance a lot). The held-out error is unchanged, 1.7-1.8 px.
- **The reference eye translation is (0.46, -0.56) mm, not 0.** fullrec/pose assumes 0 at f530. That ~0.7 mm offset is the
  "old aim ~30 px" in eye-position terms.
- **Status: PROPOSED only.** geom_bn, the shared rig JSON, Unity and UNITY_VIEW2 were not modified.

**By eye** (`GLINTS_HELDOUT.png`, 4 held-out frames spread over the hour): the proposed predictions (cyan) sit on the observed
glints (green). The old rig (red) is about 30-50 px outside both glints, i.e. it predicts the glints too far apart, as T8 found.

## H2: penumbra vs caster-receiver distance (`code/penumbra.py`, `penumbra.json`, `PENUMBRA.png`)

**Method**
- For each shadow track of 30 accepted reopenings, take the steady frame, which has no motion blur.
- Caster and depth come from the BA anchor; d = caster-to-receiver distance (median 12 mm, p10-p90 6.5-15).
- Spread coefficient g = |J^T n|: J is the image motion of the shadow per radian of light direction, n is the across-streak
  direction from the structure tensor. g is 430-1210 px/rad.
- A disc source of radius alpha adds a width of sigma = alpha g / 2.
- Measured: a Gaussian dip fitted across the streak in linear light, averaged over +-5 px along the streak.

**Result:** 65 of 468 streaks were measurable (SNR > 4, coherent orientation).
- Width does not depend on g: Spearman 0.04.
- Robust fit: alpha 0.49 deg. The per-streak upper bound on alpha is 1.3 deg (median) and 4.0 deg (p95). Every streak lies below
  the alpha 5 deg curve.
- Streak contrast is median 0.43 in this subset and 0.27 over 124 streaks with SNR > 2.

**By eye** (crops in `PENUMBRA.png`):
- some "good" streaks are clear dark diagonal structures (R27, R16);
- some are soft patches where the fit found a gradient (R50, LS784);
- the measurement is crude, and only 14 % of the tracks are measurable.

**Conclusion:** the measurable streaks need an effective source of alpha <= ~1-4 deg, nowhere near the >= 25 deg that would hide it
from the cornea.

## H3 details (`code/fair_lights.py`, `code/h3_direct.py`, `h3_direct.json`)

**Mirror model:** camera -> sclera sphere -> lash point, with the same anchor as the shadows. Covers 29 % at 6.7 px. Rejected.

**Direct view:** the lid-rigid baseline is the delta = 0 case of this model; delta is the depth in front of the sclera.
- The oracle depth per track is a median of 5 mm (p10-p90 0-11.6). 74 % of tracks want delta > 1 mm.
- 3D points for delta > 1 mm:
  - 0.9 mm above eye level (p10-p90 -0.7..+2.0); 21 % below eye level; 9 % >= 2 mm above;
  - 16 mm forward (12-22).
- The lash model (fullrec round 3) is 100 % above eye level, median 4 mm.
- Upper lashes at the canthi are near eye level, and the shadow tracks are lateral (temporal x 240-450, nasal 1250-1450 picture px),
  so this is not impossible. But by eye the streaks are soft, not lash-sharp.
- Not settled.

## H4 details (`code/h4_refit.py`, `h4.json`)

**Corrected eye translation of the fit set** (proposed LEDs, exact glints; limbus + glints, or glints at fullrec's gaze where v6 has
no limbus): change median 0.75 mm, max 5.3 mm (R44, R01, R32 are glints-only frames).

**Light refit** (fr_distance's own cost and fit set, imported): az -9.5, el +12.9, r 214 mm. LOO for the L Scratch reopenings
-9.4..-9.5 / +12.8..+12.9. Fair test 5.63 / 17.9 px, unchanged.

**Lash depth:** freeing the caster depth to +-10 mm lets the LEDs anchor 42-44 % of the tracks, at 5.2-5.3 px (baselines 5.8-6.1 on
those points). That is still under half, and it needs casters up to 10 mm off their lid-fit depth.

**The geometry is not what puts the light at az -9, el +13.**

## Pictures (all checked by eye)

| file | what it shows |
|---|---|
| `GLINTS_HELDOUT.png` | raw held-out frames; observed vs predicted glints, old vs proposed LEDs |
| `FAIR_TEST_R08.png`, `FAIR_TEST_LS784.png` | raw frames 12-13, 6-7 and 0 frames before steady: observed shadow tracks (green) vs BA (yellow x) vs direct-view lash (magenta) |
| `PENUMBRA.png` | width vs spread coefficient with alpha 0.5 / 1.2 / 5 / 25 deg curves; 8 raw crops of measured streaks |

**What the FAIR_TEST pictures show** (my reading):
- In the middle frames, both predictors follow the observed cloud.
- In the earliest frame of R08, the direct-view points sit above the observations, on the lid skin, while the BA points stay with
  them.
- The real steady-frame streaks under the lash line are soft vertical grey bands.

## What would settle it (not done here)

1. **Photograph the goggle interior in IR with the LEDs on.** Does anything sit about 10 deg above the camera, e.g. the post beside
   the lens, seen via the hot mirror? It would still have to be invisible to the cornea, which these data exclude for a compact
   source.
2. **Defocus test per streak.** A lash seen directly at 16 mm forward and a shadow on the sclera at about 10 mm have different
   defocus blur at the camera's focus (70 vs 71 mm, T5). With the per-session aperture from edge blur, the measured streak width
   separates H3-direct from a cast shadow.
3. **A blink with the camera-side region blocked, or an LED off,** in a new recording.

## Files

| path | what |
|---|---|
| `code/rig.py` | rig geometry; geom_bn imported read-only |
| `code/glint_collect.py` | glint and limbus collection over the recording |
| `code/led_refit.py` | LED refit; `led_refit_joint_v0.py` is the failed joint fit, kept for the record |
| `code/fair_lights.py` | H1 / H2 / H3 on the frozen set |
| `code/h3_direct.py` | direct-view follow-up |
| `code/h4_refit.py` | corrected-pose refit and free lash depth |
| `code/penumbra.py` | penumbra measurement |
| `code/figures.py` | the pictures |
| `PROPOSED_RIG_LEDS.json`, `led_refit.json`, `led_refit_poses.npz`, `glints.npz` | rig refit |
| `fair_lights.json`, `fair_lights_pred.pkl`, `h3_direct.json`, `h4.json`, `penumbra.json`, `penumbra.npz` | hypothesis results |
| `_scratch/` | logs, crops, rejected v0 fit |

Code is also committed locally (not pushed) to the SMI_Pupillometry repo, branch integrated-analysis, `analysis/eyemodel/light_model/`, commit 350f3e4.

## Defocus test: lashes seen directly out of focus, or cast shadows? (added 2026-12-23; `code/defocus.py`, `code/defocus_fig.py`, `defocus.json`, `DEFOCUS_PROFILES.png`)

Prompted by Valentin's own reading: "some of your shadows are just lashes out of focus above the lid". CPU only.

### 1. Blur kernel vs depth
**Model** (LASH_MATCH/depth calibration):
- thin lens c = D f_px |z - s| / (z s), and sigma^2 = sigma0^2 + w^2/12 + (c/4)^2;
- s = 70 mm (rig; 71 = the depth job's evidence peak), D = 4.49 mm from the pupil-edge blur at the virtual pupil depth,
  sigma0 = 1.7 px;
- opaque lash width w = 7.9 px. This is the median dip area of the lid-borne lash tracks here; the dip area is blur-invariant.

**Check on features at known depth:** 335 lid-borne lash tracks at the steady frame, depth = the lid fit's lam0, z 61-70 mm.
- At focus 70, the predicted sigma is 5.8 px against a measured 6.2 px median (at 71: 6.7 px). The level is right.
- **Per feature the correlation is 0.05.** Width does not resolve depth feature by feature here.
- **The geometry makes this a weak cue.** The sclera (z about 73-75 mm) and the lashes (61-70 mm) straddle the focal plane at
  70-71 mm, so both are blurred by similar amounts.

### 2. Per measurable streak: width and darkening
95 streaks with SNR > 2. The clean subset excludes fits that hit the 18-19 px bound, which by eye are edges, not streaks.

| | measured | (a) lash seen directly, at its motion depth | (b) cast shadow on the sclera |
|---|---|---|---|
| sigma, median (focus 70 / 71) | 6.7 px | 6.1 / 5.8 px | 4.8 / 3.9 px |
| per-streak abs. sigma error (focus 70) | | 4.3 px (clean subset 3.7) | 2.6 px (2.1) |
| which prediction is closer | | 42 % of streaks (clean 37 %) | 58 % (63 %) |
| dip AREA, blur-invariant (clean subset, n 78) | **3.8 px** median (p10-p90 0.7-12.6) | up to the opaque lash area, 7.9 px | f x m x 7.9 px |

- **f** = the source's share of the sclera irradiance. **m** = the shadow's width magnification, median 0.9.
- **Width:** it does not favour "direct view at the motion depth". The motion-implied depths, up to 15 mm in front of the sclera,
  predict too much blur for many streaks. Width alone cannot decide, given (1).
- **Darkening (AREA): this decides.** If these streaks were cast shadows, the source would have to supply f = 0.57 of the
  irradiance (median; p10 0.09).
  - The cornea bounds a source it cannot see at f << 0.01 (T7, T8, light_src).
  - So **cast shadows are excluded for these streaks by a factor of about 10-60.**
  - A lash seen directly, out of focus, keeps its full darkening budget; blur spreads it but does not remove it. The measured areas,
    about half an in-focus opaque lash, are what a thinner or partly transparent lash seen directly gives.

### 3. H3 refit with the depth from DEFOCUS
**Setup**
- Each held-out track's depth comes only from its steady-frame streak blur: the median sigma of fits at 0, +-8 and +-16 px along the
  strand, inverted on the front (lash) branch.
- The lash body is then moved with the lid. Tracks with no measurable fit (114 of 239) get the reopening median.
- Clean: no non-steady frame is used. Scored on the frozen fair set.

| focus | all (2185) median / P90 / moving | depth measured (52 %) | BA, same points | lid-rigid / globe, same points |
|---|---|---|---|---|
| 70 | 8.35 / 27.5 / 8.30 | 8.81 | 5.62 (all) / 6.51 (measured) | 7.57 / 7.76 |
| 71 | 7.84 / 27.3 / 7.80 | 8.46 | 5.62 / 6.51 | 7.57 / 7.76 |

- **Worse than the lid-rigid baseline.** The depth from blur is too noisy to drive the motion, consistent with (1).
- This does NOT refute H3. The cue fails its own calibration check before it gets to the streaks.
- **Defocus depth and motion depth do not agree.**

### 4. Detector lashes and hidden temporal lashes
**Method:** the f531 detector strands (lashes, lash_shadows, lash_unrooted) were mapped into each steady frame with fullrec's lashid
affines.

**Result**
- 25 of 95 streaks (26 %) lie within 8 px of a detector strand. All 25 are strands the detector classes as **lash_shadows** (its
  shadow / "defocused lash" relabels); none lie on a rooted lash or an unrooted strand.
- By third: 71 nasal, 3 central, 21 temporal.
- **All 21 temporal streaks are off every detector strand.** They are candidates for the ~25 undetected temporal lashes (Kerbiriou
  prior), but nothing here proves they are lashes.

### By eye (`DEFOCUS_PROFILES.png`, 8 streaks; raw steady-frame crops with the profile line, and measured vs predicted profiles)
- **R27 nasal (tracks 0, 11):** a dense pattern of dark, slightly soft, diagonal lines crossing the sclera. They look like
  out-of-focus lashes, not like a soft shadow.
- **LS1086 t22, R27 t24:** clean 20-25 % dips of sigma 6-7 px. The f = 0.01 shadow prediction is flat there (invisible), while an
  opaque-lash dip of the same area is about as deep as measured.
- **R25 t6, R27 t41:** the fit sat on an EDGE (ramp profile, sigma at its bound). This is measurement contamination, which is why the
  clean subset is used.
- **R17 temporal, LS85:** weak 15-20 % dips.

### Updated verdict
- **The measurable streaks** (the ~20 % of shadow tracks with a fittable profile) carry the darkening of a lash seen directly, not of
  a shadow from any source the cornea allows. This supports Valentin's reading: **many of the "shadows" are lashes out of focus**.
  The R27 nasal crops look like that by eye.
- **Unresolved:** blur width does not confirm their motion-implied depths, and per feature it cannot (1).
- **The 3D-height objection is weakened but not cleared.** The implied points are low (0.9 mm above eye level), but the single-point
  depth is ill-posed for a lash body seen out of focus. The strand version could not be pinned by blur.
- **The fitted "light" (az -9, el +14, >= 150 mm) is best read as the kinematic proxy for this parallax**, not as a lamp: lid-borne
  lash bodies a few mm in front of the sclera.
- **Not tested:** the faint majority of shadow tracks, about 80 %, have no measurable profile.
- **Next, decisive:** register the streaks across many blinks and the raw hour (as the detector does) and test whether they are
  persistent lash bodies with roots in the margin. Or record a checkerboard at the goggle focus to calibrate the blur.

## LED shares, H1 on the measurable streaks, persistence (added 2026-12-23; `code/led_streaks.py`, `led_streaks.json`)

**Correction to the darkening argument above.** The cornea bound (f << 1 %) covers only sources the cornea does not reflect. The
two rig LEDs ARE reflected (the glints), so a shadow of an LED may carry a large share of the light. That argument therefore
excludes only a *hidden* source, not the LEDs.

### 1. LED share of the sclera irradiance at each streak
**Model:** point LEDs at the proposed rig directions, at r = 25 / 60 / 150 mm (directions from the glint distance profile; 150 uses
the 120 mm directions). E = max(n.l, 0) / d^2, with equal intensities. Variant: the nasal/temporal glint-area ratio as an intensity
proxy.

| streak class | n | LED share at the streak (r 25 / 60 / 150) | implied f if a shadow (median) | darkening allowed by an LED |
|---|---|---|---|---|
| nasal | 71 | nasal LED about 1.0 (the temporal LED is behind the sclera normal) | about 0.6 | 66 % of streaks |
| temporal + central | 24 | temporal LED 1.0 / 0.97 / 0.92 | 1.29 | 46 % |

- If the LEDs are the only lights, each side's sclera is lit almost entirely by its own LED. A shadow of that LED can then be as deep
  as measured for 2/3 of the nasal streaks and about half of the temporal ones.
- **The darkening test therefore does NOT exclude LED shadows.** It excludes only the hidden BA-direction source.

### 2. H1 restricted to the measurable streaks
**Method:** the lash3d model (lash3d_r3, f531 pose) is cast by each LED onto the globe at f531. Each reopening's streaks are mapped
into f531 by the inverse lashid affine. Overlap = the share of streaks within 8 px of a predicted lash-shadow polyline, against 60
random shifts of 30-150 px.

| light | nasal streaks: overlap / null mean (p) | temporal+central: overlap / null (p) |
|---|---|---|
| BA light (positive control) | 0.51 / 0.39 (p 0.33) | 0.08 / 0.08 (p 0.52) |
| nasal LED r 25 / 60 / 150 | 0.41 / 0.43 (p 0.48); 0.51 / 0.41 (p 0.35); 0.49 / 0.41 (p 0.32) | 0.13 / 0.10; 0.00 / 0.08; 0.08 / 0.08 |
| temporal LED, any r | casts NO lash3d shadow on the globe | - |

- **No light beats random.** This includes the positive control: the lash3d shadow polylines are dense, the null overlap is about
  40 %, and the f531 mapping is approximate.
- **This static test has no power. Inconclusive; I do not use it.**

### 3. Motion, persistence and rooting per streak

**Motion: each model FITTED to the streak's own track over its reopening.** Casters are the reopening's own lash tracks, depth
-10..+10 mm.

| class | observed max motion (median) | lid-rigid at sclera | lash seen directly, best depth | BA shadow | nasal-LED shadow | temporal-LED shadow | best model (counts) |
|---|---|---|---|---|---|---|---|
| nasal (71) | 58 px | 12.6 px | **6.2** | 8.4 | 5.7, but only 9 / 71 can be cast at all | 0 / 71 | BA 35, direct 20, lid-rigid 16, LED 0 |
| temporal + central (24) | 21 px | 6.4 | 5.45 | **4.9** | 5.9 (3 / 24) | 0 / 24 | BA 10, direct 7, lid-rigid 7, LED 0 |

**Prediction for an LED shadow.**
- The LED sits at eye level, ~45 deg to the side, and the lashes sit >= 2 mm above eye level, ~18 mm forward.
- The LED -> lash ray climbs, so a lid lash's LED shadow falls on the globe ABOVE the caster, mostly under the lid. Only casters at
  or near eye level can put one on the visible sclera.
- That is what the data show. Even with the caster depth free over +-10 mm, the reopening's own lash tracks can cast a nasal-LED
  shadow onto only 9 of 71 nasal streaks, and a temporal-LED shadow onto none.
- **The LED shadows that do exist cannot explain the streaks' motion.**

**Persistence and rooting** (the detector's hour-long, lid-registered registry):
- 24 of the 71 nasal streaks coincide (within 8 px) with detector lash_shadow strands. Those strands are found again in a median of
  **50 % of the raw-hour blocks**, i.e. they are persistent bodies.
- **20 of the 24 were rooted at the margin** before the detector relabelled them ("body on the globe below the border, not a sharp
  lash continuing across the border").
- The detector's own lid-vs-globe motion verdict is "undetermined" for all 24.
- Only 1 temporal streak lies on a detector strand.
- **Cross-blink recurrence among the measured streaks:** 0 other reopenings within 12 px, against 0.3 / 0.08 for random shifts.
  Too sparse to say anything: 95 streaks over 18 reopenings.

### Verdict per streak class
- **Nasal streaks (71):**
  - **Not shadows of the nasal LED.** The darkening would allow it, but geometry does not: the observed lashes cannot cast a
    nasal-LED shadow on 62 of 71, and the static lash3d test is no better than random.
  - **The other candidate is lashes seen directly.** The evidence:
    - they move a lot (58 px) and far more than a point on the sclera surface (lid-rigid at the sclera fits worst, 12.6 px);
    - a lid-borne lash at its best depth fits them at 6.2 px;
    - those on detector strands are persistent over the hour and were rooted at the margin.
  - **Most consistent with Valentin's "lashes out of focus above the lid", but not proven.** The detector's motion test could not
    decide lid vs globe for them, and the BA kinematics fit half of them slightly better.
- **Temporal streaks (24):**
  - **Not temporal-LED shadows.** That LED casts no lash shadow on the visible globe.
  - Their motion is smaller (21 px) and fitted about equally by the BA kinematics (4.9 px), a lash seen directly (5.45) and lid-rigid
    (6.4).
  - None lies on a detector strand, so their identity is open: they could be undetected temporal lashes (Kerbiriou deficit) seen
    directly, or tissue moving with the lid.
- **Overall:**
  - H1 (LED shadows) is rejected on geometry for both classes, not on darkening.
  - The BA "light" remains a kinematic proxy. There is still no physical source for it.
  - Whether the streaks are lashes seen directly is best supported for the nasal class.
