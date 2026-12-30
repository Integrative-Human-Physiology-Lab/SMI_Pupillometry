# Light direction from the whole shading: rules fixed before the first real score (2026-12-25)

**Question.** Does the shading that moves with the lid contain the shadow of the visible lashes, and from which direction does the light come? Lash height is a nuisance: it stays "undetermined" whatever comes out.

**Data.** 46 closures (227 lid positions, 365 frames averaged) from even 5-minute blocks 0, 2, 4, 6; chosen by openness 0.3-0.85, lash match >= 0.72 to a key frame, >= 3 lid heights, >= 30 px lid motion, eye still. The clip 49998-50049 (Valentin's marks) did not pass this rule and is not in the test. Code: px_dir.py (prep, tables), px_dir_score.py (real), as committed with this file.

**Model.** Eye texture free per closure and pixel; 36 smooth cosines free per lid position (this absorbs broad light and lid shadow; the solved lid shadow is OFF); shadow of all lashes the camera sees, on a 3-number height surface; one amplitude >= 0.

**Candidates.** 6 physical positions of light_tally.json + 99 free directions (az -20..80, el -20..60, 10 deg steps), each x 45 height surfaces. The broad diffuse map is not a candidate direction; the smooth field absorbs it.

**Score.** 10 folds of whole closures in time order. In turn: light, height and amplitude are chosen on the other 9; score = share of the held-out shading explained by that prediction (0 = no lash shadow). T = total over folds.

**Nulls, each with the same full search:** no lash shadow (T <= 0); lashes shuffled along the lid by 60-245 px, 40 draws; lash shadow taken from another lid position of the same closure, 8 shifts; mirrored lights.

**PASS** = T > 0 AND p <= 0.05 over the 40 shuffles AND above all 8 time shifts AND above the mirrored lights. Selection is inside T, so p is selection-corrected.
- PASS: report the direction chosen on all folds, with the lights that make up 80 % of 500 bootstraps over folds. A physical light is named only if it is among those.
- FAIL: report "no lash shadow shown", with the power below. No direction is claimed.
One look; no change afterwards. Anything tried later is labelled exploratory.

**Power (planted shadows, 24 truths).** Strength s = shadow / real leftover, rms. The real streaks (contrast / noise 0.7-1.6) correspond to s about 0.25-0.5 in the earlier full_synth.json calibration.

| s | PASS, model exactly right | PASS, stressed | light error, stressed (median deg) |
|---|---|---|---|
| 0.15 | 33 / 58 / 67 % | 0 / 17 / 50 % | 22 / 32 / 8 |
| 0.25 | 46 / 67 / 71 % | 4 / 33 / 67 % | 20 / 12 / 9 |
| 0.35 | 62 / 67 / 71 % | 17 / 42 / 62 % | 14 / 9 / 9 |
| 0.50 | 67 / 67 / 71 % | 33 / 50 / 67 % | 14 / 9 / 9 |

Three backgrounds: real leftover with flipped sign / flipped up-down / streak-free open-lid stretches. Stressed = lid pose wrong by 1 deg per axis, 0.8 mm height bumps, two lash layers. Expected power at the real contrast is therefore roughly 5-65 %, so a FAIL is weak evidence against a lash shadow. With nothing planted, none of the 3 backgrounds passes (too few to measure the false-alarm rate).
Bias: signed azimuth error is 0-2 deg on the streak-free background, but +12 to +18 deg (nasal) on the flipped-sign one when stressed.

**Already seen before this file.** For the flipped-sign leftover with nothing planted: T 0.0004, p 0.85, chosen other_unit_N. It limits only shadows of the wrong sign (bright instead of dark). The real sign has not been scored in this data set. Four of the closures' moments (42610-42650, 42943-43002) were used in earlier streak and hole tests.
