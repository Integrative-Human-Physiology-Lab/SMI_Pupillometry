# Pre-registration: do independent raters agree with the lash model? (2026-12-25)

Written before any rater answered and before any model answer on a test frame was seen. Git commit + sha256 in every round's key.
Any later change goes into section 9 with its date and reason; nothing above it is edited.

## 1. Raters
- **Independent AI raters**: fresh AI subagents with no conversation history, one per rater folder, told nothing about the hypothesis, the model or the source of an
  item. They are always reported as "independent AI raters", never as people or subjects.
- **What they cannot prove.** Raters of one model family share habits and blind spots. Their agreement with each other is not independent
  evidence of truth. So the test rests on items with KNOWN truth: an item type the raters cannot solve there is not used to judge the model.
- Blinding limit: a subagent may receive the project's general instructions and memory list from its host, so it may know that the project
  concerns eyelashes. It does not know any item's label or source. To be stated in every report.

## 2. Items
One sheet per item: close-up plain and marked, five moments plain and marked, surroundings. The line is carried through time by one image
tracker that is the same for all items and knows no label. All lines get the same smoothing and the same length range (38-110 px). Mirror
and colour are balanced over raters. Order and numbering differ per rater. Six items per rater are shown twice (mirrored, other colour).

| class | what it is | truth |
|---|---|---|
| known lash / shadow / surface / nothing / near | computer-made 3D scene (own renderer, no study data); near = a line 9-13 px beside a hair | known |
| lash, shadow, undetermined | a random draw of the model's own calls, stratified by region, lid state and contrast; never picked by confidence | the model's claim |
| miss | a dark line found by a plain ridge filter, inside the model's domain, where the model has no curve within 7 px / 35 deg | the model claims: no lash |
| decoy shifted / foreign | a model lash moved and turned, or taken from another region, to a place where the model has nothing | model: nothing |

Valentin's sanity features are not items (the columns around them are excluded).

## 3. Test frames
BN_070622, left eye, 30 fps. Only the odd 5-minute blocks (held out by the project since 2026-12-23), minus the task clip around f531
(48095-50060) and closure C1 (62560-63640). Minutes go to rounds 1, 2, 3 in turn (minute number mod 3), so every round has new
time blocks. Per round 48 frames, 16 per lid state (open / partly lowered / closed, from the pupil's visible area), at least 45 frames apart (a few fewer if a state is rare in those minutes),
drawn by a fixed seed. The lists are frozen in the key folder and given to the modeller only AFTER the model is frozen (hash recorded).
The answers file must declare every training frame; an item whose clip comes within 60 frames of one is refused.

## 4. Size
- **Round 0** (known truth only): 88 items (24 lash, 24 shadow, 16 surface, 16 nothing, 8 near), 2 forms, 10 raters, 5 raters per item, 50 sheets per rater (44 + 6 repeats).
- **Round 1**: 200 items, 4 forms, 20 raters, 5 raters per item, 56 sheets per rater: 14 lash, 8 shadow, 8 miss, 4 undetermined, 4 + 4 decoys,
  8 known (2 of each type), 6 repeats.
- Why: simulation (`power.json`, 300 runs per case; rater alpha 0.4-0.6). A model that errs like one more rater passes in 91-98 %; one wrong on 10 %
  of items unrelated to difficulty in 89-96 %; one wrong on 25 % in 0-15 %; one wrong on 30 % in 0-4 %. More raters per item gain
  little; more items gain more.

## 5. Round 0 gate (can the raters do the task?)
Score 1 if `identity` is the true type (`near`: `nothing`, or `follows` = no). `cannot_tell` scores 0.
**A type is usable if mean rater accuracy >= 0.75 and its one-sided 95 % lower bound (raters and clips resampled) >= 0.60.** If a type fails overall
but passes on items with contrast >= 5 grey, only such items of that type are used in round 1. If `shadow` fails, model shadow calls are not
judged. If `lash` or `nothing` fails, round 1 is not run with these raters.
The round-1 known items are scored the same way and reported first.

## 6. Round 1 endpoints, in this order
1. **Known truth**: accuracy per type, confusion table, self-consistency on repeats.
2. **Raters among themselves**: Krippendorff's alpha (nominal) over lash + shadow + miss items, and agreement per type. **Alpha < 0.40: the raters
   cannot judge the model, whatever the other numbers say.** 0.40-0.667 is called moderate, above it good.
3. **Primary P1**: answer = "a lash runs along this line" (lash AND follows yes / roughly) versus not. Delta = (share of raters agreeing with the
   model) - (share of rater pairs agreeing with each other), per item, averaged within the classes lash, shadow, miss and then over
   them with equal weight. **Pass: one-sided 95 % lower bound of Delta > -0.10** (raters within form and frames resampled, 4000 draws).
   The margin is half of what separates raters at alpha 0.40 from a coin-flipping model. Decoys are NOT in Delta: easy items would pull it to zero.
   `cannot_tell` counts as missing in P1; sensitivity analysis: it counts as "not a lash".
4. **Decoy gate**: share of "lash" answers on model lashes minus share on decoys: one-sided 95 % lower bound > 0.20.
5. **P2**, only if P1 passes: the same with three answers (lash / shadow / neither), same margin.
6. Descriptive: every number by region, lid state and contrast; sensitivity and specificity of the model against the rater majority; endorsement
   weighted back to all model calls; undetermined items; confidence; estimated share of ridge lines called lash that the model missed.

**The sentence "independent AI raters agree with the model" needs: usable types (5), alpha >= 0.40, P1 and the decoy gate.** Otherwise: "failed" (upper
90 % bound of Delta below -0.10), or "not shown".

## 7. Exclusions
A rater is replaced by a new one only for: missing or unreadable answers (> 10 %), opening files outside the kit, or fewer than 5 of the 8 known
round-1 items correct. Never for disagreeing with the model or the other raters. Numbers with everybody included are reported too.

## 8. Stopping and later rounds
Each round is analysed once, when its fixed N is complete; no looks in between. If the model fails it may be improved, but the next round uses new
items from its own time blocks and new raters. Rounds 2 and 3 are the last ones on this recording. **Every round is reported, with its number.**
Testing until something passes inflates the chance of a false pass: up to 3 rounds at 5 % give up to 14 %. A pass in round k is therefore reported with k
and tested at 5 % / 3 (lower bound at 98.3 %) as a second line.

## What this test cannot show
- Truth beyond what the known items support: real frames may be harder than the computer-made ones, in ways the raters all share.
- 0.2 px accuracy: a rater can say that a line follows a hair, to 1-2 px at best.
- Other eyes: all test frames come from one participant's left eye.
- Anything about hairs or shadows too faint for the raters.

## 9. Changes after this point
- 2026-12-25, before any rater answer and any model answer: (a) a `miss` line must be darker than both flanks in every third of its length, off
  highlights. The pilot on training frames had picked rims of reflections, trivial items that would have flattered the model. (b) Line smoothing uses the
  lowest polynomial within 1 px (was always cubic). (c) Analysis bug fixed, found with simulated raters: only computer-made items count as
  known truth; type usability comes from round 0 as section 5 says. (d) Round 1 has 43 test frames, not 48: only 11 closed ones exist in its minutes. (e) Decoys may not
  cross highlights.
- 2026-12-25 (f), before any model answer on a test frame: **test frames redrawn.** The model jobs declared odd-block frames they had fitted, tuned on,
  compared variants on, or looked at (centreline, closed, physics; plus the mc2 motion background). All of them +-60 frames (clip included) are out:
  65 % of the reserve. Drawn frames that fell inside were replaced by the next allowed frames of the same seeded order; the others stay.
  Not enough separate clips are left in some strata. Frames drawn now (open / partly lowered / closed): round 1: 9 / 16 / 4, round 2: 3 / 16 / 14,
  round 3: 9 / 16 / 10. Old lists are kept in the key folder. The per-state results of rounds with < 8 frames in a state are descriptive only.
- 2026-12-25 (g), after round 0 was analysed (10 of 10 raters; all gates passed: lash 120/120, shadow 102/120, surface 66/80, nothing 80/80, near 40/40), before any
  model answer: **round 0 was too easy** (sparse scenes, clean dark lashes) and no longer decides which types are usable. **Round 0b does**, with the
  same size, gates and analysis and 10 new raters. Its items are planted into real clips, in the dense fringe: a lash with a real lash's shape, depth, width and
  spacing, moving with the lid; a soft shadow cast by a real lash of the frame, multiplied into the real pixels; a crease or an eye line; and lines where
  the untouched frame shows no darker line. Depth and width are drawn from lines measured on the background frames (lash: contrast 4-15 grey, sigma 2.7-4.2 px;
  streaks: 3-15 grey, sigma 6.6-13.8 px; 10th-90th percentile). Every planted line must be darker than both flanks in every third, with the gain coming from
  the plant, not on a brightness step. Backgrounds are frames the model jobs had already used, so no test frame is spent. The known items of round 1 are
  made the same way. Limits: lines below the visibility rule are not tested; "nothing" means no visible line, since the truth of a real frame is unknown; planted
  lines carry slightly less compression noise than the frame; the shadow's light direction is random, because the physics job could not fix it.
- 2026-12-25 (h), correction to (g), before any rater saw a sheet and before any model answer: **the first build of round 0b was discarded unused.** Checking it
  showed that 16 of its 24 shadows had no lash within 75 px (their place alone could give them away) and that 20 of 88 items lay in the regions of
  Valentin's sanity features, which must not be test items. Now every planted shadow has at least two fringe lines within 75 px and may fall on the lid skin
  among the lashes as well as on the eye; sanity regions are excluded by the round 1 rule. Because lashes cross such a shadow, the untouched frame may
  hold up to 4 grey of contrast in one third of its line (median at most 1); the visibility rule on the final frame is unchanged.
- 2026-12-25 (i), before any model answer exists and before round 0b was analysed: **round 3 is merged into round 1; there are two rounds, not three.** Reason: the
  exclusions in (f) left round 1 only 4 closed frames. No frame was redrawn. Test frames now (open / partly lowered / closed): round 1: 18 / 32 / 14 (64),
  round 2: 3 / 16 / 14 (33). Items, raters, margin and gates per round are unchanged; the items are spread over more frames. This replaces "up to 3 rounds" in
  section 8: two rounds at 5 % give at most 10 % false passes. Round 2 is the last on this recording, and its open state (3 frames) is descriptive only.
  3 round 2 frames lie within 72 frames of a round 1 frame (at minute borders). If round 1 material is used for fitting, those are dropped from round 2.
- 2026-12-25 (j), after round 0b was analysed once, before any model answer. **Round 0b result, final:** lash 94/120, nothing 0.95, near 0.90 pass; **shadow 22/120
  and surface 7/80 fail.** The gates are not relaxed. With the still sheet the raters may judge the model's lash and no-lash calls, not its shadow or surface calls.
  - *Why, checked afterwards (descriptive):* (1) By an error of (h) all 24 shadows had landed on lid skin, none on the eye; there a shadow moves with the lashes. They
    were dimmed as much as the lashes (median 15 grey each) but spread wider: contrast over local noise 1.1, lashes 2.4. 8 of 24 were below visibility (matched-filter
    snr < 2: 40 of 40 answers "nothing"). Of the 16 visible ones 22 of 80 answers were "shadow", so visibility explains only part. (2) Creases had the width, depth and
    motion of lashes: ambiguous by construction (0 of 40 "surface", 29 "lash"). Eye lines hardly moved in their clips (at most 14 px): 30 of 40 "shadow".
  - **Round 0c**, new items, new clips, 10 new raters, a new sheet: five moments with the lashes held still, the same five with the eye held still, and a time slice
    across the line for each. 96 items: 24 lash, 24 shadow on the eye, 16 lines on the eye, 16 nothing, 8 near, and 8 shadows on lid skin that are reported
    but not gated. Creases are dropped. Half of the lash / nothing / near items lie over the eye, so place does not give the type away. In every item, whatever its
    type, the lid moves >= 30 px against the eye over >= 13 frames. Every planted line has contrast / local noise >= 2, and matched-filter snr >= 4 (shadow, surface) or
    >= 2 (lash). These limits were set from 0b. The eye motion that plants a line and the one that holds the sheet still use disjoint image features. No closed eyes.
    Seven example sheets are planted items from other clips. The extra answer `motion` is descriptive.
  - **Same gates. 0c is the last attempt at a shadow gate, whatever its result;** likewise for surface. The motion sheet is used in round 1 only if shadow, lash and
    nothing all pass with it, and then only for open or partly lowered frames that meet the same motion limit; shadow calls are judged only on the eye and at
    contrast / local noise >= 2. All other items keep the still sheet, the 0b gates and their own raters.
  - **If shadow fails, no rater judges shadow calls.** They are then tested only by held-out prediction and by known truth, and every report says: "independent AI raters
    could not tell lash shadows from lashes or from nothing". 0, 0b and 0c are all reported.
  - Round 1's known items on the still sheet are now 4 lash + 4 nothing per form: with failed types among them, section 7 would exclude good raters.
- 2026-12-25 (k), before any rater saw a round 0c sheet: **the first build of round 0c was discarded unused.** Planted lashes over the eye drifted by a median 17 px (up to 41) in
  the "lashes held still" row, as much as many shadows (median 23), because the turn and scale of a distant real lash had been applied to them. Real lashes stay
  within 6 px there (60 lashes, median lid travel 62 px). A planted lash now turns about its own root, and the sheet is steadied on the lashes within 80 px of the mark
  (4 px on real lashes). Shadow types are balanced over the two forms. Everything else in (j) stands, and 0c remains the last attempt.
- 2026-12-25 (l), after round 0c was analysed once, before any model answer and before any item of the streak round existed.
  - **Round 0c result, final (10 of 10 independent AI raters): every gate passes.** Shadow 118/120, surface 79/80, nothing 79/80, near 40/40, lash 96/120 (0.80, lower bound 0.675);
    alpha 0.913. With the motion sheet, and inside the limits of (j), raters may judge shadow and surface calls. Rounds so far: 0 passed (too easy, set aside), 0b failed on
    shadow and surface, 0c passed.
  - **What a "shadow" call is worth.** 4 of 24 lashes got a "shadow" majority and hold 19 of the 22 wrong votes; 3 of them are among the 12 lashes over the eye. So the
    false-shadow rate is 4/24 = 17 % of lashes (exact one-sided 95 % upper bound 34 %), over the eye 3/12 = 25 % (upper bound 53 %). The raters err together on the same item: five equal answers are
    one piece of evidence, not five. "Shadow" practically excludes a line of the eye and an empty place (0 of 32 items), but favours shadow over a lash over the eye only
    about 4 to 1. The four lashes were wider (sigma 4.4 against 3.5 px) and drifted more (12 against 6 px) than the others.
  - **Streak round s1**, separate from round 1 and no evidence about the model. Real lines named by the project (closing-lid streaks Sa, Sc; f531 streaks B, C, D), hidden among 44
    planted ones: 24 lashes over the eye, 10 shadows, 6 lines on the eye, 4 nothing. **All planted lines have the width and depth of real streaks**, so a wide, blurred lash is
    the main rival and only motion can settle it. One form, 10 new raters who all see every line, 5 repeats, the 0c sheet, text and kind of examples.
  - Limits, not relaxed for any streak: on the eye, lid not closed, >= 38 px long, lid against eye >= 30 px over >= 13 frames within +-12 frames, contrast / noise >= 2, off highlights, not one of
    Valentin's sanity features. (The wide columns around those features are not used here, because the project names these lines itself.) A streak that misses a limit is
    reported as "not testable by raters". If several frames are offered for a streak, the eligible one with most lid motion is used.
  - Already known when this was written: at f531 the lid moves 5 px against the eye and B, C, D have contrast / noise 1.1 to 1.6. At f531 they are not testable.
  - **Decision rule.** The round is valid if alpha >= 0.40 and at least 8 raters name the true type on >= 8 of 10 planted shadows, >= 5 of 6 eye lines and >= 3 of 4 empty places. A
    streak gets a verdict only if at least 8 of 10 raters give the same answer; otherwise "undecided". The false-shadow rate is the share of the 24 planted lashes that 8 or more raters call shadow. **"A cast shadow, not
    a lash" needs its one-sided 95 % upper bound <= 0.20, i.e. at most 1 of 24.** With 2 or more: "looks like a shadow to the raters, but a lash is not
    excluded". "A lash, not a shadow" needs no planted shadow called lash. The rate is reported next to every verdict.
  - The streaks share a scene and a light, so their verdicts are not independent and are not multiplied. The round does not say which lash or which light made a shadow.
    Analysed once; no second try on the same streaks and frames.
- 2026-12-25 (m), before any model answer: **closure C3 (one contiguous stretch of 177 frames in an odd block) is out of every rater round,** because the closed-lid job scored and looked at frames in it. Checked
  against all frames the model jobs declare today, with the usual margin (72 frames, so that whole clips stay > 60 away): **no frame of the round 1 or round 2 list is affected, so none was replaced;** the lists stay
  as in (i). Five of 66 background clips for planted items lay in C3; they are removed for round 1, and every builder now refuses the range. Eight of the 88 items of round 0b
  had been planted on C3 clips. That round is finished and stays as reported: its truth was planted and no model answer was involved. Rounds 0c and s1 used no C3 clip.
- 2026-12-25 (n): **the streak round s1 is not run: none of the 11 lines offered (Sa and Sc in 4 frames each; B, C, D at f531) meets the limits of (l).** The limits were not changed. Contrast / noise
  is 0.7 to 1.6 on all 11 (limit 2; the planted shadows of 0c had 2.1 or more). It stays below 2 for every line with four other flank distances and six noise samples; one half of C reaches 2.06.
  At f531 the lid also moves only 5 px against the eye (limit 30). Two lines have only 8 tracked frames, and four have no lid line in their clip. Sa, Sc, B, C and D are therefore reported as "not
  testable by raters", which is neither for nor against a shadow. No rater saw them. Other frames of the same streaks may be offered under the same limits; how many were searched
  must then be reported.
