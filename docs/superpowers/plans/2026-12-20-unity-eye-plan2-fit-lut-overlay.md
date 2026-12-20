# Unity Eye (Plan 2 of 5): rig fit, predicted glints, shadow lookup table, GUI overlay

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fit the Unity eye rig (camera, LEDs, lid thickness, LED size) to our pilot frames (CL_06012022 and
BN_070622, LEFT eye). Then predict per frame (a) the corneal glints and their secondary "baby" glints as a mask
and (b) the path-traced lid shadow factor along the pupil edge, read from an overnight lookup table. Show both
in the Iris Inspector as overlays that are OFF by default. Valentin judges them by eye: real frame | model render.

**Architecture:** New Python modules in `analysis/eyemodel/` do all the work. The GUI imports one of them
(`shadow_overlay.py`) and gets two optional `analyze()` arguments, three checkboxes and three sliders. Fast
analytic optics in Python (camera pinhole, corneal sphere, Purkinje reflections) fit the camera and the LEDs
from the glints. The Unity path tracer (geometric refracting cornea, emissive LED spheres: see the spike result)
renders the shadow factor through the persistent render server, once per grid node. Per frame we interpolate the
grid. Unit tests use a `FakeRenderer`. Integration tests use the real server and skip when the Editor holds the
project.

**Tech Stack:** Python 3.11 (`SMI_Pupillometry/.venv`), numpy, scipy (`optimize.least_squares`,
`interpolate.RegularGridInterpolator`), opencv, OpenEXR, pytest; Unity 6000.5.1f1 HDRP 17.5 path tracer through the
render server; `pupil_detectors.Detector2D` through `iris_inspect_qt.analyze`.

**Spec:** `docs/superpowers/specs/2026-12-20-eye-light-shadow-model-design.md`. Also read
`docs/superpowers/specs/2026-12-20-refraction-spike-result.md` and Plan 1
(`docs/superpowers/plans/2026-12-20-unity-eye-rig-plan1.md`).

**Prerequisites (being finished by another agent; assume they exist):** (1) the lid rests on the eye surface:
`lidGap` 0.02 mm, conforming to the cornea at the current gaze (`RigParams.lidGap`, `info.lidMarginInner` = 3D
margin polyline, `info.lidGap*`). (2) The persistent Unity **render server**: `start_server()`,
`render(params, name) -> dict`, `render_many(list) -> list[dict]`, `stop_server()`, heartbeat, job folder. The
Editor cannot be open while it runs. Task 2 adapts to its real module and function names in one place.

## Global Constraints
- Run tests from `analysis/`: `../.venv/Scripts/python.exe -m pytest tests/<file> -v`. Test-first in every task.
- Commits are local only; never push. `git add` only the task's files. Never stage `eye_image.bmp`, `Library/`,
  `Temp/`, `Logs/`, `UserSettings/`. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Read-only:** everything under `C:\Komisaruk_Lab`. `D:/Komisaruk_Lab/Iris Study/GUI_RECORDS` may be **read**
  (hand-drawn lids `lidref_f*.npz`, as `LID_BENCH/s71_lid_bench.py` does) but never written, moved or touched.
  `eye_image.bmp` is never touched.
- Derived data goes to `D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/`: `PLAN2/<session>/` (fits, reports, pages);
  `LUT/<session>/` (lookup tables). Sessions: `CL_06012022_LEFT`, `BN_070622_LEFT`.
- Frames come from `D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/<subject>/*.mp4`, read **sequentially** (cv2 seeking
  is unreliable on the Cloner H.264). Detector2D is stateful: warm it on 8 preceding frames before trusting it.
- **Orientation:** in our frames, image left = the subject's left (mirrored). LEFT eye: nasal = image right. In
  the model, +x = the subject's left, and the unflipped Unity virtual render shows +x at image right. The
  conversion lives in `geometry.py` only; no other module flips x.
- Model units are mm and degrees. Eye radius 12 mm, cornea IOR 1.376. `+gazeX` turns the cornea toward +x (the
  subject's left = frame image left). `+gazeY` is up.
- Shadow method = the **HDRP path tracer** (`eyeModel "geometric"`, `pathTracing true`, `ptSamples` 4096, 720x540,
  emissive LED spheres, double-sided cornea). Never use the eye-shader illumination map for shadows: it is 0.69 mm
  off. The raster eye-shader render is only for the look (lit image, side-by-side).
- Gaze comes from the **limbus** (calib v6 `limbus_x/y/R` plus eye shift), never from the pupil. Exception: CL has
  no v6 limbus, so it uses the pupil centre plus eye shift, flagged `src="pupil"` on every frame.
- Anti-goals (spec section 4): undo only where the factor is >= the exclude threshold; below it, exclude, never
  fill. Fit the model on glints and below-lid darkening only, **never on shape results** (nc, r(theta)). Every
  excluded, undone or masked point is recorded and shown. The model is an overlay; it changes measures only
  through the "apply" checkbox, default OFF, until Valentin approves the pilot.
- Human in the loop: every automatic step writes a picture Valentin can judge (observed red, model cyan) and has an
  override (an edited JSON or a GUI control). Thresholds are his call; the defaults below are starting values.
- Do not restart, drive, or run offscreen GUI tests against Valentin's running Iris Inspector (`analysis/_live/` is
  shared). GUI edits take effect when he restarts it.

## Review Focus
1. **Mirror sign errors** (nasal/temporal glint swap, lid tilt sign, gaze sign): one convention, pinned by
   `test_conventions_against_render` (Task 1), `test_glint_sides_left_eye` (Task 3) and `test_lid_roundtrip_render`
   (Task 6).
2. **A frame outside the LUT grid** (lid far above or over the pupil, extreme gaze, half blink): the factor is NaN,
   and the frame's points are marked "no model" (grey). They are neither excluded nor undone, and nothing is
   extrapolated. Test: `test_out_of_grid_is_nan` (Task 8) and `test_nomodel_when_out_of_grid` (Task 9).
3. **The overnight run is interrupted** (crash, Editor opened, reboot): a rerun renders only the missing nodes, and an
   incomplete LUT is never loaded. Test: `test_lut_resume_after_crash`, `test_incomplete_lut_not_loadable` (Task 8).
4. **Missing, extra or merged glints** (a glint inside the pupil, a baby glint or tear meniscus taken for a main
   glint, BN 06_L_Scratch f530): a bad frame must not drag the LED fit, and the predicted mask still covers a glint
   that falls below the brightness threshold. Test: `test_glint_extra_and_missing` (Task 3),
   `test_fit_robust_to_bad_frame` (Task 4), `test_mask_catches_dim_glint` (Task 5).
5. **No state for a frame** (lid fit failed, lid mode off, no limbus and no pupil): with "apply" ON, the measures are
   identical to "apply" OFF and the overlay says "no model". Test: `test_no_state_no_change` (Task 9).

---

### Task 1: Conventions and geometry

**Files:**
- Create: `analysis/eyemodel/geometry.py`
- Test: `analysis/tests/test_eyemodel_geometry.py`

**Interfaces:**
- Produces: `@dataclass Cam(f_px: float, dist_mm: float, width: int = 1440, height: int = 1080)`, a pinhole at
  (0, 0, -dist) looking along +z.
- Produces: `model_to_frame(xyz: np.ndarray(N,3), cam: Cam, eye_uv: tuple[float,float], mirror: bool = True) -> np.ndarray(N,2)`.
  Here `u = eye_u ∓ f*x/(z+dist)` (minus when `mirror=True`: our frames; plus for a raw Unity render) and
  `v = eye_v - f*y/(z+dist)`. Also `frame_to_ray(uv, cam, eye_uv, mirror=True) -> (origin(3,), dirs(N,3))`.
- Produces: `gaze_dir(gazeX_deg, gazeY_deg) -> np.ndarray(3,)`, the same rotation as `RigBuilder` (read it). Gaze 0
  is (0, 0, -1).
- Produces: `cornea_sphere(info: dict) -> tuple[float, float]` = (centre distance from the eye centre along the
  gaze, R), with `h = corneaApexR - irisZ`, `R = (irisR^2 + h^2) / (2h)` and centre `corneaApexR - R`.
- Produces: `render_cam_params(cam: Cam, width=720, height=540) -> dict(camDist, camFovDeg, width, height)`, with
  the focal length scaled by `width / cam.width`.
- Produces: `in_cup(p_xyz, rig: dict) -> str | None`, a port of `GoggleBuilder.CheckInCup` (same rules).

- [ ] **Step 1: Failing tests:** `test_cornea_sphere_spike_numbers` (irisR 5.24, irisZ 11.85, apex 13.85 → R 7.86
  ±0.02, centre 5.99 ±0.02); `test_project_roundtrip` (`frame_to_ray` and then the z-plane intersection gives back
  the xyz, < 1e-6); `test_mirror_flips_x` (+x lands at frame u < eye_u with mirror, > eye_u without);
  `test_in_cup_matches_unity` (z = +30 rejected, the Plan 1 defaults accepted); `test_conventions_against_render`
  (integration, skipped if the project is locked: a raster render at gazeX = +20, camMode "virtual". The dark-pupil
  centroid in the lit PNG lies within 3 px of `model_to_frame(eye centre + 11.85*gaze_dir(20,0), mirror=False)`,
  and that point is to the right of the image centre).
- [ ] **Step 2: Run** → FAIL (no module).
- [ ] **Step 3: Implement** `geometry.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git add analysis/eyemodel/geometry.py analysis/tests/test_eyemodel_geometry.py`;
  "Unity eye plan 2: geometry and orientation conventions".

### Task 2: Renderer adapter and render read-back

**Files:**
- Create: `analysis/eyemodel/renderer.py`
- Test: `analysis/tests/test_eyemodel_renderer.py`

**Interfaces:**
- Consumes: the render server (prerequisite 2); `unity_render.shadow_factor`, `unity_render._read_exr`; `geometry`.
- Produces: `class Renderer(Protocol): render_many(jobs: list[tuple[str, dict]]) -> list[dict]`. Each result is a
  dict like `unity_render.render`'s: `lit, iris_withlid, iris_nolid, info, dir`.
- Produces: `ServerRenderer()` (starts the server if it is not running, raises `unity_render.ProjectLocked` if the
  Editor holds the project). `FakeRenderer(factor_fn: Callable[[dict], np.ndarray])` writes small synthetic EXRs
  plus info JSON into a tmp dir (for unit tests).
- Produces: `pt_params(**over) -> dict`, the path-traced shadow params: eyeModel "geometric", pathTracing true,
  ptSamples 4096, 720x540, writeSeg false, writeIllumination true, plus overrides.
- Produces: `edge_profile(res: dict, angles_deg: np.ndarray, offsets_mm: np.ndarray) -> tuple[np.ndarray(nA,nO), float]`.
  It returns the shadow factor sampled along rays from the apparent pupil centre, at the apparent pupil edge plus
  the offset (mm at the iris plane, from `info.camFocalPx`, `camDist`, `irisZ`), and the apparent pupil radius in px.
  Angles are in the **frame** convention (it flips through `geometry`). The pupil edge is the inner boundary of
  the finite iris mask in the nolid map. Each sample is the mean over a ±1° wedge (path-tracer noise).

- [ ] **Step 1: Read the render server's module** and confirm its names. Write `ServerRenderer` against them; this
  class is the only place that knows them.
- [ ] **Step 2: Failing tests:** `test_fake_renderer_roundtrip` (FakeRenderer factor = 0.5 above row 200 →
  `edge_profile` gives 0.5 at angle 90° (up) and 1.0 at 270°); `test_edge_profile_mirrors_angles` (a factor dark
  only at +x in model space appears at frame angle 180°, image left); `test_server_render_pt_smoke` (integration,
  skip if locked: one `pt_params(ptSamples=256)` job returns finite factors in [0, 1.05]).
- [ ] **Step 3: Run** → FAIL.
- [ ] **Step 4: Implement** `renderer.py`.
- [ ] **Step 5: Run** → PASS.
- [ ] **Step 6: Commit** — "Unity eye plan 2: renderer adapter + edge profile read-back".

### Task 3: Pilot frames and observed glints

**Files:**
- Create: `analysis/eyemodel/sessions.py`, `analysis/eyemodel/glints.py`, `analysis/eyemodel/pilot_frames.py`
- Test: `analysis/tests/test_eyemodel_pilot.py`

**Interfaces:**
- Produces: `SESSIONS: dict[str, dict]`. `CL_06012022_LEFT` uses clips `..._03_L_Pupil`, `..._08_L_Nipple`.
  `BN_070622_LEFT` uses `..._01_Start_Baseline`, `..._05_R_Scratch`, `..._06_L_Scratch`, plus a forced frame
  `06_L_Scratch` f530. These are the clips that have hand-drawn lids.
- Produces: `limbus_cal_for(clip_mp4: Path, frame: int) -> tuple[float,float,float] | None` and
  `eye_shift_for(clip_mp4, frame) -> tuple[float,float] | None`. They mirror `Main._limbusCal`'s clip → source-part →
  `analysis/_cache/calib_*.npz` mapping (read it; do not edit the GUI). For CL they return None where v6 limbus is
  absent.
- Produces: `detect_glints(gray, cx, cy, Rr, glint_th=200, small_th=150, eye="LEFT", max_dist=3.0) -> dict` with
  `nasal`, `temporal` = `{u, v, area, peak}` or None, and `extra` = a list of smaller blobs (baby-glint
  candidates). The two largest components above `glint_th` within `max_dist*Rr` of the pupil centre count as
  glints; the side follows the orientation rule.
- Produces: `build(session: str, n_auto: int = 40) -> Path`, which writes `PLAN2/<session>/pilot_frames.json` +
  `frames/<clip>_f<frame>.png` + `contact_sheet.png`. Per entry: `clip, frame, lid_src ("hand" | "margin" |
  "lid+lash+sam"), lid_coef, ellipse, Rr, limbus (x,y,R,src), eye_shift, glints, use: true`. Hand-drawn lids use the
  true-frame recovery of `LID_BENCH/s71_lid_bench.py`. Auto frames are spread over the clips, with both glints found
  and the lid within 1.5 Rr of the pupil top. `analyze` is called through `import iris_inspect_qt as IQ` (an import
  opens no window), with the GUI defaults dark_off 25, glint_th 200, glare_pad 28, gradient, lid_mode "margin".

- [ ] **Step 1: Failing tests:** `test_glint_sides_left_eye` (a synthetic frame with blobs at image right and image
  left of the pupil → nasal = right); `test_glint_extra_and_missing` (one main blob + one small blob → temporal is
  None, the small one is in `extra`, never promoted to a main glint); `test_limbus_cal_bn_finite` (BN 05_R_Scratch
  frame 100 → R in 330-430 px); `test_build_writes_entries` (integration on BN with `n_auto=4`: the JSON has the
  hand-drawn frames with `lid_src "hand"`, f530 is present, and the PNGs exist).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the three modules.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Build both sessions.** Open the contact sheets for Valentin. He sets `use: false` on frames he rejects
  (his edit of the JSON is the override).
- [ ] **Step 6: Commit** — "Unity eye plan 2: pilot frame sets + observed glints".

### Task 4: Camera and LED fit from the glints

**Files:**
- Create: `analysis/eyemodel/glint_model.py` (P1 only in this task), `analysis/eyemodel/fit_rig.py`
- Test: `analysis/tests/test_eyemodel_fit_rig.py`

**Interfaces:**
- Consumes: `geometry.*`, `pilot_frames.json`, a reference `info` from one Unity render (irisR, irisZ, corneaApexR).
- Produces: `glint_p1(led_xyz, cam: Cam, eye_uv, gaze_deg: tuple, sphere: tuple) -> np.ndarray(2,)`, the specular
  point on the corneal sphere (exact reflection law, solved numerically) projected with mirror=True.
- Produces: `@dataclass RigFit(cam: Cam, leds: list[dict(name,x,y,z,size)], seg_eye_uv: dict[int, (u,v)],
  frames: list[dict(clip, frame, gazeX, gazeY, eye_uv, res_nasal_px, res_temporal_px, src)], dist_profile:
  list[tuple[float,float]], sphere: tuple)` plus `save(path)` / `load(path)` (JSON).
- Produces: `solve_pose(obs: dict, rig: RigFit) -> dict(gazeX, gazeY, eye_uv, src)`, per frame. The unknowns are
  gaze (2) and eye-centre image position (2). They are fitted to the limbus centre (or the pupil centre for CL) and
  to the visible glints, using the limbus-minus-glint (PCCR) relation, which is slip-invariant. With no glint
  visible, the eye centre is held at the segment value.
- Produces: `fit_rig(entries: list[dict], info: dict, R_limbus_px: float, eye="LEFT", dist_bounds=(40, 120),
  led_dist_mm=20.0) -> RigFit`. Global unknowns: each LED's direction (azimuth, elevation) from the eye centre, at a
  fixed distance `led_dist_mm` (glints constrain direction, not distance; Task 7 fits distance). Per frame:
  `solve_pose`. The camera: `f_px = R_limbus_px * (dist - irisZ) / irisR`, with `dist` profiled over `dist_bounds`
  in 5 mm steps (`dist_profile` = rms px per step, best = min). `least_squares(loss="soft_l1", f_scale=3.0)`. LEDs
  must pass `in_cup`. CL takes `R_limbus_px` as the median of `IQ.limbus_fit` R over its pilot frames.
- Output: `PLAN2/<session>/rig_fit.json`, `glint_residuals.csv`, and `glint_fit_sheet.png` (observed red,
  predicted cyan, per frame).

- [ ] **Step 1: Failing tests:** `test_glint_p1_on_axis` (LED on the camera axis → the glint at the projected cornea
  apex, < 0.1 px); `test_fit_recovers_synthetic` (synthetic entries from known LEDs, dist 70, 30 frames of random
  gaze ±15°, 0.5 px noise → LED directions within 1°, best profile dist within 10 mm); `test_fit_robust_to_bad_frame`
  (the same, with one frame's glints swapped nasal↔temporal → LED directions still within 1.5°, and that frame's
  residual is the largest).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `glint_p1`, `solve_pose`, `fit_rig`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Unity cross-check (integration test `test_fit_matches_unity_glints`, skip if locked).** For 3 pilot
  frames, raster-render the fitted rig (eye shader, `render_cam_params`, the LEDs). `detect_glints` on the render,
  flipped to frame orientation, lies within 3 px of `glint_p1`.
- [ ] **Step 6: Fit both sessions.** Show Valentin `glint_fit_sheet.png` and the dist profile. A flat profile means
  the camera distance is not identifiable from the glints. Report that, keep the bound, and do not pick a value
  silently.
- [ ] **Step 7: Commit** — "Unity eye plan 2: camera + LED fit from corneal glints".

### Task 5: Predicted glint mask, baby glints and halos

**Files:**
- Modify: `analysis/eyemodel/glint_model.py`
- Test: `analysis/tests/test_eyemodel_glint_model.py`

**Interfaces:**
- Consumes: `RigFit`, `solve_pose`, `detect_glints`.
- Produces: `purkinje(led_xyz, cam, eye_uv, gaze_deg, eye_model="LeGrand") -> dict[str, dict(u, v, rel)]` for
  P1-P4. It is exact sphere ray tracing (refract in, reflect at surface k, refract out, solved for the image point).
  Le Grand surfaces: cornea front R 7.8 / back R 6.5 at 0.55 mm; lens front R 10.2 at 3.6 mm; lens back R -6.0 at
  7.6 mm; indices 1.3771 / 1.3374 / 1.42 / 1.336. `rel` is the Fresnel normal-incidence intensity relative to P1.
- Produces: `plate_ghosts(rig: RigFit, renderer) -> list[dict(led, du, dv, rel)]`. It comes from one Unity raster
  render with `camMode "side"` (the plate's 4 % back surface) at gaze 0: bright blobs other than P1, as offsets from
  P1, which are assumed to follow P1 with gaze (this approximation is written in the output). The visor is not
  modelled; blobs it causes stay "unexplained".
- Produces: `fit_halo(entries, frames_dir) -> dict(sigma_px, bloom_lambda_px, bloom_frac, level)`. The
  per-session model of the observed glint excess above the local iris is
  `peak*[(1-b)*exp(-r^2/2σ^2) + b*exp(-r/λ)]`. It is the measured stand-in for camera blur plus H.264 bloom, until
  Plan 4 simulates the chain. Then `halo_radius(peak, halo) -> float`: the r where the excess falls below `level`
  grey levels (default 3).
- Produces: `predict_glints(obs_frame, rig, ghosts, halo) -> list[dict(kind, led, u, v, peak, radius)]`. Kinds are
  P1-P4 and ghost. The peak is the measured one for an observed P1; otherwise `rel` x the session P1 peak.
- Produces: `glint_mask(shape, glints) -> np.uint8` (discs of `radius`), and
  `edge_crossing(glints, ellipse, band_px=6) -> list[float]`, the pupil-edge angles (frame convention) whose
  ±band annulus a predicted disc intersects.
- Output: `PLAN2/<session>/glints_report.json` and `glint_mask_sheet.png` (observed blobs red, predicted cyan, the
  predicted mask outline cyan, the threshold mask magenta). For each `extra` blob: the match (kind, error px)
  within 4 px, or "unexplained".

- [ ] **Step 1: Failing tests:** `test_purkinje_on_axis_coincide` (LED and camera on the axis → P1-P4 within 0.5 px
  of the apex projection); `test_p1_matches_glint_p1` (< 0.5 px); `test_p4_inverted` (an off-axis LED → P4 on the
  opposite side of the axis from P1); `test_halo_fit_recovers_synthetic` (σ 3, λ 8, b 0.2 → within 15 %);
  `test_mask_catches_dim_glint` (a synthetic glint with peak 180 < glint_th 200 next to the pupil edge: the threshold
  mask is empty there, the predicted mask covers it); `test_edge_crossing_flag` (a glint disc at 0.9 r, nasal 15° →
  the flagged angles include 10-25°).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Real-frame check (integration `test_bn_f530_crossing`).** On BN 06_L_Scratch f530, the predicted
  nasal P1 is within 4 px of the observed one, and `edge_crossing` flags nasal 10-25°.
- [ ] **Step 6: Run on both sessions.** Show Valentin `glint_mask_sheet.png`. Report the number of baby glints
  explained per kind and the number left unexplained.
- [ ] **Step 7: Commit** — "Unity eye plan 2: predicted glint mask (Purkinje, plate ghosts, fitted halo)".

### Task 6: Per-frame state (gaze, pupil, lid parameters)

**Files:**
- Create: `analysis/eyemodel/frame_state.py`
- Test: `analysis/tests/test_eyemodel_frame_state.py`

**Interfaces:**
- Consumes: `RigFit`, `solve_pose`, `geometry`, the `analyze()` output dict `o` (`up`, `cx`, `cy`, `Rr`, `ellipse`).
- Produces: `@dataclass FrameState(gazeX, gazeY, eye_uv, pupilR_mm, lidY0, lidCurv, lidTilt, lid_rms_mm, src: dict)`.
  `src` records the gaze source (limbus | pupil), the lid source (the GUI mode or "hand"), and the pupil source.
- Produces: `lid_params_from_curve(up_coef, cam, eye_uv, gaze_deg, sphere, eyeR=12.0, gap=0.02, half_span_px) ->
  (lidY0, lidCurv, lidTilt, rms_mm)`. It samples the image curve over the pupil ± half_span and back-projects each
  ray to its outermost hit on the eye surface (sclera sphere ∪ cornea sphere at this gaze) + gap. Then it fits
  `y = lidY0 - lidCurv*x^2 - lidTilt*x` by least squares in model mm (model +x, unflipped).
- Produces: `pupil_mag(renderer, rig) -> dict` (apparent/true pupil radius at gaze 0 and at ±15°, from 3x3 raster
  renders; cached in `PLAN2/<session>/pupil_mag.json`) and `pupil_true_mm(Rr_px, cam, gaze, mag) -> float`.
- Produces: `frame_state(o, glints, limbus_cal, eye_shift, rig, mag) -> FrameState | None`. It returns None when
  `o['up']` is None, when `o['ok']` is false, or when there is neither a limbus nor a pupil centre.

- [ ] **Step 1: Failing tests:** `test_gaze_sign` (a limbus centre displaced toward frame image left → gazeX > 0);
  `test_no_lid_returns_none`; `test_cl_uses_pupil_source` (limbus_cal None → `src["gaze"] == "pupil"`);
  `test_lid_roundtrip_render` (integration, skip if locked. Raster renders with lidY0 1.5, lidCurv 0.02, lidTilt
  ±0.05: project `info.lidMarginInner` with mirror=True, fit a parabola in px, then `lid_params_from_curve` recovers
  lidY0 ±0.05 mm, lidCurv ±10 %, lidTilt with the right sign ±0.01).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity eye plan 2: per-frame state (gaze, pupil, lid -> model params)".

### Task 7: Session shadow fit (lid thickness, LED size and distance, photometry)

**Files:**
- Create: `analysis/eyemodel/fit_shadow.py`
- Test: `analysis/tests/test_eyemodel_fit_shadow.py`

**Interfaces:**
- Consumes: `FrameState`, `RigFit`, `Renderer`, `renderer.edge_profile`, `pt_params`.
- Produces: `observed_darkening(gray, cx, cy, Rr, up_coef, glmask, half_cols=15) -> (rows_px, ratio)`. Along the
  centre column ±15 (glare pixels dropped), from the lid margin down to the pupil top, divide by the iris level at
  the same radius below the pupil (median).
- Produces: `predicted_darkening(res, state, cam, rows_px) -> ratio`, the render's factor mapped into frame px.
- Produces: `fit_session_shadow(frames: list[(gray, o, FrameState)], rig, renderer, grid=None, k_max=6) -> dict(best:
  {lidThick, ledSize, ledDist}, gamma, ambient, gain, table, per_frame)`. The default grid is lidThick {1.0, 1.5,
  2.0} x ledSize {2, 3, 4} x ledDist {16, 20, 25} mm (LEDs moved along their fitted directions). nolid renders are
  shared across lidThick. Per frame, a linear fit `I = A + G*f` (with gamma from {1.0, 1.5, 2.2} applied to I) gives
  the residual RMS. The best config minimizes the total. Before rendering, it prints the render count and hours
  (about 216 renders, about 1.2 h) and asks to continue.
- Output: `PLAN2/<session>/shadow_fit.json` and `darkening_profiles.png` (per frame: observed red, predicted cyan,
  the band's lower edge marked).

- [ ] **Step 1: Failing tests:** `test_observed_darkening_synthetic` (a synthetic band of known depth and edge → edge
  within 1 px, depth within 0.02); `test_fit_recovers_lid_thick` (FakeRenderer whose band width depends on lidThick
  → the true value wins); `test_photometry_linear` (I = 20 + 100 f → A 20 ±1, G 100 ±2); `test_no_shape_inputs` (the
  function never reads `o['nc']`, `o['prof']` or `o['pts']`: pass an `o` without them and it runs).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Fit both sessions** on the hand-drawn-lid frames, where the lid is within 1 Rr of the pupil top
  (Valentin may edit the frame list). Show him `darkening_profiles.png`.
- [ ] **Step 6: Commit** — "Unity eye plan 2: session shadow fit (lid thickness, LED size/distance, photometry)".

### Task 8: Shadow lookup table (build overnight, interpolate)

**Files:**
- Create: `analysis/eyemodel/shadow_lut.py`
- Test: `analysis/tests/test_eyemodel_lut.py`

**Interfaces:**
- Consumes: `FrameState`, `RigFit`, `shadow_fit.json`, `Renderer`, `edge_profile`.
- Produces: `default_grid(states: list[FrameState]) -> dict`. The axes span the 5-95 % range of the states
  (pilot frames plus every 30th frame of the session's clips): lidY0 5 values, lidTilt 3, lidCurv 2, gazeX 3,
  gazeY 3, pupilR 3. Angles are every 2° (180); offsets_mm are [-0.1, 0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6].
- Produces: `lut_cost(grid, s_per_render=20.0) -> dict(renders, hours, disk_gb)`. The default is 810 withlid +
  27 nolid = 837 renders, about 4.7 h per session, so both pilot sessions fit in one night.
- Produces: `build_lut(session, grid, rig, shadow_fit, renderer, max_hours=10.5, force=False) -> Path`. It refuses
  over budget unless forced. Each node is written to `LUT/<session>/nodes/<key>.npz` as soon as it is done
  (resumable: nodes that exist are skipped). At the end it writes `LUT/<session>/lut.npz` (the factor array
  `[lidY0, lidTilt, lidCurv, gazeX, gazeY, pupilR, angle, offset]`, the axes, the apparent pupil px per (gaze,
  pupilR), and the angular-bin noise per node) and `lut.json`. The JSON has `complete: true` plus provenance: the
  rig_fit and shadow_fit hashes, `unity_render.code_fingerprint()`, the grid, the date, and the server version.
- Produces: `class ShadowLUT` with `load(path)` (raises unless `complete`), `in_grid(state) -> bool`,
  `factor(state, angles_deg, offsets_mm) -> np.ndarray` (multilinear; NaN out of grid, never extrapolated), and a
  `version: str` property (a hash).

- [ ] **Step 1: Failing tests (FakeRenderer):** `test_lut_exact_at_nodes`; `test_lut_interpolates_linear` (a fake
  factor linear in lidY0 → the midpoint is exact); `test_out_of_grid_is_nan`; `test_lut_resume_after_crash` (the
  fake raises after 5 jobs; the rerun renders only the remaining nodes; the result equals an uninterrupted build);
  `test_lut_cost_refuses_over_budget`; `test_incomplete_lut_not_loadable`; `test_nolid_shared` (nolid jobs =
  gaze x pupil nodes only).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Smoke test on the real server:** a 2x1x1x1x1x2 grid at ptSamples 1024 (about 2 min). The profiles are
  finite, and the band lies above the pupil.
- [ ] **Step 6: Overnight run** (the Editor closed; Valentin told first). Command:
  `../.venv/Scripts/python.exe -m eyemodel.shadow_lut build CL_06012022_LEFT BN_070622_LEFT`. In the morning, check
  that `lut.json` says `complete: true` for both sessions and look at the per-node noise (median < 0.03).
- [ ] **Step 7: Commit** (code and tests only; the LUT stays on D:) — "Unity eye plan 2: path-traced shadow lookup table".

### Task 9: Overlay module (exclude / undo / no model)

**Files:**
- Create: `analysis/eyemodel/shadow_overlay.py`
- Test: `analysis/tests/test_eyemodel_overlay.py`

**Interfaces:**
- Consumes: `ShadowLUT`, `frame_state`, `predict_glints`, `glint_mask`, `edge_crossing`, the RigFit loaded per
  session (`session_for_clip(clip_path) -> str | None` in `sessions.py`).
- Produces: `@dataclass ModelSettings(excl_below=0.40, undo_below=0.98, ambient=None (None = session A),
  annulus_mm=(-0.1, 0.6))`.
- Produces: `model_for_frame(gray, o, clip, frame, settings) -> dict`. The dict holds: `state` (FrameState | None);
  `f_edge` (N,) at `o['pts']`; `excl`, `undo` and `nomodel` (N, bool); `illum` (H x W float32: 1 outside the
  annulus, the factor inside, NaN where < excl_below); `glint_pred` (uint8 mask); `crossing` (angles); and
  `lut_version`. The masks partition the points exactly: `excl` for f < excl_below, `undo` for
  excl_below <= f < undo_below, `nomodel` for NaN.
- Produces: `undo_image(gray, illum, ambient, undo_below) -> np.float32`. Where illum is finite and < undo_below,
  `A + (I - A)/f`; elsewhere unchanged; clipped to [0, 255].
- Produces: `draw_overlay(bgr, m) -> bgr`: excluded points as red x, undone points orange, no-model points grey, the
  f = 0.5 contour cyan, predicted glints as cyan circles, and a text line with the LUT version and the state source.

- [ ] **Step 1: Failing tests:** `test_thresholds_partition`; `test_undo_identity_when_factor_one`;
  `test_undo_bounded` (f = excl_below + 1e-3 → finite, ≤ 255); `test_nomodel_when_out_of_grid`;
  `test_no_state_no_change` (state None → all points `nomodel`, illum all ones, glint_pred empty);
  `test_no_lut_for_clip` (a clip of another subject → `nomodel` everywhere, with a message, no exception).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** (loaded LUTs and rigs cached per session in the module).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity eye plan 2: shadow/glint overlay module".

### Task 10: Minimal GUI integration (default OFF)

**Files:**
- Modify: `analysis/iris_inspect_qt.py`: the `analyze()` signature and its glare and intensity sections; a new
  "Unity model" control section; `_paramsDict` and its restore; the right-pane drawing; the analyze call site in
  `redraw`.
- Test: `analysis/tests/test_gui_model_hooks.py`, `analysis/tests/data/analyze_golden_bn.npz` (created in step 1)

**Interfaces:**
- Consumes: `shadow_overlay.model_for_frame`, `undo_image`, `draw_overlay`, `ModelSettings`.
- Produces: `analyze(..., illum=None, glint_pred=None)`. With `glint_pred`, the mask is ORed into `gl` before
  `_occluded`. With `illum`, the intensity boundary runs on `undo_image(...)`, every point at a NaN `illum` is
  MISSING, and `o['model_excl']` records those points. Both None → behaviour identical to today.
- GUI: checkboxes "model shadow overlay", "predicted glint mask (model)" (shown in the right pane next to the
  magenta threshold mask, cyan outline) and "apply model to measures" (tooltip: "only after the pilot is approved"),
  all default OFF. Sliders "exclude below" (0-100 %, 40), "undo below" (0-100 %, 98), "model ambient" (0-255,
  session value). A status label shows the LUT version or "no LUT for this clip". Pass 1 = the normal analyze.
  With "apply" ON, pass 2 = analyze with `illum` / `glint_pred` from pass 1's lid, pupil and gaze.
- Settings keys (in the record and restored with default OFF): `model_shadow_show`, `model_glint_mask_show`,
  `model_apply`, `model_excl_below_pct`, `model_undo_below_pct`, `model_ambient`, `model_lut_version`.

- [ ] **Step 1: Golden first, before any edit:** save `analyze()` outputs (`pts`, `miss`, `nc`, `up`, `prof`) for 3
  BN frames (incl. 06_L_Scratch f530) with the GUI defaults, via `import iris_inspect_qt`.
- [ ] **Step 2: Failing tests:** `test_analyze_unchanged_without_model` (the golden matches with the new defaults);
  `test_analyze_excludes_nan_illum` (a NaN strip over the top of the pupil → those points are missing and in
  `o['model_excl']`); `test_glint_pred_ors_into_mask` (a predicted disc where no pixel exceeds glint_th → the
  points whose ray crosses it are missing); `test_params_dict_has_model_keys` (a static check: the keys appear in
  the `_paramsDict` source and the restore uses defaults that are OFF).
- [ ] **Step 3: Run** → FAIL (the golden test passes; the others fail).
- [ ] **Step 4: Implement** (the smallest diff; all model logic stays in `shadow_overlay.py`).
- [ ] **Step 5: Run** → PASS, and also `tests/` as a whole.
- [ ] **Step 6: Commit** — `git add analysis/iris_inspect_qt.py analysis/tests/test_gui_model_hooks.py
  analysis/tests/data/analyze_golden_bn.npz` (check `git diff --cached` first: the file already has uncommitted
  edits from other work. If they are present, stop and ask the coordinator before committing them together);
  "GUI: Unity model overlay + predicted glint mask (default OFF)". Tell Valentin that a restart picks it up. Do not
  restart the GUI for him.

### Task 11: Validation pages for Valentin

**Files:**
- Create: `analysis/eyemodel/validate_plan2.py`
- Test: `analysis/tests/test_eyemodel_validate.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `validate(session) -> Path` into `PLAN2/<session>/validation/`. Per pilot frame, one PNG with three
  panels: the real frame | a model raster render (fitted camera, LEDs, lid, gaze, pupil; flipped to frame
  orientation; same crop) | the real frame with `draw_overlay` plus the observed glints (red) vs predicted (cyan).
  Next to each: the darkening profiles (observed red, predicted cyan). Also `report.json` with: glint residual
  median and 90th percentile px per LED; the baby glints explained n/N per kind; the band lower edge error in px and
  the profile RMS per frame; the out-of-grid fraction over the session's clips; and the `edge_crossing` frames.
  Every number is reported, none is a pass or fail gate. Guide values: glint median ≤ 3 px, band edge ≤ 5 px.
- Produces: `index.html`, a plain page that lists the panels in frame order for scrolling.

- [ ] **Step 1: Failing test:** `test_report_fields` (fake inputs → every field above is present and finite or
  explicitly null).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Run both sessions.** Open `index.html` for Valentin and get his verdict per session and per frame.
  Record it verbatim in `PLAN2/<session>/verdict.json` (his words, the date). The "apply" checkbox stays a
  candidate until he approves.
- [ ] **Step 6: Commit** — "Unity eye plan 2: validation pages + report".

---

Out of scope (later plans): the pose-corrected pupil and glint-shadow use in the measures (Plan 3), the video-chain
simulation that replaces the fitted halo (Plan 4), and the new-system proposal and sphincter model (Plan 5).
