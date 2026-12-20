# Unity Eye (Plan 2 of 5): rig fit, predicted glints, shadow lookup table, GUI overlay

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fit the Unity eye rig (camera, LEDs, lid thickness, LED size) to our pilot frames (CL_06012022 and
BN_070622, LEFT eye). Then predict per frame (a) the corneal glints and their secondary "baby" glints as a mask
and (b) the path-traced lid shadow factor along the pupil edge, read from an overnight lookup table. Show both
in the Iris Inspector as overlays that are OFF by default. Valentin judges them by eye: real frame | model render.

**Architecture (revised 2026-12-20, Valentin):** the **inner loops run in Unity C#**, inside the persistent render
server, as long-running **jobs**:
- `fit_rig`: glint prediction by raycast and analytic reflection on the cornea, with an optimiser in C#.
- `frame_states`: per-frame pose, lid parameters and predicted glints for whole clips.
- `fit_shadow` and `build_lut`: path-traced renders to RenderTextures, AsyncGPUReadback, sampled at the pupil-edge
  points. No PNG/EXR per iteration, and one LUT file with a checkpoint.

**Python** does the data side: it reads video frames and measures the observed glints, lid curves and darkening
profiles. It sends them to a job **once, batched**, receives the fitted parameters and tables, and does the GUI
overlay and the validation pages. The GUI never needs Unity running: it reads the tables and the LUT, and does
only cheap geometry and interpolation in numpy, which is cross-checked against Unity.

**Tech Stack:** Unity 6000.5.1f1, HDRP 17.5 path tracer (DXR, RTX 3060 Ti), C#, Unity Test Framework (EditMode,
`-runTests`); Python 3.11 (`SMI_Pupillometry/.venv`), numpy, scipy (`RegularGridInterpolator`), opencv, pytest;
`pupil_detectors.Detector2D` through `iris_inspect_qt.analyze`.

**Spec:** `docs/superpowers/specs/2026-12-20-eye-light-shadow-model-design.md`. Also read
`docs/superpowers/specs/2026-12-20-refraction-spike-result.md` and Plan 1
(`docs/superpowers/plans/2026-12-20-unity-eye-rig-plan1.md`).

**Prerequisites (being finished by another agent; assume they exist):** (1) the lid rests on the eye surface:
`lidGap` 0.02 mm, conforming to the cornea at the current gaze (`RigParams.lidGap`; `info.lidMarginInner` is the 3D
margin polyline). (2) The persistent Unity **render server**: start once, a job folder, a heartbeat,
`render(params)` / `render_many(list)` / `stop_server()` from Python. The Editor cannot be open while it runs.
Task 1 extends it with **job kinds**. If the server's dispatch differs from what Task 1 assumes, adapt Task 1 only;
every later task uses Task 1's interfaces.

## Global Constraints
- Python tests run from `analysis/`: `../.venv/Scripts/python.exe -m pytest tests/<file> -v`. Unity tests run as
  EditMode tests through `analysis/tests/unity_tests.py::run_editmode(filter)`, which wraps `Unity.exe -batchmode
  -projectPath unity_eye -runTests -testPlatform EditMode -testFilter <f> -testResults <xml>` and needs the server
  stopped and the Editor closed. Write the failing test first in every task.
- Commits are local only; never push. `git add` only the task's files (with their `.meta`). Never stage
  `eye_image.bmp`, `Library/`, `Temp/`, `Logs/`, `UserSettings/`. Commit messages end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Read-only:** everything under `C:\Komisaruk_Lab`. `D:/Komisaruk_Lab/Iris Study/GUI_RECORDS` may be **read**
  (hand-drawn lids `lidref_f*.npz`, as `LID_BENCH/s71_lid_bench.py` does) but never written, moved or touched.
  `eye_image.bmp` is never touched.
- Derived data goes to `D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/`: `PLAN2/<session>/` (observations, fits,
  tables, reports, pages); `LUT/<session>/lut.npz` (one file per session). Sessions: `CL_06012022_LEFT`,
  `BN_070622_LEFT`.
- No per-iteration files: inside a job, images live in RenderTextures and are read with `AsyncGPUReadback`. The
  only files a job writes are its result, its progress/heartbeat, and its checkpoint.
- Frames come from `D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/<subject>/*.mp4`, read **sequentially** (cv2 seeking
  is unreliable on the Cloner H.264). Detector2D is stateful: warm it on 8 preceding frames.
- **Orientation:** in our frames, image left = the subject's left (mirrored). LEFT eye: nasal = image right. In
  the model, +x = the subject's left, and the unflipped virtual render shows +x at image right. The flip lives in
  `EyeGeometry.cs` and its Python mirror `geometry.py` only. Every job input and output is in **frame** pixels.
- Model units are mm and degrees. Eye radius 12 mm, cornea IOR 1.376. `+gazeX` turns the cornea toward +x (the
  subject's left = frame image left). `+gazeY` is up.
- Shadow method = the **HDRP path tracer**: geometric refracting cornea (double-sided, alpha 0, refraction model
  Sphere), emissive LED spheres, 4096 spp, 720x540. Never use the eye-shader illumination for shadows: it is
  0.69 mm off. `maximumSamples` above 4096 rendered black in batch mode.
- Gaze comes from the **limbus** (calib v6 plus eye shift), never from the pupil. Exception: CL has no v6 limbus, so
  it uses the pupil centre plus eye shift, flagged `src="pupil"` on every frame.
- Anti-goals (spec section 4): undo only where the factor is >= the exclude threshold; below it, exclude, never
  fill. Fit only on glints and below-lid darkening, **never on shape results** (nc, r(theta)). Every excluded,
  undone or masked point is recorded and shown. The model changes measures only through the "apply" checkbox,
  default OFF, until Valentin approves the pilot.
- Human in the loop: every automatic step writes a picture Valentin can judge (observed red, model cyan) and has an
  override (an edited JSON or a GUI control). Thresholds are his call; the defaults below are starting values.
- The lid is behind the `LidSpec` / `ILidModel` interface (Task 2). The LUT axes and every job use LidSpec, never the
  shell's internals, so that a head-model lid with lashes can replace the shell later (Task 13).
- Do not restart, drive, or run offscreen GUI tests against Valentin's running Iris Inspector (`analysis/_live/` is
  shared). GUI edits take effect when he restarts it.

## Review Focus
1. **Mirror sign errors** (nasal/temporal glint swap, lid tilt sign, gaze sign): one convention, pinned in C# and
   Python. Tests: `EyeGeometryTests.MirrorFlipAndGazeSign` (Task 2), `test_geometry_matches_unity` (Task 2),
   `test_glint_sides_left_eye` (Task 3), `FrameStateTests.LidSpecRoundtrip` (Task 6).
2. **A frame outside the LUT grid** (lid far above or over the pupil, extreme gaze, half blink): the factor is NaN,
   and the frame's points are marked "no model" (grey). They are neither excluded nor undone, and nothing is
   extrapolated. Tests: `test_out_of_grid_is_nan` (Task 9), `test_nomodel_when_out_of_grid` (Task 10).
3. **The overnight job is interrupted** (crash, Editor opened, reboot): a rerun resumes from the checkpoint, renders
   only nodes not yet done, and an incomplete LUT is never loaded. Tests: `LutJobTests.ResumeFromCheckpoint`
   (Task 9), `test_incomplete_lut_not_loadable` (Task 9).
4. **Missing, extra or merged glints** (a glint inside the pupil, a baby glint taken for a main glint, BN
   06_L_Scratch f530): a bad frame must not drag the LED fit, and the predicted mask covers a glint below the
   brightness threshold. Tests: `test_glint_extra_and_missing` (Task 3), `RigFitTests.RobustToSwappedGlints`
   (Task 5), `test_mask_catches_dim_glint` (Task 7).
5. **No state for a frame** (lid fit failed, lid mode off, no limbus and no pupil): with "apply" ON, the measures are
   identical to "apply" OFF and the overlay says "no model". Test: `test_no_state_no_change` (Task 10).

---

### Task 1: Job framework in the render server, Python client, Unity test runner

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/IrisModel.Editor.asmdef` (references the HDRP runtime and core
  assemblies the existing scripts use). Create `unity_eye/Assets/IrisModel/Tests/Editor/IrisModel.Tests.asmdef`
  (Editor only; references `IrisModel.Editor`, `UnityEngine.TestRunner`, `UnityEditor.TestRunner`, nunit;
  `UNITY_INCLUDE_TESTS`).
- Create: `unity_eye/Assets/IrisModel/Editor/Jobs/IJob.cs`, `JobRegistry.cs`, `EchoJob.cs`
- Modify: the render server's C# loop (prerequisite 2): dispatch by `kind`.
- Create: `analysis/eyemodel/server_client.py`, `analysis/tests/unity_tests.py`
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/JobRegistryTests.cs`, `analysis/tests/test_server_client.py`

**Interfaces:**
- Produces (C#): `interface IIrisJob { string Kind { get; } IEnumerator Run(JobContext ctx); }`. Here
  `JobContext { string InputJson; string OutDir; void Progress(float frac, string msg); string CheckpointPath;
  bool CancelRequested; void Result(string json); }`. `Run` is a coroutine-style enumerator so that long jobs
  yield to the server loop (heartbeat, GPU frames). `JobRegistry.Get(kind)` finds jobs by reflection over `IIrisJob`.
- Produces (Python): `submit(kind: str, payload: dict, timeout_s: float, on_progress=None) -> dict`. It writes one
  job file, waits for the result, and raises `JobFailed(log tail)` / `TimeoutError` / `ProjectLocked`.
  `submit_many(kind, payloads: list[dict]) -> list[dict]` sends one job file with a list.
- Produces: `unity_tests.run_editmode(filter: str) -> list[dict(name, result, message)]`, which parses the NUnit XML
  and skips with a clear message if the Editor or the server holds the project.

- [ ] **Step 1: Failing tests:** EditMode `JobRegistryTests.FindsEchoJob`, `EchoJobReturnsInput`; pytest
  `test_client_echo` (integration: `submit("echo", {"a": 1})` returns `{"a": 1}`, plus at least one progress
  callback), `test_client_timeout` (an echo with `sleep_s` 5 and `timeout_s` 1 → TimeoutError, and the server is
  still alive afterwards), `test_run_editmode_reports` (it runs the two EditMode tests and both pass).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Check that Plan 1's tests still pass after the asmdef split
  (`tests/test_unity_rig.py`, `tests/test_unity_render.py`).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity eye plan 2: job framework in the render server + Python client + EditMode runner".

### Task 2: Eye geometry, conventions, and the lid interface

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/EyeGeometry.cs`, `unity_eye/Assets/IrisModel/Editor/Lid/LidSpec.cs`,
  `Lid/ILidModel.cs`, `Lid/ShellLid.cs` (wraps `LidBuilder`; no change to its geometry)
- Modify: `RigParams.cs` (add `lidModel = "shell"` and `lash` = a `LashSpec`), `RigBuilder.cs` (build the lid through
  `ILidModel`)
- Create: `unity_eye/Assets/IrisModel/Editor/Jobs/GeometryProbeJob.cs`, `analysis/eyemodel/geometry.py`
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/EyeGeometryTests.cs`, `analysis/tests/test_eyemodel_geometry.py`

**Interfaces:**
- Produces (C#) `EyeGeometry`:
  - `struct Cam { float fPx, distMm; int w, h; }`
  - `Vector2 ModelToFrame(Vector3 p, Cam c, Vector2 eyeUv, bool mirror = true)`: `u = eyeU ∓ f*x/(z+dist)`, minus
    with mirror; `v = eyeV - f*y/(z+dist)`. `Ray FrameToRay(...)` is the inverse.
  - `Vector3 GazeDir(gx, gy)`: the same rotation as `RigBuilder` (gaze 0 = -z).
  - `(float centreDist, float R) CorneaSphere(eye)`: least-squares sphere through the cornea mesh vertices.
  - `string InCup(Vector3)`: `GoggleBuilder.CheckInCup`.
  - `Vector3? EyeSurfaceHit(Ray, gaze, gap)`: raycast on the eye MeshCollider, outermost hit, + gap along the normal.
- Produces (C#):
  - `[Serializable] class LidSpec { float lidY0, lidCurv, lidTilt, lidThick; LashSpec lash; }`, where
    `LashSpec { bool enabled=false; float length=8, count=80, curl=0.3, thick=0.08; }` (mm). The shell ignores the
    lashes; the head model (Task 13) uses them.
  - `interface ILidModel { GameObject Build(LidSpec s, RigParams p, Transform root); Vector3[] Margin { get; }
    IEnumerable<Renderer> ShadowCasters { get; } }`
  - `ShellLid : ILidModel`
  - `RigParams.lidModel` = "shell" | "head" ("head" throws NotImplemented until Task 13).
- Produces (Python) `geometry.py`, only what the GUI needs: `Cam`, `model_to_frame`, `frame_to_ray`,
  `eye_surface_hit_spheres(ray, gaze, sphere_params, gap)` (sclera sphere ∪ cornea sphere), and
  `lid_spec_from_curve(up_coef, cam, eye_uv, gaze, sphere_params, half_span_px) -> (lidY0, lidCurv, lidTilt, rms_mm)`.
  This last one back-projects the image curve onto the eye surface and fits `y = lidY0 - lidCurv*x^2 - lidTilt*x`
  in model mm.
- Produces: job `geometry_probe` (input: points, rays, gazes; output: the C# results, for cross-checks) and
  `session_geometry.json` (cornea sphere, sclera radius, mesh name) written by the job, which Python reads.

- [ ] **Step 1: Failing tests:** EditMode `MirrorFlipAndGazeSign` (+x lands at frame u < eyeU with mirror; gazeX +20
  moves the cornea apex to frame image left), `CorneaSphereNearLeGrand` (R 7.86 ±0.15 mm, as the spike's numbers
  predict), `InCupRejectsBehindEye`, `ShellLidMatchesLidBuilder` (same margin as Plan 1 within 1e-4 mm). Pytest
  `test_geometry_matches_unity` (integration: 50 random rays/gazes through `geometry_probe`; Python projection and
  sphere hits agree with C# within 1e-3 px / 0.02 mm; the sphere-vs-mesh gap is reported).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS, together with Plan 1's tests (the lid geometry is unchanged).
- [ ] **Step 5: Commit** — "Unity eye plan 2: eye geometry + conventions (C#/Python) + LidSpec/ILidModel".

### Task 3: Observations from our frames (Python, the data side)

**Files:**
- Create: `analysis/eyemodel/sessions.py`, `analysis/eyemodel/glints.py`, `analysis/eyemodel/observations.py`
- Test: `analysis/tests/test_eyemodel_observations.py`

**Interfaces:**
- Produces: `SESSIONS: dict[str, dict]`. `CL_06012022_LEFT` uses clips `..._03_L_Pupil`, `..._08_L_Nipple`.
  `BN_070622_LEFT` uses `..._01_Start_Baseline`, `..._05_R_Scratch`, `..._06_L_Scratch`, plus a forced frame
  `06_L_Scratch` f530. `session_for_clip(path) -> str | None`.
- Produces: `limbus_cal_for(clip, frame)` and `eye_shift_for(clip, frame)`. They mirror `Main._limbusCal`'s
  clip → source part → `analysis/_cache/calib_*.npz` mapping (read it; do not edit the GUI) and return None where
  absent.
- Produces: `detect_glints(gray, cx, cy, Rr, glint_th=200, small_th=150, eye="LEFT", max_dist=3.0) -> dict` with
  `nasal`, `temporal` = `{u, v, area, peak}` or None, and `extra` = baby-glint candidates.
- Produces: `observed_darkening(gray, cx, cy, Rr, up_coef, glmask, half_cols=15) -> (rows_px, ratio)`. Along the
  centre column ±15 with glare dropped, from the lid margin to the pupil top, divide by the iris level at the same
  radius below the pupil.
- Produces: `build(session, n_auto=40) -> Path`, which writes `PLAN2/<session>/observations.json` (the **pilot**
  payload for `fit_rig` / `fit_shadow`) + `frames/*.png` + `contact_sheet.png`. Per frame: `clip, frame, lid_src,
  lid_coef, ellipse, Rr, limbus (x,y,R,src), eye_shift, glints, darkening, use`. Hand-drawn lids use the true-frame
  recovery of `LID_BENCH/s71_lid_bench.py`. `analyze` is called through `import iris_inspect_qt as IQ` with the GUI
  defaults (dark_off 25, glint_th 200, glare_pad 28, gradient, lid_mode "margin").
- Produces: `build_clip_obs(clip, every=1) -> Path`, which writes `PLAN2/<session>/clip_obs/<clip>.npz` (per frame:
  pupil centre/Rr, limbus, eye shift, glints, lid_coef by the GUI default mode). This is the input for the
  `frame_states` job (Task 6).

- [ ] **Step 1: Failing tests:** `test_glint_sides_left_eye`; `test_glint_extra_and_missing` (one main blob + one
  small blob → temporal None, the small one only in `extra`); `test_observed_darkening_synthetic` (edge ±1 px,
  depth ±0.02); `test_limbus_cal_bn_finite` (BN 05_R_Scratch frame 100 → R in 330-430 px);
  `test_build_writes_entries` (integration, BN, `n_auto=4`: the hand-drawn frames are `lid_src "hand"` and f530 is
  present).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Build both sessions.** Open the contact sheets for Valentin. He sets `use: false` on frames he rejects.
- [ ] **Step 6: Commit** — "Unity eye plan 2: observations from frames (glints, lids, darkening)".

### Task 4: Glint optics in C# (P1 on the cornea mesh, P2-P4, plate ghosts)

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/Optics/GlintOptics.cs`, `Optics/PlateGhosts.cs`
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/GlintOpticsTests.cs`

**Interfaces:**
- Produces: `Vector2? GlintP1(Vector3 led, Cam c, Vector2 eyeUv, Vector2 gaze, EyeRig rig)`. The specular point on
  the **cornea mesh** (`Physics.Raycast` on a MeshCollider; normal interpolated from `RaycastHit.barycentricCoordinate`
  over the vertex normals). It is solved by a 2D LM on the frame pixel, starting from the analytic-sphere solution
  `GlintP1Sphere(...)`, which is also exposed. It returns null when the reflection is occluded by the lid
  (a raycast against `ILidModel.ShadowCasters`).
- Produces: `Dictionary<string, (Vector2 uv, float rel)> Purkinje(led, c, eyeUv, gaze, eye)` for P1-P4. P1 is the
  mesh one; P2-P4 use Le Grand spheres placed along the gaze axis: cornea back R 6.5 at 0.55 mm; lens front R 10.2
  at 3.6 mm; lens back R -6.0 at 7.6 mm; indices 1.3771 / 1.3374 / 1.42 / 1.336. Exact sphere ray tracing;
  `rel` = the Fresnel normal-incidence intensity relative to P1.
- Produces: `PlateGhosts.Measure(RigParams p, EyeRig rig) -> List<(string led, Vector2 duv, float rel)>`. One
  side-camera raster render of the plate's 4 % back surface at gaze 0, read with AsyncGPUReadback. Bright blobs
  other than P1 are recorded as offsets from P1; that they follow P1 with gaze is an approximation, recorded in the
  output. The visor is not modelled.
- `EyeRig` = the built scene handles (eye collider, cornea, lid, camera), built once per job.

- [ ] **Step 1: Failing EditMode tests:** `P1OnAxisAtApex` (< 0.1 px), `P1MeshMatchesSphere` (< 0.5 px over gaze
  ±20°), `PurkinjeOnAxisCoincide` (< 0.5 px), `P4Inverted` (an off-axis LED → P4 on the opposite side of the axis
  from P1), `P1OccludedByLid` (lidY0 below the glint → null), `PlateGhostsFound` (integration, GPU; ≥ 1 ghost per LED
  and finite offsets).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity eye plan 2: glint optics in C# (mesh P1, Purkinje P2-P4, plate ghosts)".

### Task 5: Rig fit job (camera + LEDs from glints, optimiser in C#)

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/Optim/Lm.cs`, `Optim/NelderMead.cs`, `Jobs/FitRigJob.cs`
- Create: `analysis/eyemodel/fit_rig.py` (the client: submit, save, draw the sheets)
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/OptimTests.cs`, `RigFitTests.cs`; `analysis/tests/test_eyemodel_fit_rig.py`

**Interfaces:**
- Produces (C#): `Lm.Solve(Func<double[], double[]> residuals, double[] x0, double[] lo, double[] hi, Loss loss =
  SoftL1(3.0)) -> (double[] x, double cost, int iters)` and `NelderMead.Minimize(...)` (for the 1D/3D grid
  refinements).
- Produces: job `fit_rig`. Input: `observations.json` frames with `use`, eye "LEFT", `R_limbus_px`,
  `dist_bounds [40,120]`, `led_dist_mm 20`. The unknowns:
  - global: each LED's direction (azimuth, elevation) from the eye centre at a fixed distance (glints fix the
    direction, not the distance; Task 8 fits the distance);
  - per frame: gaze (2) and eye-centre frame position (2), from the limbus (or the pupil for CL) and the visible
    glints. This is the limbus-minus-glint (PCCR) relation, slip-invariant;
  - camera: `fPx = R_limbus_px * (dist - irisZ)/irisR`, with `dist` profiled in 5 mm steps.
  
  LEDs must pass `InCup`. Output (`Result`): `rig_fit.json` with `cam`, `leds[{name,x,y,z,size}]`, `seg_eye_uv`,
  `frames[{clip,frame,gazeX,gazeY,eye_uv,res_nasal_px,res_temporal_px,src}]`, `dist_profile[[dist,rms]]`.
- Produces (Python): `fit_rig.run(session) -> Path`. It submits once and writes `rig_fit.json`,
  `glint_residuals.csv` and `glint_fit_sheet.png` (observed red, predicted cyan). CL takes `R_limbus_px` as the
  median `IQ.limbus_fit` R over its pilot frames.

- [ ] **Step 1: Failing tests:** EditMode `LmFitsRosenbrock`, `SoftL1DownweightsOutlier`, `RecoversSyntheticRig`
  (known LEDs, dist 70, 30 frames of gaze ±15°, 0.5 px noise → LED directions within 1°, best dist within 10 mm),
  `RobustToSwappedGlints` (one frame swapped → within 1.5°, and that frame has the largest residual). Pytest
  `test_fit_rig_job_bn` (integration: BN observations → all residual medians finite, the file written).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Fit both sessions.** Show Valentin `glint_fit_sheet.png` and the dist profile. A flat profile means
  the camera distance is not identifiable from the glints. Report that, keep the bound, and do not pick a value
  silently.
- [ ] **Step 6: Commit** — "Unity eye plan 2: rig fit job (LM in C#) + Python client".

### Task 6: Frame-states job (pose, LidSpec, pupil, predicted glints for whole clips)

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/Jobs/FrameStatesJob.cs`, `analysis/eyemodel/frame_states.py`
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/FrameStateTests.cs`; `analysis/tests/test_eyemodel_frame_states.py`

**Interfaces:**
- Consumes: `rig_fit.json`, `clip_obs/<clip>.npz` (sent as a binary sidecar with the job; one job per clip).
- Produces: job `frame_states`. Per frame it computes:
  - pose (the `FitRigJob` per-frame solve, with globals fixed);
  - `LidSpec` from `lid_coef`: back-projection with `EyeSurfaceHit` at this frame's gaze, then the least-squares
    margin fit;
  - `pupilR_mm`: the apparent Rr corrected by the cornea magnification, measured once per job from 3x3 raster
    renders by readback;
  - the predicted P1-P4 and ghosts, as frame uv + rel.
  
  It writes **one** `frame_states/<clip>.npz` with arrays `gazeX, gazeY, eye_u, eye_v, lidY0, lidCurv, lidTilt,
  lid_rms_mm, pupilR_mm, src_gaze, glints[n, k, (u,v,rel,kind)]`. NaN marks a frame with no state (no lid, no
  pupil, no limbus/pupil centre).
- Produces (Python): `frame_states.run(session)` and `load(clip) -> FrameTable` with
  `state(frame) -> FrameState | None` and `glints(frame) -> list[dict]`.

- [ ] **Step 1: Failing tests:** EditMode `LidSpecRoundtrip` (render-free: ShellLid with lidY0 1.5, lidCurv 0.02,
  lidTilt ±0.05 → project `Margin` with mirror → a parabola in px → back to LidSpec: lidY0 ±0.05 mm, lidCurv ±10 %,
  tilt sign right ±0.01), `GazeSignFromLimbus` (limbus displaced to frame image left → gazeX > 0),
  `NoLidGivesNaN`. Pytest `test_python_lidspec_matches_job` (Python `lid_spec_from_curve` agrees with the job within
  0.03 mm on 20 BN frames), `test_cl_src_pupil`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS; then run the job on every clip of both sessions.
- [ ] **Step 5: Commit** — "Unity eye plan 2: frame-states job (pose, LidSpec, pupil, predicted glints)".

### Task 7: Predicted glint mask (Python: halo, mask, edge crossing, baby-glint report)

**Files:**
- Create: `analysis/eyemodel/glint_mask.py`
- Test: `analysis/tests/test_eyemodel_glint_mask.py`

**Interfaces:**
- Consumes: `FrameTable.glints(frame)`, `observations.json`.
- Produces: `fit_halo(observations, frames_dir) -> dict(sigma_px, bloom_lambda_px, bloom_frac, level=3)`. The
  per-session fit of the observed glint excess above the local iris is
  `peak*[(1-b)exp(-r^2/2σ^2) + b exp(-r/λ)]`: the measured stand-in for blur plus H.264 bloom until Plan 4. Then
  `halo_radius(peak, halo) -> float`.
- Produces: `glint_mask(shape, glints, halo, p1_peak) -> np.uint8`. The peak is the measured one for a visible P1;
  otherwise `rel x p1_peak`.
- Produces: `edge_crossing(glints, halo, ellipse, band_px=6) -> list[float]`: the frame angles where a predicted disc
  meets the pupil edge ± band.
- Produces: `report(session) -> Path`, which writes `glints_report.json` (each `extra` blob matched to a kind within
  4 px, or "unexplained"; counts per kind) and `glint_mask_sheet.png` (observed red, predicted cyan, the predicted
  mask outline cyan, the threshold mask magenta).

- [ ] **Step 1: Failing tests:** `test_halo_fit_recovers_synthetic` (σ 3, λ 8, b 0.2 → within 15 %);
  `test_mask_catches_dim_glint` (peak 180 < glint_th 200 next to the pupil edge: the threshold mask misses it, the
  predicted mask covers it); `test_edge_crossing_flag` (a disc at 0.9 r, nasal 15° → flags include 10-25°);
  `test_bn_f530_crossing` (integration: the predicted nasal P1 within 4 px of the observed, crossing flagged).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS; produce the reports for both sessions and show Valentin the sheets.
- [ ] **Step 5: Commit** — "Unity eye plan 2: predicted glint mask (halo fit, edge crossing, baby-glint report)".

### Task 8: Shadow sampler on the GPU + session shadow fit job

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/Shadow/ShadowSampler.cs`, `Shadow/IShadowSampler.cs`,
  `Jobs/FitShadowJob.cs`
- Create: `analysis/eyemodel/fit_shadow.py` (the client and the profile sheet)
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/ShadowSamplerTests.cs`, `FitShadowTests.cs`;
  `analysis/tests/test_eyemodel_fit_shadow.py`

**Interfaces:**
- Produces: `interface IShadowSampler { IEnumerator Sample(RigParams p, LidSpec lid, float[] anglesDeg, float[]
  offsetsMm, ShadowSample result); }`. `ShadowSample` holds `float[nA, nO] factor`, `float apparentPupilPx`,
  `float noise`, and `float[] columnProfile` (the centre column ±15, for the fit). `ShadowSampler` is the real
  implementation:
  - path-traced withlid and nolid into RenderTextures, accumulating until `ptSamples`, read by AsyncGPUReadback;
  - the pupil edge = the inner boundary of the iris mask in the nolid image;
  - the factor sampled along rays from the apparent pupil centre at edge + offset (mm at the iris plane), averaged
    over ±1° wedges;
  - angles in the frame convention;
  - the nolid result cached per (gaze, pupil, LEDs).
  
  `FakeShadowSampler(Func<LidSpec, RigParams, float[,]>)` is the test double.
- Produces: job `fit_shadow`. Input: `rig_fit.json` + the pilot frames' FrameState and observed darkening, with
  `k_max` 6 frames. The grid: lidThick {1.0, 1.5, 2.0} x ledSize {2, 3, 4} x ledDist {16, 20, 25} mm along the
  fitted directions. Per frame, the photometry `I = A + G*f` (I with gamma from {1.0, 1.5, 2.2}) by linear least
  squares in C#; the best config minimizes the total RMS. Before rendering, it reports the planned render count and
  hours (about 216, about 1.2 h) in the progress; the Python client asks to continue. Output: `shadow_fit.json`
  (best, gamma, A, G per frame, the table, the predicted profiles).
- Produces: job `shadow_probe` (one sampler call → JSON; for the cross-check test).
- Produces (Python): `fit_shadow.run(session)`, which draws `darkening_profiles.png` (observed red, predicted cyan,
  the band's lower edge marked).

- [ ] **Step 1: Failing tests:** pytest `test_sampler_matches_exr_pipeline` (integration, GPU: the job
  `shadow_probe` (one `ShadowSampler` call, returned as JSON) and Plan 1's EXR harness on the same params; the
  readback factor agrees with `unity_render.shadow_factor` at the same points within 0.02); EditMode `PhotometryLinear` (I = 20 + 100 f → A ±1,
  G ±2), `FitRecoversLidThick` (FakeShadowSampler where the band width depends on lidThick → the true value wins),
  `FitUsesNoShapeInputs` (the input schema has no nc/prof/pts fields; extra fields are rejected).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Fit both sessions** on frames where the lid is within 1 Rr of the pupil top (Valentin may edit the
  list). Show him `darkening_profiles.png`.
- [ ] **Step 6: Commit** — "Unity eye plan 2: GPU shadow sampler + session shadow fit job".

### Task 9: LUT job (one file, checkpointed) + Python loader

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/Jobs/BuildLutJob.cs`, `unity_eye/Assets/IrisModel/Editor/Shadow/NpzWriter.cs`
- Create: `analysis/eyemodel/shadow_lut.py`
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/LutJobTests.cs`; `analysis/tests/test_eyemodel_lut.py`

**Interfaces:**
- Produces (Python): `default_grid(session) -> dict`, from `frame_states/*.npz`. The axes span the 5-95 % range:
  lidY0 5 values, lidTilt 3, lidCurv 2, gazeX 3, gazeY 3, pupilR 3. Angles every 2° (180); offsets_mm
  [-0.1, 0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6]. `lut_cost(grid, s_per_render=20) -> dict(renders, hours, disk_gb)`:
  810 withlid + 27 nolid = 837 renders, about 4.7 h per session, so both pilot sessions fit in one night.
- Produces: job `build_lut`. Input: grid, `rig_fit.json`, `shadow_fit.json`, `max_hours` 10.5, `force`. It refuses
  over budget unless forced. It iterates the nodes with `IShadowSampler` and writes **one** file,
  `LUT/<session>/lut.npz`, by `NpzWriter` (zip of `.npy` members): `factor[lidY0, lidTilt, lidCurv, gazeX, gazeY,
  pupilR, angle, offset]`, `pupil_px`, `noise`, `done` (bool per node), and `meta.json` (`complete`, the grid, the
  rig/shadow fit hashes, the code fingerprint, the server version, the date). **Checkpoint:** the same file is
  rewritten atomically (tmp + rename) every 10 nodes. On start the job loads it if the meta (grid + hashes)
  matches, and skips the `done` nodes. A meta mismatch → it refuses and names the difference.
- Produces (Python): `class ShadowLUT` with `load(path)` (raises unless `meta.complete`), `in_grid(state) -> bool`,
  `factor(state, angles_deg, offsets_mm) -> np.ndarray` (multilinear; NaN out of grid, never extrapolated), and a
  `version: str` property (a hash).

- [ ] **Step 1: Failing tests:** EditMode with `FakeShadowSampler`: `WritesNpzNumpyCanRead` (pytest reads it),
  `ResumeFromCheckpoint` (cancel after 5 nodes; a rerun samples only the remaining nodes; the result equals an
  uninterrupted build), `RefusesOverBudget`, `RefusesMetaMismatch`, `NolidShared` (nolid samples = gaze x pupil
  nodes). Pytest: `test_lut_exact_at_nodes`, `test_lut_interpolates_linear`, `test_out_of_grid_is_nan`,
  `test_incomplete_lut_not_loadable`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Smoke test on the GPU:** a 2x1x1x1x1x2 grid at ptSamples 1024 (about 2 min). The profiles are finite
  and the band lies above the pupil.
- [ ] **Step 6: Overnight run** (the Editor closed; Valentin told first):
  `../.venv/Scripts/python.exe -m eyemodel.shadow_lut build CL_06012022_LEFT BN_070622_LEFT` (two jobs, queued). In
  the morning, `meta.complete` is true for both and the median noise is < 0.03.
- [ ] **Step 7: Commit** (code and tests only; the LUT stays on D:) — "Unity eye plan 2: checkpointed LUT job + Python loader".

### Task 10: Overlay module (exclude / undo / no model)

**Files:**
- Create: `analysis/eyemodel/shadow_overlay.py`
- Test: `analysis/tests/test_eyemodel_overlay.py`

**Interfaces:**
- Consumes: `ShadowLUT`, `FrameTable`, `geometry.lid_spec_from_curve` (when the GUI's lid differs from the table's
  lid: hand-drawn or another mode), `glint_mask`, `edge_crossing`.
- Produces: `@dataclass ModelSettings(excl_below=0.40, undo_below=0.98, ambient=None (None = session A),
  annulus_mm=(-0.1, 0.6))`.
- Produces: `model_for_frame(gray, o, clip, frame, settings) -> dict`. The dict holds: `state`; `f_edge` (N,) at
  `o['pts']`; `excl`, `undo`, `nomodel` (N, bool; an exact partition: f < excl_below / excl_below <= f <
  undo_below / NaN); `illum` (H x W float32: 1 outside the annulus, the factor inside, NaN where < excl_below);
  `glint_pred` (uint8); `crossing`; `lut_version`. Only numpy: no Unity at GUI time.
- Produces: `undo_image(gray, illum, ambient, undo_below) -> np.float32`. Where illum is finite and < undo_below,
  `A + (I - A)/f`; elsewhere unchanged; clipped to [0, 255].
- Produces: `draw_overlay(bgr, m) -> bgr`: excluded points red x, undone orange, no-model grey, the f = 0.5
  contour cyan, predicted glints cyan, and a text line with the LUT version and the state source.

- [ ] **Step 1: Failing tests:** `test_thresholds_partition`, `test_undo_identity_when_factor_one`,
  `test_undo_bounded`, `test_nomodel_when_out_of_grid`, `test_no_state_no_change` (state None → all `nomodel`,
  illum ones, empty glint_pred), `test_no_lut_for_clip` (another subject → `nomodel`, a message, no exception),
  `test_gui_lid_overrides_table_lid`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** (LUTs and tables cached per session).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity eye plan 2: shadow/glint overlay module".

### Task 11: Minimal GUI integration (default OFF)

**Files:**
- Modify: `analysis/iris_inspect_qt.py`: the `analyze()` signature and its glare and intensity sections; a new
  "Unity model" control section; `_paramsDict` and its restore; the right-pane drawing; the analyze call site in
  `redraw`.
- Test: `analysis/tests/test_gui_model_hooks.py`, `analysis/tests/data/analyze_golden_bn.npz` (created in step 1)

**Interfaces:**
- Produces: `analyze(..., illum=None, glint_pred=None)`. With `glint_pred`, it is ORed into `gl` before
  `_occluded`. With `illum`, the intensity boundary runs on `undo_image(...)`, every point at a NaN `illum` is
  MISSING, and `o['model_excl']` records them. Both None → behaviour identical to today.
- GUI: checkboxes "model shadow overlay", "predicted glint mask (model)" (shown in the right pane next to the
  magenta threshold mask, cyan outline) and "apply model to measures" (tooltip: "only after the pilot is approved"),
  all default OFF. Sliders "exclude below" (40 %), "undo below" (98 %), "model ambient" (session value). A status
  label shows the LUT version or "no LUT for this clip". With "apply" ON, a second analyze pass uses `illum` /
  `glint_pred` from the first pass.
- Settings keys (in the record and restored with default OFF): `model_shadow_show`, `model_glint_mask_show`,
  `model_apply`, `model_excl_below_pct`, `model_undo_below_pct`, `model_ambient`, `model_lut_version`.

- [ ] **Step 1: Golden first, before any edit:** save `analyze()` outputs (`pts`, `miss`, `nc`, `up`, `prof`) for 3
  BN frames (incl. 06_L_Scratch f530) with the GUI defaults.
- [ ] **Step 2: Failing tests:** `test_analyze_unchanged_without_model`, `test_analyze_excludes_nan_illum`,
  `test_glint_pred_ors_into_mask`, `test_params_dict_has_model_keys`.
- [ ] **Step 3: Run** → FAIL (the golden test passes; the others fail).
- [ ] **Step 4: Implement** (the smallest diff; the logic stays in `shadow_overlay.py`).
- [ ] **Step 5: Run** → PASS, and `tests/` as a whole.
- [ ] **Step 6: Commit** — `git add analysis/iris_inspect_qt.py analysis/tests/test_gui_model_hooks.py
  analysis/tests/data/analyze_golden_bn.npz`. Check `git diff --cached` first: if other work's uncommitted edits
  are in the file, stop and ask the coordinator. Message: "GUI: Unity model overlay + predicted glint mask (default
  OFF)". Tell Valentin that a restart picks it up. Do not restart the GUI for him.

### Task 12: Validation pages for Valentin

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/Jobs/LookJob.cs` (batched lit raster renders for a list of frame states,
  written as one PNG per frame: these are deliverables, not iteration files)
- Create: `analysis/eyemodel/validate_plan2.py`
- Test: `analysis/tests/test_eyemodel_validate.py`

**Interfaces:**
- Produces: job `look`. Input: a list of `{frame id, cam, leds, LidSpec, gaze, pupilR}`; output: lit PNGs flipped to
  frame orientation, cropped like the frame.
- Produces: `validate(session) -> Path` into `PLAN2/<session>/validation/`. Per pilot frame: the real frame | the
  model look render | the real frame + `draw_overlay` + observed glints (red) vs predicted (cyan); the darkening
  profiles (observed red, predicted cyan). Also `report.json`: glint residual median and 90th percentile px per LED;
  the baby glints explained n/N per kind; the band lower edge error in px and the profile RMS per frame; the
  out-of-grid fraction over the session's clips; the `edge_crossing` frames. Every number is reported, none is a
  gate. Guide values: glint median ≤ 3 px, band edge ≤ 5 px. Plus `index.html` to scroll.

- [ ] **Step 1: Failing test:** `test_report_fields` (fake inputs → every field present and finite or explicitly null).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Run both sessions.** Open `index.html` for Valentin and record his verdict verbatim in
  `PLAN2/<session>/verdict.json`. "Apply" stays a candidate until he approves.
- [ ] **Step 6: Commit** — "Unity eye plan 2: validation pages + report".

### Task 13 (optional, later; not part of the Plan 2 deliverable): head-model lid with eyelashes

Lash shadows are visibly part of the shadow in our videos. A separate spike is evaluating Unity's Digital Human.
Start this task only after that spike reports, and after Valentin chooses.

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/Lid/HeadLid.cs` (`ILidModel`); `RigParams.lidModel = "head"`
- Test: `unity_eye/Assets/IrisModel/Tests/Editor/HeadLidTests.cs`

**Interfaces:**
- Consumes: `LidSpec` (the margin curve and thickness, as today; `LashSpec` length/count/curl/thick, now honoured).
  `HeadLid.Build` deforms or places the head model's upper lid so its margin follows the LidSpec curve, and attaches
  the lash meshes along it.
  `ShadowCasters` includes the lashes.
- Nothing else changes: `ShadowSampler`, the jobs and the LUT axes see only `LidSpec`. Lash parameters become extra
  fitted session constants in `fit_shadow` (not LUT axes), unless Valentin asks for them per frame.

- [ ] **Step 1: Failing EditMode tests:** `HeadLidMarginMatchesSpec` (the margin within 0.05 mm of the LidSpec curve
  over the pupil span), `LashesCastShadow` (real ShadowSampler, GPU: with lashes on, the band factor drops
  versus off, and the factor shows a striped angular texture).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5:** Re-run `fit_shadow` with `lidModel "head"`, rebuild the LUT, and give Valentin side-by-side pages
  for shell vs head.
- [ ] **Step 6: Commit** — "Unity eye plan 2 (optional): head-model lid with eyelashes".

---

Out of scope (later plans): the pose-corrected pupil and glint-shadow use in the measures (Plan 3), the video-chain
simulation that replaces the fitted halo (Plan 4), and the new-system proposal and sphincter model (Plan 5).
