# Unity Eye Rig (Plan 1 of 5): HDRP eye + SMI goggle rig + lid + render harness

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Unity 6 HDRP scene of the SMI goggle rig: Unity's official HDRP eye, our parameterized upper lid, a
hot mirror, a side camera and two rim LEDs. Python renders it headless from a JSON parameter file, and gets back
the lit image plus the iris illumination map (with and without the lid casting shadows). Valentin can open and
fly around it.

**Architecture:** Editor C# scripts in `unity_eye/Assets/IrisModel/Editor/` build the scene from a `RigParams`
JSON and render with `-batchmode` (GPU, no `-nographics`). A Python module `analysis/eyemodel/unity_render.py`
writes the JSON, runs Unity, and returns output paths. Tests are pytest integration tests that run real renders
and check geometry in the images. Later plans fit the rig to our frames (Plan 2: fit, lookup table, undo/exclude,
GUI overlay), predict glints and the pose-corrected pupil (Plan 3), simulate the video chain (Plan 4), and write
the new-system proposal (Plan 5).

**Tech Stack:** Unity 6000.5.1f1, HDRP 17.5.0 (built-in package), HDRP Material Samples (Eye prefabs),
Direct3D12 + DXR ray tracing (RTX 3060 Ti), C#; Python 3.11 (`SMI_Pupillometry/.venv`), numpy, opencv, pytest.

**Spec:** `docs/superpowers/specs/2026-12-20-eye-light-shadow-model-design.md`

## Global Constraints
- Unity Editor: `C:/Program Files/Unity 6000.5.1f1/Editor/Unity.exe`; project: `SMI_Pupillometry/unity_eye`.
- Units in the scene: **millimetres**. Eye centre at the origin, gaze along -z toward the virtual camera, y up,
  x = subject's LEFT for the left eye (image left/right = anatomical left/right, mirrored).
- Eyeball radius 12 mm; cornea refractive index 1.376 (human cornea; HDRP's default may differ, so set it explicitly).
- Image size 1440x1080 (our left-eye frames) unless the params say otherwise.
- Commits local only; never push. Never commit `Library/`, `Temp/`, `Logs/`, `UserSettings/`.
- Render outputs go to `D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/` (data drive), never into the repo.
- A Unity instance with the project open in the Editor locks it: tests must detect that and skip with a clear message.

## Review Focus
1. **The lid crosses the pupil** (lidY0 below the pupil top): the lid mesh must stay valid and cast its shadow onto
   the iris, with no holes or flipped normals. Test: `test_lid_over_pupil_renders` (Task 4).
2. **Extreme gaze** (±30°) rotates the eye under the fixed lid: no z-fighting or eye poking through the lid.
   Test: `test_extreme_gaze_no_artifacts` (Task 4).
3. **DXR unavailable** (wrong graphics API, driver): the harness must fall back to shadow maps and say so in the
   output JSON, not silently render without shadows. Test: `test_shadow_mode_reported` (Task 1).
4. **Unity hangs or the license lapses** in batch mode: the Python wrapper times out, kills Unity and raises
   with the log tail. Test: `test_timeout_kills_unity` (Task 6).
5. **LED placed behind the mirror or outside the goggle**: the render is black or lit from behind; the harness
   must reject LED positions outside the eye-cup volume. Test: `test_led_outside_cup_rejected` (Task 5).

---

### Task 1: HDRP project with ray tracing, and a minimal render harness

**Files:**
- Modify: `unity_eye/Packages/manifest.json` (add `"com.unity.render-pipelines.high-definition": "17.5.0"`)
- Create: `unity_eye/Assets/IrisModel/Editor/ProjectSetup.cs`
- Create: `unity_eye/Assets/IrisModel/Editor/RigParams.cs`
- Create: `unity_eye/Assets/IrisModel/Editor/RenderHarness.cs`
- Create: `analysis/tests/test_unity_rig.py`
- Delete: `unity_eye/Assets/Editor/EyeShadow.cs`, `unity_eye/Assets/Scenes/EyePrototype.unity` (spike; superseded)

**Interfaces:**
- Produces: `ProjectSetup.Run()` (static, executeMethod): installs HDRP settings, sets the Direct3D12 graphics API,
  enables ray tracing in the HDRP asset, imports the HDRP **Material Samples** sample.
- Produces: `[Serializable] class RigParams` with the fields used by all later tasks (start with `width`, `height`,
  `outDir`, `name`, `shadowMode` = "raytraced"|"shadowmap"); JSON via `JsonUtility`.
- Produces: `RenderHarness.RenderFromJson()` (executeMethod; reads `-params <path>`): builds the scene with
  `RigBuilder.Build(RigParams)` (a stub in this task: one cube + one light), renders, writes `<outDir>/<name>_lit.png`
  and `<outDir>/<name>_info.json` with `{"shadowMode": <used>, "hdrp": true, "unityVersion": ...}`.

- [ ] **Step 1: Install pytest in the venv** — `../.venv/Scripts/python.exe -m pip install pytest` (from `analysis/`).
- [ ] **Step 2: Write the failing tests** in `analysis/tests/test_unity_rig.py`:
  `test_hdrp_render_not_black` (the stub render's mean grey > 5), `test_shadow_mode_reported` (info.json's
  `shadowMode` is "raytraced" on this machine, and the field exists).
- [ ] **Step 3: Run them** — `../.venv/Scripts/python.exe -m pytest tests/test_unity_rig.py -v` → FAIL (no harness).
- [ ] **Step 4: Implement** `ProjectSetup.Run`, `RigParams`, `RenderHarness`; run `ProjectSetup.Run` once headless.
  Ray tracing needs DX12: `PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneWindows64, new[]{GraphicsDeviceType.Direct3D12})`.
  If `SystemInfo.supportsRayTracing` is false at render time, use shadow maps and report "shadowmap".
- [ ] **Step 5: Run the tests** → PASS.
- [ ] **Step 6: Commit** — `git add unity_eye/Packages unity_eye/ProjectSettings unity_eye/Assets/IrisModel analysis/tests/test_unity_rig.py` (plus the deletions); message "Unity rig: HDRP + ray tracing + render harness".

### Task 2: The official HDRP eye at anatomical scale

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/RigBuilder.cs` (replaces the stub)
- Test: `analysis/tests/test_unity_rig.py`

**Interfaces:**
- Consumes: `RigParams`, `RenderHarness`.
- Produces: `RigBuilder.Build(RigParams p) -> GameObject root` with children `Eye` (instance of the Material
  Samples `Eye2 Variant` prefab, scaled so the eyeball radius = `p.eyeR` = 12 mm), `VirtualCam`.
  New `RigParams` fields: `eyeR=12`, `corneaIOR=1.376`, `gazeX=0`, `gazeY=0` (deg), `camDist=60` (mm, virtual
  camera to eye centre), `camFovDeg`, `pupilR=2.5` (mm).
- The HDRP eye shader expects a mesh of size 1 in object space: scale the instance, not the mesh.

- [ ] **Step 1: Failing tests:** `test_eye_iris_diameter_px` (render at camDist 60, fov from params; the dark-pupil
  and iris discs are found in the image; the iris diameter in px equals 2*6 mm projected, ±5 %);
  `test_gaze_moves_pupil` (gazeX=+20 moves the pupil centre toward image right, by ≥10 % of the iris width).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `RigBuilder.Build` with the prefab, scale, IOR, and pupil size (via the eye material's
  pupil parameters for now; an arbitrary outline r(theta) comes in Plan 3).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity rig: HDRP eye at 12 mm, gaze, pupil".

### Task 3: The SMI goggle rig: hot mirror, side camera, housing

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/GoggleBuilder.cs`
- Modify: `RigBuilder.cs` (call `GoggleBuilder.Build`), `RigParams.cs`
- Test: `analysis/tests/test_unity_rig.py`

**Interfaces:**
- Produces: `GoggleBuilder.Build(RigParams p, Transform root)`: a rough housing (box shell, eye-cup opening), the
  **hot mirror** (a thin glass plate, `mirrorThick=1.0` mm, vertical, rotated `mirrorYawDeg=45` about y, its centre
  `mirrorDist=20` mm in front of the eye along -z), and `SideCam` at the temple, looking at the mirror.
- New `RigParams` fields: `mirrorDist`, `mirrorYawDeg`, `mirrorThick`, `camMode` = "virtual"|"side".
- The mirror reflects infrared (a reflective material on the plate's front surface, ~100 % for our purposes); its back
  surface keeps ~4 % glass reflection (needed by the baby-glint check in Plan 3).

- [ ] **Step 1: Failing test** `test_side_cam_equals_flipped_virtual`: render with `camMode="side"` and with
  `camMode="virtual"` (the virtual camera placed at the mirror image of SideCam); the side image equals the virtual
  image flipped left-right, normalized cross-correlation ≥ 0.95 over the eye region.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `GoggleBuilder.Build` and the virtual-camera placement (reflection of SideCam in the
  mirror plane).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity rig: SMI goggles, hot mirror, side camera".

### Task 4: The parameterized upper lid

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/LidBuilder.cs`
- Modify: `RigBuilder.cs`, `RigParams.cs`
- Test: `analysis/tests/test_unity_rig.py`

**Interfaces:**
- Produces: `LidBuilder.Build(RigParams p, Transform root) -> GameObject Lid` (head-fixed; it does not rotate with
  gaze): a shell `lidGap` above the eye/cornea surface, `lidThick` thick, covering everything above the **margin
  curve** y = `lidY0` - `lidCurv`*x² - `lidTilt`*x (mm, in the virtual-camera frame), closed by a **lip** face along
  the margin.
- New `RigParams` fields: `lidY0=2.0`, `lidCurv=0.015`, `lidTilt=0`, `lidGap=0.3`, `lidThick=1.5`.

- [ ] **Step 1: Failing tests:** `test_lid_margin_position` (in the virtual-camera render, the lid's lower edge at
  the image centre column lies at the projected y of `lidY0`, ±2 px); `test_lid_over_pupil_renders` (lidY0 = 0.5 mm,
  below the pupil top: no holes in the lid, coverage of its region ≥ 99 %); `test_extreme_gaze_no_artifacts`
  (gazeY = +30 and -30: no eye pixels above the margin curve).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `LidBuilder.Build` (procedural mesh; the margin is sampled at ≥ 400 points; normals point
  outward on the shell and down on the lip).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity rig: parameterized upper lid with lip".

### Task 5: Rim LEDs and the iris illumination map

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/LedBuilder.cs`
- Modify: `RenderHarness.cs`, `RigParams.cs`
- Test: `analysis/tests/test_unity_rig.py`

**Interfaces:**
- Produces: `LedBuilder.Build(RigParams p, Transform root)`: `leds` = list of `{x,y,z,size,intensity}` (mm; area
  lights of `size` mm). Default two LEDs, nasal and temporal at pupil height, on the eye-cup rim 18 mm from the
  eye centre.
- Rejects any LED outside the eye-cup volume (inside the housing, in front of the eye, not behind the mirror plane)
  with an exception naming the LED.
- `RenderHarness` additionally writes `<name>_iris_withlid.exr` and `<name>_iris_nolid.exr`: the iris with a
  neutral uniform albedo, all else hidden from the camera but still casting shadows, linear HDR. Their ratio is the
  **lid shadow factor**, and `info.json` gets `"illumination": "<name>_iris_withlid.exr / <name>_iris_nolid.exr"`.

- [ ] **Step 1: Failing tests:** `test_shadow_band_below_lid` (LEDs below the eye: the shadow factor < 0.5 in a band
  just below the margin, > 0.95 in the lower half of the iris); `test_led_outside_cup_rejected` (an LED at z = +30,
  behind the eye, makes the harness exit non-zero with the LED named in the log).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `LedBuilder.Build` and the two illumination renders.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Unity rig: rim LEDs + iris illumination map".

### Task 6: Python wrapper and the incoming-refraction spike

**Files:**
- Create: `analysis/eyemodel/__init__.py`, `analysis/eyemodel/unity_render.py`
- Create: `docs/superpowers/specs/2026-12-20-refraction-spike-result.md`
- Test: `analysis/tests/test_unity_render.py`

**Interfaces:**
- Produces: `render(params: dict, name: str, timeout_s: int = 600) -> dict` returning `{"lit": Path, "iris_withlid":
  Path, "iris_nolid": Path, "info": dict}`. It writes the JSON to `UNITY_RENDERS/`, runs Unity
  `-batchmode -projectPath ... -executeMethod RenderHarness.RenderFromJson -params <json> -quit -logFile <log>`,
  and caches by a hash of `params` (a second call with the same params returns without rendering). It raises
  `RuntimeError(log tail)` on non-zero exit, and `TimeoutError` after killing Unity on timeout. It raises
  `ProjectLocked` when `unity_eye/Temp/UnityLockfile` exists and is held.
- Produces: `shadow_factor(withlid: Path, nolid: Path) -> np.ndarray` (float32, NaN outside the iris).

- [ ] **Step 1: Failing tests:** `test_render_returns_paths_and_caches` (the second call takes < 2 s);
  `test_timeout_kills_unity` (timeout_s=1 raises TimeoutError and leaves no Unity process with this project path);
  `test_shadow_factor_range` (all finite values within [0, 1.05]).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `unity_render.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Refraction spike.** With the same rig, render the lid shadow band (a) with HDRP ray-traced shadows
  and the eye shader, and (b) with the **HDRP path tracer** and a geometric cornea (a transparent refracting
  mesh, IOR 1.376). Measure the band's vertical position and width at the centre column in both. Write
  `2026-12-20-refraction-spike-result.md`: both numbers, the difference in px and mm, the render times, and the
  decision. If the band moves by > 3 px, (b) becomes the method for Plan 2; otherwise (a) is used.
- [ ] **Step 6: Commit** — "Unity rig: Python render wrapper + refraction spike result".

### Task 7: Hand-over scene for Valentin

**Files:**
- Create: `unity_eye/Assets/IrisModel/Editor/SaveScene.cs`
- Create: `unity_eye/Assets/Scenes/SMI_Rig.unity` (generated)

**Interfaces:**
- Produces: menu item `IrisStudy/Build SMI rig scene` and executeMethod `SaveScene.Build()`: builds the rig with the
  default `RigParams`, keeps the normal materials (the eye looks like an eye, the pupil dark, the lid opaque),
  frames the Scene view on the eye, and saves `Assets/Scenes/SMI_Rig.unity`.

- [ ] **Step 1: Failing test** `test_saved_scene_exists_and_has_rig` (the scene file exists and its YAML contains
  the objects `Eye`, `Lid`, `HotMirror`, `SideCam`, `LED_nasal`, `LED_temporal`).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `SaveScene.Build` and run it headless.
- [ ] **Step 4: Run** → PASS; then open the Editor on `SMI_Rig.unity` for Valentin.
- [ ] **Step 5: Commit** — "Unity rig: SMI_Rig scene for viewing".
