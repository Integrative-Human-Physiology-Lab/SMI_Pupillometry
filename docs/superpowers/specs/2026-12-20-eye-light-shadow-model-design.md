# Eye light-and-shadow model in Unity: design

Date: 2026-12-20. Owner: Valentin (Komisaruk Lab, Iris Study). Status: draft for approval.

## 1. Intent and why
The Iris Study measures pupil **shape** (non-circularity, the localized "onset pull" to touch stimuli) from
close-up infrared eye video recorded with SMI video-oculography goggles. The upper eyelid casts a **shadow on
the iris** right next to the pupil's top edge. That shadow darkens the iris, weakens the pupil edge, and
the boundary methods (gradient, intensity) then misplace or lose edge points. This is exactly the region where the
shape results are most fragile (2026-12-19/20 analysis: lid handling changed shape values by about 2x).

Valentin wants a **physical 3D model of light and shadow**, not a contrast heuristic:
- the infrared LEDs, the eyeball and cornea, and the upper lid's lip, in the SMI goggle geometry;
- the model predicts, per frame, how much light reaches each iris point near the pupil edge;
- **(b) undo** the lid shadow where it is partial (divide the observed image by the predicted illumination), and
  **(a) exclude** pupil-edge points where too little light arrives to undo it honestly.

Valentin (2026-12-20) adds two more uses of the same model:
- **Glints:** they cost us a lot of pupil edge. The model also predicts the glints (and their faint "baby glint"
  copies) from the LEDs and the cornea, so they can be explained, masked exactly and designed away.
- **Eye pose:** when the eye turns, the pupil looks smaller and oval to the camera. The 3D model maps the apparent
  pupil back to its true size and shape (pose-corrected pupil size).

Secondary purposes:
- a rough 3D model of the SMI rig (camera, hot mirror, LEDs) to help **design a new recording system**;
- a simulation of our **video chain**, so that synthetic frames look like ours and show what compression did (e.g.
  stuck pixels smeared into blobs). Two chains exist (Valentin): Komisaruk setup per the README = analog composite
  -> HD Flow wireless -> Night Owl DVR -> Cloner H.264; Serrador lab = analog composite -> Cloner H.264 directly.
  The simulation takes the chain as a setting.

**Success = Valentin looks at it:** raw frames before and after, with overlays of the predicted shadow, the
undone image and the excluded points, and judges that they are right.

## 2. Goals
1. A Unity 6 **HDRP** project (`SMI_Pupillometry/unity_eye`) with:
   - Unity's official **HDRP eye** sample for eyeball and cornea refraction;
   - our own **parameterized upper lid**: a lip whose margin follows a given curve, with fitted height and thickness;
   - the **SMI goggle rig**: a virtual mirrored camera (the hot mirror is optically equivalent to a camera straight
     in front of the eye with the image flipped left-right), two infrared point/area LEDs;
   - a pupil whose **outline can be set to any shape r(theta)**, not only HDRP's round dilation control.
2. Headless rendering driven from Python: a parameter file in, per-render outputs back:
   - the lit image;
   - the **illumination map of the iris**: the iris lit with the lid casting shadows divided by the iris lit without.
3. A **fitting step**, per subject (and per session, since the goggle camera has focus/aim knobs):
   - LED positions from the glints;
   - camera scale and placement from the iris and limbus size;
   - lid lip height and thickness, and LED size, from the observed darkening below the lid on chosen frames.
4. Per frame, using the fitted model plus the frame's measured lid margin line, gaze and pupil:
   - the predicted illumination along the pupil edge and in the iris band next to it;
   - **undo** (image / illumination) where illumination >= a threshold;
   - **exclude** (mark missing) edge points where illumination < the threshold.
   The threshold is Valentin's call, set by looking.
5. **Video-chain simulation:** push rendered frames through an approximation of our chain (analog blur and noise,
   DVR scaling, H.264 at the Cloner's settings, stuck pixels) so synthetic frames can be compared with real ones.
6. **Glint prediction:** LED reflections off the cornea (and the mirror plate's second surface) rendered per frame;
   compared with the observed glints and tails; used to mask glint-affected edge points exactly.
7. **Pose-corrected pupil:** from the fitted eye pose, map the observed pupil outline back to the eye's own frame
   (true size and shape), reported next to the apparent values.
8. **Integration:** the GUI shows the predicted shadow and the undo/exclude result as a toggleable overlay; the batch
   analysis can use the same per-frame outputs.

## 3. Non-goals (for this design)
- The **new-system proposal** document: a separate project that comes after and draws on this model.
- A **pupillary sphincter / muscle model**: next extension; this design only keeps the pupil outline settable.
- Photoreal skin, lashes or head; the lid needs only geometry that casts the right shadow.
- Lower-lid shadow (light comes from below; the lower lid rarely shadows the iris).
- Absolute 3D measurements in mm (no camera calibration exists); fitted values are what they are.

## 4. Anti-goals (would make it a failure even if it runs)
- Modifying pixels where the model is not confident: the undo must only apply where the illumination is above the
  threshold; elsewhere points are excluded, never "filled in".
- A model tuned to make results look good: parameters are fitted on darkening below the lid, never on the
  shape results.
- Hiding what was done: every undone or excluded point is recorded and shown.
- Replacing the human-in-the-loop review: the model is another overlay Valentin judges.

## 5. Constraints and known facts
- **Rig:** SMI goggles. A vertical hot-mirror plate in front of each eye, about 45 deg sideways; a camera in the
  side housing at the temple; three adjustment knobs on the housing (likely focus and camera aim). Clear front
  visor in Valentin's lab, so room light reaches the eye.
- **LEDs:** inside the goggle on the eye-cup rim, close to the eye. Two glints are visible, nasal and temporal at
  about pupil height. Exact positions unknown, so they are fitted from the glints.
- **Image orientation:** image left/right = the subject's anatomical left/right (mirror). Left eye nasal = image
  right; right eye nasal = image left.
- **Video chain:** Komisaruk setup: composite (NTSC/PAL unknown) -> HD Flow wireless -> Night Owl DVR (both eyes
  combined) -> HDMI 1080p -> Evolve Cloner, H.264, 4:3. Serrador lab: composite -> Cloner directly. Left recorder
  30 fps, right 60 fps. Which chain recorded which dataset is to be confirmed per study.
- **Possible "baby glints":** second-surface reflections of the LEDs in the mirror plate (to be checked in the model).
- **Data per frame already available:** the lid margin line (margin detector); glints; the pupil edge (two methods);
  the 3D eye model (left eye, focal length guessed 4000 px); SAM eye/pupil masks (left eye); stuck-pixel map.
- **Tools:** Unity 6000.5.1f1 is installed and licensed (Personal). Headless batch rendering works, but HDRP rendering
  needs the GPU, so no -nographics. RTX 3060 Ti, so ray-traced shadows are available. Python 3.11 venv in SMI_Pupillometry.
- **Repo rules:** commits local only, no push; data stays under Komisaruk_Lab / D:; Unity's Library/Temp are
  not committed.

## 6. Approaches considered
| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | **HDRP, official eye sample + our parameterized lid + virtual mirrored camera + ray-traced shadows** | Heavier setup and slower renders (seconds); physically right where it matters (refraction); the lid follows our data | **Chosen** (Valentin, 2026-12-20) |
| B | HDRP with the full Digital Human head (anatomical lids) | Most realistic, but the animated lid is hard to place on our measured margin line each frame; heavy assets; license unchecked | Rejected |
| C | Built-in pipeline (current prototype) + Asset Store eye mesh | Fast and simple, but no cornea refraction, so the shadow lands in the wrong place on the iris | Rejected |
| - | Blender (Swirski & Dodgson eyemodel, Cycles) | Physically correct and MIT-licensed, but Valentin wants Unity | Rejected by Valentin |
| - | UnityEyes | Compiled app only; no control of lid or lights | Not usable |

## 7. Decided by Valentin
- Unity, not Blender; an existing Unity eye model rather than from scratch (approach A).
- Use: undo partial shadow where possible (b) and exclude points otherwise (a).
- Success judged visually by him.
- Include a rough SMI rig model (to inform a new system) and the video compression of our data.
- Later: a pupillary sphincter model.
- **No physical measurements of the goggles are available:** everything (LEDs, camera, mirror) is fitted from the
  video; the results judge whether the fit is right (Valentin, 2026-12-20).
- **Pilot: CL and BN, left eye** (hand-drawn lids exist, clear lid shadows), then extend to all subjects and the right eye.
- **Overlay first:** the model's shadow / undo / exclude results are shown in the GUI for Valentin to judge; they
  feed the analysis numbers only after he approves them on the pilot (then versioned before/after results).

## 8. Calls made by Claude (proposals; check)
- The hot mirror is modelled as a virtual camera straight in front of the eye with the image flipped, not as a
  reflecting plate. The exception is the "baby glint" check, which needs the plate's two surfaces.
- LEDs as small area lights; their size is fitted from the shadow's soft edge (penumbra).
- Fitting per subject and session, on a few hand-picked frames where the shadow is clearly visible; then applied
  to all frames of that session.
- Python drives Unity through JSON parameter files and reads PNG/EXR outputs back; renders are cached by parameters.
- The previous built-in-pipeline prototype (EyeShadow.cs) is kept only as the scaffold of the render-and-read loop.
- **Refraction of the INCOMING light is required**: the shadow on the iris is cast by light that passes through the
  cornea. HDRP's eye shader bends the view ray but its shadow rays may run straight. So the first build step is a
  **spike**: does HDRP (raster + ray-traced shadows) refract light reaching the iris? If not, use the HDRP **path
  tracer** with a geometric cornea (a refracting mesh), which models light transport physically. Correctness
  wins over render speed.
- **Speed: lookup table, not per-frame renders.** Per fitted session, pre-render the illumination map over a grid
  of the few per-frame variables (lid margin height and tilt, gaze, pupil radius) and interpolate per frame. The
  GUI overlay and the batch both read the table, so it is fast while scrubbing.
- **Image formation in the fit:** besides the LEDs, the fit includes an **ambient infrared term** (clear visor, room
  light) and a **camera response** (gain and gamma, estimated from the iris/sclera levels). Undo = (image -
  ambient-model) inverted through the response, divided by the LED illumination; points where that inversion is
  unstable are excluded.
- **Reference geometry:** the Unity eye is fitted on its own (iris/limbus size, glints, lid line). The existing pye3d
  model (guessed focal length) serves only as an initial guess. The limbus is the reference for gaze, per the
  project's rule.

## 9. Left to the builder
- How the HDRP eye sample is imported (Material Samples package) and adapted (mesh scale, iris texture neutralized
  to uniform albedo for the illumination map).
- Lid mesh construction (shell plus lip) and how the margin curve from the image maps onto the 3D lid.
- The pupil-outline mechanism (mesh deformation or shader mask) that accepts r(theta).
- Fitting method (grid search or optimizer) and the error measure for the darkening profiles.
- Video-chain simulation details (blur kernel, noise, H.264 settings via ffmpeg).
- GUI overlay and batch integration details.
