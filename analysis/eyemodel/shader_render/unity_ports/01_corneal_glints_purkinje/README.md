# Port 01: every corneal glint, traced analytically (checklist items 1, 2, 4, 5, 6, 7, 8; 3 kept)

**For the unity-look agent.** These files are ready to drop into Valentin's project. Nothing has been applied to it; that is
your job. I have not compiled them in Unity. The maths was checked by a CPU emulation of the same code on BN f531 (section 4).

| file | what |
|---|---|
| `EyeOptics.hlsl` | Analytic eye: four coaxial conic surfaces, closed-form ray–conic intersection, Snell, Fresnel. It traces P1, P2 and P4 for one camera ray. LED-face (ellipse) and capsule emitters. |
| `GlintTracePass.shader` | HDRP 17 full-screen custom pass. It adds every glint to the pre-exposed colour buffer (Blend One One), with the camera PSF applied by gathering. |
| `GlintTraceCustomPass.cs` | The `CustomPass` that sets the uniforms from the rig's Transforms and Lights. The defaults are BN f531. |
| `EMULATED_vs_REAL_f531.png` | CPU emulation of this pass on f531 against the raw frame: real / emulated / difference (128 + 2 x diff), x2 nearest. |
| `emulation_check.json` | The numbers of section 4. |

Code for the checks (repo `analysis/eyemodel/shader_render/`): `eyeoptics.py`, `sr_purkinje_check.py`, `sr_p2_fit.py`,
`sr_place_sources.py`, `sr_glint_emulate.py`.

## 1. Why the HDRP lights cannot do this, and what the pass does instead

- An HDRP sphere light's specular highlight is an isotropic lobe. The real T glint is the **image of the LED's face** in the
  corneal mirror:
  - face 2.8 x 3.3 mm (GLINT_SHAPE 2a) times the mirror Jacobian (8.5 x 11.2 px/mm) gives the oval, h/w 1.46;
  - N's larger face times its small Jacobian (2.8 x 3.4 px/mm) gives the nearly round glint.
- A raster has no internal surfaces, so P2 and P4 are absent.
- **What the pass does:**
  - Per pixel, it follows the camera ray through an analytic eye.
  - It tests the exit rays against emitters with real shapes: the LED faces as ellipses, N2 as a disc, S + its tail as a
    capsule.
  - It multiplies by the Fresnel throughput of the path.
  - It gathers the camera PSF by re-evaluating the analytic signal at sub-pixel offsets. This is the Shadertoy way to filter an
    analytic image: supersample it, don't post-blur it.

## 2. The physics and where every number comes from

**Eye.** All in eye-local mm, +z into the eye. The anterior apex is at `(0.021, -0.008, -13.85)`, from my fit of the
exported `cornea_front` mesh (median residual 0.1 µm).

| surface | R (mm) | Q | depth below apex (mm) | index after (950 nm) | source |
|---|---|---|---|---|---|
| cornea front | 7.80 | -0.19 | 0 | 1.369 | RIG_REFIT/CORNEA_BN joint fit |
| cornea back | **6.45** | -0.31 | 0.55 | 1.329 | **R2 fitted here to BN's own two P2 images** (below); Q and CCT: Pentacam population (ForwardIris.cs) |
| lens front | 10.2 | -3.13 | 3.60 | 1.405 | Navarro 1985 (unaccommodated) |
| lens back | -6.0 | -1.0 | 7.60 | 1.329; surface (cortex) index 1.386 for the reflectance | Navarro 1985; GRIN cortex |

**P2 is a measurement of BN's posterior cornea.** With the population back radius (6.18 mm), the model puts both P2 images
~25 % too far from their P1. I scanned R2 6.0–8.0 mm at CCT 0.50 / 0.55 / 0.60 (`_scratch/p2_fit.json`):
- R2 6.4 mm fits both P2 to 2.7–3.1 px rms;
- I use 6.45 mm;
- Navarro (6.5 mm) and Liou–Brennan (6.40 mm) sit in the same range, and the population 6.18 mm misses by 10 px;
- this is a by-product worth keeping: an in-vivo posterior corneal radius for BN, from video.

**Positions (sr_purkinje_check.py, `_scratch/purkinje_check.json`), picture px:**

| feature | model | real (measured by you, contact.py) | error |
|---|---|---|---|
| P1 T | (291.75, 548.75) | (293.38, 548.97) | 1.6 px |
| P1 N | (774.25, 520.0) | (772.53, 519.98) | 1.7 px |
| P1 M (T's hot-mirror image) | (677.25, 533.75) | (678.12, 534.53) | 1.2 px |
| P2_n − N | (−38.8, +1.8) with R2 6.4 | (−38, +3) | ~1.4 px |
| P2_t − T | (+43.8, −3.3) | (+41, −1) | ~3.6 px |
| P4_n | (382.8, 534.2) | (396, 526) | 15.6 px (population lens, pupil 2.29 mm; P4 moves 1.9x with gaze, so it is very sensitive to the lens pose) |
| P4_t | blocked by the iris (no exit ray through the pupil) | not seen | consistent |

**N2 and S: placed as goggle-fixed sources by inverting the corneal mirror, with the distance chosen by gaze rigidity**
(sr_place_sources.py, `_scratch/sources_placement.json`).
- For each measured offset from N (N2 +64, −1; S +18, +26.6; S tail +31, +43), the pixel's ray is reflected at the cornea and
  the source is placed at distance D along the reflected ray.
- D is then tested by rotating the eye ±5 deg and measuring how far the feature's offset from N moves per px of N motion.

| D (mm) | N2 slope | S slope |
|---|---|---|
| 20 | 0.127 | 0.109 |
| 40 | 0.066 | 0.043 |
| **60** | 0.045 | **0.020** |
| **90** | **0.028** | 0.004 |
| 150 | 0.022 | 0.013 |

- **S:** measured slope 0.02 (PUZZLES / look_fixes: rigid with N, sd 1 px), so D ≈ 60 mm. The source sits at rig
  (−51.9, −4.7, −47.6), about 17 mm from the nasal LED toward the eye and 6 mm lower. That fits "a weak goggle-fixed extended
  source", e.g. the nasal LED's light off the eye-cup wall.
- **N2:** measured slope ≤ 0.05, so D ≥ 60 mm. I use 90 mm (the nasal LED's own distance): rig (−86.0, 2.0, −49.0). This is
  consistent with PUZZLES 1's two candidates (the other unit's LED across the nose bridge, or a mirror image near the nasal
  LED). The glint alone cannot tell them apart; the 10-s "cover the other unit" test can.

**Radiance: P2 is each LED's unsaturated radiometer.**
- P1 is clipped. P2 carries only (1 − R1)² × ((1.369 − 1.329)/(2.698))² = 2.1e-4 of the face radiance and is not clipped.
- So P2's contrast fixes the LED radiance. I calibrated in display-linear units (1.0 = the sensor's clip):
  - T 170, N 340;
  - P1 cores are therefore 4.1x (T) and 8.2x (N) over the clip. That over-exposure is GLINT_SHAPE's Phi, which makes the
    saturated area grow through the PSF wing.
- **P4 with the physical reflectance (cortex 1.386 / vitreous 1.329) comes out only 1.4x too bright.** gainP4 is 0.7.
- **The mirror image M** is already right in Unity. `mirrorImageRadiance` 15 is a placeholder: set it so M's peak matches the
  real one, or switch your existing M light off and use this one, so all glints share one PSF.

**PSF.**
- Core Gaussian sigma (1.28, 1.92) px: the unsaturated M glint, GLINT_SHAPE 1.
- Plus a pillbox wing, diameter 12.5 px (gs_model's c), weight 0.10.
- These are picture px of a 1451 x 1080 render. **Scale `psfSigmaPx` and `psfWingDiameterPx` by (render width / 1451)** if
  the VirtualCam renders at another size.

## 3. How to install (unity-look agent)

1. Copy the three files into `Assets/IrisModel/Shaders/GlintTrace/`.
2. Add a global `CustomPassVolume`, injection point **Before Post Process**, and add `GlintTraceCustomPass` to it. Assign:
   - `eye` = SMI_Head_Rig/Eye;
   - `rig` = SMI_Head_Rig;
   - `ledTemporal` / `ledNasal` = the `[refit]` lights;
   - `ledMirrorImage` = `LED_temporal [refit] (mirror image)`.
3. **Remove the double glint.** HDRP's own specular from the LEDs on the cornea glaze must go, or every glint appears twice
   (round lobe + traced face). Choose one:
   - (a) Disable the glint-twin lights `(glint)`, and put the cornea renderer on its own Rendering Layer that the `[refit]` LED
     lights do not include. This needs Light Layers on in the HDRP asset.
   - (b) Set the CorneaGlaze material's specular to zero, if it is used only for glints.
   - Keep the `[refit]` lights' specular for the skin, the margin and the meniscus.
4. Tonemapping: the pass writes display-linear radiance. Use it with port 02 (camera tone curve, no HDRP tonemapper). Under
   another tonemapper the glint contrasts will not match.
5. Calibration targets on f531, computed from the raw frame by `sr_glint_emulate.py`:

| | real | CPU emulation of this pass (defaults) |
|---|---|---|
| T saturated (≥ 250) area / h/w | 824 px / 1.47 | 883 px / 1.48 |
| N saturated area / h/w | 368 px / 1.12 | 356 px / 1.07 |
| T / N area at grey ≥ 140 | 1298 / 609 px | 1062 / 439 px (the real wing is wider than a 12.5 px pillbox: raise `psfWingWeight` if you need the 140 contour) |
| P2_n / P2_t contrast (disc r 5 px, minus the inpainted background, grey) | 52 / 24 | 55 / 30 |
| S contrast | 60 | 60 |
| N2 contrast | 118 | 90 (saturated core; raise `n2RadiusMm` to 1.1 for the area) |
| P4_n contrast | 25 | 28 |

## 4. Checked by eye (EMULATED_vs_REAL_f531.png)

- Every feature lands where the real one is: T, N, M, P2_t, P2_n, S + tail, N2, and P4_n (10 px nasal-down of the real one).
- The difference panel shows:
  - T's 1.6 px offset (a crescent);
  - N's wider real wing (a ring);
  - P2_t, which is brighter and sharper than the real faint spot. The real one is softer: scatter or the tear film, not
    modelled.
- The background behind the emulation is the raw frame with its spots inpainted. That is why the right of the difference
  panel shows sclera texture: it is not part of the pass.

## 5. Not included / limits

- **Glint bites (lashes on the LED → cornea path).**
  - Camera-side occlusion is handled: the depth test stops a glint behind a lash, lid or skin.
  - The light-side bite needs the lashes inside the pass. My Monte Carlo renderer has it (SHADER_RENDER/RESULTS.md). In Unity it
    would need the lash capsules as a structured buffer. Ask if you want that.
- **P3** (lens front) is not drawn: it is not seen in the data, and the model gives no exit ray near the LEDs.
- **Lens and pupil.** The P4 position depends on the population lens; BN's own lens is not known.
- **Tear film.** No tear-film thin-film or break-up: GLINT_SHAPE 2e found none detectable.
- **Licence.** Re-implemented from the maths:
  - iq, "Ray-Surface intersection functions" (https://iquilezles.org/articles/intersectors/), for the disc / capsule forms;
  - Navarro, Santamaría & Bescós, JOSA A 2(8):1273 (1985), for the lens;
  - Fresnel / Snell.
  - No Shadertoy code is used, so no NOTICE entry is needed.
