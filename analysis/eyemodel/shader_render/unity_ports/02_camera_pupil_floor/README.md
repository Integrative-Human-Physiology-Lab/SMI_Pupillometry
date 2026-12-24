# Port 02: pupil floor darkness (checklist 9) and the camera itself (tone curve, PSF, sensor defects, noise; checklist 11)

These files are for the unity-look agent to apply. Not compiled in Unity by me.

| file | what |
|---|---|
| `NIRCamera.cs` + `NIRCamera.shader` | HDRP 17 custom post-process (After Post Process). Takes linear display radiance and outputs camera grey. Steps: camera PSF (Gaussian σ 1.1 px), the LEFT sensor's fixed defect pattern, tone curve 14 + 241·L^0.45 with clip, Gaussian sensor noise. |
| `SENSOR_FIXED_PATTERN_LEFT_grey_plus128_x256.png` | 16-bit, 1451 x 1080, picture coordinates. Value = (deviation in grey + 128) x 256. Source: HOT_MIRROR `_scratch/fixed_pattern.npz` 'fine', the 48 defect blobs, identical in all 10 LEFT sessions. Import as R16, linear, no compression, no mipmaps. |

## 1. Why the Unity pupil is 59 grey and the real one 12

**Physics of the real pupil.**
- The goggle is a **dark-pupil** geometry. Seen from the pupil, the LEDs are ~50–60 deg off the camera axis:
  - T at rig (23.3, −2.4, −23.4), N at (−63.9, 1.7, −63.2), camera at (−0.1, 0, −83).
- The retinal retro-reflection that makes a bright pupil returns only within ~2–3 deg of the source. RIT-Eyes models it as a
  Beckmann lobe that is bright within 2.25 deg (Nair et al. 2020, https://arxiv.org/abs/2006.03642).
- The fundus spot each LED lights is imaged far from the part of the retina conjugate to the camera. The camera sees only
  intra-ocular scatter, so **L_pupil ≈ 0**.

**The real floor: 12 grey, p5 8, p95 19.**
- That is the sensor black (~12–14) plus noise of σ ≈ 3.3 grey (after H.264).
- The port reproduces it with L = 0: 14 ± 3.3 gives p5 8.6, p95 19.4.
- BN's median 12 suggests the true black is ~12; the shared value (14) is kept.

**What lifts Unity's pupil to 59.** In order of likelihood; check each with the pupil-floor probe.
1. **The cornea glaze's diffuse veil.** `CorneaGlaze (display only)` is HDRP/Lit, transparent, colour (0.95, 0.97, 1, 0.05).
   Even at alpha 0.05 a Lit transparent receives diffuse from the LEDs and from the ambient probe, and lays it over the black
   backdrop.
   - Fix: with port 01 doing the glints, the glaze is not needed in the preview. Disable its renderer.
   - Or keep it with BaseColor alpha 0 and only specular ("Preserve specular lighting" on, Blend mode Premultiply).
2. **Ambient light.** The goggle is dark: only the LEDs light the eye.
   - Visual Environment: Sky type None; Ambient Mode Static with a black probe (or Indirect Lighting Controller, Indirect
     Diffuse/Reflection multiplier 0).
   - Fog off; SSGI/SSR off for the preview.
3. **Post.** Bloom off (it is a glare wing, and port 01 models the real one). Vignette, Film Grain, Chromatic Aberration off.
   - **Tonemapping None**: the ACES/Neutral shoulders and toe move every grey.
   - Exposure Fixed (see 3).
4. `PupilBackdrop (display only)` is Unlit black (good). It must be the first opaque surface behind the pupil: no sclera
   back-faces in front of it.

## 2. What the camera port does, and the numbers

| step | value | source |
|---|---|---|
| PSF | Gaussian σ 1.1 px (picture px; scaled by render width / 1451) | GLINT_SHAPE: glint edge spread 1.0–1.2 px, depth-independent |
| fixed defect pattern | + deviation (grey), mirrored for the Unity view | HOT_MIRROR #4 (48 blobs, 17–47 grey peaks; they appear as the white dots in the pupil) |
| tone curve | grey = 14 + 241·L^0.45, clip 0..255 | blur_model / light_model (L = 1 is the clip) |
| noise | Gaussian, σ 3.3 grey, independent per pixel and frame | f531 pupil floor p5–p95 |

**Exposure.**
- Set HDRP Exposure **Fixed**, and choose the value so that L = 1 is the sensor clip. Calibrate on one plateau: the f531
  sclera ~140 grey corresponds to L = ((140 − 14)/241)^(1/0.45) = 0.24.
- Port 01's glint radiances are in the same display-linear units, so once the sclera is right the glints are too.

**H.264.**
- No shader imitates H.264 well: 4x4 integer transform, deblocking, the encoder's motion search. The literature search found
  no shader that models H.264 specifically.
- For any comparison where compression matters, render to PNG and re-encode with the recorder's structure (INJECTION:
  Constrained Baseline, 30 fps, GOP 60, I/P only, QP I 26 / P 24):
  `ffmpeg -framerate 30 -i f%05d.png -c:v libx264 -profile:v baseline -g 60 -bf 0 -qp 24 -pix_fmt yuv420p out.mp4`
  (`-x264-params ipratio=1.08` brings I to ~26).
- Then the real noise correlation and the defect smear (1-px defect → ~16 px blob) appear by themselves.
- In that case set `noiseSigmaGrey` to the **pre**-compression value (~2.5) and use a 1-px version of the defect map. Ask me
  for it: the blobs in this PNG are already smeared by H.264.

## 3. Install

1. Copy both files into `Assets/IrisModel/Shaders/NIRCamera/`, and the PNG into `Assets/IrisModel/Textures/`.
2. HDRP Global Settings → Custom Post Process Orders → **After Post Process** → add `NIRCamera`.
3. Add `NIR Camera (BN goggle)` to the VirtualCam's volume: enable it, assign the PNG to `fixedPattern`. If the VirtualCam
   RenderTexture is not sRGB, set `outputIsSRGB` off.
4. Check: pupil floor median 14 (12 real), p5/p95 ≈ 8.6/19.4. The defect dots in the pupil sit where the real ones are, in the
   mirrored view.

## Licence

Re-implemented. The PCG hash is from Jarzynski & Olano, JCGT 9(3) 2020 (public paper). No Shadertoy code is used.
