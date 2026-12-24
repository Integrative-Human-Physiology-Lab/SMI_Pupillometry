# Port 05: lash streaks, defocused lashes, motion blur (checklist 13, "lash streaks / defocused lashes")

**Why HDRP's Depth of Field can't be used here.**
- The real lashes sit ~7 mm in front of the focal plane (~66 vs 73 mm). Their blur circle is 23 px, Gaussian σ ≈ 5.8 px.
- HDRP's physical DoF cannot produce this in our scene. The scene is in **millimetres**, but HDRP's physical camera assumes
  **metres**.
- With the VirtualCam's focal length (17.9 mm, sensor 4.8 x 3.6 mm), matching the measured blur needs f-number ≈ 0.006.
  HDRP clamps the f-number to ≥ 0.7, so its physical mode always renders our lashes sharp.
- (The export's `st_dofInfo` says "blur radius 27 px at −10 mm": that is the batch renderer's own DoF, not the live preview's.)

| file | what |
|---|---|
| `ThinLensDoF.shader` + `ThinLensDoF.cs` | Custom post-process (Before Post Process). A thin lens with the glint-measured optics: blur-circle diameter c = A·F·\|z − s\|/(z·s), σ = c/4. Uses the depth buffer in mm. Scatter-as-gather over a golden-angle spiral, in linear light. |

## Numbers

| | value | source |
|---|---|---|
| focus s | 73.0 mm | GLINT_SHAPE 2c (M glint never defocused, virtual image 73.05 / 73.28 mm) |
| aperture A | 3.2 mm | GLINT_SHAPE 2c + blur_model (lashes ~65.7 mm, σ 6.2 px): the consistent pair |
| F | from the projection matrix (4764 px at 1451 x 1080) | geom_bn camera |
| camera PSF | σ 1.1 px | port 02 (applied after this port, so in quadrature) |
| exposure / motion | e ≈ 0.35 frame (0.32–0.42) | blur_model; GLINT_SHAPE 2d (two fast frames: 0.38 / 0.48) |

## The lash material (from the Monte Carlo appearance fit)

v1's single-view fit found the best shared appearance of the real f531 lashes: **darkness 0.4, width 0.09 mm, hair grey 8**
(montecarlo/REVIEW a_f531). Fitted lashes beat the detector baseline in every third.
- **Width 0.09 mm** (tube diameter at the root), tapering to 0.35x at the tip (mc_geom).
- **Opacity 0.4 at the core.** In NIR, melanin absorbs far less (the iris goes light at 850 nm for the same reason), so a lash
  transmits ~60 % at its core.
  - HDRP: Lit, Surface Type **Transparent**, alpha 0.4, BaseColor black (hair grey 8 is below the sensor black 14, so the
    hair's own radiance is ~0).
  - **Transparent Depth Postpass ON.** Then the DoF port reads the lash's depth and blurs the lash by its own σ, not the
    background's.
- **Shading model.** It does not matter for appearance: the hair radiance is ~0 in this lighting. Kajiya–Kay / Marschner
  (HDRP Hair) would only matter for rim-lit lashes. Keep Lit.
- **Shadows.** The LED shadows of the lashes on skin and globe use the alpha: Cast Shadows ON, Transparent "Shadows from
  alpha" if available. Otherwise set an alpha-clip shadow pass at 0.4 dither.
  - Light-side **glint bites** (a lash between an LED and the cornea dims that glint) need port 01 to see the lashes. That is
    not in port 01 yet; the Monte Carlo renderer has it.

## Motion blur

- HDRP Motion Blur works on motion vectors. The lashes ride the lid, so the lid (and the lashes as its children) needs motion
  vectors: Motion Vectors "Per Object" on their renderers.
- Set the intensity so that the blur length = 0.35 x the per-frame displacement. In HDRP the shutter is the intensity times
  the frame time.
- Our own (Monte Carlo) renderer models the blur exactly: a Gaussian covariance of the sub-step positions, per lash segment.

## Install

1. Copy both files into `Assets/IrisModel/Shaders/ThinLensDoF/`.
2. Register under Before Post Process, add to the VirtualCam volume, enable it. HDRP Depth Of Field **off**.
3. **Check on f531.** A lash crossing the iris should show a ~6 px σ streak with a centre-line contrast of about 0.4 x (lash
   alone). The `SHADER_RENDER` side-by-side shows the real band.
4. **Cost.** 96 samples per pixel at full resolution is ~1–2 ms on the 3060 Ti. Use 48 for live scrubbing.

## Licence

Thin lens: Potmesil & Chakravarty, "A lens and aperture camera model for synthetic image generation", SIGGRAPH 1981. Single-
pass gather DoF is the standard real-time technique (several Shadertoy single-pass DoF shaders exist; the ones found by
search, e.g. https://www.shadertoy.com/view/lstBDl, could not be opened, so none was used). Re-implemented; no code copied.
