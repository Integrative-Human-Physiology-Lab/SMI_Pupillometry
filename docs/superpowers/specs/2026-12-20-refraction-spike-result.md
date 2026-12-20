# Refraction spike: does the lid shadow land in the right place on the iris? (result)

Date: 2026-12-20. Plan 1, Task 6 step 5. Script: `analysis/eyemodel/refraction_spike.py`.
Raw numbers and profiles: `D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/spike/spike_result.json`.

## Question
HDRP's eye shader bends the **view** ray (it draws the iris seen through the cornea), but it shades the iris pixel
at the **cornea surface**: the light and the shadow test start from the cornea, not from the iris plane, and the
light is never bent. Does that put the lid's shadow band on the iris in the wrong place?

## Set-up (same rig for all three renders)
- Virtual camera 60 mm in front of the eye, vertical fov 30 deg, 720x540 px. Eye radius 12 mm (HDRP eye mesh scaled
  23.8x: iris plane 11.85 mm in front of the centre, iris radius 5.24 mm, cornea apex 13.85 mm).
- Lid: lidY0 2.0 mm, lidCurv 0.015, gap 0.3 mm, thickness 1.5 mm. Projected lid edge at the centre column: row 226.2.
- Two LEDs above-front of the eye (5, 6, -22.5) and (10, 6, -22) mm, 3 mm emitters (big enough for the path tracer
  to converge).
- Shadow factor = (iris lit with the lid) / (iris lit without it). Profile along the centre column, mean of 31 columns.
  Band lower edge = where the factor rises through half of the lit level below the band.
  Scale at the iris plane: 0.0478 mm/px.

| | Method | Band lower edge (row) | Band width (px) | Band width (mm) | Lit level below | Render time |
|---|---|---|---|---|---|---|
| (a) | HDRP ray-traced shadows + HDRP eye shader (cornea IOR 1.376) | 247.9 | 21.7 | 1.04 | 1.00 | 2.2 s (both maps, 8 frames each) |
| (b) | HDRP path tracer, geometric eye: refracting cornea mesh IOR 1.376 + iris disc | 262.4 | 36.2 | 1.73 | 0.81 | 42.0 s (2 x 4096 spp) |
| (b0) | as (b) with IOR 1.0 (control: same geometry, no refraction) | 271.9 | 45.7 | 2.18 | 1.00 | 36.5 s (2 x 4096 spp) |

**Difference (b) - (a): +14.5 px = +0.69 mm** (the band reaches 14.5 px further down the iris in the physical render).
(b) - (b0): -9.5 px = -0.45 mm.

Centre-column profiles (row: factor):
- (a)  226: 0.00, 238: 0.00, 244: 0.22, 250: 0.64, 256: 0.96, 262: 1.00 ... 310: 1.00
- (b)  226: 0.12, 238: 0.13, 250: 0.11, 256: 0.19, 262: 0.40, 268: 0.59, 274: 0.79, 280: 0.84 ... 310: 0.79
- (b0) 226: 0.03, 238: 0.01, 256: 0.01, 262: 0.15, 268: 0.36, 274: 0.57, 280: 0.77, 286: 0.90, 292: 1.00

## Reading
1. The eye shader puts the band too high and too narrow: 14.5 px (0.69 mm) above the physical render. Two errors add
   up. Shading at the cornea surface instead of the iris plane, about 2 mm deeper, makes the band too short (see
   (b0): the same geometry without refraction gives a band 24 px longer than (a)). Refraction, which the shader
   ignores for the light, shortens the band again by 9.5 px but does not cancel the first error.
2. In the physical render the lid also takes away about 19 % of the light below the band (lit level 0.81): the
   cornea gathers light from a wider cone, part of which passes the lid. The shadow floor under the lid is 0.12, not
   0: light inter-reflected from the lid and the iris (the path tracer has indirect light, the raster render has none).
3. The band at the pupil edge, which is what the shape analysis needs, is exactly where (a) and (b) disagree most.

## Decision
The band moves by more than 3 px (14.5 px), so **(b) the HDRP path tracer with a geometric cornea is the method for
Plan 2** (fit, lookup table, undo/exclude). The eye-shader render (a) stays for the look of the eye (lit image,
glints, Valentin's scene), not for the illumination map.

## Notes for Plan 2
- In HDRP's path tracer the LEDs must be **emissive spheres**: next-event (shadow) rays toward light components do not
  refract, so only BSDF-sampled paths that hit an emitter carry refracted light. The `LED_*` point lights are turned
  off in this mode (`SpikeBuilder.EmissiveLeds`).
- The cornea material must be **double-sided**, transparent, with alpha 0 and refraction model Sphere: HDRP's
  PathTracingDXR pass forces single-sided refractive materials to the "thin" model (no bending), and Lit's
  transmission is 1 - alpha. (Both were found the hard way: with either one wrong, IOR 1.0 and 3.0 gave the same image.)
- Noise: small emitters are found only by BSDF sampling. 3 mm emitters at 4096 spp with 31-column averaging gave
  clean profiles; real LED sizes (about 1 mm) will need about 9x the samples, or larger effective emitters.
  `maximumSamples` 16384 returned an all-black image in batch mode (HDRP 17.5); 4096 works.
- Speed: about 20 s per 720x540 path-traced frame at 4096 spp on the RTX 3060 Ti, which makes the lookup table
  (spec section 8) mandatory.
- The geometric eye reuses the HDRP eye mesh: its cornea is the part of the mesh inside the iris radius (352
  triangles, smooth normals). A finer cornea mesh is worth it before fitting.
- The LEDs here are above-front of the eye. The plan's default rim LEDs (18 mm from the eye centre, pupil height)
  sit behind the cornea apex plane and light the front of the eye only at grazing angles.
