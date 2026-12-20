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
- Lid: lidY0 2.0 mm, lidCurv 0.015, thickness 1.5 mm, **resting on the eye** (inner surface = the eye mesh surface,
  sclera or cornea at the current gaze, + 0.02 mm tear film; measured gap 0.010-0.043 mm). Projected lid edge at the
  centre column: row 226.5.
- Two LEDs above-front of the eye (5, 6, -22.5) and (10, 6, -22) mm, 3 mm emitters (big enough for the path tracer
  to converge).
- Shadow factor = (iris lit with the lid) / (iris lit without it). Profile along the centre column, mean of 31 columns.
  Band lower edge = where the factor rises through half of the lit level below the band.
  Scale at the iris plane: 0.0478 mm/px.

### Result (lid resting on the eye, re-run 2026-12-20)

| | Method | Band lower edge (row) | Band width (px) | Band width (mm) | Lit level below | Render time |
|---|---|---|---|---|---|---|
| (a) | HDRP ray-traced shadows + HDRP eye shader (cornea IOR 1.376) | 243.5 | 17.1 | 0.82 | 1.00 | 39.1 s* |
| (b) | HDRP path tracer, geometric eye: refracting cornea mesh IOR 1.376 + iris disc | 257.0 | 30.5 | 1.46 | 0.82 | 90.5 s* (2 x 4096 spp) |
| (b0) | as (b) with IOR 1.0 (control: same geometry, no refraction) | 266.3 | 39.9 | 1.90 | 1.00 | 77.1 s* (2 x 4096 spp) |

\* Render times now include building the resting lid and measuring its gap (about 15-20 s per Unity render).

**Difference (b) - (a): +13.5 px = +0.64 mm** (the band reaches 13.5 px further down the iris in the physical render).
(b) - (b0): -9.3 px = -0.45 mm.

Centre-column profiles (row: factor):
- (a)  226: 0.00, 238: 0.05, 244: 0.54, 250: 0.96, 256: 1.00 ... 310: 1.00
- (b)  226: 0.11, 238: 0.13, 250: 0.16, 256: 0.36, 262: 0.59, 268: 0.79, 274: 0.88, 280: 0.85 ... 310: 0.80
- (b0) 226: 0.05, 244: 0.01, 256: 0.12, 262: 0.32, 268: 0.55, 274: 0.80, 280: 0.95, 286: 1.00

### Change from the first run (lid floating 0.3 mm above the cornea-apex sphere)
The first run used a lid shaped as a sphere 0.3 mm outside the cornea apex, which left about 1.8 mm of air between
the lid and the sclera. Valentin saw the gap in SMI_Rig; a real lid rests on the tear film. Old vs new:

| | Band lower edge (row) old -> new | Band width (px) old -> new |
|---|---|---|
| (a) | 247.9 -> 243.5 | 21.7 -> 17.1 |
| (b) | 262.4 -> 257.0 | 36.2 -> 30.5 |
| (b0) | 271.9 -> 266.3 | 45.7 -> 39.9 |
| (b) - (a) | +14.5 px (0.69 mm) -> +13.5 px (0.64 mm) | |

The resting lid makes every band about 5 px (0.25 mm) narrower: its lip now sits on the cornea instead of 0.3-0.5 mm
in front of it, so less of the iris below the margin is in its shadow. The difference between the methods hardly
changes, and the decision stands. (Raw numbers of the first run:
`D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/spike/spike_result_floatinglid.json`.)

## Reading
1. The eye shader puts the band too high and too narrow: 13.5 px (0.64 mm) above the physical render. Two errors add
   up. Shading at the cornea surface instead of the iris plane, about 2 mm deeper, makes the band too short (see
   (b0): the same geometry without refraction gives a band 23 px longer than (a)). Refraction, which the shader
   ignores for the light, shortens the band again by 9.3 px but does not cancel the first error.
2. In the physical render the lid also takes away about 18 % of the light below the band (lit level 0.82): the
   cornea gathers light from a wider cone, part of which passes the lid. The shadow floor under the lid is 0.12, not
   0: light inter-reflected from the lid and the iris (the path tracer has indirect light, the raster render has none).
3. The band at the pupil edge, which is what the shape analysis needs, is exactly where (a) and (b) disagree most.

## Decision
The band moves by more than 3 px (13.5 px with the resting lid; 14.5 px with the first, floating lid), so **(b) the HDRP path tracer with a geometric cornea is the method for
Plan 2** (fit, lookup table, undo/exclude). The eye-shader render (a) stays for the look of the eye (lit image,
glints, Valentin's scene), not for the illumination map.

Note (later the same day): the goggle geometry was updated from Valentin's photos (foam eye cup with its front wall at
z = -21.9 mm, mirror 38 mm away). The spike's LEDs were moved from z = -22.5 / -22.0 to -21.5 / -21.0 mm so they sit
inside the cup; the numbers above were measured before that change (virtual camera, mirror not in the light path).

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
