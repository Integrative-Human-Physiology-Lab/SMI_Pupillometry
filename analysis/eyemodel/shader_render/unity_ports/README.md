# UNITY_PORTS: Shadertoy / real-time techniques ported to Valentin's HDRP scene, one folder per unexplained feature of BN f531

**For the unity-look agent to apply.** I did not open Unity or edit the project. Nothing here has been compiled in Unity yet.
Where a port is physics I could check without Unity, a CPU mirror of the same maths was run against the real frame. Those
mirrors are in repo `analysis/eyemodel/shader_render/`.

| look_fixes # | feature | port | checked how | status |
|---|---|---|---|---|
| 1 | T glint oval (h/w 1.46) | 01 | CPU emulation vs raw f531 | emulated h/w 1.48, saturated area 883 vs 824 px |
| 2 | N glint size / shape | 01 | same | 356 vs 368 px, h/w 1.07 vs 1.12 |
| 3 | medium glint M | 01 (optional; already right) | position 1.2 px | Unity's own M is fine |
| 4, 5 | P2_N, P2_T | 01 | model positions vs your offsets | ≤ 3.6 px with R2 = 6.45 mm (**BN's posterior cornea, fitted from his P2**) |
| 6 | P4_N | 01 | same | 15.6 px off (population lens) |
| 7 | S, the 8 o'clock spot + smear | 01 | placed by mirror inversion; distance from gaze rigidity (slope 0.020 at D 60 mm = measured 0.02) | contrast 60 vs 60 |
| 8 | N2 | 01 | same (D 90 mm, slope 0.028) | position exact by construction; contrast 90 vs 118 |
| 9 | pupil floor 12 grey | 02 | physics: dark-pupil geometry; noise matches p5/p95 | settings list + camera post |
| 10 | limbus ramp + dark outer band | 03 | fitted to your profiles | targets in README |
| 11 | sensor defects | 02 | the HOT_MIRROR fixed pattern as a texture | ready |
| 12 | fan | 10 | physics check: **found a 2–3x conflict** between glint radiometry and the refit LED intensities | open |
| 13 | lid band | 04 | numpy mirror vs band_physics | agrees ≤ 0.1 mm at gaps ≤ 59 px; differs at large gaps (limbus cut-off, explained) |
| 13 | lash streaks / defocus | 05 | HDRP's physical DoF cannot do a mm scene (it needs f/0.006); own thin-lens DoF | ready |
| 13 | skin speckle, NIR SSS | 06 | literature values; World Scale 0.001 | not compared |
| 13 | iris texture / crypts / depth | 07 | BN keeps his own texture; the missing x1.10 refraction magnification is the real gap | not compared |
| 13 | tear meniscus | 08 | numbers + why the highlight is a PSF-wide line | not compared |
| 13 | caruncle | 09 | recipe | not compared |

Suggested order: 02 (camera, so greys mean something), 01, 03, 04, 05, then 06–10.
