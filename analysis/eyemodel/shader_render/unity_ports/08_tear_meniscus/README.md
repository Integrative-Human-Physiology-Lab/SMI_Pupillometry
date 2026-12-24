# Port 08: tear meniscus highlight (checklist 13, look_fixes' "tear meniscus")

The geometry already exists: `LidMarginStrip.BuildMeniscus`, LashMultiFrameJob `meniscus`, `menHmm 0.25`, `menArcMm 0.32`,
`menIor 1.336`. This port only gives the physical numbers and the reason the highlight is a thin line.

| quantity | value | source |
|---|---|---|
| upper meniscus height | 268 ± 76 µm (and 267 ± 54) | Wang et al., IOVS 2006; AJO 2008 (band_physics, read in full) |
| radius of curvature | 241 ± 152 µm (254 ± 82) | same |
| index at 850–950 nm | **1.327–1.329** (not 1.336, the 589 nm value) | water dispersion; cornea medium 1.329 in ForwardIris |
| F0 | ((1.328 − 1)/(2.328))² = 0.020 | Fresnel |

**Why a thin bright line.**
- The meniscus is a concave water fillet of radius r ≈ 0.24 mm along the lid.
- An LED images into it where the surface normal bisects the LED and camera directions. For a cylinder that is one line along
  the lid.
- Its width across is set by the LED's angular size seen from the meniscus (0.5 mm at 30–90 mm, 0.3–1 deg). That gives
  r x 0.5–2 deg ≈ 2–8 µm, far below a pixel (15 µm), so the observed width is the PSF (σ 1.1 px) and the line's
  brightness ~ F0 x LED radiance x (width / pixel).
- It is a weak, PSF-wide line hugging the lid border, brighter under the nasal LED.

**HDRP.**
- Water material: smoothness 1, specular colour 0.020 (or IOR 1.328), not transparent-refractive in the raster (that is the
  path tracer's job).
- Keep the `[refit]` LEDs' specular ON for the meniscus. Port 01's light-layer split removes them only from the cornea.
- **Check.** On f531 the highlight should sit 0–3 px below the border and peak ≤ +20 grey over the band. If it is wider than
  ~3 px, the strip's curvature is too flat (radius too large) or its smoothness is < 1.

**Note (band_physics).** The meniscus does not create the dark band (port 04); it deepens it slightly and moves its minimum
down 1–3 px.
