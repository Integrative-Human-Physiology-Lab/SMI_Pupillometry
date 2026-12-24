# Port 07: iris texture, crypts, depth (checklist 13, "iris texture")

**Status.** Not yet compared with f531; look_fixes lists the iris texture as "to check after fixes".

**BN already has the right texture.** `iris_BN.png` is his own stroma, which PreviewLook maps on IrisMorph. NIR makes stroma
visible through even a brown iris: melanin is nearly transparent at 850 nm (NIST IR 8252, search-confirmed). So for BN:
- **keep his texture**;
- fix the **display albedo**: PreviewLook uses 0.5 x texture, but the real mid-iris L is 0.112, i.e. grey 104 on f531. Set the
  albedo after ports 02 / 10 so the mid-iris grey matches, rather than by eye;
- the **depth / parallax** is physical already: IrisMorph is a 3D surface (Meta OCT morph), so stroma relief parallaxes
  correctly under gaze. A flat disc with parallax mapping (the Unreal / HDRP eye-shader trick) is not needed. **The missing
  piece is the corneal refraction in the raster preview** (a x1.10 magnification). The pupil and limbus are 22–25 px small in
  the raster for that reason (mc2 check), and it is the same cause as port 03's +0.3 mm. For the preview, scale the iris
  texture's apparent radius by 1.10 about the pupil centre, or use the path tracer (pt_cornea_fix: x1.121–1.126 correct).

**`IrisStroma.hlsl` (other subjects, or low strength for BN).** Procedural NIR stroma detail:
- radial fibres;
- crypts as radially elongated Worley cells just outside the collarette;
- the collarette at 1/3 of the iris width;
- outer circular contraction furrows.

Multiply it into the base colour. Shader Graph inputs: rN = (r − r_pupil)/(R_limbus − r_pupil) from Position (Object) of
IrisMorph; ang = atan2(y, x); Strength 0.5; CryptDensity 9; FibreCount 220.

**Literature.**
- Lefohn et al., "An Ocularist's Approach to Human Iris Synthesis", IEEE CG&A 23(6) 2003 (layered painted stroma; search-
  confirmed).
- François et al., "Image-Based Modeling of the Human Eye", IEEE TVCG 15(5) 2009 (refraction removed from iris photos; the
  inverse of what we need for BN's texture; search-confirmed).
- Bérard et al., "High-Quality Capture of Eyes", ACM TOG 33(6) 2014 (iris deformation with pupil size; IrisMorph's job).
- TekF's "Realistic Eye" Shadertoy (https://www.shadertoy.com/view/XsfGWj; page not readable here, metadata from search)
  ray-traces iris refraction through the cornea. That is the right model for the preview, at shader cost.

**Licence.** Re-implemented Worley / value noise. No Shadertoy code is used.
