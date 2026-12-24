# Port 06: lid skin, NIR subsurface scattering and specular speckle (checklist 13, "skin speckle")

**Status.** Physics and code are ready. **Not yet compared with f531**: look_fixes lists skin speckle as "to check after fixes".

## 1. Subsurface scattering at 850 nm (HDRP Diffusion Profile)

**What changes in the NIR.** Melanin and haemoglobin absorb far less there. The cohort data quoted by the eye-harvest search
(PMC10704088, search-confirmed, values vary between studies, PMC10368038) give:
- upper-dermis μa ≈ 0.005 /mm at 850 nm, against 0.094 /mm at 475 nm;
- μs' ≈ 1–1.5 /mm, g 0.8–0.95.

**So the diffusion length is millimetres.** L_d = 1/sqrt(3 μa (μa + μs')) ≈ 4–7 mm, and a profile with **scattering distance
~2–3 mm** (grey, the same in all channels) is the starting point. Lid skin looks soft and translucent in NIR, and shadow edges
on skin blur by ~1 mm: the lash shadows on the lid are soft for this reason, not only from the LED size.

**HDRP settings.**
- Diffusion Profile:
  - Scattering Distance (R = G = B) 2.5 mm.
  - **World Scale = 0.001**: one scene unit is 1 mm, and HDRP assumes metres. This is the most likely reason a profile looks
    wrong in this scene.
  - Transmission mode Thin Object for the lid (thickness map ≈ 0.6 mm at the margin).
  - Dual-lobe specular: smoothness 0.45 / 0.80, mix 0.85 / 0.15.
- ShadowMatchJob already creates a skin DiffusionProfile (`skinDp`). Check its World Scale.
- Reference: Jimenez et al., "Separable Subsurface Scattering", CGF 34(6) 2015
  (https://graphics.unizar.es/papers/Separable-Subsurface-Scattering.pdf), the algorithm behind HDRP's SSS; Penner 2011
  pre-integrated skin is the cheaper alternative.

## 2. Specular speckle (`SkinMicroSpeckle.hlsl`)

**What it is.** Real lid skin under point LEDs shows sparse micro-glints: oily ridges and pore rims whose normals happen to
bisect LED and camera. A smooth mesh with one roughness cannot make them.

**What the function does.** It perturbs the normal with two octaves of value noise with analytic derivatives (pores
0.15 mm, furrows 0.5 mm). It raises the smoothness on ~15 % of the area (oily ridges). It is evaluated on the head proxy's
object position in mm, so the pattern is skin-fixed and does not swim with gaze.

**Shader Graph wiring.** Inputs:
- PositionMm = Position (Object; the head proxy is mm);
- NormalWS, TangentWS (World);
- PoreMm 0.15, FurrowMm 0.5;
- SlopePore 0.25, SlopeFurrow 0.12;
- RidgeFraction 0.15.

Outputs: NormalOutWS → Normal (World space), Smoothness → Smoothness.

**Check on f531.** Count the skin micro-glints above the local background by +20 grey in a 200 x 100 px lid patch, real vs
Unity. Tune `RidgeFraction` (count) and `SlopePore` (spread).

## Licence

Re-implemented noise: value noise with an analytic derivative, as explained in iq's noise-derivative articles. The article page
was not opened by me. No Shadertoy code is used.
