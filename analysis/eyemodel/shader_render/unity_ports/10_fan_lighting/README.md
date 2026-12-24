# Port 10: the fan (nasal-bright lighting gradient, checklist 12)

**What it is.** A goggle-fixed lighting gradient (12-21 notes). The rig LEDs are aimed at the apex, cos^n beams with 25 deg
half power, and nasal is ~2x temporal.

**Physics check from the exported scene (Unity's refit LEDs).**
- Beam: cos^n with n = ln 0.5 / ln cos 25 = **7.0**. The scene's cookie `RigRefit_LedBeam_cos_half25deg` implements it.
- Irradiance at the apex ~ I / r²:
  - T: 214 cd at ~33 mm gives 0.20;
  - N: 4671 cd at ~90 mm gives 0.58.
  - So **N/T ≈ 2.9 at the apex.**
- The gradient across the eye comes from:
  - each LED's own 1/r² across the ~24 mm field. T is close (33 mm), so its fall-off across the eye is steep: (33/45)² ≈ 0.55
    from the temporal to the nasal canthus;
  - the cos^7 beam, which drops ~25 % per 10 deg off-axis;
  - the Lambert term on the curved globe and lid.

**Check (after ports 02 and 03, before touching any light).**
1. Radial profiles at ±30 deg sectors (your `limbus_profile.py`): the real temporal sector is darker than the nasal on BOTH sides
   of the limbus (iris 89 / 66 vs 104 / 87; sclera 102 vs 140). The ratio temporal / nasal in linear light is ≈ 0.6 on the
   sclera.
2. The same ratio in Unity. If it is wrong, it is the LED distances, not the albedos: RIG_REFIT 5 leaves the nasal LED's
   distance unidentified, and GLINT_SHAPE 2a's same-part hypothesis puts it at 50–55 mm.
3. **Port 01's glint radiometry is an independent measurement, and it disagrees.**
   - Irradiance from an LED at the eye is E = L x Ω, where L is the face radiance and Ω the solid angle of its face seen from
     the eye.
   - The glint measures both, without knowing the distance:
     - **L** from the unsaturated P2: T 170, N 340, display-linear;
     - **Ω** from the glint's image size: the GLINT_SHAPE faces at the refit distances, T 7.2 mm² / 33² mm², N 24.5 mm² / 90²
       mm², so Ω_N/Ω_T = 0.46.
   - So **E_N / E_T ≈ 2.0 x 0.46 ≈ 0.9 from the glints**, against **2.9 from the refit intensities** and **~2 in the real
     fan**.
   - Moving the nasal LED does not change the glint number: Ω is what the glint size measures.
   - **A 2–3x conflict between the LED as seen in the cornea and the LED as a lamp.** Possible causes: the face is not uniformly
     bright (a small die behind a diffusing dome, so the saturated glint overstates Ω; GLINT_SHAPE 1 already says the saturated
     area overstates the emitter); the beams are not apex-aimed; or part of the 'nasal' diffuse light is the weak goggle sources
     (N2 / S are nasal).
   - **Not resolved.** Keep the refit intensities for the diffuse light (they fit the image), port 01's radiances for the glints,
     and note the conflict for RIG_REFIT.
