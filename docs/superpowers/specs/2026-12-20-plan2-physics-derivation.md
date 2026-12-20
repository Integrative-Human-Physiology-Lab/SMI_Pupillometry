# Plan 2: rig parameters derived from physics, then refined by the fit

Date: 2026-12-20. Code: `analysis/eyemodel/physics.py` (derivation), the `fit_rig` job (refinement). Numbers: `D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/PLAN2/<session>/rig_fit.json`.

Each value is tagged: **[M]** measured, **[A]** assumed or prior, **[C]** computed from M and A, **[F]** fitted.

## 1. The eye (anatomical, not the HDRP mesh)
- The HDRP eye mesh measures as a **10.19 mm** cornea sphere (centre 3.72 mm from the eye centre, fit rms 0.016 mm) [M, `geometry_probe`]. Its limbus radius is 5.24 mm [M]. Le Grand's cornea is 7.8 mm and a human limbus is ~5.9 mm (HVID 11.8 mm) [A].
- Glint offsets scale with the corneal radius, and the shadow on the iris depends on corneal refraction. So the optics, the fit and the path-traced shadows use an **anatomical eye** (`EyeOptics.LeGrand`) [C]:
  - sclera R 12 mm [A];
  - cornea R 7.8 mm [A], placed to meet the sclera exactly at the limbus (radius 5.9 mm [A]). The limbus plane is then at sqrt(144 - 5.9^2) = **10.45 mm** in front of the eye centre, the cornea centre at **5.35 mm**, and the apex at **13.15 mm** [C];
  - iris plane 3.4 mm behind the apex, at **9.75 mm** [A: anterior chamber depth 3.6 mm minus the lens bulge];
  - index 1.376 [A].
- Valentin decides whether the rendered *look* should also switch to this eye. Today only the optics and shadows use it.

## 2. Camera (thin lens)
- Image scale: limbus R 392 px [M, BN calib v6] / 5.9 mm [A] = **66.4 px/mm** [C].
- The sensor is a 1/3" chip [A]. Its 3.6 mm height maps to the 1080 picture rows, which gives **300 px/mm** on the sensor [C].
- Magnification m = 66.4 / 300 = **0.221** [C].
- M12 lens, f = 12 mm [A]:
  - object distance d_o = f(1 + 1/m) = **66.2 mm** (lens to the focus plane, i.e. the pupil plane);
  - image distance d_i = f(1 + m) = 14.66 mm;
  - pinhole-equivalent focal length = d_i x 300 = **4397 px**;
  - vertical field of view **14.0 deg** [C].
- Camera to eye centre = 66.2 + the iris-plane depth. This gives **~76-78 mm** [C]; **78 mm** is used.
- Fit: the glint residual is **flat in the camera distance** [F]. BN median 0.87 px at 40 mm, 0.72 px at 78 mm, 0.65 px at 120 mm. **The glints do not identify the distance**, so it stays at the thin-lens 78 mm. The camera scale then follows from the limbus: fPx = R_limbus (D - 10.45) / 5.9 = **4455 px** for BN [C]. This agrees with the thin-lens 4397 px within 1.3 %.

## 2b. Update (coordinator, goggle reference photos): camera path ~86 mm
- The lens sits ~48 mm lateral of the eye, and the plate is 38 mm from the eye at 45 deg. The camera's optical path is therefore **~86 mm** [M, photos] (73-78 mm was assumed above).
- With m = 0.22, the lens is f = m d/(1 + m) = **~15.5 mm**, i.e. a ~16 mm M12 [C], not 12 mm.
- The glints do not constrain the distance (section 2), so the fits now take **86 mm as the prior**. This applies to `fit_rig.D_PHYSICS`, `pose.solve_subject` and `frame_states.build_session`.
- The camera scale still follows from the limbus radius: fPx = R_limbus (86 - 10.45) / 5.9 = **5020 px** for BN.
- The IR is 950 nm and stroboscopic (SMI flyer).

## 3. LEDs
- Glints fix the LED **directions** only. Valentin no longer has the goggles, so the **distance** cannot be measured. It is fitted later from the shadows (edge hardness and position, illumination falloff).
- The first fit placed the LEDs on the eye-cup rim plane (z = cupFrontZ + 1.5 = -20.4 mm) [A].
  - BN result [F]: nasal LED 42.5 deg and temporal LED 51.6 deg off the camera axis, both at eye level.
  - Glint residuals [F]: nasal median 0.46 px; temporal median 1.14 px, p90 29 px.
  - The temporal LED sits on the rim's radius bound (18.9 of 19 mm). The rim-plane constraint is therefore active.
  - A direction parametrisation (azimuth and elevation from the cornea centre, at a nominal distance) is staged. It is not applied yet, because the head agent holds the render server.
- For comparison, the orthographic estimate from BN f531 is ~47 and ~63 deg (head spike `params_derivation.md`). The difference comes from the finite LED distance and the per-frame gaze.
- LED size: about 1 mm apparent radius (the lit dome of a 3 mm T-1 LED) [A]. It is refined from the shadow penumbra.

## 4. CL_06012022 (different scale and set-up)
- CL has no QC-good calibrated limbus in its pilot clips. Its radius is taken from the QC-good segments of part _1: 409.8 and 420.1 px, so **415 px** [M, approximate].
- CL's pupil is ~90 px (BN ~249 px). Its nasal glint sits ~1.5 mm from the pupil centre (BN 3.1 mm), and the temporal glint is mostly absent (8 of 61 frames).
- The rim-plane fit fails for CL: median 14 px, with both LEDs on the inner radius bound. CL's LED directions are closer to the camera axis, which is consistent with the goggles sitting farther from the face.
- So the CL rig is **not** the BN rig. The pose tracking reuses the BN rig for every subject and flags this.
