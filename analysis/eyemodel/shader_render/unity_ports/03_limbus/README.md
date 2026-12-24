# Port 03: the limbus profile (checklist 10)

**Real vs Unity (look_fixes).**
- Real: a soft iris → sclera ramp, and an outer iris band darker than the mid iris.
- Unity: a hard step, plus a thin dark line (62 grey, ~6 px) at the iris edge.

| file | what |
|---|---|
| `LimbusBlend.hlsl` | Shader Graph Custom Functions `LimbusIris` and `LimbusSclera` (File mode). They work from the fragment's distance to the eye axis, in mm. |
| `LimbusGlobals.cs` | Sets the globals: the eye's world→local matrix and the limbus numbers below. |

## The numbers (real f531, from your `limbus_profiles.json`, nasal ±30 deg sector, converted to LINEAR light)

| quantity | real | in the port |
|---|---|---|
| mid iris (r 300 px) | grey 104, L 0.112 | the texture as is |
| outer iris band (r 358–376 px) | grey 86–88, L 0.068 | × **0.61** (linear), ramping in from 1.4 to 0.5 mm inside the edge |
| sclera (r > 440 px) | grey 140, L 0.237 | the sclera albedo as is |
| iris → sclera step: 10 / 50 / 90 % | r 384 / 405 / 422 px | logistic, **10–90 % width 0.57 mm** (38 px at 66.8 px/mm) |
| where the step is centred | real r50 ~20 px beyond the raster's iris edge (376.8 px) | **centre at R + 0.30 mm**. This is the same +0.3 mm as the batch trace's "12-21" blend: the raster lacks the cornea's 1.1x magnification of the iris (the pupil is 25 px small for the same reason, mc2 check). |

**The temporal sector is darker on both sides of the edge.**
- Iris 89 → 57 grey, sclera 102.
- That is the goggle lighting gradient (the fan, port 10), not albedo. Check the temporal profile only after the lighting is
  right; it should then follow by itself.

## Physics (why a ramp and a dark band)

**The ramp.**
- The corneo-scleral junction is not an edge.
- The opaque sclera overlaps the clear cornea across the ~1 mm limbal zone, thinning toward it, so the iris image fades into
  the sclera.
- The ~0.6 mm 10–90 % width is that overlap, blurred by the camera PSF (1.1 px, negligible here).

**The dark outer band.**
- The ciliary zone and the iris root are seen and lit through the steep corneal periphery. There the Fresnel loss rises and the
  refracted LED light arrives at grazing incidence.
- The scleral spur also partly hides the root.
- Real-time eye shaders expose this as a "limbal ring":
  - Unity's HDRP Eye shader has limbal-ring size / fade / intensity
    (https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@12.1/manual/eye-shader.html);
  - Jimenez & von der Pahlen, "Separable SSS and Photorealistic Eyes Rendering", SIGGRAPH 2012 Advances
    (https://www.advances.realtimerendering.com/s2012/index.html).
- Here the band is set from the measured profile instead of by eye.

**The thin dark line in Unity.**
- It is the limbal WALL of `AnatomicalEye.ScleraShell` (the opaque ring from 2.3 mm behind the limbus), or the IrisMorph rim's
  normals facing away from the LEDs.
- With the blend, the wall and the rim fall where α > 0.5 and take the sclera / iris-edge colour.
- If the line survives, give the wall the sclera material with `LimbusSclera`.

## Install (unity-look agent)

The iris and sclera materials are HDRP/Lit now, so the function needs a graph.
- **(A) Shader Graph.** Make an HDRP Lit Shader Graph per material:
  - Base Color = BaseColorMap × BaseColor → Custom Function (File `LimbusBlend.hlsl`, name `LimbusIris` for the iris,
    `LimbusSclera` for the sclera) → Base Color;
  - input `PositionAbsWS` = Position node, space Absolute World;
  - keep the current smoothness / normal settings;
  - add `LimbusGlobals` to SMI_Head_Rig/Eye.
- **(B) Bake, no graph.** Apply the same two functions to the iris texture (iris_BN.png, through IrisMorph's UV → radius map)
  and to a sclera texture. This is less exact under gaze changes but needs no new shader.
- **Check:** rerun your `limbus_profile.py` on the new VirtualCam picture. The targets are the table above: 10/50/90 % at
  384/405/422 px, band 86–88 grey, no dip below ~85 at the edge.

## Licence

Re-implemented from the measured profile. No shader code is copied.
