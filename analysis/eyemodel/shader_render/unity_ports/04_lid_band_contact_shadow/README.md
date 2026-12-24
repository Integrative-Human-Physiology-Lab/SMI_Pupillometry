# Port 04: the dark band under the upper-lid border (checklist 13, "lid band")

**What it is.** LASH_MATCH/band_physics showed the band is the **shadow of the lid's contact line (posterior lid lip) on the
iris, cast through the refracting cornea**:
- a bare lid lip reproduces its depth, position and width with no free parameter;
- the meniscus deepens it slightly;
- the lashes change it by ≤ 0.03.

**Why the Unity preview cannot show it.**
- The raster preview's cornea is a non-refracting glaze, so HDRP's shadow maps put the lid's shadow where straight light rays
  would.
- The path tracer refracts correctly (pt_cornea_fix), but it is not the live view.
- This port computes the refracted visibility analytically, per iris fragment, and multiplies the iris base colour.

| file | what |
|---|---|
| `LidContactShadow.hlsl` | Shader Graph Custom Function `LidBand` for the iris material (inputs: absolute world position, base colour). For each light it solves the corneal ENTRY point of the refracted path to the iris point by fixed-point iteration (forward refraction only), then tests it against the lid contact line y_c(x). LEDs plus a sampled goggle-fixed field. |
| `LidContactGlobals.cs` | Sets the globals. It **fits the contact line** to the LidMarginStrip vertices that touch the globe (per 0.5 mm of x, the vertex nearest the cornea conic / globe), and reports the fit rms. |
| `check_vs_band_physics.json` | The numpy mirror of the same iteration (`analysis/eyemodel/shader_render/sr_lidband_check.py`). |

## The physics in two lines

- At the steep upper cornea, light from the goggle-fixed LEDs refracts so that inside the eye it travels down-and-back.
- Iris points just below the contact B therefore receive light that entered ABOVE B, where the lid covers the cornea. Their
  shadow edge lies a fixed ~0.25–0.45 mm below B.
- The camera's own refraction puts B's image almost exactly over that edge, so the band hangs from the border at every gap.

## Check against band_physics (numpy mirror; LED-only 50 % edge, on the iris plane, mm below B)

| gap (px) | 17 | 29 | 59 | 100 | 120 |
|---|---|---|---|---|---|
| band_physics (geom_bn rig LEDs, 2.5D cylinder cornea) | 0.24 | 0.26 | 0.32 | 0.38 | 0.38 |
| this port, refit **nasal** LED (3D sphere) | 0.445 | 0.455 | 0.46 | 0.435 | 0.745 |
| this port, refit temporal LED | 0.085 | 0.11 | 0.37 | 1.0 | 1.3 |
| this port, geom_bn rig LEDs | 0.14 | 0.16 | 0.33 | 0.98 | 1.30 |

- **Small and medium gaps (17–59 px):** the port and band_physics agree within 0.1 mm (≤ 7 px).
- **Large gaps (100–120 px):** the temporal LED's edge runs away to 1.0–1.3 mm. This is a real difference of the 3D geometry.
  - At those lid heights the temporal LED's light reaches the upper iris only through the corneal periphery beyond the limbus
    (|E| > 6 mm), i.e. through the opaque sclera.
  - band_physics' x-invariant cylinder cornea has no limbus there.
  - So the 3D port predicts a deeper, wider band on the temporal side at large gaps.
  - This is testable on the real frames: band_physics' all-eyes > 90 px bin (real min 0.64 @ 4.3 px, half 26 px) is the
    comparison.
- **The light mix matters.** band_physics needed LED + a broad goggle-fixed field: LED-only vs field-only shift the minimum by
  ±0.05 and the half-recovery by 16–37 px. The field is the `_IS_Field` ring (22–70 deg about the camera direction, weight
  `fieldWeight` relative to the LEDs).
  - Start at weight 1.
  - Tune it on the real band profiles (`band_physics/real_bands.json`: BN f95 min 0.57 @ 6 px, half 29 px; f98 0.63 @ 4 px,
    half 41 px), measured the same way (column median below the border).

## Install (unity-look agent)

1. In the iris Shader Graph (the same graph as port 03):
   - Base Color → `LimbusIris` → **`LidBand`** (File `LidContactShadow.hlsl`) → Base Color.
   - Input `PositionAbsWS` = Position (Absolute World).
2. Add `LidContactGlobals` to SMI_Head_Rig/Eye:
   - assign the LidMarginStrip and the two `[refit]` LEDs;
   - check `contactFitRmsMm` (< 0.05 mm expected for a smooth strip);
   - tick `refitEveryFrame` if the lid moves live.
3. **Avoid a double shadow.** The HDRP shadow of the lid on the (unrefracted) iris lands at the wrong place.
   - In the two `[refit]` LEDs use Custom Shadow Layers, and leave the iris's rendering layer out of the layers whose shadows it
     receives;
   - or set the head proxy / margin strip to "Shadows Only = off, Cast Shadows = off" for the preview. The lashes' own
     shadows are unaffected (port 05).
4. Gaze or lid change: everything is per frame (eye-local maths), so no rebake.

## Licence

Re-implemented from band_physics' physics (our own work) and Snell's law. No external code.
