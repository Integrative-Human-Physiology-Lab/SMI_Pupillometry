// RigParams.cs -- every parameter of the SMI eye rig, read from JSON (JsonUtility). Units: mm, degrees.
// Scene frame: eye centre at the origin, gaze along -z toward the virtual camera, y up, x = subject's LEFT
// (left eye). The virtual camera looks along +z, so +x is image right in its (unflipped) render.
using System;

[Serializable]
public class RigParams
{
    // ---- output ----
    public int width = 1440, height = 1080;
    public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS";
    public string name = "render";

    // ---- rendering ----
    public string shadowMode = "raytraced";   // "raytraced" | "shadowmap"; falls back to shadowmap if DXR is unavailable
    public float exposureEV = -3f;            // fixed exposure (EV100); no auto exposure, no tonemapping
    public int accum = 8;                     // renders averaged per output image (ray-traced shadow noise)

    // ---- eye (Task 2) ----
    public float eyeR = 12f;                  // eyeball radius
    public float corneaIOR = 1.369f;          // human cornea (HDRP's eye hard-codes 1.3333; our shader copy exposes it)
    public float gazeX = 0f, gazeY = 0f;      // deg: +gazeX turns the cornea toward +x (image right), +gazeY up
    public float pupilR = 2.5f;               // pupil radius
    public string irisLook = "ir";            // "ir": grey iris, black pupil, light sclera (like our IR frames); "sample": HDRP textures

    // ---- virtual camera (Task 2): straight in front of the eye, looking along +z ----
    public float camDist = 86f;               // virtual camera to eye centre = plate-to-eye 38 + lens-to-plate 48 (the lens sits
                                              // ~48 mm lateral of the eye: VisualEyes/2D-VOG front photo, GOGGLE_REFERENCE)
    public float camFovDeg = 11.5f;           // vertical field of view: BN framing (iris ~half the 4:3 width) at 86 mm
    public float camHeight = 0f;              // lens height above eye level (mm); SMI photos: at eye height
    public float camPitchDeg = 0f;            // + looks up at the mirror/eye; SMI photos: no vertical tilt

    // ---- SMI goggles (Task 3) ----
    public float mirrorDist = 38f;            // hot-mirror centre, in front of the eye along -z (in front of the eye cup)
    public float mirrorYawDeg = 45f;          // vertical plate turned about y; eye-side normal (sin, 0, cos)
    public float mirrorThick = 1f;            // plate thickness (back surface = plain glass, ~4 %)
    public float mirrorW = 42f, mirrorH = 48f;  // the IR plate (five-sided, upper outer corner cut; evidENT 62000011) ...
    public float mirrorCutCorner = 12f;       // (unused: the plate is the 2D-VOG spare part's pentagon, see GoggleBuilder.Plate)
    public float mirrorReflectivity = 1f;     // IR reflectance of the front surface (0: no mirror image)

    // ---- goggle SHELL (photo_02, Valentin 2026-12-20): the black moulded plastic shell along the goggle outline,
    //      spanning BOTH eyes, nose cut-out, resting on the cheeks and the nose bridge; NO foam around the eyes (the
    //      only foam is the headband); the space in front of the eye is open up to the plate (visor off). SideCam's
    //      direct view of the eye is blocked by the temple box. ----
    public float cupFaceZ = -8f;              // shell back, on the face (SMI_Head_Rig: follows Gawain's skin)
    public float cupFrontZ = -18f;            // front edge of the shell = the goggle frame band
    public float frameW = 184f, frameH = 70f; // goggle frame/visor opening, outer size (both eyes; front photo ~184 x 75 mm)
    public float frameCentreX = -31.5f;       // the frame's centre = the nose (half the interpupillary distance nasally)
    public float cupWall = 15f;               // shell band width
    public float noseNotchW = 34f;            // nose cut-out: width at the bottom edge ...
    public float noseNotchTopY = -12f;        // ... the shell crosses the nose bridge below the eye's inner corner
    public float cupReflectance = 0.04f;      // black plastic, NIR reflectance (slightly glossy)
    public float cupNasalHalfW = 15f, cupTemporalHalfW = 20f, cupHalfH = 16f;   // (compat, unused)
    public float cupRadius = 20f;             // (compat, unused)
    public float cupAperture = 0f;            // (unused since 2026-12-20: there is no front wall)
    public float lensBarrelLength = 14f;      // M12 lens + holder in the temple box's inner wall: limits SideCam's view cone
    public float lensBarrelRadius = 5f;       //   to +-20 deg (the eye is >= 23 deg off the camera axis)
    public string camMode = "virtual";        // "virtual": camera straight in front (unflipped); "side": SideCam via the mirror

    // ---- upper lid (Task 4), head-fixed. Margin curve y = lidY0 - lidCurv*x^2 - lidTilt*x (virtual-camera frame) ----
    public float lidY0 = 2.0f;
    public float lidCurv = 0.015f;            // 1/mm
    public float lidTilt = 0f;                // mm/mm
    public float lidGap = 0.02f;              // tear film: the lid rests on the eye surface (sclera or cornea, current gaze)
    public float lidThick = 1.5f;             // shell (and lip) thickness
    public string lidModel = "shell";       // ILidModel behind LidSpec: "shell" (LidBuilder) | "head" (Plan 2 Task 13)
    public LashSpec lash = new LashSpec();    // eyelashes (the shell ignores them; the head model uses them)

    // ---- infrared LEDs (Task 5): small spherical lights, mm; empty = the two defaults (LedBuilder.Defaults) ----
    public Led[] leds = new Led[0];
    public bool ledAtLens = false;            // optional LED on a post beside the camera lens (rendered at its mirror image)
    public float lensLedOffset = 6f;          // mm beside the lens, toward the face

    // ---- refraction spike (Task 6) ----
    public string eyeModel = "shader";        // "shader": HDRP eye shader; "geometric": sclera + refracting cornea mesh + iris disc
    public bool pathTracing = false;          // HDRP path tracer (LEDs become emissive spheres)
    public int ptSamples = 1024;              // path-traced samples per pixel
    public float emitterRadiance = 100f;      // emissive LED sphere radiance (path tracing)
    public bool lidVisible = true;            // false: the lid is removed (for withlid/nolid pairs of path-traced renders)
    public bool illumLook = false;            // lit render with the illumination look (white iris, black sclera, no specular)

    // ---- test occluders (shadow-receiving checks): opaque boxes or lash cards (alpha-clipped stripes) ----
    public Occluder[] occluders = new Occluder[0];

    // ---- outputs ----
    public bool writeSeg = true;              // <name>_seg.png: lid red, eye green, unlit (geometry checks)
    public bool measureLidGap = false;        // info.json lidGapMin/Max/Median: physics raycasts, ~15 s per render
    public bool writeIllumination = true;     // <name>_iris_withlid.exr / _iris_nolid.exr (linear HDR, VirtualCam)
}

[Serializable]
public class Occluder
{
    public string name = "occluder";
    public float x, y, z;                     // centre, mm
    public float sx = 2f, sy = 2f, sz = 0.3f; // size, mm (a lash card uses sx x sy)
    public bool lash = false;                 // true: a card with alpha-clipped stripes (like the lash cards of a head model)
}
