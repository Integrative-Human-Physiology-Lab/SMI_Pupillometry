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
    public float corneaIOR = 1.376f;          // human cornea (HDRP's eye hard-codes 1.3333; our shader copy exposes it)
    public float gazeX = 0f, gazeY = 0f;      // deg: +gazeX turns the cornea toward +x (image right), +gazeY up
    public float pupilR = 2.5f;               // pupil radius
    public string irisLook = "ir";            // "ir": grey iris, black pupil, light sclera (like our IR frames); "sample": HDRP textures

    // ---- virtual camera (Task 2): straight in front of the eye, looking along +z ----
    public float camDist = 60f;               // virtual camera to eye centre
    public float camFovDeg = 30f;             // vertical field of view

    // ---- SMI goggles (Task 3) ----
    public float mirrorDist = 20f;            // hot-mirror centre, in front of the eye along -z
    public float mirrorYawDeg = 45f;          // vertical plate turned about y; eye-side normal (sin, 0, cos)
    public float mirrorThick = 1f;            // plate thickness (back surface = plain glass, ~4 %)
    public string camMode = "virtual";        // "virtual": camera straight in front (unflipped); "side": SideCam via the mirror

    // ---- upper lid (Task 4), head-fixed. Margin curve y = lidY0 - lidCurv*x^2 - lidTilt*x (virtual-camera frame) ----
    public float lidY0 = 2.0f;
    public float lidCurv = 0.015f;            // 1/mm
    public float lidTilt = 0f;                // mm/mm
    public float lidGap = 0.02f;              // tear film: the lid rests on the eye surface (sclera or cornea, current gaze)
    public float lidThick = 1.5f;             // shell (and lip) thickness

    // ---- infrared LEDs (Task 5): small spherical lights, mm; empty = the two defaults (LedBuilder.Defaults) ----
    public Led[] leds = new Led[0];

    // ---- refraction spike (Task 6) ----
    public string eyeModel = "shader";        // "shader": HDRP eye shader; "geometric": sclera + refracting cornea mesh + iris disc
    public bool pathTracing = false;          // HDRP path tracer (LEDs become emissive spheres)
    public int ptSamples = 1024;              // path-traced samples per pixel
    public float emitterRadiance = 100f;      // emissive LED sphere radiance (path tracing)
    public bool lidVisible = true;            // false: the lid is removed (for withlid/nolid pairs of path-traced renders)
    public bool illumLook = false;            // lit render with the illumination look (white iris, black sclera, no specular)

    // ---- outputs ----
    public bool writeSeg = true;              // <name>_seg.png: lid red, eye green, unlit (geometry checks)
    public bool measureLidGap = false;        // info.json lidGapMin/Max/Median: physics raycasts, ~15 s per render
    public bool writeIllumination = true;     // <name>_iris_withlid.exr / _iris_nolid.exr (linear HDR, VirtualCam)
}
