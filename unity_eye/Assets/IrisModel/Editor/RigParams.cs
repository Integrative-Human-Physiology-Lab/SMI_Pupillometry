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
}
