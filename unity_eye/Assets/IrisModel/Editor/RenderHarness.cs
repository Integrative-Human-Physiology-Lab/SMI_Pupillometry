// RenderHarness.cs -- headless render entry for the Iris Study eye rig (Plan 1).
// Unity.exe -batchmode -projectPath unity_eye -executeMethod RenderHarness.RenderFromJson -params <json> -quit -logFile <log>
// Builds the rig from RigParams, renders, writes <outDir>/<name>_lit.png and <outDir>/<name>_info.json.
using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class RenderHarness
{
    [Serializable]
    public class RenderInfo
    {
        public string shadowMode;
        public string shadowModeReason;
        public bool hdrp;
        public string unityVersion;
        public string graphicsDevice;
        public string camMode = "virtual";
        public float renderSeconds;
        // geometry of the built rig (mm, px)
        public float eyeScale, irisR, irisZ, corneaApexR, camFocalPx;
        public string illumination;
        public string eyeModel, renderer;
        // lid on the eye: margin polylines (x,y,z flattened, mm) and the lid-to-eye gap over the lid's inner surface
        public float[] lidMarginInner, lidMarginOuter;
        public float lidGapMin, lidGapMax, lidGapMedian;
        public int lidGapSamples, lidGapMisses;   // "<name>_iris_withlid.exr / <name>_iris_nolid.exr" = the lid shadow factor
    }

    public static void RenderFromJson()
    {
        try
        {
            string path = Arg("-params");
            if (path == null) throw new ArgumentException("missing -params <json>");
            var p = JsonUtility.FromJson<RigParams>(File.ReadAllText(path));
            Render(p);
        }
        catch (Exception e)
        {
            Debug.LogError("RenderHarness FAILED: " + e);
            EditorApplication.Exit(1);
        }
    }

    static string Arg(string name)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1];
        return null;
    }

    // "virtual": the camera straight in front of the eye; the goggles are hidden from it (the housing still casts
    // shadows). "side": SideCam at the temple sees the eye in the hot mirror (planar reflection probe).
    static Camera SetupCamMode(RigParams p, Transform root, RenderInfo info, bool rt)
    {
        var goggles = root.Find("Goggles");
        var mirror = goggles.Find("HotMirror");
        if (p.camMode == "side")
        {
            GoggleBuilder.AddMirrorProbe(p, mirror, rt);
            info.camMode = "side";
            return goggles.Find("SideCam").GetComponent<Camera>();
        }
        if (p.camMode != "virtual") throw new ArgumentException("camMode must be 'virtual' or 'side', got " + p.camMode);
        foreach (var r in goggles.Find("Housing").GetComponentsInChildren<MeshRenderer>())
            r.enabled = false;                       // the housing casts no shadows; hidden from the virtual camera
        foreach (var r in mirror.GetComponentsInChildren<MeshRenderer>()) r.enabled = false;
        info.camMode = "virtual";
        return root.Find("VirtualCam").GetComponent<Camera>();
    }

    // segmentation: lid red, eye green, both unlit; eye cup and temple box blue (they occlude); everything else hidden. Materials are restored afterwards.
    static void WriteSeg(RigParams p, Transform root, Camera cam)
    {
        var saved = new System.Collections.Generic.List<(Renderer r, Material m, bool on)>();
        var red = HdrpUtil.Unlit(Color.red, true); var green = HdrpUtil.Unlit(Color.green); var blue = HdrpUtil.Unlit(Color.blue, true);   // double-sided: occluders seen from inside (lens barrel)
        foreach (var r in root.GetComponentsInChildren<Renderer>(true))
        {
            saved.Add((r, r.sharedMaterial, r.enabled));
            bool lid = r.transform.IsChildOf(root.Find("Lid")), eye = r.transform.IsChildOf(root.Find("Eye"));
            var cup = root.Find("Goggles/EyeCup"); var box = root.Find("Goggles/TempleBox");
            if (lid) r.sharedMaterial = red; else if (eye) r.sharedMaterial = green;
            else if ((cup != null && r.transform.IsChildOf(cup)) || (box != null && r.transform.IsChildOf(box)))
                r.sharedMaterial = blue;                                                     // cushion, frame, temple box occlude
            else r.enabled = false;
        }
        var px = HdrpUtil.RenderFloat(cam, p.width, p.height, 1);
        HdrpUtil.SavePng(px, p.width, p.height, Path.Combine(p.outDir, p.name + "_seg.png"));
        foreach (var s in saved) { s.r.sharedMaterial = s.m; s.r.enabled = s.on; }
    }

    // the iris illumination map: the eye with a neutral uniform albedo (iris and pupil white, sclera black, flat
    // normals, no limbal ring), direct specular off (no glints), everything else hidden from the camera but still
    // casting shadows; rendered with the lid (withlid) and without it (nolid), linear HDR, from VirtualCam.
    // withlid / nolid = the lid's shadow factor on the iris.
    static void WriteIllumination(RigParams p, Transform root, RenderInfo info)
    {
        var cam = root.Find("VirtualCam").GetComponent<Camera>();
        var eyeR = root.Find("Eye").GetComponentInChildren<MeshRenderer>();
        var eyeMat = eyeR.sharedMaterial;
        var illum = new Material(eyeMat);
        RigBuilder.MakeIllumination(illum);
        eyeR.sharedMaterial = illum;
        var lid = root.Find("Lid").GetComponentsInChildren<MeshRenderer>();
        var saved = new System.Collections.Generic.List<(Renderer r, bool on, UnityEngine.Rendering.ShadowCastingMode mode)>();
        foreach (var r in root.GetComponentsInChildren<Renderer>(true))
        {
            saved.Add((r, r.enabled, r.shadowCastingMode));
            if (r == eyeR) continue;
            if (r.transform.IsChildOf(root.Find("Goggles/HotMirror"))) r.enabled = false;
            else r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.ShadowsOnly;
        }
        HdrpUtil.SetCameraSpecular(cam, false);
        string a = p.name + "_iris_withlid.exr", b = p.name + "_iris_nolid.exr";
        HdrpUtil.SaveExr(HdrpUtil.RenderFloat(cam, p.width, p.height, p.accum), p.width, p.height, Path.Combine(p.outDir, a));
        foreach (var r in lid) r.enabled = false;
        HdrpUtil.SaveExr(HdrpUtil.RenderFloat(cam, p.width, p.height, p.accum), p.width, p.height, Path.Combine(p.outDir, b));
        HdrpUtil.SetCameraSpecular(cam, true);
        foreach (var s in saved) { s.r.enabled = s.on; s.r.shadowCastingMode = s.mode; }
        eyeR.sharedMaterial = eyeMat;
        info.illumination = a + " / " + b;
    }

    static float[] Flat(System.Collections.Generic.List<Vector3> pts)
    {
        var a = new float[pts.Count * 3];
        for (int i = 0; i < pts.Count; i++) { a[3 * i] = pts[i].x; a[3 * i + 1] = pts[i].y; a[3 * i + 2] = pts[i].z; }
        return a;
    }

    // gap between the lid's inner surface and the eye, measured independently of LidBuilder: physics raycasts
    // (back faces on) from the eye centre against a MeshCollider of the eye mesh, at every inner-lid vertex and
    // triangle centre. gap = |point| - distance to the outermost eye hit along the same direction (< 0: inside).
    static void MeasureLidGap(Transform root, MeshRenderer eyeR, RenderInfo info)
    {
        var col = eyeR.gameObject.AddComponent<MeshCollider>();
        col.sharedMesh = eyeR.GetComponent<MeshFilter>().sharedMesh;
        bool back = Physics.queriesHitBackfaces;
        Physics.queriesHitBackfaces = true;
        Physics.SyncTransforms();
        var inner = root.Find("Lid/LidInner").GetComponent<MeshFilter>().sharedMesh;
        var v = inner.vertices; var t = inner.triangles;
        var pts = new System.Collections.Generic.List<Vector3>(v);
        for (int i = 0; i < t.Length; i += 3) pts.Add((v[t[i]] + v[t[i + 1]] + v[t[i + 2]]) / 3f);
        var gaps = new System.Collections.Generic.List<float>();
        int miss = 0;
        foreach (var q in pts)
        {
            float best = -1f;
            foreach (var h in Physics.RaycastAll(Vector3.zero, q.normalized, 40f))
                if (h.collider == col && h.distance > best) best = h.distance;
            if (best < 0f) { miss++; continue; }
            gaps.Add(q.magnitude - best);
        }
        Physics.queriesHitBackfaces = back;
        UnityEngine.Object.DestroyImmediate(col);
        gaps.Sort();
        info.lidGapSamples = gaps.Count; info.lidGapMisses = miss;
        if (gaps.Count > 0) { info.lidGapMin = gaps[0]; info.lidGapMax = gaps[gaps.Count - 1]; info.lidGapMedian = gaps[gaps.Count / 2]; }
        Debug.Log($"RenderHarness: lid gap over {gaps.Count} samples ({miss} misses): min {info.lidGapMin:F4} median {info.lidGapMedian:F4} max {info.lidGapMax:F4} mm");
    }

    public static RenderInfo Render(RigParams p)
    {
        var t0 = DateTime.Now;
        ShaderUtil.allowAsyncCompilation = false;   // no cyan placeholder shaders in batch renders
        Directory.CreateDirectory(p.outDir);
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var info = new RenderInfo { hdrp = UnityEngine.Rendering.GraphicsSettings.defaultRenderPipeline is UnityEngine.Rendering.HighDefinition.HDRenderPipelineAsset,
                                    unityVersion = Application.unityVersion, graphicsDevice = SystemInfo.graphicsDeviceType.ToString() };
        if (!info.hdrp) throw new Exception("HDRP is not the active render pipeline: run ProjectSetup.Run first");

        bool rt = p.shadowMode == "raytraced" && HdrpUtil.RayTracingAvailable(out info.shadowModeReason);
        if (p.shadowMode != "raytraced") info.shadowModeReason = "requested " + p.shadowMode;
        info.shadowMode = rt ? "raytraced" : "shadowmap";
        if (p.shadowMode == "raytraced" && !rt) Debug.LogWarning("RenderHarness: ray tracing unavailable (" + info.shadowModeReason + "): falling back to shadow maps");

        var root = RigBuilder.Build(p, rt);
        var vol = HdrpUtil.MakeVolume(p, root.transform);
        var eyeR = root.transform.Find("Eye").GetComponentInChildren<MeshRenderer>();
        info.lidMarginInner = Flat(LidBuilder.LastMarginInner); info.lidMarginOuter = Flat(LidBuilder.LastMarginOuter);
        if (p.measureLidGap) MeasureLidGap(root.transform, eyeR, info);
        info.eyeModel = p.eyeModel; info.renderer = p.pathTracing ? "pathtracer" : "raster";
        if (p.eyeModel == "geometric") SpikeBuilder.GeometricEye(p, eyeR, p.illumLook);
        else if (p.illumLook) { var m = new Material(eyeR.sharedMaterial); RigBuilder.MakeIllumination(m); eyeR.sharedMaterial = m; }
        if (!p.lidVisible) foreach (var r in root.transform.Find("Lid").GetComponentsInChildren<Renderer>()) r.enabled = false;
        if (p.pathTracing)
        {
            if (!rt) throw new Exception("path tracing needs DXR: " + info.shadowModeReason);
            SpikeBuilder.EmissiveLeds(p, root.transform.Find("LEDs"));
            SpikeBuilder.EnablePathTracing(vol, p.ptSamples);
        }
        var cam = SetupCamMode(p, root.transform, info, rt);
        HdrpUtil.SetCameraRayTracing(cam, rt);
        if (p.illumLook) HdrpUtil.SetCameraSpecular(cam, false);

        var g = RigBuilder.Last;
        info.eyeScale = g.scale; info.irisR = g.irisR; info.irisZ = g.irisZ; info.corneaApexR = g.apexR;
        info.camFocalPx = (p.height / 2f) / Mathf.Tan(p.camFovDeg * Mathf.Deg2Rad / 2f);

        var px = p.pathTracing ? HdrpUtil.RenderPathTraced(cam, p.width, p.height, p.ptSamples)
                               : HdrpUtil.RenderFloat(cam, p.width, p.height, p.accum);
        HdrpUtil.SavePng(px, p.width, p.height, Path.Combine(p.outDir, p.name + "_lit.png"));
        HdrpUtil.SaveExr(px, p.width, p.height, Path.Combine(p.outDir, p.name + "_lit.exr"));

        if (p.writeSeg) WriteSeg(p, root.transform, cam);
        if (p.writeIllumination) WriteIllumination(p, root.transform, info);

        info.renderSeconds = (float)(DateTime.Now - t0).TotalSeconds;
        File.WriteAllText(Path.Combine(p.outDir, p.name + "_info.json"), JsonUtility.ToJson(info, true));
        Debug.Log($"RenderHarness: rendered {p.name} ({info.shadowMode}) in {info.renderSeconds:F1}s -> {p.outDir}");
        return info;
    }
}
