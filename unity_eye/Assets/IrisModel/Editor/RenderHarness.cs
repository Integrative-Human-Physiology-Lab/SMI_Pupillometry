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
            r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.ShadowsOnly;
        foreach (var r in mirror.GetComponentsInChildren<MeshRenderer>()) r.enabled = false;
        info.camMode = "virtual";
        return root.Find("VirtualCam").GetComponent<Camera>();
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
        HdrpUtil.MakeVolume(p, root.transform);
        var cam = SetupCamMode(p, root.transform, info, rt);
        HdrpUtil.SetCameraRayTracing(cam, rt);

        var g = RigBuilder.Last;
        info.eyeScale = g.scale; info.irisR = g.irisR; info.irisZ = g.irisZ; info.corneaApexR = g.apexR;
        info.camFocalPx = (p.height / 2f) / Mathf.Tan(p.camFovDeg * Mathf.Deg2Rad / 2f);

        var px = HdrpUtil.RenderFloat(cam, p.width, p.height, p.accum);
        HdrpUtil.SavePng(px, p.width, p.height, Path.Combine(p.outDir, p.name + "_lit.png"));

        info.renderSeconds = (float)(DateTime.Now - t0).TotalSeconds;
        File.WriteAllText(Path.Combine(p.outDir, p.name + "_info.json"), JsonUtility.ToJson(info, true));
        Debug.Log($"RenderHarness: rendered {p.name} ({info.shadowMode}) in {info.renderSeconds:F1}s -> {p.outDir}");
        return info;
    }
}
