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
        var cam = root.transform.Find("VirtualCam").GetComponent<Camera>();
        HdrpUtil.SetCameraRayTracing(cam, rt);

        var px = HdrpUtil.RenderFloat(cam, p.width, p.height, p.accum);
        HdrpUtil.SavePng(px, p.width, p.height, Path.Combine(p.outDir, p.name + "_lit.png"));

        info.renderSeconds = (float)(DateTime.Now - t0).TotalSeconds;
        File.WriteAllText(Path.Combine(p.outDir, p.name + "_info.json"), JsonUtility.ToJson(info, true));
        Debug.Log($"RenderHarness: rendered {p.name} ({info.shadowMode}) in {info.renderSeconds:F1}s -> {p.outDir}");
        return info;
    }
}

// Task 1 stub: one cube and one light in front of the virtual camera (replaced by the real rig in Task 2).
public static class RigBuilder
{
    public static GameObject Build(RigParams p, bool rayTraced)
    {
        var root = new GameObject("Rig");
        var cube = GameObject.CreatePrimitive(PrimitiveType.Cube);
        cube.name = "StubCube";
        cube.transform.SetParent(root.transform, false);
        cube.transform.localScale = Vector3.one * 15f;
        cube.transform.localRotation = Quaternion.Euler(30, 40, 0);
        cube.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(new Color(0.7f, 0.7f, 0.7f));
        HdrpUtil.PointLight("StubLight", new Vector3(-20, 20, -40), 2000f, 1f, rayTraced, root.transform);
        var cam = HdrpUtil.MakeCamera("VirtualCam", 30f, root.transform);
        cam.transform.localPosition = new Vector3(0, 0, -60);
        cam.transform.LookAt(Vector3.zero);
        return root;
    }
}
