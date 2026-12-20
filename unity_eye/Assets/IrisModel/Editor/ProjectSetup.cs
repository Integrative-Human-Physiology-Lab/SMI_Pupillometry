// ProjectSetup.cs -- one-time project configuration for the Iris Study eye rig (Plan 1, Task 1).
// Run headless:  Unity.exe -batchmode -projectPath unity_eye -executeMethod ProjectSetup.Run -quit -logFile <log>
// - Direct3D12 as the only Windows graphics API (DXR ray tracing needs it), linear colour space;
// - an HDRP asset with ray tracing, screen-space (ray-traced) shadows and high-resolution shadow maps, assigned
//   as the default render pipeline (quality levels use the default);
// - the HDRP "Material Samples" sample (Eye2/Eye3 Variant prefabs) copied into Assets/Samples.
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class ProjectSetup
{
    public const string HdrpAssetPath = "Assets/IrisModel/Settings/HDRP_IrisRig.asset";
    public const string HdrpPackage = "com.unity.render-pipelines.high-definition";
    public const string SamplesDir = "Assets/Samples/High Definition RP/17.5.0/Material Samples";

    [MenuItem("IrisStudy/Project setup (HDRP + DXR + samples)")]
    public static void Run()
    {
        // 1. graphics API + colour space
        PlayerSettings.colorSpace = ColorSpace.Linear;
        PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.StandaloneWindows64, false);
        PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneWindows64, new[] { UnityEngine.Rendering.GraphicsDeviceType.Direct3D12 });

        // 2. HDRP asset with ray tracing
        Directory.CreateDirectory(Path.GetDirectoryName(HdrpAssetPath));
        var asset = AssetDatabase.LoadAssetAtPath<HDRenderPipelineAsset>(HdrpAssetPath);
        if (asset == null)
        {
            asset = ScriptableObject.CreateInstance<HDRenderPipelineAsset>();
            AssetDatabase.CreateAsset(asset, HdrpAssetPath);
        }
        var so = new SerializedObject(asset);
        Set(so, "m_RenderPipelineSettings.supportRayTracing", true);
        Set(so, "m_RenderPipelineSettings.supportedRayTracingMode", (int)RenderPipelineSettings.SupportedRayTracingMode.Both);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.supportScreenSpaceShadows", true);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.maxScreenSpaceShadowSlots", 8);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.maxPunctualShadowMapResolution", 4096);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.maxAreaShadowMapResolution", 4096);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.punctualLightShadowAtlas.shadowAtlasResolution", 16384);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.areaLightShadowAtlas.shadowAtlasResolution", 8192);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.punctualShadowFilteringQuality", (int)HDShadowFilteringQuality.High);
        Set(so, "m_RenderPipelineSettings.hdShadowInitParams.areaShadowFilteringQuality", (int)HDAreaShadowFilteringQuality.High);
        Set(so, "m_RenderPipelineSettings.supportedLitShaderMode", (int)RenderPipelineSettings.SupportedLitShaderMode.Both);
        Set(so, "m_RenderPipelineSettings.supportTransparentBackface", true);
        Set(so, "m_RenderPipelineSettings.lightLoopSettings.planarReflectionAtlasSize", 8192);
        Set(so, "m_RenderPipelineSettings.supportLightLayers", true);       // the hot mirror is not lit directly   // hot-mirror reflection (side camera)
        so.ApplyModifiedPropertiesWithoutUndo();
        EditorUtility.SetDirty(asset);

        GraphicsSettings.defaultRenderPipeline = asset;
        for (int i = 0; i < QualitySettings.names.Length; i++)
        {
            QualitySettings.SetQualityLevel(i, false);
            QualitySettings.renderPipeline = null;      // use the default (our HDRP asset)
            QualitySettings.shadows = ShadowQuality.All;
        }

        // 3. HDRP Material Samples (the official eye). Copied file-for-file (same GUIDs as Package Manager's
        //    sample import); the Common dependency samples are not needed by the eye and pull in TextMeshPro.
        ImportMaterialSamples();

        // 4. Gawain head (Unity "Heretic" sample, non-commercial licence) for the head rig: copied from the local
        //    download into Assets/ThirdParty/Gawain (git-ignored); skipped when the download is absent
        //    (GawainHead lives in Assembly-CSharp-Editor, outside this asmdef: called by reflection)
        try { System.Type.GetType("GawainHead, Assembly-CSharp-Editor")?.GetMethod("ImportAssets")?.Invoke(null, null); }
        catch (System.Exception e) { Debug.LogWarning("ProjectSetup: Gawain import skipped: " + e.Message); }

        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
        Debug.Log($"ProjectSetup: HDRP asset {HdrpAssetPath} (ray tracing on), D3D12, samples in {SamplesDir}");
    }

    static void ImportMaterialSamples()
    {
        if (Directory.Exists(SamplesDir) && File.Exists(Path.Combine(SamplesDir, "Prefabs/Eye2 Variant.prefab")))
            return;
        var pkg = UnityEditor.PackageManager.PackageInfo.FindForPackageName(HdrpPackage);
        if (pkg == null) throw new System.Exception("HDRP package not found (manifest.json must list " + HdrpPackage + ")");
        string src = Path.Combine(pkg.resolvedPath, "Samples~", "MaterialSamples");
        CopyDir(src, SamplesDir);
        AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
    }

    static void CopyDir(string src, string dst)
    {
        Directory.CreateDirectory(dst);
        foreach (var f in Directory.GetFiles(src)) File.Copy(f, Path.Combine(dst, Path.GetFileName(f)), true);
        foreach (var d in Directory.GetDirectories(src)) CopyDir(d, Path.Combine(dst, Path.GetFileName(d)));
    }

    static void Set(SerializedObject so, string path, object v)
    {
        var p = so.FindProperty(path);
        if (p == null) { Debug.LogWarning("ProjectSetup: no property " + path); return; }
        switch (v)
        {
            case bool b: p.boolValue = b; break;
            case int i: p.intValue = i; break;   // enums too: intValue sets the underlying value
        }
    }
}
