// HdrpUtil.cs -- small HDRP helpers for the eye rig: materials, lights, camera frame settings, the global volume,
// and float readback of a camera render.
using System.IO;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class HdrpUtil
{
    public static bool RayTracingAvailable(out string why)
    {
        var asset = GraphicsSettings.defaultRenderPipeline as HDRenderPipelineAsset;
        if (asset == null) { why = "HDRP is not the active pipeline (run ProjectSetup.Run)"; return false; }
        if (!SystemInfo.supportsRayTracing) { why = $"SystemInfo.supportsRayTracing=false (device {SystemInfo.graphicsDeviceType})"; return false; }
        if (!asset.currentPlatformRenderPipelineSettings.supportRayTracing) { why = "ray tracing disabled in the HDRP asset"; return false; }
        why = "ok";
        return true;
    }

    public static Material Lit(Color c, float smoothness = 0f, float metallic = 0f, bool doubleSided = false)
    {
        var m = new Material(Shader.Find("HDRP/Lit"));
        m.SetColor("_BaseColor", c);
        m.SetFloat("_Smoothness", smoothness);
        m.SetFloat("_Metallic", metallic);
        if (doubleSided) m.SetFloat("_DoubleSidedEnable", 1f);
        HDMaterial.ValidateMaterial(m);
        return m;
    }

    public static Light PointLight(string name, Vector3 pos, float candela, float radius, bool rayTraced, Transform parent)
    {
        var g = new GameObject(name);
        if (parent) g.transform.SetParent(parent, false);
        g.transform.localPosition = pos;
        var hd = g.AddHDLight(LightType.Point);
        var L = g.GetComponent<Light>();
        L.lightUnit = LightUnit.Candela;
        L.intensity = candela;
        L.range = 2000f;
        L.shapeRadius = radius;
        L.shadows = LightShadows.Soft;
        hd.useRayTracedShadows = rayTraced;
        hd.numRayTracingSamples = 32;
        hd.filterTracedShadow = false;
        hd.shadowNearPlane = 0.1f;
        hd.SetShadowResolutionOverride(true);
        hd.SetShadowResolution(4096);
        return L;
    }

    static void FS(HDAdditionalCameraData d, FrameSettingsField f, bool on)
    {
        d.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)f] = true;
        d.renderingPathCustomFrameSettings.SetEnabled(f, on);
    }

    public static Camera MakeCamera(string name, float fovDeg, Transform parent)
    {
        var g = new GameObject(name);
        if (parent) g.transform.SetParent(parent, false);
        var cam = g.AddComponent<Camera>();
        cam.fieldOfView = fovDeg;
        cam.nearClipPlane = 1f;
        cam.farClipPlane = 2000f;
        var d = g.AddComponent<HDAdditionalCameraData>();
        d.clearColorMode = HDAdditionalCameraData.ClearColorMode.Color;
        d.backgroundColorHDR = Color.black;
        d.antialiasing = HDAdditionalCameraData.AntialiasingMode.None;
        d.customRenderingSettings = true;
        FS(d, FrameSettingsField.SSAO, false);
        FS(d, FrameSettingsField.ContactShadows, false);
        FS(d, FrameSettingsField.Volumetrics, false);
        FS(d, FrameSettingsField.MotionVectors, false);
        FS(d, FrameSettingsField.SubsurfaceScattering, false);   // sample diffusion profiles are in metres, our scene in mm
        return cam;
    }

    public static void SetCameraRayTracing(Camera cam, bool on)
    {
        var d = cam.GetComponent<HDAdditionalCameraData>();
        FS(d, FrameSettingsField.RayTracing, on);
        FS(d, FrameSettingsField.ScreenSpaceShadows, on);
    }

    public static void SetCameraSpecular(Camera cam, bool on)
    {
        var d = cam.GetComponent<HDAdditionalCameraData>();
        FS(d, FrameSettingsField.DirectSpecularLighting, on);
        FS(d, FrameSettingsField.SkyReflection, on);
    }

    // global volume: fixed exposure, no tonemapping, no bloom, no sky (black ambient: only our lights)
    public static Volume MakeVolume(RigParams p, Transform parent)
    {
        var g = new GameObject("GlobalVolume");
        if (parent) g.transform.SetParent(parent, false);
        var vol = g.AddComponent<Volume>();
        vol.isGlobal = true;
        vol.priority = 1000;
        var prof = ScriptableObject.CreateInstance<VolumeProfile>();
        prof.name = "IrisRigProfile";
        vol.sharedProfile = prof;
        var exp = prof.Add<Exposure>(true); exp.mode.Override(ExposureMode.Fixed); exp.fixedExposure.Override(p.exposureEV);
        var tm = prof.Add<Tonemapping>(true); tm.mode.Override(TonemappingMode.None);
        var bl = prof.Add<Bloom>(true); bl.intensity.Override(0f);
        var ve = prof.Add<VisualEnvironment>(true); ve.skyType.Override(0); ve.skyAmbientMode.Override(SkyAmbientMode.Dynamic);
        var rts = prof.Add<RayTracingSettings>(true); rts.rayBias.Override(0.001f); rts.extendShadowCulling.Override(true);
        return vol;
    }

    // Render `accum` times, average, return linear float RGBA (row 0 = bottom, Unity order)
    public static Color[] RenderFloat(Camera cam, int w, int h, int accum)
    {
        var rt = new RenderTexture(w, h, 24, GraphicsFormat.R32G32B32A32_SFloat);
        rt.Create();
        cam.targetTexture = rt;
        var sum = new Color[w * h];
        var tex = new Texture2D(w, h, TextureFormat.RGBAFloat, false, true);
        for (int warm = 0; warm < 2; warm++) cam.Render();   // history, exposure, RT acceleration structure
        for (int k = 0; k < accum; k++)
        {
            cam.Render();
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
            tex.Apply();
            var px = tex.GetPixels();
            for (int i = 0; i < px.Length; i++) sum[i] += px[i];
        }
        RenderTexture.active = null;
        for (int i = 0; i < sum.Length; i++) sum[i] /= accum;
        cam.targetTexture = null;
        rt.Release();
        Object.DestroyImmediate(tex);
        return sum;
    }

    public static Material Unlit(Color c, bool doubleSided = false)
    {
        var m = new Material(Shader.Find("HDRP/Unlit"));
        m.SetColor("_UnlitColor", c);
        if (doubleSided) m.SetFloat("_DoubleSidedEnable", 1f);
        HDMaterial.ValidateMaterial(m);
        return m;
    }

    // path tracing: HDRP accumulates one sample per render while nothing moves; read after `samples` renders
    public static Color[] RenderPathTraced(Camera cam, int w, int h, int samples)
    {
        var rt = new RenderTexture(w, h, 24, GraphicsFormat.R32G32B32A32_SFloat);
        rt.Create();
        cam.targetTexture = rt;
        for (int k = 0; k < samples + 2; k++) cam.Render();
        var tex = new Texture2D(w, h, TextureFormat.RGBAFloat, false, true);
        RenderTexture.active = rt;
        tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        tex.Apply();
        var px = tex.GetPixels();
        RenderTexture.active = null;
        cam.targetTexture = null;
        rt.Release();
        Object.DestroyImmediate(tex);
        return px;
    }

    public static Color[] FlipX(Color[] px, int w, int h)
    {
        var o = new Color[px.Length];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) o[y * w + x] = px[y * w + (w - 1 - x)];
        return o;
    }

    public static void SavePng(Color[] px, int w, int h, string file)
    {
        var tex = new Texture2D(w, h, TextureFormat.RGB24, false);
        var c32 = new Color32[px.Length];
        for (int i = 0; i < px.Length; i++)
        {
            var c = px[i];
            c32[i] = new Color32(Srgb(c.r), Srgb(c.g), Srgb(c.b), 255);
        }
        tex.SetPixels32(c32);
        tex.Apply();
        File.WriteAllBytes(file, tex.EncodeToPNG());
        Object.DestroyImmediate(tex);
    }

    public static void SaveExr(Color[] px, int w, int h, string file)
    {
        var tex = new Texture2D(w, h, TextureFormat.RGBAFloat, false, true);
        tex.SetPixels(px);
        tex.Apply();
        File.WriteAllBytes(file, tex.EncodeToEXR(Texture2D.EXRFlags.OutputAsFloat));
        Object.DestroyImmediate(tex);
    }

    static byte Srgb(float v)
    {
        v = Mathf.Clamp01(v);
        v = v <= 0.0031308f ? 12.92f * v : 1.055f * Mathf.Pow(v, 1f / 2.4f) - 0.055f;
        return (byte)Mathf.RoundToInt(v * 255f);
    }
}
