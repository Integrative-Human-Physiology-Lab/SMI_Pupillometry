// RigBuilder.cs -- builds the SMI eye rig scene from RigParams (Plan 1).
// Eye: an instance of HDRP's Material Samples "Eye2 Variant" prefab (Unity's official eye: eyeball mesh of size 1
// with the cornea bulge along object +z, iris plane and cornea refraction done in the Eye shader). The instance is
// scaled (not the mesh) so the eyeball radius is p.eyeR mm, turned so the cornea looks along -z (toward the
// virtual camera), and rotated by the gaze. The shader is our copy of HDRP's Eye.shadergraph whose cornea IOR
// is a material property (_CorneaIOR), set to p.corneaIOR (HDRP hard-codes 1.3333).
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;

public static class RigBuilder
{
    public const string EyePrefab = ProjectSetup.SamplesDir + "/Prefabs/Eye2 Variant.prefab";
    public const string EyeShader = "Assets/IrisModel/Shaders/EyeIOR.shadergraph";

    // Eye shadergraph property references (HDRP Eye.shadergraph)
    public const string P_IrisTex = "Texture2D_D8BF6575", P_ScleraTex = "Texture2D_5F873FC1";
    public const string P_IrisNormalStrength = "Vector1_FC0895C8", P_ScleraNormalStrength = "Vector1_70564D59";
    public const string P_PupilRadius = "Vector1_DFF948F3", P_PupilAperture = "Vector1_FEA38ABB";
    public const string P_MinAperture = "Vector1_2D21A623", P_MaxAperture = "Vector1_49C490F5";
    public const string P_LimbalIntensity = "Vector1_A6DA845F", P_IrisClampColor = "Color_83777D09";
    public const string P_CorneaSmoothness = "Vector1_8F0D1174", P_CorneaIOR = "_CorneaIOR";
    public const float BuiltinIrisRadiusOS = 0.22f;   // EyeUtils.hlsl BUILTIN_IRIS_RADIUS (object space)
    public const float TexPupilRadius = 0.31f;        // pupil radius (fraction of iris radius) in our iris textures

    public class EyeGeom
    {
        public float scale;        // object space -> mm
        public float irisR;        // mm, iris radius (iris plane)
        public float irisZ;        // mm, iris plane distance in front of the eye centre
        public float apexR;        // mm, cornea apex distance from the eye centre
        public float zcOS;         // object-space z of the eyeball centre
    }

    public static EyeGeom Last;   // geometry of the most recently built rig

    public static GameObject Build(RigParams p, bool rayTraced)
    {
        var root = new GameObject("Rig");
        var eye = BuildEye(p, root.transform, out var g);
        var cam = HdrpUtil.MakeCamera("VirtualCam", p.camFovDeg, root.transform);
        cam.transform.localPosition = new Vector3(0, 0, -p.camDist);
        cam.transform.localRotation = Quaternion.identity;     // looks along +z at the eye; +x = image right
        GoggleBuilder.Build(p, root.transform, out _);
        LidBuilder.Build(p, root.transform, g.apexR, HdrpUtil.Lit(new Color(0.75f, 0.62f, 0.58f), 0.3f, 0f, true));
        // provisional light (the goggle's LEDs come in Task 5): in front of the eye, slightly below the axis
        // (behind the mirror plane, like IR room light through the visor; the plate casts no shadow)
        HdrpUtil.PointLight("KeyLight", new Vector3(0, -6, -32), 400f, 1f, rayTraced, root.transform);
        Last = g;
        return root;
    }

    public static GameObject BuildEye(RigParams p, Transform parent, out EyeGeom g)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(EyePrefab);
        if (prefab == null) throw new System.Exception("missing " + EyePrefab + " (run ProjectSetup.Run)");
        var eye = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
        eye.name = "Eye";
        eye.transform.SetParent(parent, false);
        eye.transform.localPosition = Vector3.zero;
        eye.transform.localScale = Vector3.one;
        // gaze: +gazeX turns the cornea toward +x (image right), +gazeY up. The lid is NOT a child (head-fixed).
        eye.transform.localRotation = Quaternion.Euler(p.gazeY, -p.gazeX, 0);

        var mr = eye.GetComponentInChildren<MeshRenderer>();
        var mesh = mr.GetComponent<MeshFilter>().sharedMesh;
        g = Measure(mesh, p.eyeR);
        var t = mr.transform;
        t.localScale = Vector3.one * g.scale;
        t.localRotation = Quaternion.Euler(0, 180, 0);          // object +z (cornea) -> scene -z
        t.localPosition = new Vector3(0, 0, g.zcOS * g.scale);   // eyeball centre at the origin
        g.irisR = BuiltinIrisRadiusOS * g.scale;

        var shader = AssetDatabase.LoadAssetAtPath<Shader>(EyeShader);
        if (shader == null) throw new System.Exception("missing " + EyeShader);
        var mat = new Material(mr.sharedMaterial) { name = "EyeRig" };
        mat.shader = shader;
        mat.SetFloat(P_CorneaIOR, p.corneaIOR);
        SetPupil(mat, p.pupilR / g.irisR);
        if (p.irisLook == "ir") { mat.SetTexture(P_IrisTex, IrisTexture(0.30f, 0.0f)); mat.SetTexture(P_ScleraTex, Flat(0.80f)); }
        HDMaterial.ValidateMaterial(mat);
        mr.sharedMaterial = mat;
        return eye;
    }

    // pupil radius as a fraction of the iris radius: CirclePupilAnimation with aperture 0 -> min aperture
    public static void SetPupil(Material m, float frac)
    {
        m.SetFloat(P_PupilRadius, TexPupilRadius);
        m.SetFloat(P_MinAperture, frac);
        m.SetFloat(P_PupilAperture, 0f);
    }

    // uniform materials for the iris illumination map: iris (and pupil) white, sclera black, flat, no limbal ring
    public static void MakeIllumination(Material m)
    {
        m.SetTexture(P_IrisTex, Flat(1f));
        m.SetTexture(P_ScleraTex, Flat(0f));
        m.SetFloat(P_IrisNormalStrength, 0f);
        m.SetFloat(P_ScleraNormalStrength, 0f);
        m.SetFloat(P_LimbalIntensity, 0f);
        m.SetColor(P_IrisClampColor, Color.white);
    }

    static EyeGeom Measure(Mesh mesh, float eyeR)
    {
        var v = mesh.vertices;
        float xmin = float.MaxValue, xmax = float.MinValue, zmin = float.MaxValue;
        foreach (var a in v) { xmin = Mathf.Min(xmin, a.x); xmax = Mathf.Max(xmax, a.x); zmin = Mathf.Min(zmin, a.z); }
        float R = (xmax - xmin) / 2f, zc = zmin + R;
        float apex = 0f;
        foreach (var a in v) apex = Mathf.Max(apex, (a - new Vector3(0, 0, zc)).magnitude);
        var g = new EyeGeom { scale = eyeR / R, zcOS = zc };
        g.apexR = apex * g.scale;
        g.irisZ = (0f - 0.02f - zc) * g.scale;     // iris plane at object z = -BUILTIN_IRIS_PLANE_OFFSET
        Debug.Log($"RigBuilder: eye mesh R={R:F4} OS, centre z={zc:F4} OS, apex={apex:F4} OS -> scale {g.scale:F3}, " +
                  $"iris R {BuiltinIrisRadiusOS * g.scale:F2} mm at {g.irisZ:F2} mm, cornea apex {g.apexR:F2} mm");
        return g;
    }

    static Texture2D Flat(float v)
    {
        var t = new Texture2D(4, 4, TextureFormat.RGBA32, false, false);
        var c = new Color[16];
        for (int i = 0; i < 16; i++) c[i] = new Color(v, v, v, 1);
        t.SetPixels(c); t.Apply();
        return t;
    }

    // IR-look iris: uniform grey with a black pupil of radius TexPupilRadius (of the iris radius)
    static Texture2D IrisTexture(float grey, float pupil)
    {
        int n = 512;
        var t = new Texture2D(n, n, TextureFormat.RGBA32, true, false);
        var c = new Color[n * n];
        for (int y = 0; y < n; y++) for (int x = 0; x < n; x++)
        {
            float u = (x + 0.5f) / n * 2 - 1, w = (y + 0.5f) / n * 2 - 1;
            float r = Mathf.Sqrt(u * u + w * w);
            float k = Mathf.Clamp01((r - TexPupilRadius) / 0.01f + 0.5f);   // ~1 px anti-aliased edge
            float val = Mathf.Lerp(pupil, grey, k);
            c[y * n + x] = new Color(val, val, val, 1);
        }
        t.SetPixels(c); t.Apply();
        t.wrapMode = TextureWrapMode.Clamp;
        return t;
    }
}

