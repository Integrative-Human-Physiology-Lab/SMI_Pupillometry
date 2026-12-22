// SpikeBuilder.cs -- the incoming-refraction spike (Plan 1, Task 6 step 5).
// Question: does the lid shadow land in the right place on the iris when the light reaching the iris is refracted
// by the cornea? HDRP's eye shader refracts the VIEW ray only; its iris pixels are shaded (and shadow-tested) at
// the cornea surface. Method (b): the HDRP path tracer with a GEOMETRIC eye: the HDRP eye mesh split into an
// opaque sclera and a transparent refracting cornea (solid dielectric, IOR corneaIOR), plus an opaque iris disc at
// the shader's iris plane (object z = -0.02, radius 0.22): camera and light paths both refract physically.
// LEDs are emissive spheres in this mode: the path tracer's next-event (shadow) rays toward light components do
// not refract, so the refracted light can only arrive by BSDF-sampled paths hitting an emitter.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class SpikeBuilder
{
    const float IrisPlaneOS = -0.02f;

    // replace the shader eye by geometry, in the eye mesh's object frame (same scale, rotation, gaze)
    // splitOS: cornea/sclera split radius (object space; <= 0 = the shader's built-in iris radius 0.22). The anatomical eye
    // opens the sclera at the population limbus (5.85 mm) instead of the sample mesh's 5.24 mm.
    public static void GeometricEye(RigParams p, MeshRenderer eyeR, bool illumLook, float splitOS = -1f)
    {
        var mesh = eyeR.GetComponent<MeshFilter>().sharedMesh;
        float irisOS = splitOS > 0 ? splitOS : RigBuilder.BuiltinIrisRadiusOS;
        var v = mesh.vertices; var t = mesh.triangles;
        var sclT = new List<int>(); var corT = new List<int>();
        for (int i = 0; i < t.Length; i += 3)
        {
            bool cornea = true;
            for (int k = 0; k < 3; k++)
            {
                var a = v[t[i + k]];
                if (new Vector2(a.x, a.y).magnitude > irisOS + 0.005f || a.z < IrisPlaneOS) cornea = false;
            }
            (cornea ? corT : sclT).AddRange(new[] { t[i], t[i + 1], t[i + 2] });
        }
        var parent = eyeR.transform;
        Part("ScleraGeo", Sub(mesh, sclT), HdrpUtil.Lit(illumLook ? Color.black : new Color(0.8f, 0.8f, 0.8f)), parent);
        Part("CorneaGeo", Sub(mesh, corT), Cornea(p.corneaIOR), parent);
        var iris = GameObject.CreatePrimitive(PrimitiveType.Quad);      // replaced by a disc mesh below
        Object.DestroyImmediate(iris.GetComponent<Collider>());
        iris.name = "IrisGeo";
        iris.GetComponent<MeshFilter>().sharedMesh = Disc(irisOS, 256);
        iris.transform.SetParent(parent, false);
        iris.transform.localPosition = new Vector3(0, 0, IrisPlaneOS);
        iris.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(illumLook ? Color.white : new Color(0.3f, 0.3f, 0.3f));
        eyeR.enabled = false;
        var cm = parent.Find("CorneaGeo").GetComponent<MeshRenderer>().sharedMaterial;
        float zmax = float.MinValue; foreach (var a in v) zmax = Mathf.Max(zmax, a.z);
        Debug.Log($"SpikeBuilder: split r {irisOS:F4} OS, cornea {corT.Count / 3} tris, sclera {sclT.Count / 3} tris, mesh z max {zmax:F4} OS; " +
                  $"cornea keywords [{string.Join(",", cm.shaderKeywords)}], _Ior {cm.GetFloat("_Ior")}, queue {cm.renderQueue}");
    }

    // LEDs as emissive spheres (path tracing): diameter = LED size
    public static void EmissiveLeds(RigParams p, Transform ledsRoot)
    {
        foreach (var L in ledsRoot.GetComponentsInChildren<Light>())
        {
            var s = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            Object.DestroyImmediate(s.GetComponent<Collider>());
            s.name = L.name + "_emitter";
            s.transform.SetParent(L.transform, false);
            s.transform.localScale = Vector3.one * (2f * L.shapeRadius);
            s.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Unlit(Color.white * p.emitterRadiance);
            s.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;
            L.enabled = false;
        }
    }

    public static void EnablePathTracing(Volume vol, int samples)
    {
        var pt = vol.sharedProfile.Add<PathTracing>(true);
        pt.enable.Override(true);
        pt.maximumSamples.Override(samples);
        pt.maximumDepth.Override(8);
        pt.maximumIntensity.Override(1e6f);
    }

    static Material Cornea(float ior)
    {
        var m = new Material(Shader.Find("HDRP/Lit"));
        m.SetColor("_BaseColor", new Color(1, 1, 1, 0));   // refraction: transmittanceMask = 1 - alpha
        m.SetFloat("_Smoothness", 1f);
        m.SetFloat("_Metallic", 0f);
        HDMaterial.SetSurfaceType(m, true);
        m.SetFloat("_RefractionModel", 2f);                    // sphere: solid dielectric interface
        m.SetFloat("_Ior", ior);
        m.SetColor("_TransmittanceColor", Color.white);
        m.SetFloat("_ATDistance", 1000f);
        m.SetFloat("_DoubleSidedEnable", 1f);   // HDRP's path tracer forces single-sided refractive materials to "thin" (no bending)
        HDMaterial.ValidateMaterial(m);
        return m;
    }

    static void Part(string name, Mesh m, Material mat, Transform parent)
    {
        var g = new GameObject(name);
        g.transform.SetParent(parent, false);
        g.AddComponent<MeshFilter>().sharedMesh = m;
        g.AddComponent<MeshRenderer>().sharedMaterial = mat;
    }

    static Mesh Sub(Mesh src, List<int> tris)
    {
        var m = new Mesh { indexFormat = IndexFormat.UInt32 };
        m.vertices = src.vertices; m.normals = src.normals; m.uv = src.uv;
        m.SetTriangles(tris, 0);
        m.RecalculateBounds();
        return m;
    }

    // disc in the object xy plane facing +z (the cornea side)
    static Mesh Disc(float r, int n)
    {
        var V = new List<Vector3> { Vector3.zero }; var T = new List<int>();
        for (int i = 0; i <= n; i++) { float a = 2 * Mathf.PI * i / n; V.Add(new Vector3(r * Mathf.Cos(a), r * Mathf.Sin(a), 0)); }
        for (int i = 1; i <= n; i++) { T.Add(0); T.Add(i); T.Add(i + 1); }
        var m = new Mesh(); m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals();
        if (m.normals[0].z < 0) { for (int i = 0; i < T.Count; i += 3) { int x = T[i + 1]; T[i + 1] = T[i + 2]; T[i + 2] = x; } m.SetTriangles(T, 0); m.RecalculateNormals(); }
        return m;
    }
}
