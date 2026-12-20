// GawainHead.cs -- the Unity Demo Team "Heretic" head (Gawain) for the SMI head rig, cropped to the LEFT orbit.
// Licence: Unity EULA in the digital-human sample, educational / non-commercial use only, attribution to Unity.
// The assets are NOT committed: ImportAssets() copies them from the local download into Assets/ThirdParty/Gawain
// (git-ignored); everything generated from them goes to Assets/ThirdParty/Gawain/Generated (git-ignored too).
//
// Frames: Gawain is in metres, face toward +Z, subject's left = -X. The rig is in mm with the eye centre at the
// origin, gaze toward -z, x = subject's LEFT. Map: rig = 1000 * Rot180Y(gawain - E), E = Gawain's left-eye centre
// placed so his corneal apex lands on the rig eye's apex. Rot180Y(x, y, z) = (-x, y, -z).
// Crop: triangles whose three vertices lie in a box around the left eye (orbit, brow, lids, nasal bridge, upper
// cheek, ~74 x 58 mm); faces are deleted, not re-meshed, and the lid blendshapes are carried over.
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;

public static class GawainHead
{
    public const string Src = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/downloads/heretic_sample_zip/extracted/com.unity.demoteam.digital-human.sample/Runtime/Gawain";
    public const string RefPicture = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/target_BN_f531_picture.png";
    public const string Dst = "Assets/ThirdParty/Gawain";
    public const string Gen = Dst + "/Generated";
    public const string RefDst = "Assets/ThirdParty/Reference/BN_070622_L_f531_picture.png";
    static readonly string[] Models = { "Gawain_RIG.fbx", "Gawain_RIG_add_lashes.fbx", "Gawain_RIG_add_brows.fbx", "Gawain_RIG_add_tearline.fbx", "Gawain_RIG_add_lacrima.fbx" };
    static readonly string[] Textures = { "Material_Skin/Gawain_face_Albedo.tif", "Material_Skin/Gawain_face_Normal.tif",
                                          "Material_Hair/Gawain_lashes_Albedo.tif", "Material_Hair/Gawain_lashes_Normal.tif",
                                          "Material_Hair/Gawain_brows_Albedo.tif", "Material_Hair/Gawain_brows_Normal.tif" };
    static readonly string[] NormalMaps = { "Gawain_face_Normal.tif", "Gawain_lashes_Normal.tif", "Gawain_brows_Normal.tif" };

    // Gawain's left eye (metres, his model space): bounds centre of GEO_Eye_left, corneal apex 15.7 mm in front
    public static readonly Vector3 GEyeL = new Vector3(-0.0341f, 1.7037f, 0.1143f);
    public static readonly Vector3 GApexL = GEyeL + new Vector3(0, 0, 0.0157f);
    // crop box relative to GEyeL (metres, Gawain axes): temporal -X ... across the nose bridge +X, chin -Y ... brow +Y, front z
    public static Vector3 CropMin = new Vector3(-0.036f, -0.030f, -0.022f), CropMax = new Vector3(0.040f, 0.030f, 0.05f);
    // lid-related blendshapes kept on the crop (Snappers names without the "SNAPPERS:Head_blendShape." prefix)
    static readonly string[] KeepShapeKeys = { "eye_", "lid", "brow", "blink", "squint", "sqz", "cheek_raise", "wide", "Look" };

    public static bool HaveAssets => File.Exists(Path.Combine(Dst, "Models", Models[0]));

    [MenuItem("IrisStudy/Head rig/Import Gawain assets (local, not committed)")]
    public static void ImportAssets()
    {
        if (!Directory.Exists(Src)) { Debug.LogWarning("GawainHead: no local download at " + Src + " (head rig unavailable)"); return; }
        Directory.CreateDirectory(Dst + "/Models"); Directory.CreateDirectory(Dst + "/Textures"); Directory.CreateDirectory(Path.GetDirectoryName(RefDst));
        foreach (var m in Models) Copy(Path.Combine(Src, "Models", m), Path.Combine(Dst, "Models", m));
        foreach (var t in Textures) Copy(Path.Combine(Src, "Materials", t), Path.Combine(Dst, "Textures", Path.GetFileName(t)));
        if (File.Exists(RefPicture)) Copy(RefPicture, RefDst);
        AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
        // blendshapes without blendshape normals (the full Snappers import with normals runs out of memory); no animation
        foreach (var m in Models)
        {
            var imp = (ModelImporter)AssetImporter.GetAtPath($"{Dst}/Models/{m}");
            if (imp == null) continue;
            imp.importBlendShapes = true; imp.importBlendShapeNormals = ModelImporterNormals.None;
            imp.importAnimation = false; imp.materialImportMode = ModelImporterMaterialImportMode.None; imp.isReadable = true;
            imp.SaveAndReimport();
        }
        foreach (var n in NormalMaps)
        {
            var ti = (TextureImporter)AssetImporter.GetAtPath($"{Dst}/Textures/{n}");
            if (ti != null && ti.textureType != TextureImporterType.NormalMap) { ti.textureType = TextureImporterType.NormalMap; ti.SaveAndReimport(); }
        }
        var ri = (TextureImporter)AssetImporter.GetAtPath(RefDst);
        if (ri != null) { ri.sRGBTexture = true; ri.mipmapEnabled = false; ri.npotScale = TextureImporterNPOTScale.None; ri.SaveAndReimport(); }
        Debug.Log("GawainHead: assets imported into " + Dst);
    }

    static void Copy(string a, string b) { if (!File.Exists(b) || new FileInfo(a).Length != new FileInfo(b).Length) File.Copy(a, b, true); }

    public class Built { public SkinnedMeshRenderer head; public MeshFilter lashes; public Transform root; public int trisBefore, trisAfter, lashTris; public Vector3[] lashRest; public int[] lashNearest; }

    static Vector3 ToRig(Vector3 q, Vector3 E) { var d = (q - E) * 1000f; return new Vector3(-d.x, d.y, -d.z); }
    static Vector3 DirToRig(Vector3 d) => new Vector3(-d.x, d.y, -d.z);

    // apexR: distance (mm) of the rig eye's corneal apex from the eye centre (RigBuilder.Last.apexR)
    public static Built Build(Transform parent, float apexR)
    {
        Directory.CreateDirectory(Gen);
        var E = GApexL - new Vector3(0, 0, apexR / 1000f);
        var root = new GameObject("GawainHead (cropped, left orbit)");
        root.transform.SetParent(parent, false);
        var b = new Built { root = root.transform };

        var tex = new System.Func<string, Texture2D>(n => AssetDatabase.LoadAssetAtPath<Texture2D>($"{Dst}/Textures/{n}"));
        var skin = Mat("Skin", tex("Gawain_face_Albedo.tif"), tex("Gawain_face_Normal.tif"), 0.4f, false, 0.6f);
        var lash = Mat("Lashes", tex("Gawain_lashes_Albedo.tif"), tex("Gawain_lashes_Normal.tif"), 0.4f, true, 1f); lash.SetColor("_BaseColor", new Color(0.35f, 0.35f, 0.35f, 1));
        var brow = Mat("Brows", tex("Gawain_brows_Albedo.tif"), tex("Gawain_brows_Normal.tif"), 0.3f, true, 1f);
        var caruncle = Mat("Caruncle", null, null, 0.7f, false, 1f); caruncle.SetColor("_BaseColor", new Color(0.75f, 0.5f, 0.5f, 1));
        var tear = Mat("Tearline", null, null, 0.95f, false, 1f); tear.SetColor("_BaseColor", new Color(0.8f, 0.75f, 0.75f, 1));

        // ---- head: Snappers head mesh (bind pose), cropped, lid blendshapes kept ----
        var rig = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>($"{Dst}/Models/Gawain_RIG.fbx"));
        try
        {
            var smr = rig.GetComponentsInChildren<SkinnedMeshRenderer>(true).First(s => s.name == "SNAPPERS:Head");
            var src = smr.sharedMesh;
            var crop = Crop(src, E, true, out b.trisBefore, out b.trisAfter);
            crop.name = "GawainHead_leftOrbit";
            Save(crop, "GawainHead_leftOrbit.asset");
            var go = new GameObject("Head");
            go.transform.SetParent(root.transform, false);
            var r = go.AddComponent<SkinnedMeshRenderer>();
            r.sharedMesh = crop; r.sharedMaterial = skin; r.updateWhenOffscreen = true;
            r.localBounds = crop.bounds;
            b.head = r;
        }
        finally { Object.DestroyImmediate(rig); }

        // ---- lashes (left eye only), brows (left), tearline + caruncle (left) ----
        b.lashes = Part("Gawain_RIG_add_lashes.fbx", null, E, lash, root.transform, "Lashes", 0.03f, out b.lashTris);
        Part("Gawain_RIG_add_brows.fbx", null, E, brow, root.transform, "Brow", 0.045f, out _);
        Part("Gawain_RIG_add_tearline.fbx", "Eye_left_blur", E, tear, root.transform, "Tearline", 0.03f, out _);
        Part("Gawain_RIG_add_lacrima.fbx", "Lacrima_left_low", E, caruncle, root.transform, "Caruncle", 0.03f, out _);

        // lash follow map: nearest head vertex (rig frame), within 6 mm
        var hv = b.head.sharedMesh.vertices; var lv = b.lashes.sharedMesh.vertices;
        b.lashRest = lv; b.lashNearest = new int[lv.Length];
        for (int j = 0; j < lv.Length; j++)
        {
            int best = -1; float bd = 36f;
            for (int i = 0; i < hv.Length; i++) { float d = (hv[i] - lv[j]).sqrMagnitude; if (d < bd) { bd = d; best = i; } }
            b.lashNearest[j] = best;
        }
        Debug.Log($"GawainHead: head triangles {b.trisBefore} -> {b.trisAfter} (cropped), lashes {b.lashTris} triangles");
        return b;
    }

    static Material Mat(string name, Texture2D albedo, Texture2D normal, float smooth, bool clip, float normalScale)
    {
        var m = new Material(Shader.Find("HDRP/Lit")) { name = "Gawain_" + name };
        if (albedo) m.SetTexture("_BaseColorMap", albedo);
        if (normal) { m.SetTexture("_NormalMap", normal); m.SetFloat("_NormalScale", normalScale); }
        m.SetFloat("_Smoothness", smooth); m.SetFloat("_Metallic", 0);
        if (clip) { HDMaterial.SetAlphaClipping(m, true); HDMaterial.SetAlphaCutoff(m, 0.35f); m.SetFloat("_DoubleSidedEnable", 1f); }
        HDMaterial.ValidateMaterial(m);
        Save(m, $"Gawain_{name}.mat");
        return m;
    }

    static void Save(Object o, string file)
    {
        var path = $"{Gen}/{file}";
        AssetDatabase.DeleteAsset(path);
        AssetDatabase.CreateAsset(o, path);
    }

    // keep triangles with all vertices inside the crop box (Gawain frame, relative to GEyeL); compact the vertices;
    // transform to the rig frame; carry over the lid blendshapes
    static Mesh Crop(Mesh src, Vector3 E, bool shapes, out int trisBefore, out int trisAfter)
    {
        var v = src.vertices; var n = src.normals; var uv = src.uv; var t = src.triangles;
        trisBefore = t.Length / 3;
        bool In(Vector3 q) { var d = q - GEyeL; return d.x >= CropMin.x && d.x <= CropMax.x && d.y >= CropMin.y && d.y <= CropMax.y && d.z >= CropMin.z && d.z <= CropMax.z; }
        var map = new Dictionary<int, int>(); var T = new List<int>();
        for (int i = 0; i < t.Length; i += 3)
        {
            if (!(In(v[t[i]]) && In(v[t[i + 1]]) && In(v[t[i + 2]]))) continue;
            for (int k = 0; k < 3; k++) { if (!map.TryGetValue(t[i + k], out int j)) { j = map.Count; map[t[i + k]] = j; } T.Add(j); }
        }
        trisAfter = T.Count / 3;
        var idx = new int[map.Count]; foreach (var kv in map) idx[kv.Value] = kv.Key;
        var m = new Mesh { indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
        m.SetVertices(idx.Select(i => ToRig(v[i], E)).ToList());
        if (n != null && n.Length == v.Length) m.SetNormals(idx.Select(i => DirToRig(n[i])).ToList());
        if (uv != null && uv.Length == v.Length) m.SetUVs(0, idx.Select(i => uv[i]).ToList());
        // Rot180Y is a proper rotation: winding stays valid
        m.SetTriangles(T, 0);
        if (shapes)
        {
            var dv = new Vector3[v.Length]; var dn = new Vector3[v.Length]; var dt = new Vector3[v.Length];
            for (int s = 0; s < src.blendShapeCount; s++)
            {
                string name = src.GetBlendShapeName(s).Replace("SNAPPERS:Head_blendShape.", "");
                if (!KeepShapeKeys.Any(k => name.Contains(k))) continue;
                for (int f = 0; f < src.GetBlendShapeFrameCount(s); f++)
                {
                    src.GetBlendShapeFrameVertices(s, f, dv, dn, dt);
                    var V = idx.Select(i => DirToRig(dv[i]) * 1000f).ToArray();
                    if (V.All(x => x.sqrMagnitude < 1e-8f)) break;     // shape does not touch the crop
                    m.AddBlendShapeFrame(name, src.GetBlendShapeFrameWeight(s, f), V, null, null);
                }
            }
        }
        if (n == null || n.Length != v.Length) m.RecalculateNormals();
        m.RecalculateTangents(); m.RecalculateBounds();
        return m;
    }

    static MeshFilter Part(string fbx, string child, Vector3 E, Material mat, Transform parent, string name, float maxDist, out int tris)
    {
        var inst = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>($"{Dst}/Models/{fbx}"));
        try
        {
            var mfs = inst.GetComponentsInChildren<MeshFilter>(true).Where(f => child == null || f.name == child).ToList();
            var V = new List<Vector3>(); var N = new List<Vector3>(); var UV = new List<Vector2>(); var T = new List<int>();
            foreach (var mf in mfs)
            {
                var src = mf.sharedMesh; var v = src.vertices; var n = src.normals; var uv = src.uv; var t = src.triangles;
                var w = v.Select(q => mf.transform.TransformPoint(q)).ToArray();
                var map = new Dictionary<int, int>();
                for (int i = 0; i < t.Length; i += 3)
                {
                    bool keep = true; for (int k = 0; k < 3; k++) if ((w[t[i + k]] - GEyeL).magnitude > maxDist) keep = false;
                    if (!keep) continue;
                    for (int k = 0; k < 3; k++)
                    {
                        int a = t[i + k];
                        if (!map.TryGetValue(a, out int j))
                        {
                            j = V.Count; map[a] = j; V.Add(ToRig(w[a], E));
                            N.Add(n != null && n.Length == v.Length ? DirToRig(mf.transform.TransformDirection(n[a])) : Vector3.up);
                            UV.Add(uv != null && uv.Length == v.Length ? uv[a] : Vector2.zero);
                        }
                        T.Add(j);
                    }
                }
            }
            var m = new Mesh { indexFormat = UnityEngine.Rendering.IndexFormat.UInt32, name = "Gawain_" + name };
            m.SetVertices(V); m.SetNormals(N); m.SetUVs(0, UV); m.SetTriangles(T, 0); m.RecalculateBounds();
            if (UV.Count > 0) m.RecalculateTangents();
            Save(m, $"Gawain_{name}.asset");
            tris = T.Count / 3;
            var go = new GameObject(name); go.transform.SetParent(parent, false);
            var f2 = go.AddComponent<MeshFilter>(); f2.sharedMesh = m;
            go.AddComponent<MeshRenderer>().sharedMaterial = mat;
            return f2;
        }
        finally { Object.DestroyImmediate(inst); }
    }
}
