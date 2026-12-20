// EyeShadow.cs -- 3D light-and-shadow model of the eye for the Iris Study (2026-12-20, Valentin's request).
// Builds a procedural eye (sclera with a hole for the iris, iris disc, pupil, upper LID as a thick shell with a lip
// along the margin curve), infrared point lights, and a camera; renders (1) the lit scene and (2) the iris lit with
// and without the lid casting shadows. The ratio of (2) is the lid's shadow factor per iris pixel.
// Units: millimetres. Eye centre at the origin, looking at the camera along -z. y up, x = image right.
// Run headless: Unity.exe -batchmode -projectPath <proj> -executeMethod EyeShadow.RenderFromJson -params <json> -quit
using UnityEngine;
using UnityEditor;
using System.IO;
using System.Collections.Generic;

[System.Serializable] public class EyeParams {
    public float eyeR = 12f, irisR = 6f, irisZ = -10.6f, pupilR = 2.0f;
    public float gazeX = 0f, gazeY = 0f;                 // degrees: eye rotation (lid stays)
    public float lidY0 = 2.0f, lidCurv = 0.02f;           // margin curve on the lid shell: y = lidY0 - lidCurv*x^2 (mm)
    public float lidGap = 0.5f, lidThick = 1.5f;          // lid shell starts lidGap above the eye surface, lidThick thick
    public float[] lights = new float[] { -14f, -10f, -60f, 14f, -10f, -60f };   // x,y,z of each IR light (mm)
    public float lightRange = 400f, lightIntensity = 3f;
    public float camZ = -80f, camFov = 17f;
    public int width = 1440, height = 1080;
    public string outPrefix = "D:/Komisaruk_Lab/Iris Study/UNITY_LOGS/render";
}

public static class EyeShadow {
    static Material Mat(Color c) { var m = new Material(Shader.Find("Standard")); m.color = c; m.SetFloat("_Glossiness", 0f); return m; }

    // sphere patch mesh: keep triangles whose 3 vertices pass keep(v)
    static Mesh SpherePatch(float R, System.Func<Vector3, bool> keep, int nT = 240, int nP = 480, bool inward = false) {
        var V = new List<Vector3>(); var T = new List<int>();
        for (int i = 0; i <= nT; i++) for (int j = 0; j <= nP; j++) {
            float th = Mathf.PI * i / nT, ph = 2 * Mathf.PI * j / nP;
            V.Add(new Vector3(R * Mathf.Sin(th) * Mathf.Cos(ph), R * Mathf.Cos(th), R * Mathf.Sin(th) * Mathf.Sin(ph)));
        }
        int W = nP + 1;
        for (int i = 0; i < nT; i++) for (int j = 0; j < nP; j++) {
            int a = i * W + j, b = a + 1, c = a + W, d = c + 1;
            if (keep(V[a]) && keep(V[b]) && keep(V[c])) { if (inward) { T.Add(a); T.Add(b); T.Add(c); } else { T.Add(a); T.Add(c); T.Add(b); } }
            if (keep(V[b]) && keep(V[d]) && keep(V[c])) { if (inward) { T.Add(b); T.Add(d); T.Add(c); } else { T.Add(b); T.Add(c); T.Add(d); } }
        }
        var m = new Mesh(); m.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32; m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals(); return m;
    }
    static GameObject Obj(string name, Mesh mesh, Material mat, Transform parent = null) {
        var g = new GameObject(name); g.AddComponent<MeshFilter>().sharedMesh = mesh; var r = g.AddComponent<MeshRenderer>(); r.sharedMaterial = mat;
        if (parent) g.transform.SetParent(parent, false); return g;
    }
    static Mesh Disc(float r, int n = 256) {
        var V = new List<Vector3> { Vector3.zero }; var T = new List<int>();
        for (int i = 0; i <= n; i++) { float a = 2 * Mathf.PI * i / n; V.Add(new Vector3(r * Mathf.Cos(a), r * Mathf.Sin(a), 0)); }
        for (int i = 1; i <= n; i++) { T.Add(0); T.Add(i + 1); T.Add(i); }
        var m = new Mesh(); m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals(); return m;
    }

    public static void RenderFromJson() {
        string path = null; var args = System.Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length - 1; i++) if (args[i] == "-params") path = args[i + 1];
        var p = path != null ? JsonUtility.FromJson<EyeParams>(File.ReadAllText(path)) : new EyeParams();
        Render(p);
    }

    public static void Render(EyeParams p) {
        var scene = UnityEditor.SceneManagement.EditorSceneManager.NewScene(UnityEditor.SceneManagement.NewSceneSetup.EmptyScene);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat; RenderSettings.ambientLight = Color.black;
        QualitySettings.shadows = ShadowQuality.All; QualitySettings.shadowResolution = ShadowResolution.VeryHigh; QualitySettings.shadowDistance = 500f;
        QualitySettings.shadowCascades = 1; QualitySettings.pixelLightCount = 8;

        // eye (rotates with gaze): sclera with a hole where the iris sits, iris disc, pupil disc
        var eye = new GameObject("Eye"); eye.transform.rotation = Quaternion.Euler(-p.gazeY, p.gazeX, 0);
        float holeR = p.irisR;
        Obj("Sclera", SpherePatch(p.eyeR, v => !(v.z < 0 && new Vector2(v.x, v.y).magnitude < holeR)), Mat(new Color(0.85f, 0.85f, 0.85f)), eye.transform);
        var iris = Obj("Iris", Disc(p.irisR), Mat(new Color(0.6f, 0.6f, 0.6f)), eye.transform); iris.transform.localPosition = new Vector3(0, 0, p.irisZ);
        var pupil = Obj("Pupil", Disc(p.pupilR), Mat(new Color(0.02f, 0.02f, 0.02f)), eye.transform); pupil.transform.localPosition = new Vector3(0, 0, p.irisZ - 0.02f);

        // upper lid (head-fixed): a thick shell above the margin curve y = lidY0 - lidCurv*x^2, plus its edge strip
        System.Func<Vector3, bool> above = v => v.z < 4f && v.y > p.lidY0 - p.lidCurv * v.x * v.x;
        var lidMat = Mat(new Color(0.75f, 0.65f, 0.6f));
        float r0 = p.eyeR + p.lidGap, r1 = r0 + p.lidThick;
        var lid = new GameObject("Lid");
        Obj("LidInner", SpherePatch(r0, above, inward: true), lidMat, lid.transform);
        Obj("LidOuter", SpherePatch(r1, above), lidMat, lid.transform);
        // lip: the edge face between the two shells along the margin
        { var V = new List<Vector3>(); var T = new List<int>(); int n = 400;
          for (int i = 0; i <= n; i++) {
              float x = -r1 + 2 * r1 * i / n, y = p.lidY0 - p.lidCurv * x * x;
              foreach (float r in new[] { r0, r1 }) { float zz = r * r - x * x - y * y; V.Add(zz > 0 ? new Vector3(x, y, -Mathf.Sqrt(zz)) : new Vector3(x, y, 0)); }
          }
          for (int i = 0; i < n; i++) { int a = 2 * i; T.AddRange(new[] { a, a + 1, a + 2, a + 1, a + 3, a + 2 }); }
          var m = new Mesh(); m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals();
          var lip = Obj("LidLip", m, lidMat, lid.transform); }
        foreach (var r in lid.GetComponentsInChildren<MeshRenderer>()) r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.TwoSided;

        // infrared lights
        for (int k = 0; k + 2 < p.lights.Length; k += 3) {
            var lg = new GameObject("IR" + k / 3); var L = lg.AddComponent<Light>(); L.type = LightType.Point; L.range = p.lightRange; L.intensity = p.lightIntensity;
            L.shadows = LightShadows.Soft; L.shadowStrength = 1f; L.shadowBias = 0.05f; L.shadowNormalBias = 0.3f; L.shadowNearPlane = 0.1f;
            lg.transform.position = new Vector3(p.lights[k], p.lights[k + 1], p.lights[k + 2]);
        }
        // camera
        var cg = new GameObject("Cam"); var cam = cg.AddComponent<Camera>(); cg.transform.position = new Vector3(0, 0, p.camZ); cg.transform.LookAt(Vector3.zero);
        cam.fieldOfView = p.camFov; cam.nearClipPlane = 1f; cam.farClipPlane = 1000f; cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = Color.black;
        var rt = new RenderTexture(p.width, p.height, 24, RenderTextureFormat.ARGB32); cam.targetTexture = rt;

        Save(cam, rt, p.outPrefix + "_lit.png");
        // shadow factor on the iris: iris+pupil white, everything else invisible to the camera but still casting shadows
        var white = Mat(Color.white);
        iris.GetComponent<MeshRenderer>().sharedMaterial = white; pupil.GetComponent<MeshRenderer>().sharedMaterial = white;
        foreach (var r in lid.GetComponentsInChildren<MeshRenderer>()) r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.ShadowsOnly;
        eye.transform.Find("Sclera").GetComponent<MeshRenderer>().shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.ShadowsOnly;
        Save(cam, rt, p.outPrefix + "_iris_withlid.png");
        foreach (var r in lid.GetComponentsInChildren<MeshRenderer>()) r.enabled = false;
        Save(cam, rt, p.outPrefix + "_iris_nolid.png");
        File.WriteAllText(p.outPrefix + "_params.json", JsonUtility.ToJson(p, true));
        Debug.Log("EyeShadow: rendered " + p.outPrefix);
    }
    static void Save(Camera cam, RenderTexture rt, string file) {
        cam.Render(); RenderTexture.active = rt; var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0); tex.Apply(); File.WriteAllBytes(file, tex.EncodeToPNG()); RenderTexture.active = null;
    }
}

// Menu + headless entry: build the prototype scene (built-in pipeline spike, 2026-12-20) and SAVE it so it can be
// opened in the Editor: Assets/Scenes/EyePrototype.unity. Throwaway: the design (HDRP eye) replaces it.
public static class EyePrototypeScene {
    static Material MatPub(Color c) { var m = new Material(Shader.Find("Standard")); m.color = c; m.SetFloat("_Glossiness", 0f); return m; }
    [MenuItem("IrisStudy/Build prototype eye scene")]
    public static void Build() {
        var p = new EyeParams(); p.lidY0 = 1.5f; p.lidCurv = 0.015f; p.lights = new float[] { -14f, -14f, -60f, 14f, -14f, -60f }; p.lightIntensity = 0.35f;
        p.outPrefix = "D:/Komisaruk_Lab/Iris Study/UNITY_LOGS/scene";
        EyeShadow.Render(p);                       // builds the objects in a new scene (and renders the PNGs)
        // restore the normal look (Render switched the lid to shadows-only for the iris map)
        foreach (var r in Object.FindObjectsByType<MeshRenderer>(FindObjectsSortMode.None)) { r.enabled = true; r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On; }
        var cam = Object.FindFirstObjectByType<Camera>(); if (cam) cam.targetTexture = null;
        // restore the materials too (Render painted iris + pupil white for the light-only iris map)
        var iris = GameObject.Find("Eye/Iris"); var pupil = GameObject.Find("Eye/Pupil");
        if (iris) iris.GetComponent<MeshRenderer>().sharedMaterial = MatPub(new Color(0.6f, 0.6f, 0.6f));
        if (pupil) pupil.GetComponent<MeshRenderer>().sharedMaterial = MatPub(new Color(0.02f, 0.02f, 0.02f));
        System.IO.Directory.CreateDirectory("Assets/Scenes");
        UnityEditor.SceneManagement.EditorSceneManager.SaveScene(UnityEditor.SceneManagement.EditorSceneManager.GetActiveScene(), "Assets/Scenes/EyePrototype.unity");
        Debug.Log("EyePrototype scene saved");
    }
}
