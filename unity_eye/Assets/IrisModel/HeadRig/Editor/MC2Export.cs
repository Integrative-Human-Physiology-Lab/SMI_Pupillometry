// MC2Export.cs -- exports the OPEN scene's rig geometry for the lash Monte Carlo v2 (LASH_MATCH/montecarlo_v2, nvdiffrast renderer),
// and (step vii) loads the Monte Carlo's lashes back into the scene. Editor-only, inactive in batch mode. Never saves the scene.
// Command channel: UNITY_VIEW2/_live/mc2_cmd.json  {"id": "...", "cmd": "export" | "lashes" | "lashes_off", "args": ["<dir or json>"]}
//   result -> _live/mc2_result.json
// export <dir>: everything in the SMI_Head_Rig frame (HeadRigState transform; mm, globe centre origin, +y up, -z toward the camera):
//   scene.json : VirtualCam (pos, forward, up, vfov, physical + DOF settings, culling mask), HeadRigState (gaze, pupil, eye pose),
//                every Light (type, enabled, position, axis, intensity, unit, spot angles, shapeRadius, shadows, cookie, HD roles),
//                every enabled, active renderer (path, layer, materials + base colour, shadow casting, mesh file, counts)
//   mesh_<k>.bin: float32 vertices (n x 3, rig frame) | float32 normals (n x 3) | int32 triangles (m x 3); skinned meshes are baked
//                (blendshapes + bones) first.
// lashes <json>: MC2 lash polylines (rig frame, mm) -> tube meshes under "MC2_Lashes" (tinted by existence probability);
// lashes_off: removes them.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[InitializeOnLoad]
public static class MC2Export
{
    [Serializable] class Cmd { public string id = ""; public string cmd = ""; public string[] args = new string[0]; }
    static string CmdPath => Path.Combine(LiveCommand.Dir, "mc2_cmd.json");
    static string ResPath => Path.Combine(LiveCommand.Dir, "mc2_result.json");
    static double next; static string lastId = null;

    static MC2Export()
    {
        if (Application.isBatchMode) return;
        lastId = SessionState.GetString("MC2Export.lastId", null);
        if (string.IsNullOrEmpty(lastId))   // never replay an answered command after an Editor restart (see LiveCommand.cs)
            try { if (File.Exists(ResPath)) { var m = System.Text.RegularExpressions.Regex.Match(File.ReadAllText(ResPath), "\"id\"\\s*:\\s*\"([^\"]*)\""); if (m.Success) lastId = m.Groups[1].Value; } } catch { }
        EditorApplication.update += Tick;
    }

    static void Tick()
    {
        double now = EditorApplication.timeSinceStartup; if (now < next) return; next = now + 0.5;
        if (!File.Exists(CmdPath)) return;
        Cmd c; try { c = JsonUtility.FromJson<Cmd>(File.ReadAllText(CmdPath)); } catch { return; }
        if (c == null || string.IsNullOrEmpty(c.id) || c.id == lastId) return;
        lastId = c.id; SessionState.SetString("MC2Export.lastId", c.id);
        string msg; bool ok = true;
        try
        {
            switch (c.cmd)
            {
                case "export": msg = Export(c.args.Length > 0 ? c.args[0] : "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/unity_export"); break;
                case "lashes": msg = LoadLashes(c.args[0]); break;
                case "lashes_off": msg = RemoveLashes(); break;
                case "quit": EditorApplication.delayCall += () => EditorApplication.Exit(0); msg = "exiting without saving"; break;   // scene NOT saved
                default: throw new Exception("unknown mc2 cmd " + c.cmd);
            }
        }
        catch (Exception e) { ok = false; msg = e.ToString(); }
        File.WriteAllText(ResPath, "{\"id\": \"" + c.id + "\", \"ok\": " + (ok ? "true" : "false") + ", \"message\": \"" + Esc(msg) + "\", \"time\": \"" + DateTime.Now.ToString("s") + "\"}");
    }

    static string Esc(string s) => s.Replace("\\", "/").Replace("\"", "'").Replace("\r", " ").Replace("\n", " | ");
    static string V(Vector3 v) => $"[{v.x:R}, {v.y:R}, {v.z:R}]";
    static string Q(string s) => "\"" + Esc(s ?? "") + "\"";
    static string PathOf(Transform t) => t.parent == null ? t.name : PathOf(t.parent) + "/" + t.name;

    static HeadRigState St() => UnityEngine.Object.FindFirstObjectByType<HeadRigState>() ?? throw new Exception("no HeadRigState in the open scene");

    public static string Export(string dir)
    {
        var st = St(); var rig = st.transform; var cam = st.virtualCam ?? throw new Exception("no VirtualCam");
        Directory.CreateDirectory(dir);
        var sb = new StringBuilder(); sb.Append("{\n");
        sb.Append($" \"scene\": {Q(UnityEngine.SceneManagement.SceneManager.GetActiveScene().path)},\n \"time\": {Q(DateTime.Now.ToString("s"))},\n");
        sb.Append($" \"rig_path\": {Q(PathOf(rig))}, \"rig_lossy_scale\": {V(rig.lossyScale)},\n");
        // camera
        var hc = cam.GetComponent<HDAdditionalCameraData>();
        sb.Append(" \"camera\": {");
        sb.Append($"\"pos\": {V(rig.InverseTransformPoint(cam.transform.position))}, \"forward\": {V(rig.InverseTransformDirection(cam.transform.forward))}, \"up\": {V(rig.InverseTransformDirection(cam.transform.up))}, ");
        sb.Append($"\"vfov\": {cam.fieldOfView:R}, \"near\": {cam.nearClipPlane:R}, \"far\": {cam.farClipPlane:R}, \"physical\": {(cam.usePhysicalProperties ? "true" : "false")}, \"sensor\": [{cam.sensorSize.x:R}, {cam.sensorSize.y:R}], \"focal\": {cam.focalLength:R}, \"culling_mask\": {cam.cullingMask}, ");
        if (hc != null) sb.Append($"\"aperture\": {hc.physicalParameters.aperture:R}, \"focus_distance\": {hc.physicalParameters.focusDistance:R}, ");
        sb.Append($"\"st_fNumber\": {st.fNumber:R}, \"st_focusMm\": {st.focusMm:R}, \"st_lensFocalMm\": {st.lensFocalMm:R}, \"st_dofOn\": {(st.dofOn ? "true" : "false")}, \"st_dofInfo\": {Q(st.dofInfo)}}},\n");
        // eye
        var eye = st.eye;
        sb.Append($" \"eye\": {{\"pos\": {V(rig.InverseTransformPoint(eye.position))}, \"forward\": {V(rig.InverseTransformDirection(eye.forward))}, \"up\": {V(rig.InverseTransformDirection(eye.up))}, \"right\": {V(rig.InverseTransformDirection(eye.right))}, \"lossy_scale\": {V(eye.lossyScale)}, \"gazeX\": {st.gazeX:R}, \"gazeY\": {st.gazeY:R}, \"pupilR\": {st.pupilR:R}, \"irisR\": {st.irisR:R}}},\n");
        sb.Append($" \"lid\": {{\"blinkL\": {st.blinkL:R}, \"upperLidUpL\": {st.upperLidUpL:R}, \"squintL\": {st.squintL:R}, \"headOffset\": {V(st.headOffset)}}},\n");
        // lights
        sb.Append(" \"lights\": [\n"); bool first = true;
        foreach (var L in UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            var hd = L.GetComponent<HDAdditionalLightData>();
            if (!first) sb.Append(",\n"); first = false;
            sb.Append($"  {{\"name\": {Q(L.name)}, \"path\": {Q(PathOf(L.transform))}, \"enabled\": {(L.enabled && L.gameObject.activeInHierarchy ? "true" : "false")}, \"type\": {Q(L.type.ToString())}, ");
            sb.Append($"\"pos\": {V(rig.InverseTransformPoint(L.transform.position))}, \"axis\": {V(rig.InverseTransformDirection(L.transform.forward))}, \"intensity\": {L.intensity:R}, \"unit\": {Q(L.lightUnit.ToString())}, ");
            sb.Append($"\"spot\": {L.spotAngle:R}, \"inner_spot\": {L.innerSpotAngle:R}, \"radius\": {L.shapeRadius:R}, \"range\": {L.range:R}, \"shadows\": {Q(L.shadows.ToString())}, \"cookie\": {Q(L.cookie != null ? L.cookie.name : "")}");
            if (hd != null) sb.Append($", \"affect_diffuse\": {(hd.affectDiffuse ? "true" : "false")}, \"affect_specular\": {(hd.affectSpecular ? "true" : "false")}, \"rt_shadows\": {(hd.useRayTracedShadows ? "true" : "false")}, \"max_smoothness\": {hd.maxSmoothness:R}");
            sb.Append("}");
        }
        sb.Append("\n ],\n");
        // renderers
        sb.Append(" \"renderers\": [\n"); first = true; int k = 0;
        foreach (var r in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
        {
            if (!r.enabled || !r.gameObject.activeInHierarchy) continue;
            Mesh m = null; Matrix4x4 toRig; bool baked = false;
            if (r is SkinnedMeshRenderer smr)
            {
                if (smr.sharedMesh == null) continue;
                m = new Mesh(); smr.BakeMesh(m, true); baked = true;
                toRig = rig.worldToLocalMatrix * Matrix4x4.TRS(smr.transform.position, smr.transform.rotation, Vector3.one);
            }
            else if (r is MeshRenderer)
            {
                var mf = r.GetComponent<MeshFilter>(); if (mf == null || mf.sharedMesh == null) continue; m = mf.sharedMesh;
                toRig = rig.worldToLocalMatrix * r.transform.localToWorldMatrix;
            }
            else continue;
            if (!m.isReadable) { if (!first) sb.Append(",\n"); first = false; sb.Append($"  {{\"path\": {Q(PathOf(r.transform))}, \"unreadable\": true}}"); continue; }
            var vs = m.vertices; var ns = m.normals; var tris = m.triangles;
            var nm = toRig.inverse.transpose;
            string file = $"mesh_{k:D3}.bin";
            using (var bw = new BinaryWriter(File.Open(Path.Combine(dir, file), FileMode.Create)))
            {
                foreach (var v in vs) { var p = toRig.MultiplyPoint3x4(v); bw.Write(p.x); bw.Write(p.y); bw.Write(p.z); }
                for (int i = 0; i < vs.Length; i++) { var n = ns.Length == vs.Length ? nm.MultiplyVector(ns[i]).normalized : Vector3.zero; bw.Write(n.x); bw.Write(n.y); bw.Write(n.z); }
                foreach (var t in tris) bw.Write(t);
            }
            var mats = r.sharedMaterials.Select(mt => mt == null ? "\"\"" : Q(mt.name + " | " + (mt.shader != null ? mt.shader.name : "") + " | " + (mt.HasProperty("_BaseColor") ? mt.GetColor("_BaseColor").ToString("F4") : "-"))).ToArray();
            if (!first) sb.Append(",\n"); first = false;
            sb.Append($"  {{\"k\": {k}, \"path\": {Q(PathOf(r.transform))}, \"type\": {Q(r.GetType().Name)}, \"baked\": {(baked ? "true" : "false")}, \"layer\": {r.gameObject.layer}, \"file\": {Q(file)}, \"n_vert\": {vs.Length}, \"n_tri\": {tris.Length / 3}, \"shadow_casting\": {Q(r.shadowCastingMode.ToString())}, \"materials\": [{string.Join(", ", mats)}], \"bounds_rig_centre\": {V(rig.InverseTransformPoint(r.bounds.center))}, \"bounds_size\": {V(r.bounds.size)}}}");
            if (baked) UnityEngine.Object.DestroyImmediate(m);
            k++;
        }
        sb.Append("\n ]\n}\n");
        File.WriteAllText(Path.Combine(dir, "scene.json"), sb.ToString());
        return $"exported {k} meshes + camera + lights to {dir}";
    }

    // ---------------------------------------------------------------------------------------------------- step (vii): lashes back in
    [Serializable] class LashIn { public float[] p; public float[] w; public float prob = 1f; public string id = ""; }
    [Serializable] class LashSet { public string source = ""; public LashIn[] lashes = new LashIn[0]; }
    const string LashRoot = "MC2_Lashes";

    public static string RemoveLashes()
    {
        var st = St(); var t = st.transform.Find(LashRoot); if (t == null) return "no " + LashRoot;
        Undo.DestroyObjectImmediate(t.gameObject); SceneView.RepaintAll(); return "removed " + LashRoot;
    }

    public static string LoadLashes(string json)
    {
        var st = St(); var rig = st.transform; RemoveLashes();
        var set = JsonUtility.FromJson<LashSet>(File.ReadAllText(json));
        var root = new GameObject(LashRoot); Undo.RegisterCreatedObjectUndo(root, "MC2 lashes"); root.transform.SetParent(rig, false);
        var shader = Shader.Find("HDRP/Lit");
        int n = 0;
        foreach (var L in set.lashes)
        {
            int K = L.p.Length / 3; if (K < 2) continue;
            var P = new Vector3[K]; for (int i = 0; i < K; i++) P[i] = new Vector3(L.p[3 * i], L.p[3 * i + 1], L.p[3 * i + 2]);
            var mesh = Tube(P, L.w); var go = new GameObject($"lash_{n:D3}_{L.id}_p{L.prob:F2}"); go.transform.SetParent(root.transform, false);
            go.AddComponent<MeshFilter>().sharedMesh = mesh; var mr = go.AddComponent<MeshRenderer>();
            var mat = new Material(shader); mat.SetFloat("_DoubleSidedEnable", 1f); mat.SetFloat("_CullMode", 0f); mat.SetFloat("_CullModeForward", 0f); mat.EnableKeyword("_DOUBLESIDED_ON");
            float g = Mathf.Lerp(0.25f, 0.03f, Mathf.Clamp01(L.prob));
            var col = new Color(g, g * 0.6f, g * 0.5f); mat.SetColor("_BaseColor", col); mat.SetFloat("_Smoothness", 0.35f); mr.sharedMaterial = mat;
            mr.shadowCastingMode = ShadowCastingMode.On; n++;
        }
        SceneView.RepaintAll(); return $"{n} MC2 lashes loaded from {Path.GetFileName(json)} ({set.source})";
    }

    static Mesh Tube(Vector3[] P, float[] w, int sides = 8)
    {
        int K = P.Length; var verts = new List<Vector3>(); var tris = new List<int>();
        Vector3 prevN = Vector3.zero;
        for (int i = 0; i < K; i++)
        {
            var t = (i < K - 1 ? P[i + 1] - P[i] : P[i] - P[i - 1]).normalized;
            var n = i == 0 ? Vector3.Cross(t, Mathf.Abs(t.y) < 0.9f ? Vector3.up : Vector3.right).normalized : (prevN - Vector3.Dot(prevN, t) * t).normalized;
            prevN = n; var b = Vector3.Cross(t, n); float r = 0.5f * (w != null && w.Length == K ? w[i] : 0.09f);
            for (int s = 0; s < sides; s++) { float a = 2 * Mathf.PI * s / sides; verts.Add(P[i] + r * (Mathf.Cos(a) * n + Mathf.Sin(a) * b)); }
        }
        for (int i = 0; i < K - 1; i++) for (int s = 0; s < sides; s++)
            {
                int a = i * sides + s, b2 = i * sides + (s + 1) % sides, c = a + sides, d = b2 + sides;
                tris.AddRange(new[] { a, c, b2, b2, c, d });
            }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(verts); m.SetTriangles(tris, 0); m.RecalculateNormals(); m.RecalculateBounds(); return m;
    }
}

// Headless export (no graphics device at all: -batchmode -nographics): opens the saved scene and exports it, then exits.
//   Unity.exe -batchmode -nographics -projectPath <unity_eye> -executeMethod MC2ExportBatch.Run -logFile <log>   (env MC2_EXPORT_DIR)
public static class MC2ExportBatch
{
    public static void Run()
    {
        int code = 0;
        try
        {
            var sc = UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/SMI_Head_Rig_Anatomical.unity", UnityEditor.SceneManagement.OpenSceneMode.Single);
            var dir = Environment.GetEnvironmentVariable("MC2_EXPORT_DIR"); if (string.IsNullOrEmpty(dir)) dir = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo_v2/unity_export";
            Debug.Log("MC2ExportBatch: " + MC2Export.Export(dir) + " (scene " + sc.path + ", not saved)");
        }
        catch (Exception e) { Debug.LogError("MC2ExportBatch: " + e); code = 1; }
        EditorApplication.Exit(code);
    }
}
