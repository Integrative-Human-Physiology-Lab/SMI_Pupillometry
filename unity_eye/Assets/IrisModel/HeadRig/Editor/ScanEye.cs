// ScanEye.cs -- swappable anterior segment: replace the analytic Le Grand cornea (front conic, back sphere) and the flat
// iris disc by IMPORTED meshes (e.g. an OCT/MRI-reconstructed anterior segment), for the forward trace, the glints, the
// raster render and the section view.
//
// Input (ShadowMatchJob.In.scanEye):
//   "path/anterior.obj"                       one OBJ with groups/objects named cornea_front, cornea_back, iris
//                                             (name match is by substring, case-insensitive: "front", "back"/"post", "iris")
//   "front.stl;back.stl;iris.obj"            three files (STL binary/ASCII or OBJ), in that order
// Units mm. Frame (scanFrame):
//   "apex" (default): optical axis = z, +z INTO the eye (posterior), anterior corneal apex at the origin, +y up,
//                     +x = the subject's LEFT for a left eye (set scanFlipX for a right-eye scan) -> placed with the apex
//                     at the rig's apex (Eye frame z = -13.85) looking down the rig's gaze axis
//   "eye":            already in the rig's Eye frame (eye centre at the origin, -z toward the camera, mm)
// The iris surface is the ANTERIOR iris surface (what the camera sees); its pupil hole may be left open. Iris albedo uv =
// the same planar mapping as the analytic disc (ForwardIris.Uv), so the per-subject IR iris texture still applies.
// Missing surfaces fall back to the analytic ones (e.g. a scanned iris with the Le Grand cornea).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;

public static class ScanEye
{
    public const int Layer = 15;
    public class Surfaces
    {
        public MeshCollider front, back, iris; public GameObject root; public string source = "";
        public Vector3[][] normals = new Vector3[3][];   // per-surface mesh vertex normals (local), for smooth refraction normals
        public int[][] tris = new int[3][];              // render-mesh triangles (the collider holds them twice: as is + reversed)
    }

    // ---- loading ----
    public static Dictionary<string, Mesh> Load(string spec)
    {
        var parts = spec.Split(';').Select(s => s.Trim()).Where(s => s.Length > 0).ToArray();
        var outD = new Dictionary<string, Mesh>();
        if (parts.Length == 1 && parts[0].EndsWith(".obj", StringComparison.OrdinalIgnoreCase))
        {
            foreach (var kv in LoadObj(parts[0]))
            {
                string k = kv.Key.ToLowerInvariant();
                string role = k.Contains("iris") ? "iris" : (k.Contains("back") || k.Contains("post")) ? "cornea_back" : k.Contains("front") || k.Contains("ant") || k.Contains("cornea") ? "cornea_front" : null;
                if (role != null && !outD.ContainsKey(role)) outD[role] = kv.Value;
            }
        }
        else
        {
            string[] roles = { "cornea_front", "cornea_back", "iris" };
            for (int i = 0; i < parts.Length && i < 3; i++)
            {
                if (parts[i] == "-" ) continue;
                var m = parts[i].EndsWith(".stl", StringComparison.OrdinalIgnoreCase) ? LoadStl(parts[i]) : LoadObj(parts[i]).Values.FirstOrDefault();
                if (m != null) outD[roles[i]] = m;
            }
        }
        return outD;
    }
    public static Dictionary<string, Mesh> LoadObj(string path)
    {
        var V = new List<Vector3>(); var groups = new Dictionary<string, List<int>>(); string cur = "default"; var inv = CultureInfo.InvariantCulture;
        foreach (var raw in File.ReadLines(path))
        {
            var l = raw.Trim(); if (l.Length == 0 || l[0] == '#') continue;
            var t = l.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
            if (t[0] == "v") V.Add(new Vector3(float.Parse(t[1], inv), float.Parse(t[2], inv), float.Parse(t[3], inv)));
            else if (t[0] == "g" || t[0] == "o") cur = t.Length > 1 ? string.Join(" ", t.Skip(1)) : "default";
            else if (t[0] == "f")
            {
                var idx = t.Skip(1).Select(s => { int i = int.Parse(s.Split('/')[0], inv); return i < 0 ? V.Count + i : i - 1; }).ToArray();
                if (!groups.TryGetValue(cur, out var g)) groups[cur] = g = new List<int>();
                for (int k = 1; k + 1 < idx.Length; k++) { g.Add(idx[0]); g.Add(idx[k]); g.Add(idx[k + 1]); }
            }
        }
        var res = new Dictionary<string, Mesh>();
        foreach (var kv in groups) res[kv.Key] = Compact(V, kv.Value, kv.Key);
        return res;
    }
    public static Mesh LoadStl(string path)
    {
        var bytes = File.ReadAllBytes(path); var V = new List<Vector3>(); var T = new List<int>();
        bool ascii = bytes.Length > 5 && System.Text.Encoding.ASCII.GetString(bytes, 0, 5) == "solid" && System.Text.Encoding.ASCII.GetString(bytes).Contains("facet");
        if (ascii)
        {
            var inv = CultureInfo.InvariantCulture;
            foreach (var raw in File.ReadLines(path))
            {
                var t = raw.Trim().Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                if (t.Length == 4 && t[0] == "vertex") { T.Add(V.Count); V.Add(new Vector3(float.Parse(t[1], inv), float.Parse(t[2], inv), float.Parse(t[3], inv))); }
            }
        }
        else
        {
            int n = BitConverter.ToInt32(bytes, 80);
            for (int i = 0; i < n; i++)
            {
                int o = 84 + i * 50 + 12;
                for (int k = 0; k < 3; k++) { T.Add(V.Count); V.Add(new Vector3(BitConverter.ToSingle(bytes, o + 12 * k), BitConverter.ToSingle(bytes, o + 12 * k + 4), BitConverter.ToSingle(bytes, o + 12 * k + 8))); }
            }
        }
        return Compact(V, T, Path.GetFileNameWithoutExtension(path));
    }
    // weld duplicate positions (STL soup), keep only used vertices, smooth normals
    static Mesh Compact(List<Vector3> V, List<int> T, string name)
    {
        var map = new Dictionary<(int, int, int), int>(); var nv = new List<Vector3>(); var nt = new List<int>(T.Count);
        foreach (var i in T)
        {
            var p = V[i]; var k = ((int)Mathf.Round(p.x * 1e4f), (int)Mathf.Round(p.y * 1e4f), (int)Mathf.Round(p.z * 1e4f));
            if (!map.TryGetValue(k, out int j)) { j = nv.Count; nv.Add(p); map[k] = j; }
            nt.Add(j);
        }
        var m = new Mesh { name = name, indexFormat = IndexFormat.UInt32 }; m.SetVertices(nv); m.SetTriangles(nt, 0); m.RecalculateNormals(); m.RecalculateBounds(); return m;
    }

    // ---- placement in the rig ----
    public static Surfaces Build(Transform eye, string spec, string frame, bool flipX, float apex, Material corneaMat, Material irisMat, ForwardIris.Eye eForUv)
    {
        var meshes = Load(spec); if (meshes.Count == 0) { Debug.LogError("ScanEye: no surfaces loaded from " + spec); return null; }
        var old = eye.Find("ScanEye"); if (old != null) UnityEngine.Object.DestroyImmediate(old.gameObject);
        var root = new GameObject("ScanEye"); root.transform.SetParent(eye, false);
        var s = new Surfaces { root = root, source = spec };
        string[] roles = { "cornea_front", "cornea_back", "iris" };
        for (int r = 0; r < 3; r++)
        {
            if (!meshes.TryGetValue(roles[r], out var src)) continue;
            var v = src.vertices;
            for (int i = 0; i < v.Length; i++)
            {
                var p = v[i]; if (flipX) p.x = -p.x;
                if (frame != "eye") p = new Vector3(p.x, p.y, p.z - apex);        // apex frame (+z posterior, apex at 0) -> Eye frame
                v[i] = p;
            }
            var m = new Mesh { name = "Scan_" + roles[r], indexFormat = IndexFormat.UInt32 }; m.SetVertices(v);
            var tri = src.triangles; if (flipX) for (int i = 0; i < tri.Length; i += 3) { int t = tri[i + 1]; tri[i + 1] = tri[i + 2]; tri[i + 2] = t; }
            m.SetTriangles(tri, 0); m.RecalculateNormals(); m.RecalculateBounds();
            // render side: every surface faces the camera (-z); a mesh wound the other way would be back-face culled in
            // the raster passes (dark iris, wrong K scaling of the forward-traced iris)
            if (m.normals.Average(nn => nn.z) > 0)
            {
                for (int i = 0; i < tri.Length; i += 3) { int t = tri[i + 1]; tri[i + 1] = tri[i + 2]; tri[i + 2] = t; }
                m.SetTriangles(tri, 0); m.RecalculateNormals();
            }
            if (r == 2 && eForUv != null) m.SetUVs(0, v.Select(p => ForwardIris.Uv(eForUv, p)).ToList());
            var go = new GameObject(roles[r]); go.transform.SetParent(root.transform, false); go.layer = Layer;
            go.AddComponent<MeshFilter>().sharedMesh = m;
            var mr = go.AddComponent<MeshRenderer>(); mr.sharedMaterial = r == 2 ? irisMat : corneaMat; mr.shadowCastingMode = ShadowCastingMode.Off;
            // colliders are single-sided: duplicate the triangles reversed so rays from either side hit
            var cm = new Mesh { name = m.name + "_collider", indexFormat = IndexFormat.UInt32 }; cm.SetVertices(v);
            var t2 = new List<int>(tri); for (int i = 0; i < tri.Length; i += 3) t2.AddRange(new[] { tri[i], tri[i + 2], tri[i + 1] });
            cm.SetTriangles(t2, 0); cm.RecalculateBounds();
            var mc = go.AddComponent<MeshCollider>(); mc.sharedMesh = cm; s.tris[r] = tri;
            if (r == 0) s.front = mc; else if (r == 1) s.back = mc; else s.iris = mc;
            s.normals[r] = m.normals;
        }
        Physics.SyncTransforms();
        Debug.Log($"ScanEye: {spec} -> front {(s.front != null)}, back {(s.back != null)}, iris {(s.iris != null)} (frame {frame}, flipX {flipX})");
        return s;
    }

    // ray (Eye frame) against one scanned surface: distance (Eye-frame mm) + smooth normal (Eye frame), facing against d
    public static bool Hit(ForwardIris.Eye e, MeshCollider c, int role, Vector3 o, Vector3 d, out float t, out Vector3 n)
    {
        t = 0; n = Vector3.zero; if (c == null) return false;
        const float eps = 1e-4f; var o2 = o + d * eps;
        var ray = new Ray(e.eye.TransformPoint(o2), e.eye.TransformDirection(d));
        if (!c.Raycast(ray, out var hit, 500f)) return false;
        var p = e.eye.InverseTransformPoint(hit.point); t = (p - o).magnitude;
        var N = e.scan.normals[role]; var tris = e.scan.tris[role]; int ti = hit.triangleIndex;
        if (N != null && tris != null && ti >= 0)
        {
            int nt = tris.Length / 3; bool rev = ti >= nt; ti %= nt; var b = hit.barycentricCoordinate;
            int i0 = tris[3 * ti], i1 = rev ? tris[3 * ti + 2] : tris[3 * ti + 1], i2 = rev ? tris[3 * ti + 1] : tris[3 * ti + 2];
            var nl = N[i0] * b.x + N[i1] * b.y + N[i2] * b.z;
            n = e.eye.InverseTransformDirection(c.transform.TransformDirection(nl)).normalized;
        }
        else n = e.eye.InverseTransformDirection(hit.normal).normalized;
        if (Vector3.Dot(n, d) > 0) n = -n;
        return true;
    }
    // the anterior surface point straight in front of (x, y) (for photon targets); false outside the scanned cornea
    public static bool FrontAt(ForwardIris.Eye e, float x, float y, out Vector3 q, out Vector3 n)
    {
        q = n = Vector3.zero;
        if (!Hit(e, e.scan.front, 0, new Vector3(x, y, -e.apex - 10f), Vector3.forward, out float t, out n)) return false;
        q = new Vector3(x, y, -e.apex - 10f + t); return true;
    }

    // a test file: the analytic Le Grand surfaces + flat iris annulus as an OBJ in the "apex" frame (for checking the swap)
    public static void WriteAnalyticObj(string path, ForwardIris.Eye e, float rFront = 6f, float rBack = 5.4f, float irisOuter = 6f, float pupilHole = 0f)
    {
        var inv = CultureInfo.InvariantCulture; var sb = new System.Text.StringBuilder("# analytic Le Grand anterior segment, apex frame (+z posterior), mm\n"); int vbase = 1;
        void Surf(string g, Func<float, float> zOf, float r0, float r1)
        {
            int nr = 80, na = 256; sb.Append("g " + g + "\n");
            for (int i = 0; i <= nr; i++) for (int j = 0; j < na; j++) { float r = Mathf.Lerp(r0, r1, i / (float)nr), a = j * 2 * Mathf.PI / na; sb.AppendFormat(inv, "v {0} {1} {2}\n", r * Mathf.Cos(a), r * Mathf.Sin(a), zOf(r)); }
            for (int i = 0; i < nr; i++) for (int j = 0; j < na; j++) { int a = vbase + i * na + j, b = vbase + i * na + (j + 1) % na, c = a + na, d = b + na; sb.Append($"f {a} {c} {b}\nf {b} {c} {d}\n"); }
            vbase += (nr + 1) * na;
        }
        Surf("cornea_front", r => (e.R - Mathf.Sqrt(Mathf.Max(0, e.R * e.R - (1 + e.Q) * r * r))) / (1 + e.Q), 0.0001f, rFront);
        Surf("cornea_back", r => e.thick + (e.R2 - Mathf.Sqrt(Mathf.Max(0, e.R2 * e.R2 - (1 + e.Q2) * r * r))) / (1 + e.Q2), 0.0001f, rBack);
        Surf("iris", r => e.apex - e.irisZ, Mathf.Max(0.0001f, pupilHole), irisOuter);
        File.WriteAllText(path, sb.ToString());
    }
}

// batch check without the GPU (-nographics): the swapped (mesh) path must reproduce the analytic one
public static class ScanEyeCheck
{
    public static void Run()
    {
        var eyeGo = new GameObject("EyeCheck"); var e = new ForwardIris.Eye { eye = eyeGo.transform, irisZ = 13.85f - 3.3f, irisRmm = 6f };
        var iris = new GameObject("IrisCheck"); iris.transform.SetParent(eyeGo.transform, false); iris.transform.localPosition = new Vector3(0, 0, -e.irisZ); iris.transform.localScale = Vector3.one * (e.irisRmm / e.irisRos); e.iris = iris.transform;
        string obj = Path.Combine(Application.temporaryCachePath, "analytic_anterior.obj"); ScanEye.WriteAnalyticObj(obj, e);
        var s = ScanEye.Build(eyeGo.transform, obj, "apex", false, e.apex, null, null, e);
        var rng = new System.Random(1); var dP = new List<float>(); var dT = new List<float>(); int both = 0, onlyA = 0, onlyS = 0;
        for (int k = 0; k < 20000; k++)
        {
            var o = new Vector3((float)(rng.NextDouble() * 40 - 20), (float)(rng.NextDouble() * 40 - 20), -40f);
            var tgt = new Vector3((float)(rng.NextDouble() * 10 - 5), (float)(rng.NextDouble() * 10 - 5), -13.85f); var d = (tgt - o).normalized;
            e.scan = null; bool a = ForwardIris.ToIris(e, o, d, out var pA, out var TA, out _, out var tA);
            e.scan = s; bool b = ForwardIris.ToIris(e, o, d, out var pB, out var TB, out _, out var tB);
            if (a && b) { both++; dP.Add((pA - pB).magnitude); dT.Add(Mathf.Abs(TA - TB)); } else if (a) onlyA++; else if (b) onlyS++;
        }
        // single-surface probes
        e.scan = s; int hf = 0, hb = 0, hi = 0;
        for (int k = 0; k < 200; k++) { var o = new Vector3(k * 0.02f - 2, 0.5f, -40); if (ForwardIris.HitAnterior(e, o, Vector3.forward, out _, out _)) hf++; if (ScanEye.Hit(e, s.back, 1, o, Vector3.forward, out _, out _)) hb++; if (ScanEye.Hit(e, s.iris, 2, o, Vector3.forward, out _, out _)) hi++; }
        string probe = $"probes front {hf}/200 back {hb}/200 iris {hi}/200; colliders enabled {s.front.enabled} mesh verts {s.front.sharedMesh.vertexCount}, bounds {s.front.bounds}";
        Debug.Log(probe); File.WriteAllText("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/logs/scan_eye_check.txt", $"both {both} onlyA {onlyA} onlyS {onlyS}\n" + probe + "\n");
        if (dP.Count == 0) return;
        dP.Sort(); dT.Sort();
        string msg = $"ScanEyeCheck: both {both}, analytic only {onlyA}, mesh only {onlyS}; iris point diff median {dP[dP.Count / 2]:F4} mm, p99 {dP[(int)(dP.Count * 0.99)]:F4}, max {dP[dP.Count - 1]:F4}; T diff p99 {dT[(int)(dT.Count * 0.99)]:F5}";
        Debug.Log(msg); File.AppendAllText("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/logs/scan_eye_check.txt", msg + "\n");
    }
}

// batch probe (no GPU): load SCAN_EYE_OBJ (env), shoot axial rays at r = 0..6 mm (y up) through the imported cornea,
// report where they land on the imported iris (depth behind the apex) vs the analytic eye
public static class ScanEyeProbe
{
    public static void Run()
    {
        string obj = Environment.GetEnvironmentVariable("SCAN_EYE_OBJ");
        var eyeGo = new GameObject("EyeProbe"); var e = new ForwardIris.Eye { eye = eyeGo.transform, irisZ = 13.85f - 3.3f, irisRmm = 6f };
        var iris = new GameObject("IrisProbe"); iris.transform.SetParent(eyeGo.transform, false); iris.transform.localPosition = new Vector3(0, 0, -e.irisZ); iris.transform.localScale = Vector3.one * (e.irisRmm / e.irisRos); e.iris = iris.transform;
        var s = ScanEye.Build(eyeGo.transform, obj, "apex", false, e.apex, null, null, e);
        var sb = new System.Text.StringBuilder($"ScanEyeProbe {obj}\nr_entry  scan: iris_y iris_depth  |  analytic: iris_y iris_depth\n");
        for (float r = 0f; r <= 6.01f; r += 0.5f)
        {
            var o = new Vector3(0, r, -40f); var d = Vector3.forward;
            e.scan = s; bool a = ForwardIris.ToIris(e, o, d, out var pS, out _, out _, out _);
            e.scan = null; bool b = ForwardIris.ToIris(e, o, d, out var pA, out _, out _, out _);
            sb.AppendLine($"{r:F1}  {(a ? $"{pS.y:F3} {pS.z + e.apex:F3}" : "miss")}  |  {(b ? $"{pA.y:F3} {pA.z + e.apex:F3}" : "miss")}");
        }
        File.WriteAllText("D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/logs/scan_eye_probe.txt", sb.ToString()); Debug.Log(sb.ToString());
    }
}
