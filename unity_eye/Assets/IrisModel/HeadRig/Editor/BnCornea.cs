// BnCornea.cs -- live switch of the anterior cornea between the imported SCAN (ScanEye/cornea_front, eye 080187a6d4be) and BN's
// OWN cornea fitted from BN's glints over the whole BN_070622 LEFT hour (RIG_REFIT/CORNEA_BN, analysis/eyemodel/rig_refit/cornea_fit.py).
//   bn   : Eye/CorneaBN/cornea_front = quadric x^2/Rx + y^2/Ry + ((1+Q)/Rm) s^2 - 2 s = 0 (s = depth behind the apex, apex 13.85 mm in front
//          of the globe centre, as ScanEye; Rm = (Rx+Ry)/2; x = rig +x = temporal for the left eye), out to the scan's radius. It takes the
//          scan front's CURRENT material / layer / ray-tracing mode (display glaze, or the PT water material if pt_cornea is on); the scan
//          front's renderer is disabled. ForwardIris.AnalyticCornea + FrontR/FrontQ make refract_iris (raster virtual image) and any
//          ForwardIris camera ray use BN's front conic (Rm, Q) and the analytic posterior surface (Pentacam population, CCT 0.55).
//   scan : back to the scan front, ForwardIris defaults restored.
// Names: the BN surface is called 'cornea_front' so LashLightDemo.SetPtCornea and AnatomicalEye.PreviewLook treat it like the scan's;
// it is NOT 'CorneaConic' (AnatomicalEye.Apply hides that one whenever a ScanEye exists). If the refracted iris was on, it is rebuilt.
// After a domain reload the ForwardIris statics are re-synced from the scene (InitializeOnLoad).
// Input: UNITY_VIEW2/cornea_bn_input.json (analysis/eyemodel/rig_refit/unity/make_input.py). Live: cornea bn|scan|info.
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

[InitializeOnLoad]
public static class BnCornea
{
    public const string RootName = "CorneaBN";
    static string InputPath => Path.GetFullPath(Path.Combine(Application.dataPath, "../../cornea_bn_input.json"));
    [Serializable] class In { public float Rx = 7.89f, Ry = 7.89f, Q = 0f, hMax = -1f; public string source = ""; }
    const float Apex = 13.85f, DefR = 7.89f, DefQ = -0.23f;

    static BnCornea() { EditorApplication.delayCall += Resync; }
    static void Resync()
    {
        try { var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var r = st != null && st.eye != null ? BnRenderer(st) : null; if (r != null && r.enabled && File.Exists(InputPath)) SetStatics(Load()); }
        catch (Exception e) { Debug.LogWarning("BnCornea resync: " + e.Message); }
    }
    static In Load() => JsonUtility.FromJson<In>(File.ReadAllText(InputPath));
    static void SetStatics(In a) { ForwardIris.AnalyticCornea = true; ForwardIris.FrontR = 0.5f * (a.Rx + a.Ry); ForwardIris.FrontQ = a.Q; }
    static void ResetStatics() { ForwardIris.AnalyticCornea = false; ForwardIris.FrontR = DefR; ForwardIris.FrontQ = DefQ; }
    static HeadRigState St() => UnityEngine.Object.FindFirstObjectByType<HeadRigState>() ?? throw new Exception("no HeadRigState");
    static MeshRenderer ScanFront(HeadRigState st) => st.eye.Find("ScanEye/cornea_front")?.GetComponent<MeshRenderer>();
    static MeshRenderer BnRenderer(HeadRigState st) => st.eye.Find(RootName + "/cornea_front")?.GetComponent<MeshRenderer>();
    public static bool IsBn() { var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var r = st != null && st.eye != null ? BnRenderer(st) : null; return r != null && r.enabled; }

    public static string Command(string sub)
    {
        switch ((sub ?? "").ToLowerInvariant())
        {
            case "bn": return Set(true);
            case "scan": return Set(false);
            case "info": return Info();
            default: throw new Exception("cornea bn|scan|info");
        }
    }

    static Mesh Build(In a, float hMax, int nr = 120, int na = 256)
    {
        float p = 1f + a.Q, Rm = 0.5f * (a.Rx + a.Ry);
        var V = new Vector3[1 + nr * na]; var N = new Vector3[V.Length]; var T = new System.Collections.Generic.List<int>();
        Vector3 P(float x, float y, out Vector3 n)
        {
            float k = x * x / a.Rx + y * y / a.Ry, disc = Mathf.Max(0f, 1f - (p / Rm) * k), s = Rm * (1f - Mathf.Sqrt(disc)) / p;
            n = new Vector3(x / a.Rx, y / a.Ry, p * s / Rm - 1f).normalized; return new Vector3(x, y, -Apex + s);   // outward (toward -z)
        }
        V[0] = P(0, 0, out N[0]);
        for (int i = 1; i <= nr; i++) for (int j = 0; j < na; j++) { float h = hMax * i / nr, an = 2 * Mathf.PI * j / na; int id = 1 + (i - 1) * na + j; V[id] = P(h * Mathf.Cos(an), h * Mathf.Sin(an), out N[id]); }
        for (int j = 0; j < na; j++) T.AddRange(new[] { 0, 1 + (j + 1) % na, 1 + j });
        for (int i = 1; i < nr; i++) for (int j = 0; j < na; j++)
            {
                int a0 = 1 + (i - 1) * na + j, a1 = 1 + (i - 1) * na + (j + 1) % na, b0 = a0 + na, b1 = a1 + na;
                T.AddRange(new[] { a0, a1, b1, a0, b1, b0 });
            }
        var m = new Mesh { name = $"CorneaBN_R{a.Rx:F2}x{a.Ry:F2}_Q{a.Q:F2}", indexFormat = IndexFormat.UInt32 }; m.vertices = V; m.SetTriangles(T, 0); m.normals = N; m.RecalculateBounds();
        // winding: Unity front faces are clockwise seen from the viewer; make the geometric face normal agree with the outward normal
        var tri = m.triangles; var fn = Vector3.Cross(V[tri[4]] - V[tri[3]], V[tri[5]] - V[tri[3]]);
        if (Vector3.Dot(fn, N[tri[3]]) < 0) { for (int i = 0; i < tri.Length; i += 3) { int t = tri[i + 1]; tri[i + 1] = tri[i + 2]; tri[i + 2] = t; } m.triangles = tri; }
        return m;
    }

    public static string Set(bool bn)
    {
        var st = St(); var scan = ScanFront(st) ?? throw new Exception("no ScanEye/cornea_front in the eye (anatomical_eye on first)");
        var im = st.eye.GetComponentInChildren<IrisMorph>(true); var mf = im != null ? im.GetComponent<MeshFilter>() : null; bool refr = mf != null && im.mesh != null && mf.sharedMesh != im.mesh;
        var br = BnRenderer(st); string msg;
        if (bn)
        {
            if (!File.Exists(InputPath)) throw new Exception("no " + InputPath + " (run analysis/eyemodel/rig_refit/unity/make_input.py)");
            var a = Load(); float hMax = a.hMax > 0 ? a.hMax : Mathf.Max(5.5f, 0.5f * (scan.GetComponent<MeshFilter>().sharedMesh.bounds.size.x));
            var root = st.eye.Find(RootName);
            if (root == null) { var g = new GameObject(RootName); g.transform.SetParent(st.eye, false); Undo.RegisterCreatedObjectUndo(g, "BN cornea"); root = g.transform; }
            var fr = root.Find("cornea_front");
            if (fr == null) { var g = new GameObject("cornea_front"); g.transform.SetParent(root, false); g.AddComponent<MeshFilter>(); g.AddComponent<MeshRenderer>(); fr = g.transform; }
            fr.gameObject.layer = scan.gameObject.layer; fr.GetComponent<MeshFilter>().sharedMesh = Build(a, hMax);
            br = fr.GetComponent<MeshRenderer>(); Undo.RecordObjects(new UnityEngine.Object[] { br, scan }, "cornea bn");
            br.sharedMaterial = scan.sharedMaterial; br.shadowCastingMode = scan.shadowCastingMode; br.rayTracingMode = scan.rayTracingMode; br.enabled = true;
            scan.enabled = false; SetStatics(a);
            msg = $"cornea BN: Rx {a.Rx:F3} Ry {a.Ry:F3} Q {a.Q:F3} mm out to r {hMax:F2} mm, material {(br.sharedMaterial != null ? br.sharedMaterial.name : "-")} ({a.source}); scan front hidden";
        }
        else
        {
            Undo.RecordObject(scan, "cornea scan"); scan.enabled = true;
            if (br != null) { scan.sharedMaterial = br.sharedMaterial; Undo.RecordObject(br, "cornea scan"); br.enabled = false; }   // keep pt_cornea's current material
            ResetStatics(); msg = "cornea SCAN (080187a6d4be) shown, BN cornea hidden";
        }
        if (refr) msg += "; refracted iris rebuilt: " + LashLightDemo.SetRefractIris(true);
        SceneView.RepaintAll(); return msg;
    }

    public static string Info()
    {
        var st = St(); var s = ScanFront(st); var b = BnRenderer(st);
        return $"scan front {(s != null && s.enabled ? "ON" : "off")}, BN front {(b != null && b.enabled ? "ON " + b.GetComponent<MeshFilter>().sharedMesh.name : "off")}, ForwardIris analytic {ForwardIris.AnalyticCornea} R {ForwardIris.FrontR:F3} Q {ForwardIris.FrontQ:F3}, scan loaded {(ShadowMatchJob.Scan != null)}";
    }

    const string Menu = "IrisStudy/Cornea/";
    static void Report(Func<string> f) { try { Debug.Log("BnCornea: " + f()); } catch (Exception e) { Debug.LogError("BnCornea: " + e.Message); } }
    [MenuItem(Menu + "BN (fitted from BN's glints)", false, 1)] static void MB() => Report(() => Set(true));
    [MenuItem(Menu + "BN (fitted from BN's glints)", true)] static bool MBv() { UnityEditor.Menu.SetChecked(Menu + "BN (fitted from BN's glints)", IsBn()); return true; }
    [MenuItem(Menu + "Scan (080187a6d4be)", false, 2)] static void MS() => Report(() => Set(false));
    [MenuItem(Menu + "Scan (080187a6d4be)", true)] static bool MSv() { UnityEditor.Menu.SetChecked(Menu + "Scan (080187a6d4be)", !IsBn()); return true; }
}
