// LidMargin.cs -- the upper lid MARGIN as a real edge + the TEAR MENISCUS along it (Valentin: "this is what we want the
// most": the space between the lid and the eye and the internal shadow it creates).
// Contact line: for each horizontal position x on the eye (Eye frame, mm), walking up the globe/cornea surface, the
// first point whose outward normal meets Gawain's draped lid within 1 mm = where the lid rests on the tear film.
// Margin: an extruded block along that line; cross-section in the plane (n = globe normal outward, u = up along the
// surface): from the contact point it extends radially out by `thick` (posterior mucocutaneous junction on the globe
// -> anterior lash line), its lower face is the margin surface, the anterior-lower corner rounded with radius `round`,
// height `blockH` into the lid tissue. Opaque skin (occluder for light and camera).
// Meniscus: a concave water strip (IOR 1.336) filling the corner between the globe and the margin's lower face:
// legs of length `menH` along the margin face and down the globe, free surface a circular arc of radius `menR`
// (centre in the air, so the surface sags into the corner). Refracts + reflects (glossy water); in the forward trace
// it refracts photons and camera rays (layer LayerWater).
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class LidMargin
{
    public const int LayerWater = 14;
    public static List<(Vector3 P, Vector3 n, Vector3 u)> LastCols = new List<(Vector3 P, Vector3 n, Vector3 u)>();   // contact line (Eye frame) of the last Build
    public class Params { public float thick = 1.75f, round = 0.3f, menH = 0.25f, menR = 0.32f, blockH = 1.5f, tiltDeg = 0f; public float corneaR = 7.8f, corneaQ = -0.25f, apex = 13.85f, globeR = 12f; }

    // globe/cornea surface point with Eye-frame (x, y) in front (-z), and its outward normal
    static bool Surface(Params p, float x, float y, out Vector3 P, out Vector3 n)
    {
        P = n = Vector3.zero; float r2 = x * x + y * y; if (r2 >= p.globeR * p.globeR) return false;
        float zs = -Mathf.Sqrt(p.globeR * p.globeR - r2); var Ps = new Vector3(x, y, zs); var ns = Ps.normalized;
        float h = Mathf.Sqrt(r2), q1 = 1 + p.corneaQ, disc = p.corneaR * p.corneaR - q1 * h * h;
        if (disc > 0 && h < 6.0f)
        {
            float s = (p.corneaR - Mathf.Sqrt(disc)) / q1, zc = -p.apex + s;
            if (zc < zs) { P = new Vector3(x, y, zc); n = new Vector3(2 * x, 2 * y, 2 * q1 * s - 2 * p.corneaR).normalized; return true; }
        }
        P = Ps; n = ns; return true;
    }

    public static (GameObject margin, GameObject meniscus, int columns) Build(Params p, Transform eye, Collider head, Material skin, Transform parent)
    {
        var cols = new List<(Vector3 P, Vector3 n, Vector3 u)>();
        for (float x = -13.5f; x <= 13.5f; x += 0.25f)
        {
            for (float y = -2f; y <= 11f; y += 0.04f)
            {
                if (!Surface(p, x, y, out var P, out var n)) break;
                var wP = eye.TransformPoint(P + n * 0.01f); var wn = eye.TransformDirection(n);
                if (head.Raycast(new Ray(wP, wn), out _, 1.0f))
                {
                    Surface(p, x, y + 0.04f, out var P2, out _);
                    var u = Vector3.ProjectOnPlane(P2 - P, n).normalized;                 // up along the surface
                    cols.Add((P, n, u)); break;
                }
            }
        }
        if (cols.Count < 4) { Debug.LogWarning("LidMargin: contact line not found"); return (null, null, cols.Count); }
        // smooth the contact line a little (raycast quantisation)
        for (int it = 0; it < 2; it++) for (int i = 1; i < cols.Count - 1; i++)
            { var cc = cols[i]; cc.P = (cols[i - 1].P + 2 * cc.P + cols[i + 1].P) / 4; cols[i] = cc; }

        LastCols = new List<(Vector3 P, Vector3 n, Vector3 u)>(cols);
        // margin profile in (n, u) coordinates: A (contact, posterior lower) -> rounded anterior-lower corner -> top
        var prof = new List<Vector2> { new Vector2(0, 0) };
        int nr = 6; float t = p.thick, rr = Mathf.Clamp(p.round, 0.01f, t * 0.9f);
        prof.Add(new Vector2(t - rr, 0));
        for (int k = 1; k < nr; k++) { float a = -Mathf.PI / 2 + k * (Mathf.PI / 2) / nr; prof.Add(new Vector2(t - rr + rr * Mathf.Cos(a), rr + rr * Mathf.Sin(a))); }
        prof.Add(new Vector2(t, rr));
        // tilt (2026-12-21): the lower face rises toward the front by tiltDeg (front edge tucked back/up toward the eye, so
        // the camera sees a thin edge instead of the face); the top of the block stays put
        float tt = Mathf.Tan(p.tiltDeg * Mathf.Deg2Rad); for (int i = 1; i < prof.Count; i++) prof[i] = new Vector2(prof[i].x, prof[i].y + prof[i].x * tt);
        float top = Mathf.Max(p.blockH, t * tt + rr + 0.3f); prof.Add(new Vector2(t, top)); prof.Add(new Vector2(0, top));
        var margin = Extrude("LidMargin", cols, prof, eye, parent, skin, true);
        // meniscus: A'' = (menH, 0) on the margin face, A' = (0, -menH) down the globe; concave arc radius menR
        float h = p.menH, rm = Mathf.Max(p.menR, h / Mathf.Sqrt(2) + 1e-3f), c = (h + Mathf.Sqrt(2 * rm * rm - h * h)) / 2;
        var C = new Vector2(c, -c); var mp = new List<Vector2> { new Vector2(0, 0), new Vector2(h, 0) };
        float a0 = Mathf.Atan2(0 - C.y, h - C.x), a1 = Mathf.Atan2(-h - C.y, 0 - C.x);
        if (a1 > a0) a1 -= 2 * Mathf.PI;                                                     // short way, through the corner side
        for (int k = 1; k < 10; k++) { float a = Mathf.Lerp(a0, a1, k / 10f); mp.Add(C + rm * new Vector2(Mathf.Cos(a), Mathf.Sin(a))); }
        mp.Add(new Vector2(0, -h));
        var water = new Material(Shader.Find("HDRP/Lit")) { name = "TearMeniscus" };
        water.SetColor("_BaseColor", new Color(1, 1, 1, 0)); water.SetFloat("_Smoothness", 0.98f);
        HDMaterial.SetSurfaceType(water, true); water.SetFloat("_RefractionModel", 3f); water.SetFloat("_Ior", 1.336f); water.SetFloat("_DoubleSidedEnable", 1f);
        HDMaterial.ValidateMaterial(water);
        var men = Extrude("TearMeniscus", cols, mp, eye, parent, water, false);
        men.layer = LayerWater; men.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;
        return (margin, men, cols.Count);
    }

    // extrude a closed profile (n, u coordinates at each contact point) along the contact line; mesh in the parent frame
    static GameObject Extrude(string name, List<(Vector3 P, Vector3 n, Vector3 u)> cols, List<Vector2> prof, Transform eye, Transform parent, Material m, bool collider)
    {
        var V = new List<Vector3>(); var T = new List<int>(); int np = prof.Count;
        foreach (var c in cols) foreach (var q in prof) V.Add(parent.InverseTransformPoint(eye.TransformPoint(c.P + c.n * q.x + c.u * q.y)));
        for (int i = 0; i < cols.Count - 1; i++) for (int k = 0; k < np; k++)
            {
                int a = i * np + k, b = i * np + (k + 1) % np, a2 = a + np, b2 = b + np;
                T.AddRange(new[] { a, a2, b, b, a2, b2 });
            }
        // end caps (fan)
        for (int k = 1; k < np - 1; k++) { T.AddRange(new[] { 0, k + 1, k }); int o = (cols.Count - 1) * np; T.AddRange(new[] { o, o + k, o + k + 1 }); }
        var mesh = new Mesh { indexFormat = IndexFormat.UInt32, name = name }; mesh.SetVertices(V); mesh.SetTriangles(T, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
        var go = new GameObject(name); go.transform.SetParent(parent, false);
        go.AddComponent<MeshFilter>().sharedMesh = mesh; var r = go.AddComponent<MeshRenderer>(); r.sharedMaterial = m;
        m.SetFloat("_DoubleSidedEnable", 1f); HDMaterial.ValidateMaterial(m);
        // colliders are single-sided: duplicate the triangles reversed so rays from either side hit
        var mc = new Mesh { indexFormat = IndexFormat.UInt32 }; mc.SetVertices(V); var T2 = new List<int>(T); for (int i = 0; i < T.Count; i += 3) T2.AddRange(new[] { T[i], T[i + 2], T[i + 1] }); mc.SetTriangles(T2, 0); mc.RecalculateBounds();
        go.AddComponent<MeshCollider>().sharedMesh = mc;
        return go;
    }
}
