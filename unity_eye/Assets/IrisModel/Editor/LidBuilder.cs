// LidBuilder.cs -- the parameterized upper eyelid (Plan 1, Task 4). Head-fixed (not a child of the Eye).
// A spherical shell around the eye centre, inner radius r0 = cornea apex + lidGap (so the eye can turn under it
// at any gaze without poking through), lidThick thick, covering everything above the MARGIN CURVE
//     y = lidY0 - lidCurv * x^2 - lidTilt * x        (mm, scene/virtual-camera frame, x = image right)
// on the front half of the shell (z <= 0), closed along the margin by the LIP face (normals down).
// The margin is sampled at nMargin >= 400 points; the shell is built column-wise from the margin up to z = 0,
// so its lower boundary is exactly the margin curve (no stair-stepping, no holes).
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

public static class LidBuilder
{
    public const int nMargin = 480;
    public static int nUp = 160;     // rows from the margin up to z = 0 (SaveScene uses fewer: a lighter mesh asset)

    public static float MarginY(RigParams p, float x) => p.lidY0 - p.lidCurv * x * x - p.lidTilt * x;

    public static GameObject Build(RigParams p, Transform root, float apexR, Material mat)
    {
        float r0 = apexR + p.lidGap, r1 = r0 + p.lidThick;
        var lid = new GameObject("Lid");
        lid.transform.SetParent(root, false);
        Part("LidInner", Shell(p, r0, true), mat, lid.transform);
        Part("LidOuter", Shell(p, r1, false), mat, lid.transform);
        Part("LidLip", Lip(p, r0, r1), mat, lid.transform);
        return lid;
    }

    static void Part(string name, Mesh m, Material mat, Transform parent)
    {
        var g = new GameObject(name);
        g.transform.SetParent(parent, false);
        g.AddComponent<MeshFilter>().sharedMesh = m;
        var r = g.AddComponent<MeshRenderer>();
        r.sharedMaterial = mat;
        r.shadowCastingMode = ShadowCastingMode.TwoSided;
    }

    // shell of radius r over the region above the margin, front half (z <= 0). inward: normals toward the eye.
    static Mesh Shell(RigParams p, float r, bool inward)
    {
        var V = new List<Vector3>(); var T = new List<int>();
        int W = nUp + 1;
        int cols = 0;
        var colIndex = new List<int>();
        for (int i = 0; i <= nMargin; i++)
        {
            float x = -r + 2f * r * i / nMargin;
            float rho = Mathf.Sqrt(Mathf.Max(r * r - x * x, 0f));
            if (rho < 1e-3f) { colIndex.Add(-1); continue; }
            float ym = MarginY(p, x);
            if (ym >= rho) { colIndex.Add(-1); continue; }             // margin above the shell here: nothing
            float phi0 = Mathf.Asin(Mathf.Clamp(ym / rho, -1f, 1f));   // angle in the y-z circle, from -z toward +y
            colIndex.Add(V.Count);
            for (int j = 0; j <= nUp; j++)
            {
                float phi = Mathf.Lerp(phi0, Mathf.PI / 2f, (float)j / nUp);
                V.Add(new Vector3(x, rho * Mathf.Sin(phi), -rho * Mathf.Cos(phi)));
            }
            cols++;
        }
        for (int i = 0; i < nMargin; i++)
        {
            int a0 = colIndex[i], b0 = colIndex[i + 1];
            if (a0 < 0 || b0 < 0) continue;
            for (int j = 0; j < nUp; j++)
            {
                int a = a0 + j, b = b0 + j, c = a0 + j + 1, d = b0 + j + 1;
                T.AddRange(new[] { a, c, b, b, c, d });
            }
        }
        var m = MakeMesh(V, T);
        // orient: inner shell normals toward the centre, outer away
        Orient(m, v => inward ? -v : v);
        return m;
    }

    static Mesh Lip(RigParams p, float r0, float r1)
    {
        var V = new List<Vector3>(); var T = new List<int>();
        int prev = -1;
        for (int i = 0; i <= nMargin; i++)
        {
            float x = -r1 + 2f * r1 * i / nMargin;
            float ym = MarginY(p, x);
            float z0sq = r0 * r0 - x * x - ym * ym, z1sq = r1 * r1 - x * x - ym * ym;
            if (z1sq <= 0f) { prev = -1; continue; }
            // inner edge: on the inner shell if the margin is inside it, else on the eye's axis plane (z=0)
            var inner = new Vector3(x, ym, z0sq > 0f ? -Mathf.Sqrt(z0sq) : 0f);
            var outer = new Vector3(x, ym, -Mathf.Sqrt(z1sq));
            int k = V.Count;
            V.Add(inner); V.Add(outer);
            if (prev >= 0) T.AddRange(new[] { prev, prev + 1, k, prev + 1, k + 1, k });
            prev = k;
        }
        var m = MakeMesh(V, T);
        Orient(m, v => Vector3.down);
        return m;
    }

    static Mesh MakeMesh(List<Vector3> V, List<int> T)
    {
        var m = new Mesh { indexFormat = IndexFormat.UInt32 };
        m.SetVertices(V);
        m.SetTriangles(T, 0);
        m.RecalculateNormals();
        m.RecalculateBounds();
        return m;
    }

    // flip the winding if the majority of normals disagree with want(vertex)
    static void Orient(Mesh m, System.Func<Vector3, Vector3> want)
    {
        var v = m.vertices; var n = m.normals;
        float s = 0f;
        for (int i = 0; i < v.Length; i++) s += Vector3.Dot(n[i], want(v[i]).normalized);
        if (s >= 0f) return;
        var t = m.triangles;
        for (int i = 0; i < t.Length; i += 3) { int x = t[i + 1]; t[i + 1] = t[i + 2]; t[i + 2] = x; }
        m.triangles = t;
        m.RecalculateNormals();
    }
}
