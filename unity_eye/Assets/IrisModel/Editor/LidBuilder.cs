// LidBuilder.cs -- the parameterized upper eyelid (Plan 1, Task 4; resting on the eye since 2026-12-20).
// Head-fixed (not a child of the Eye), but built for the CURRENT gaze: the lid rests on the eye like a real lid on
// the tear film. Its inner surface follows the eye surface (the eye mesh as rendered: sclera, or the cornea where
// the cornea is under it, after the gaze rotation) at the tear-film gap lidGap; the outer surface is lidThick
// further out along the same directions. It covers everything above the MARGIN CURVE
//     y = lidY0 - lidCurv * x^2 - lidTilt * x        (mm, scene/virtual-camera frame, x = image right)
// on the front half (up to z = 0), and is closed along the margin by the LIP face (normals down), whose inner edge
// touches the eye. The margin is sampled at nMargin >= 400 points; each column runs from the margin point up to
// z = 0, so the lower boundary is exactly the margin curve.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

public static class LidBuilder
{
    public const int nMargin = 480;
    public static int nUp = 160;     // rows from the margin up to z = 0 (SaveScene uses fewer: a lighter mesh asset)

    // margin polylines of the last built lid (scene frame, every sample), for info.json
    public static List<Vector3> LastMarginInner = new List<Vector3>(), LastMarginOuter = new List<Vector3>();

    public static float MarginY(RigParams p, float x) => p.lidY0 - p.lidCurv * x * x - p.lidTilt * x;

    public static GameObject Build(RigParams p, Transform root, MeshRenderer eye, Material mat)
    {
        var surf = new EyeSurface(eye);
        var lid = new GameObject("Lid");
        lid.transform.SetParent(root, false);
        float gIn = p.lidGap, gOut = p.lidGap + p.lidThick;
        var inner = Column(p, surf, gIn, out var mIn);
        var outer = Column(p, surf, gOut, out var mOut, true);
        var innerMesh = Shell(inner, true);
        PushOut(innerMesh, surf, 0.5f * p.lidGap);
        Part("LidInner", innerMesh, mat, lid.transform);
        Part("LidOuter", Shell(outer, false), mat, lid.transform);
        Part("LidLip", Lip(mIn, mOut), mat, lid.transform);
        LastMarginInner.Clear(); LastMarginOuter.Clear();
        for (int i = 0; i <= nMargin; i++)
        {
            if (mIn[i].HasValue) LastMarginInner.Add(mIn[i].Value);
            if (mOut[i].HasValue) LastMarginOuter.Add(mOut[i].Value);
        }
        return lid;
    }

    // point with the given (x, y) on the surface "eye + offset" (front side, z < 0); null if (x, y) is off it
    public static Vector3? OnSurface(EyeSurface s, float x, float y, float offset)
    {
        float r = s.MeanRadius + offset;
        Vector3 q = Vector3.zero;
        for (int it = 0; it < 12; it++)
        {
            float zz = r * r - x * x - y * y;
            if (zz <= 0f) return null;
            q = new Vector3(x, y, -Mathf.Sqrt(zz));
            float re = s.RadiusCone(q.normalized);
            if (float.IsNaN(re)) return null;
            float rn = re + offset;
            if (Mathf.Abs(rn - r) < 1e-6f) { r = rn; break; }
            r = rn;
        }
        float z2 = r * r - x * x - y * y;
        return z2 > 0f ? new Vector3(x, y, -Mathf.Sqrt(z2)) : (Vector3?)null;
    }

    // columns: for each margin sample, the margin point on "eye + offset" and the points up to z = 0
    static List<Vector3>[] Column(RigParams p, EyeSurface s, float offset, out Vector3?[] margin, bool smooth = false)
    {
        float xr = s.MaxRadius + offset;
        var cols = new List<Vector3>[nMargin + 1];
        margin = new Vector3?[nMargin + 1];
        for (int i = 0; i <= nMargin; i++)
        {
            float x = -xr + 2f * xr * i / nMargin;
            var m = OnSurface(s, x, MarginY(p, x), offset);
            margin[i] = m;
            if (!m.HasValue) continue;                       // margin off the eye at this x: no column
            var mh = m.Value.normalized;
            var top = new Vector3(mh.x, Mathf.Sqrt(Mathf.Max(0f, 1f - mh.x * mh.x)), 0f).normalized;
            if (top.y <= mh.y) continue;                     // margin above the top of the eye here
            var col = new List<Vector3> { m.Value };
            for (int j = 1; j <= nUp; j++)
            {
                var d = Vector3.Slerp(mh, top, (float)j / nUp).normalized;
                float re = s.RadiusCone(d);
                if (float.IsNaN(re)) re = s.MeanRadius;
                if (smooth)
                {
                    // outer surface: smooth (3 deg cone mean), so it does not inherit the eye mesh's facets, but
                    // never closer than half the lid thickness to the inner surface
                    float rs = s.RadiusMean(d, 3f);
                    if (!float.IsNaN(rs)) re = Mathf.Max(rs, re - 0.5f * p.lidThick);
                }
                col.Add(d * (re + offset));
            }
            cols[i] = col;
        }
        return cols;
    }

    // no inner-lid triangle may come closer to the eye than minGap at its centre (flat triangles over concave
    // creases): push its vertices out radially by the deficit (exact raycast), a few passes
    static void PushOut(Mesh m, EyeSurface s, float minGap)
    {
        var v = m.vertices; var t = m.triangles;
        for (int pass = 0; pass < 3; pass++)
        {
            int moved = 0;
            for (int i = 0; i < t.Length; i += 3)
            {
                var c = (v[t[i]] + v[t[i + 1]] + v[t[i + 2]]) / 3f;
                float re = s.Radius(c.normalized);
                if (float.IsNaN(re)) continue;
                float def = re + minGap - c.magnitude;
                if (def <= 0f) continue;
                for (int k = 0; k < 3; k++) { var q = v[t[i + k]]; v[t[i + k]] = q.normalized * (q.magnitude + def); }
                moved++;
            }
            if (moved == 0) break;
        }
        m.vertices = v;
        m.RecalculateNormals();
        m.RecalculateBounds();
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

    static Mesh Shell(List<Vector3>[] cols, bool inward)
    {
        var V = new List<Vector3>(); var T = new List<int>();
        var start = new int[cols.Length];
        for (int i = 0; i < cols.Length; i++)
        {
            start[i] = -1;
            if (cols[i] == null) continue;
            start[i] = V.Count;
            V.AddRange(cols[i]);
        }
        for (int i = 0; i + 1 < cols.Length; i++)
        {
            int a0 = start[i], b0 = start[i + 1];
            if (a0 < 0 || b0 < 0) continue;
            for (int j = 0; j < nUp; j++)
            {
                int a = a0 + j, b = b0 + j, c = a0 + j + 1, d = b0 + j + 1;
                T.AddRange(new[] { a, c, b, b, c, d });
            }
        }
        var m = MakeMesh(V, T);
        Orient(m, v => inward ? -v : v);   // inner shell normals toward the eye, outer away
        return m;
    }

    static Mesh Lip(Vector3?[] mIn, Vector3?[] mOut)
    {
        var V = new List<Vector3>(); var T = new List<int>();
        int prev = -1;
        for (int i = 0; i < mIn.Length; i++)
        {
            if (!mIn[i].HasValue || !mOut[i].HasValue) { prev = -1; continue; }
            int k = V.Count;
            V.Add(mIn[i].Value); V.Add(mOut[i].Value);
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

// the eye surface as rendered (eye mesh triangles in the scene frame, after scale and gaze rotation):
// Radius(dir) = distance from the eye centre to the outermost surface along dir (ray / triangle intersection)
public class EyeSurface
{
    readonly Vector3[] A, B, C, Cd;
    readonly float[] CosCut;
    public readonly float MeanRadius, MaxRadius;

    public EyeSurface(MeshRenderer eye)
    {
        var mesh = eye.GetComponent<MeshFilter>().sharedMesh;
        var M = eye.transform.localToWorldMatrix;    // the rig root sits at the origin with no rotation
        var v = mesh.vertices; var t = mesh.triangles;
        int n = t.Length / 3;
        A = new Vector3[n]; B = new Vector3[n]; C = new Vector3[n]; Cd = new Vector3[n]; CosCut = new float[n];
        float sum = 0f, max = 0f;
        for (int i = 0; i < n; i++)
        {
            A[i] = M.MultiplyPoint3x4(v[t[3 * i]]); B[i] = M.MultiplyPoint3x4(v[t[3 * i + 1]]); C[i] = M.MultiplyPoint3x4(v[t[3 * i + 2]]);
            var c = ((A[i] + B[i] + C[i]) / 3f).normalized;
            Cd[i] = c;
            float ang = Mathf.Max(Vector3.Angle(c, A[i]), Mathf.Max(Vector3.Angle(c, B[i]), Vector3.Angle(c, C[i])));
            CosCut[i] = Mathf.Cos((ang + 0.5f) * Mathf.Deg2Rad);
            sum += A[i].magnitude;
            max = Mathf.Max(max, Mathf.Max(A[i].magnitude, Mathf.Max(B[i].magnitude, C[i].magnitude)));
        }
        MeanRadius = sum / n; MaxRadius = max;
        BuildGrid();
    }

    // direction grid (2 deg lat/lon cells): each cell lists the triangles whose angular extent can reach it, so a ray
    // tests a handful of triangles instead of all of them
    const float CellDeg = 2f;
    int nLat, nLon;
    int[][] cells;

    void BuildGrid()
    {
        nLat = Mathf.CeilToInt(180f / CellDeg); nLon = Mathf.CeilToInt(360f / CellDeg);
        var lists = new List<int>[nLat * nLon];
        float cellRad = CellDeg * 0.75f * Mathf.Deg2Rad;     // > half the cell diagonal
        var cutW = new float[Cd.Length];                       // triangle cone (CosCut) widened by the cell radius
        for (int i = 0; i < Cd.Length; i++) cutW[i] = Mathf.Cos(Mathf.Acos(Mathf.Clamp(CosCut[i], -1f, 1f)) + cellRad);
        for (int a = 0; a < nLat; a++)
            for (int b = 0; b < nLon; b++)
            {
                var c = CellCentre(a, b);
                for (int i = 0; i < Cd.Length; i++)
                {
                    if (Vector3.Dot(c, Cd[i]) >= cutW[i]) (lists[a * nLon + b] ??= new List<int>()).Add(i);
                }
            }
        cells = new int[lists.Length][];
        for (int k = 0; k < lists.Length; k++) cells[k] = lists[k]?.ToArray() ?? new int[0];
    }

    Vector3 CellCentre(int a, int b)
    {
        float lat = (-90f + (a + 0.5f) * CellDeg) * Mathf.Deg2Rad, lon = (-180f + (b + 0.5f) * CellDeg) * Mathf.Deg2Rad;
        return new Vector3(Mathf.Cos(lat) * Mathf.Sin(lon), Mathf.Sin(lat), Mathf.Cos(lat) * Mathf.Cos(lon));
    }

    int CellOf(Vector3 d)
    {
        float lat = Mathf.Asin(Mathf.Clamp(d.y, -1f, 1f)) * Mathf.Rad2Deg, lon = Mathf.Atan2(d.x, d.z) * Mathf.Rad2Deg;
        int a = Mathf.Clamp((int)((lat + 90f) / CellDeg), 0, nLat - 1), b = Mathf.Clamp((int)((lon + 180f) / CellDeg), 0, nLon - 1);
        return a * nLon + b;
    }

    // outermost eye radius within a small cone around d (centre + 8 directions at coneDeg): building the lid on this
    // keeps its flat triangles from dipping into the eye at concave creases (cornea/sclera junction)
    public float coneDeg = 0.35f;
    public float RadiusCone(Vector3 d)
    {
        float best = Radius(d);
        var u = Vector3.Cross(d, Mathf.Abs(d.y) < 0.9f ? Vector3.up : Vector3.right).normalized;
        var w = Vector3.Cross(d, u);
        float a = coneDeg * Mathf.Deg2Rad;
        for (int k = 0; k < 8; k++)
        {
            float ph = k * Mathf.PI / 4f;
            var dd = (d + Mathf.Tan(a) * (Mathf.Cos(ph) * u + Mathf.Sin(ph) * w)).normalized;
            float r = Radius(dd);
            if (!float.IsNaN(r) && (float.IsNaN(best) || r > best)) best = r;
        }
        return best;
    }

    // mean eye radius over a cone (centre + 2 rings of 8 directions): a smooth version of the faceted mesh surface
    public float RadiusMean(Vector3 d, float deg)
    {
        float sum = 0f; int n = 0;
        var u = Vector3.Cross(d, Mathf.Abs(d.y) < 0.9f ? Vector3.up : Vector3.right).normalized;
        var w = Vector3.Cross(d, u);
        for (int ring = 0; ring <= 2; ring++)
            for (int k = 0; k < (ring == 0 ? 1 : 8); k++)
            {
                float a = deg * ring / 2f * Mathf.Deg2Rad, ph = k * Mathf.PI / 4f + ring * 0.39f;
                var dd = (d + Mathf.Tan(a) * (Mathf.Cos(ph) * u + Mathf.Sin(ph) * w)).normalized;
                float r = Radius(dd);
                if (!float.IsNaN(r)) { sum += r; n++; }
            }
        return n > 0 ? sum / n : float.NaN;
    }

    public float Radius(Vector3 d)
    {
        float best = float.NaN;
        foreach (int i in cells[CellOf(d)])
        {
            if (Vector3.Dot(d, Cd[i]) < CosCut[i]) continue;
            // Moller-Trumbore, ray origin at the eye centre
            Vector3 e1 = B[i] - A[i], e2 = C[i] - A[i], h = Vector3.Cross(d, e2);
            float a = Vector3.Dot(e1, h);
            if (Mathf.Abs(a) < 1e-9f) continue;
            float f = 1f / a;
            Vector3 s = -A[i];
            float u = f * Vector3.Dot(s, h);
            if (u < -1e-6f || u > 1f + 1e-6f) continue;
            Vector3 q = Vector3.Cross(s, e1);
            float w = f * Vector3.Dot(d, q);
            if (w < -1e-6f || u + w > 1f + 1e-6f) continue;
            float tt = f * Vector3.Dot(e2, q);
            if (tt > 0f && (float.IsNaN(best) || tt > best)) best = tt;
        }
        return best;
    }
}
