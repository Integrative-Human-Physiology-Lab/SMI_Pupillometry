// EyeGeometry.cs -- the eye/camera conventions of Plan 2, in one place (Python mirror: analysis/eyemodel/geometry.py).
// Model frame: eye centre at the origin, gaze 0 along -z toward the virtual camera at z = -distMm, y up, +x = the
// subject's LEFT. Our frames are mirrored (image left = the subject's left): with mirror, a model point projects to
// u = eyeU - f*x/(z + dist), v = eyeV - f*y/(z + dist), so +x lands at frame image LEFT. eyeUv = the eye centre's
// frame pixel. Gaze = Quaternion.Euler(gazeY, -gazeX, 0) on (0, 0, -1) (RigBuilder): +gazeX turns the cornea toward +x.
using System;
using System.Collections.Generic;
using UnityEngine;

public static class EyeGeometry
{
    [Serializable] public struct Cam { public float fPx, distMm; public int w, h; }

    public static Vector2 ModelToFrame(Vector3 p, Cam c, Vector2 eyeUv, bool mirror = true)
    {
        float zz = p.z + c.distMm, s = mirror ? -1f : 1f;
        return new Vector2(eyeUv.x + s * c.fPx * p.x / zz, eyeUv.y - c.fPx * p.y / zz);
    }

    public static Ray FrameToRay(Vector2 uv, Cam c, Vector2 eyeUv, bool mirror = true)
    {
        float s = mirror ? -1f : 1f;
        var d = new Vector3(s * (uv.x - eyeUv.x) / c.fPx, -(uv.y - eyeUv.y) / c.fPx, 1f).normalized;
        return new Ray(new Vector3(0, 0, -c.distMm), d);
    }

    public static Vector3 GazeDir(float gx, float gy) => Quaternion.Euler(gy, -gx, 0) * new Vector3(0, 0, -1);

    // the cornea vertices of the HDRP eye mesh (object xy radius < the iris radius, in front of the iris plane), in
    // world (rig) coordinates
    public static List<Vector3> CorneaVertices(MeshRenderer eye)
    {
        var mesh = eye.GetComponent<MeshFilter>().sharedMesh;
        var M = eye.transform.localToWorldMatrix;
        var outp = new List<Vector3>();
        foreach (var a in mesh.vertices)
            if (new Vector2(a.x, a.y).magnitude < RigBuilder.BuiltinIrisRadiusOS * 0.95f && a.z > -0.02f) outp.Add(M.MultiplyPoint3x4(a));
        return outp;
    }

    // least-squares sphere through points: |p|^2 = 2 c.p + k, R^2 = k + |c|^2
    public static (Vector3 centre, float R, float rms) FitSphere(List<Vector3> pts)
    {
        var A = new double[4, 4]; var b = new double[4];
        foreach (var p in pts)
        {
            double[] row = { 2 * p.x, 2 * p.y, 2 * p.z, 1 };
            double y = (double)p.x * p.x + (double)p.y * p.y + (double)p.z * p.z;
            for (int i = 0; i < 4; i++) { b[i] += row[i] * y; for (int j = 0; j < 4; j++) A[i, j] += row[i] * row[j]; }
        }
        var x = Solve(A, b);
        var c = new Vector3((float)x[0], (float)x[1], (float)x[2]);
        float R = (float)Math.Sqrt(x[3] + x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        double ss = 0; foreach (var p in pts) { double d = (p - c).magnitude - R; ss += d * d; }
        return (c, R, (float)Math.Sqrt(ss / Math.Max(1, pts.Count)));
    }

    // (distance of the cornea sphere's centre from the eye centre, along the gaze; radius)
    public static (float centreDist, float R) CorneaSphere(MeshRenderer eye)
    {
        var s = FitSphere(CorneaVertices(eye));
        return (s.centre.magnitude, s.R);
    }

    public static string InCup(RigParams p, Vector3 x) => GoggleBuilder.CheckInCup(p, x);

    // first (outermost) hit of a camera ray on the eye mesh collider, + gap along the surface normal; null if none
    public static Vector3? EyeSurfaceHit(Ray r, Collider eyeCol, float gap)
    {
        Physics.SyncTransforms();
        if (eyeCol.Raycast(r, out var h, 500f)) return h.point + gap * h.normal;
        return null;
    }

    // analytic two-sphere eye (sclera R at the origin U cornea sphere along the gaze), as geometry.py
    public static Vector3? EyeSurfaceHitSpheres(Ray r, Vector2 gaze, float scleraR, float corneaR, float corneaCentre, float gap)
    {
        float best = float.MaxValue;
        var cc = GazeDir(gaze.x, gaze.y) * corneaCentre;
        foreach (var (c, R) in new[] { (Vector3.zero, scleraR + gap), (cc, corneaR + gap) })
        {
            var oc = r.origin - c; float b = Vector3.Dot(r.direction, oc), disc = b * b - (oc.sqrMagnitude - R * R);
            if (disc < 0) continue;
            float t = -b - Mathf.Sqrt(disc);
            if (t > 0 && t < best) best = t;
        }
        return best < float.MaxValue ? r.origin + best * r.direction : (Vector3?)null;
    }

    static double[] Solve(double[,] A, double[] b)
    {
        int n = b.Length; var M = (double[,])A.Clone(); var y = (double[])b.Clone();
        for (int k = 0; k < n; k++)
        {
            int piv = k; for (int i = k + 1; i < n; i++) if (Math.Abs(M[i, k]) > Math.Abs(M[piv, k])) piv = i;
            for (int j = 0; j < n; j++) { var t = M[k, j]; M[k, j] = M[piv, j]; M[piv, j] = t; }
            { var t = y[k]; y[k] = y[piv]; y[piv] = t; }
            for (int i = k + 1; i < n; i++) { double f = M[i, k] / M[k, k]; for (int j = k; j < n; j++) M[i, j] -= f * M[k, j]; y[i] -= f * y[k]; }
        }
        var x = new double[n];
        for (int i = n - 1; i >= 0; i--) { double s = y[i]; for (int j = i + 1; j < n; j++) s -= M[i, j] * x[j]; x[i] = s / M[i, i]; }
        return x;
    }
}
