// LidContactGlobals.cs -- sets the globals of LidContactShadow.hlsl, and FITS the lid contact line y_c(x) = c0 + c1 x + c2 x^2
// (eye-local mm) to the LidMarginStrip's vertices that touch the globe (posterior lip): per 0.5 mm bin of x, the vertex nearest the
// anterior corneal conic / the globe sphere. Refit when the lid pose changes (refitEveryFrame for live lid sliders).
using System.Collections.Generic;
using UnityEngine;

[ExecuteAlways]
public class LidContactGlobals : MonoBehaviour
{
    public Transform eye;                       // SMI_Head_Rig/Eye
    public MeshFilter lidMarginStrip;           // SMI_Head_Rig/LashLightDemo (BN f531)/LidMarginStrip
    public Light ledTemporal, ledNasal;         // the [refit] LEDs
    public float corneaR = 7.80f, corneaQ = -0.19f, apexZ = -13.85f, nEye = 1.3375f, globeR = 12.0f;
    public float softMm = 0.04f;                // lip rounding + source size
    public float ledExponent = 7.0f;            // cos^n with half power at 25 deg: n = ln 0.5 / ln cos 25 = 7.0
    public float fieldPolarMinDeg = 22f, fieldPolarMaxDeg = 70f, fieldWeight = 1.0f; public bool fieldUpperHalfOnly = false;   // band_physics' goggle-fixed dome
    public bool refitEveryFrame = false;
    public Vector3 contact;                     // c0, c1, c2 (read-only result)
    public float contactFitRmsMm;

    float DistToEyeSurface(Vector3 p)
    {
        Vector3 q = p - new Vector3(0, 0, apexZ); float F = q.sqrMagnitude + corneaQ * q.z * q.z - 2 * corneaR * q.z;
        Vector3 g = 2 * q + new Vector3(0, 0, 2 * corneaQ * q.z - 2 * corneaR); float dc = Mathf.Abs(F) / Mathf.Max(g.magnitude, 1e-6f);
        float ds = Mathf.Abs(p.magnitude - globeR); return Mathf.Min(dc, ds);
    }
    public void FitContact()
    {
        if (lidMarginStrip == null || eye == null || lidMarginStrip.sharedMesh == null) return;
        var V = lidMarginStrip.sharedMesh.vertices; var best = new Dictionary<int, (float d, Vector3 p)>();
        foreach (var v in V)
        {
            Vector3 p = eye.InverseTransformPoint(lidMarginStrip.transform.TransformPoint(v)); int bin = Mathf.RoundToInt(p.x / 0.5f); float d = DistToEyeSurface(p);
            if (!best.TryGetValue(bin, out var b) || d < b.d) best[bin] = (d, p);
        }
        // least squares y = c0 + c1 x + c2 x^2
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, t0 = 0, t1 = 0, t2 = 0;
        foreach (var b in best.Values) { double x = b.p.x, y = b.p.y; s0 += 1; s1 += x; s2 += x * x; s3 += x * x * x; s4 += x * x * x * x; t0 += y; t1 += x * y; t2 += x * x * y; }
        var A = new double[3, 3] { { s0, s1, s2 }, { s1, s2, s3 }, { s2, s3, s4 } }; var B = new double[] { t0, t1, t2 }; var c = Solve3(A, B);
        contact = new Vector3((float)c[0], (float)c[1], (float)c[2]);
        double r = 0; foreach (var b in best.Values) { double e = b.p.y - (c[0] + c[1] * b.p.x + c[2] * b.p.x * b.p.x); r += e * e; } contactFitRmsMm = (float)System.Math.Sqrt(r / System.Math.Max(1, best.Count));
    }
    static double[] Solve3(double[,] A, double[] b)
    {
        int n = 3; var M = new double[n, n + 1]; for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) M[i, j] = A[i, j]; M[i, n] = b[i]; }
        for (int i = 0; i < n; i++) { int p = i; for (int k = i + 1; k < n; k++) if (System.Math.Abs(M[k, i]) > System.Math.Abs(M[p, i])) p = k;
            for (int j = 0; j <= n; j++) { var t = M[i, j]; M[i, j] = M[p, j]; M[p, j] = t; }
            for (int k = i + 1; k < n; k++) { double f = M[k, i] / M[i, i]; for (int j = i; j <= n; j++) M[k, j] -= f * M[i, j]; } }
        var x = new double[n]; for (int i = n - 1; i >= 0; i--) { double s = M[i, n]; for (int j = i + 1; j < n; j++) s -= M[i, j] * x[j]; x[i] = s / M[i, i]; } return x;
    }
    void OnEnable() { FitContact(); }
    void Update()
    {
        if (eye == null) return; if (refitEveryFrame) FitContact();
        Shader.SetGlobalMatrix("_IS_EyeWorldToLocal", eye.worldToLocalMatrix);
        Shader.SetGlobalVector("_IS_LidContact", new Vector4(contact.x, contact.y, contact.z, softMm));
        Shader.SetGlobalVector("_IS_CorneaRQ", new Vector4(corneaR, corneaQ, apexZ, nEye));
        void Led(string p, Light L)
        {
            if (L == null || !L.isActiveAndEnabled) { Shader.SetGlobalVector(p, Vector4.zero); return; }
            Vector3 pos = eye.InverseTransformPoint(L.transform.position); Vector3 ax = eye.InverseTransformDirection(L.transform.forward).normalized;
            Shader.SetGlobalVector(p, new Vector4(pos.x, pos.y, pos.z, L.intensity)); Shader.SetGlobalVector(p + "_axis", new Vector4(ax.x, ax.y, ax.z, ledExponent));
        }
        Led("_IS_LedT", ledTemporal); Led("_IS_LedN", ledNasal);
        Shader.SetGlobalVector("_IS_Field", new Vector4(fieldPolarMinDeg, fieldPolarMaxDeg, fieldWeight, fieldUpperHalfOnly ? 1 : 0));
    }
}
