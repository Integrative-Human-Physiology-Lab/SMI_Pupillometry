using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

public class OptimTests
{
    [Test]
    public void LmFitsRosenbrock()
    {
        var s = Lm.Solve(x => new[] { 10 * (x[1] - x[0] * x[0]), 1 - x[0] }, new double[] { -1.2, 1 }, new double[] { -5, -5 }, new double[] { 5, 5 }, 0, 500);
        Assert.AreEqual(1.0, s.x[0], 1e-4); Assert.AreEqual(1.0, s.x[1], 1e-4);
    }

    [Test]
    public void SoftL1DownweightsOutlier()
    {
        // fit a constant to 20 points at 1.0 and one at 100: least squares -> ~5.7, soft-L1 -> close to 1
        var y = new List<double>(); for (int i = 0; i < 20; i++) y.Add(1.0); y.Add(100.0);
        System.Func<double[], double[]> r = x => y.ConvertAll(v => x[0] - v).ToArray();
        var ls = Lm.Solve(r, new double[] { 0 }, new double[] { -1e3 }, new double[] { 1e3 }, 0, 200);
        var rb = Lm.Solve(r, new double[] { 0 }, new double[] { -1e3 }, new double[] { 1e3 }, 1.0, 200);
        Assert.Greater(ls.x[0], 5.0);
        Assert.Less(System.Math.Abs(rb.x[0] - 1.0), 0.5);
    }
}

public class GlintOpticsTests
{
    static readonly EyeGeometry.Cam Cam = new EyeGeometry.Cam { fPx = 4400, distMm = 78 };
    static readonly Vector2 Euv = new Vector2(726, 540);

    [Test]
    public void P1OnAxisAtApex()
    {
        var eye = EyeOptics.LeGrand();
        var uv = GlintOptics.GlintP1Sphere(new Vector3(0, 0, -60), Cam, Euv, Vector2.zero, eye, out var P);
        Assert.IsTrue(uv.HasValue);
        Assert.Less((uv.Value - Euv).magnitude, 0.1f);
        Assert.AreEqual(-eye.ApexZ, P.z, 1e-3);
    }

    [Test]
    public void P1ObeysReflectionAndSides()
    {
        var eye = EyeOptics.LeGrand();
        var L = new Vector3(-12, 0, -20.4f);                      // subject's right (nasal for the LEFT eye)
        var uv = GlintOptics.GlintP1Sphere(L, Cam, Euv, Vector2.zero, eye, out var P);
        Assert.IsTrue(uv.HasValue);
        Assert.Greater(uv.Value.x, Euv.x);                       // -x -> image RIGHT (mirrored frames): nasal glint right
        var n = (P - eye.CorneaCentrePos(Vector2.zero)).normalized;
        var toCam = (new Vector3(0, 0, -78) - P).normalized; var toLed = (L - P).normalized;
        Assert.AreEqual(Vector3.Dot(n, toCam), Vector3.Dot(n, toLed), 1e-3);
    }

    [Test]
    public void P1OccludedByOccluder()
    {
        var eye = EyeOptics.LeGrand();
        var L = new Vector3(-12, 0, -20.4f);
        var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
        try
        {
            box.transform.position = new Vector3(-8, 0, -18); box.transform.localScale = new Vector3(3, 3, 3);
            Physics.SyncTransforms();
            var occ = new List<Collider> { box.GetComponent<Collider>() };
            Assert.IsNull(GlintOptics.GlintP1(L, Cam, Euv, Vector2.zero, eye, occ));
            Assert.IsNotNull(GlintOptics.GlintP1(L, Cam, Euv, Vector2.zero, eye, new List<Collider>()));
        }
        finally { Object.DestroyImmediate(box); }
    }
}

public class RigFitTests
{
    static RigFitData Synthetic(Vector3 ledN, Vector3 ledT, float D, int n, float noise, int seed, out float[] gx, out float[] gy)
    {
        var eye = EyeOptics.LeGrand(); var rng = new System.Random(seed);
        float Rl = 392f; var cam = RigFit.CamFor(D, Rl, eye);
        var d = new RigFitData { n = n, Rlimb = Rl, cu = new float[n], cv = new float[n], nu = new float[n], nv = new float[n], tu = new float[n], tv = new float[n], srcPupil = new bool[n] };
        gx = new float[n]; gy = new float[n];
        float N() => (float)((rng.NextDouble() - 0.5) * 2 * noise);
        for (int i = 0; i < n; i++)
        {
            gx[i] = (float)(rng.NextDouble() * 30 - 15); gy[i] = (float)(rng.NextDouble() * 20 - 10);
        }
        float mx = 0, my = 0; for (int i = 0; i < n; i++) { mx += gx[i] / n; my += gy[i] / n; }
        for (int i = 0; i < n; i++)
        {
            gx[i] -= mx; gy[i] -= my;                              // the fit's gauge: mean gaze (frames with both glints) straight ahead
            var g = new Vector2(gx[i], gy[i]); var euv = new Vector2(700 + (float)rng.NextDouble() * 60, 520 + (float)rng.NextDouble() * 40);
            var c = EyeGeometry.ModelToFrame(eye.LimbusCentrePos(g), cam, euv); d.cu[i] = c.x + N(); d.cv[i] = c.y + N();
            var a = GlintOptics.GlintP1Sphere(ledN, cam, euv, g, eye, out _); var b = GlintOptics.GlintP1Sphere(ledT, cam, euv, g, eye, out _);
            d.nu[i] = a.HasValue ? a.Value.x + N() : float.NaN; d.nv[i] = a.HasValue ? a.Value.y + N() : float.NaN;
            d.tu[i] = b.HasValue ? b.Value.x + N() : float.NaN; d.tv[i] = b.HasValue ? b.Value.y + N() : float.NaN;
        }
        return d;
    }

    static float Dir(Vector3 a, Vector3 b) { var c = EyeOptics.LeGrand().CorneaCentrePos(Vector2.zero); return Vector3.Angle(a - c, b - c); }

    [Test]
    public void RecoversSyntheticRig()
    {
        var p = new RigParams(); float z = p.cupFrontZ + 1.5f;
        var ledN = RigFit.Led(Mathf.PI * 1.02f, 12.5, z); var ledT = RigFit.Led(-0.05, 15.0, z);
        var d = Synthetic(ledN, ledT, 70f, 30, 0.5f, 1, out _, out _);
        RigFitResult best = null; double[] warm = null;
        for (float D = 55; D <= 95; D += 5)
        {
            var r = RigFit.FitAtD(d, D, p, EyeOptics.LeGrand(), warm, 80); warm = r.x;
            if (best == null || r.cost < best.cost) best = r;
        }
        Debug.Log($"RecoversSyntheticRig: best D {best.D}, rms {best.rmsPx:F2} px, nasal err {Dir(best.ledN, ledN):F2} deg, temporal err {Dir(best.ledT, ledT):F2} deg");
        Assert.Less(Dir(best.ledN, ledN), 1f); Assert.Less(Dir(best.ledT, ledT), 1f);
        Assert.Less(Mathf.Abs(best.D - 70f), 10.01f);
    }

    [Test]
    public void RobustToSwappedGlints()
    {
        var p = new RigParams(); float z = p.cupFrontZ + 1.5f;
        var ledN = RigFit.Led(Mathf.PI * 1.02f, 12.5, z); var ledT = RigFit.Led(-0.05, 15.0, z);
        var d = Synthetic(ledN, ledT, 75f, 30, 0.5f, 2, out _, out _);
        int k = 7; (d.nu[k], d.tu[k]) = (d.tu[k], d.nu[k]); (d.nv[k], d.tv[k]) = (d.tv[k], d.nv[k]);
        var r = RigFit.FitAtD(d, 75f, p, EyeOptics.LeGrand(), null, 80);
        var d0 = Synthetic(ledN, ledT, 75f, 30, 0.5f, 2, out _, out _);
        var r0 = RigFit.FitAtD(d0, 75f, p, EyeOptics.LeGrand(), null, 80);
        Debug.Log($"RobustToSwappedGlints: clean fit err {Dir(r0.ledN, ledN):F2}/{Dir(r0.ledT, ledT):F2} deg rms {r0.rmsPx:F2} iters {r0.iters}; swapped err {Dir(r.ledN, ledN):F2}/{Dir(r.ledT, ledT):F2} rms {r.rmsPx:F2} iters {r.iters}");
        Assert.Less(Dir(r.ledN, ledN), 1.5f); Assert.Less(Dir(r.ledT, ledT), 1.5f);
        float worst = 0; int wi = -1;
        for (int i = 0; i < d.n; i++) { float e = Mathf.Max(r.resN[i], r.resT[i]); if (e > worst) { worst = e; wi = i; } }
        Assert.AreEqual(k, wi);
    }
}
