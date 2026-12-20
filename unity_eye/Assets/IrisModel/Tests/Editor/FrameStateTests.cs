using NUnit.Framework;
using UnityEngine;

public class FrameStateTests
{
    static readonly EyeGeometry.Cam Cam = new EyeGeometry.Cam { fPx = 4400, distMm = 78 };

    static string Json(FrameStatesJob.In a) => JsonUtility.ToJson(a);

    [Test]
    public void GazeSignFromLimbus()
    {
        // synthetic frames: gaze +10 deg (toward +x = frame image LEFT), slip of the eye centre; the job recovers both
        var eye = EyeOptics.LeGrand(); var lN = new Vector3(-12, 0, -20.4f); var lT = new Vector3(13, 0, -20.4f);
        var gz = new Vector2(10, -3); var euv = new Vector2(760, 530);
        var c = EyeGeometry.ModelToFrame(eye.LimbusCentrePos(gz), Cam, euv);
        var gn = GlintOptics.GlintP1Sphere(lN, Cam, euv, gz, eye, out _).Value; var gt = GlintOptics.GlintP1Sphere(lT, Cam, euv, gz, eye, out _).Value;
        Assert.Less(c.x, euv.x);                                    // +gazeX: limbus centre at frame image left of the eye centre
        var a = new FrameStatesJob.In { cu = new[] { c.x }, cv = new[] { c.y }, nu = new[] { gn.x }, nv = new[] { gn.y }, tu = new[] { gt.x }, tv = new[] { gt.y },
                                        src_pupil = new[] { 0 }, fPx = Cam.fPx, distMm = Cam.distMm, ledN = new[] { lN.x, lN.y, lN.z }, ledT = new[] { lT.x, lT.y, lT.z } };
        var ctx = new JobContext { InputJson = Json(a) };
        var o = JsonUtility.FromJson<FrameStatesJob.Out>(JobRunner.RunToEnd(new FrameStatesJob(), ctx));
        Assert.AreEqual(10f, o.gazeX[0], 0.1f); Assert.AreEqual(-3f, o.gazeY[0], 0.1f);
        Assert.AreEqual(760f, o.eye_u[0], 0.5f); Assert.AreEqual(530f, o.eye_v[0], 0.5f);
    }

    [Test]
    public void LidSpecRoundtrip()
    {
        // a margin y = lidY0 - curv x^2 - tilt x on the Le Grand eye surface, projected (mirror) -> image parabola -> LidSpec
        var eye = EyeOptics.LeGrand(); var euv = new Vector2(726, 540);
        foreach (float tilt in new[] { -0.05f, 0f, 0.05f })
        {
            float y0 = 1.5f, curv = 0.02f;
            var us = new double[41]; var vs = new double[41];
            for (int k = 0; k < 41; k++)
            {
                float x = -5 + k * 0.25f, y = y0 - curv * x * x - tilt * x;
                float zz = -Mathf.Sqrt(Mathf.Max(0, 144.0004f - x * x - y * y));   // sclera + 0.02 (the curve lies on the sclera here)
                var r = new Ray(new Vector3(x, y, -100), Vector3.forward);
                var h = EyeGeometry.EyeSurfaceHitSpheres(r, Vector2.zero, eye.scleraR, eye.corneaR, eye.CorneaCentre, 0.02f).Value;
                var uv = EyeGeometry.ModelToFrame(h, Cam, euv); us[k] = uv.x; vs[k] = uv.y;
            }
            var p = Polyfit2(us, vs);
            var L = FrameStatesJob.LidSpecFromCurve((float)p[0], (float)p[1], (float)p[2], Cam, euv, Vector2.zero, eye, 250f, euv.x);
            Assert.AreEqual(y0, L.y0, 0.05f); Assert.AreEqual(curv, L.c, 0.1f * curv); Assert.AreEqual(tilt, L.t, 0.01f);
        }
    }

    [Test]
    public void NoLidGivesNaN()
    {
        var a = new FrameStatesJob.In { cu = new[] { 726f }, cv = new[] { 540f }, nu = new[] { -1e9f }, nv = new[] { -1e9f }, tu = new[] { -1e9f }, tv = new[] { -1e9f }, src_pupil = new[] { 0 } };
        var o = JsonUtility.FromJson<FrameStatesJob.Out>(JobRunner.RunToEnd(new FrameStatesJob(), new JobContext { InputJson = Json(a) }));
        Assert.IsTrue(float.IsNaN(o.lidY0[0]));
        Assert.AreEqual(0, o.n_glints[0]);
    }

    static double[] Polyfit2(double[] x, double[] y)
    {
        var M = new double[3, 3]; var r = new double[3];
        for (int k = 0; k < x.Length; k++) { double[] row = { x[k] * x[k], x[k], 1 }; for (int i = 0; i < 3; i++) { r[i] += row[i] * y[k]; for (int j = 0; j < 3; j++) M[i, j] += row[i] * row[j]; } }
        // Gaussian elimination
        for (int c = 0; c < 3; c++) for (int i = c + 1; i < 3; i++) { double f = M[i, c] / M[c, c]; for (int j = c; j < 3; j++) M[i, j] -= f * M[c, j]; r[i] -= f * r[c]; }
        var s = new double[3]; for (int i = 2; i >= 0; i--) { double v = r[i]; for (int j = i + 1; j < 3; j++) v -= M[i, j] * s[j]; s[i] = v / M[i, i]; }
        return s;
    }
}
