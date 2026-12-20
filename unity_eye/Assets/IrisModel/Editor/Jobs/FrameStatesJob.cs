// FrameStatesJob.cs -- job "frame_states" (Plan 2, Task 6; brought forward for movement tracking): per frame, the eye
// pose with the rig (camera + LEDs, fitted once per session/goggle set-up) held fixed: gaze (eye ROTATION) from the
// limbus (or pupil) centre + the glints, and the eye centre's frame pixel (eye_u, eye_v: goggle/head SLIP relative to
// the camera). The LEDs are fixed to the goggles, so the glints separate rotation from slip (PCCR); the pupil SHAPE is
// never used. Frames are solved in order, each warm-started from the previous one. Also, per frame, the LidSpec of
// the image lid curve (back-projected on the Le Grand two-sphere eye at that gaze) when lid coefficients are given.
// Input arrays (missing <= -1e8): cu, cv, src_pupil, nu, nv, tu, tv, [lid_a, lid_b, lid_c, Rr]; rig: fPx, distMm,
// ledN (x,y,z), ledT (x,y,z). Output arrays of the same length.
using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class FrameStatesJob : IIrisJob
{
    [Serializable] public class In
    {
        public float[] cu, cv, nu, nv, tu, tv, lid_a, lid_b, lid_c, Rr; public int[] src_pupil;
        public float fPx = 4400, distMm = 78, R_limbus_px = 392; public float[] ledN = { -12, 0, -20.4f }, ledT = { 12, 0, -20.4f };
        public float lid_half_span_px = 300;
    }
    [Serializable] public class Out
    {
        public float[] gazeX, gazeY, eye_u, eye_v, rms_px, lidY0, lidCurv, lidTilt, lid_rms_mm, pupilR_mm, pred_nu, pred_nv, pred_tu, pred_tv;
        public int[] n_glints;
        public EyeOptics eye;
    }
    public string Kind => "frame_states";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson);
        int n = a.cu.Length; var eye = EyeOptics.LeGrand();
        var d = new RigFitData { n = n, cu = a.cu, cv = a.cv, nu = a.nu, nv = a.nv, tu = a.tu, tv = a.tv, Rlimb = a.R_limbus_px, srcPupil = new bool[n] };
        for (int i = 0; i < n; i++) d.srcPupil[i] = a.src_pupil != null && i < a.src_pupil.Length && a.src_pupil[i] != 0;
        var cam = new EyeGeometry.Cam { fPx = a.fPx, distMm = a.distMm };
        var lN = new Vector3(a.ledN[0], a.ledN[1], a.ledN[2]); var lT = new Vector3(a.ledT[0], a.ledT[1], a.ledT[2]);
        var o = Alloc(n); o.eye = eye;
        float gx = 0, gy = 0;
        for (int i = 0; i < n; i++)
        {
            int ng = (RigFit.Has(a.nu[i]) ? 1 : 0) + (RigFit.Has(a.tu[i]) ? 1 : 0);
            o.n_glints[i] = ng;
            if (!RigFit.Has(a.cu[i]))
            {
                Nan(o, i);
            }
            else
            {
                var s = RigFit.Pose(d, i, lN, lT, cam, eye, gx, gy);
                o.gazeX[i] = s.gx; o.gazeY[i] = s.gy; o.eye_u[i] = s.eu; o.eye_v[i] = s.ev; o.rms_px[i] = s.rms;
                if (ng > 0) { gx = s.gx; gy = s.gy; }
                var gz = new Vector2(s.gx, s.gy); var euv = new Vector2(s.eu, s.ev);
                var pn = GlintOptics.GlintP1Sphere(lN, cam, euv, gz, eye, out _); var pt = GlintOptics.GlintP1Sphere(lT, cam, euv, gz, eye, out _);
                o.pred_nu[i] = pn?.x ?? float.NaN; o.pred_nv[i] = pn?.y ?? float.NaN; o.pred_tu[i] = pt?.x ?? float.NaN; o.pred_tv[i] = pt?.y ?? float.NaN;
                if (a.lid_a != null && i < a.lid_a.Length && RigFit.Has(a.lid_a[i]))
                {
                    var L = LidSpecFromCurve(a.lid_a[i], a.lid_b[i], a.lid_c[i], cam, euv, gz, eye, a.lid_half_span_px, a.cu[i]);
                    o.lidY0[i] = L.y0; o.lidCurv[i] = L.c; o.lidTilt[i] = L.t; o.lid_rms_mm[i] = L.rms;
                }
                else { o.lidY0[i] = o.lidCurv[i] = o.lidTilt[i] = o.lid_rms_mm[i] = float.NaN; }
                // true pupil radius: apparent radius / (px per mm at the apparent pupil) / the cornea's magnification (~1.13)
                if (a.Rr != null && i < a.Rr.Length && RigFit.Has(a.Rr[i]))
                    o.pupilR_mm[i] = a.Rr[i] / (cam.fPx / (cam.distMm - eye.IrisZ)) / 1.13f;
                else o.pupilR_mm[i] = float.NaN;
            }
            if (i % 50 == 49) { ctx.Progress((i + 1) / (float)n, $"frame_states: {i + 1}/{n}"); yield return null; }
        }
        ctx.Result(JsonUtility.ToJson(o));
    }

    // the image lid curve v = a u^2 + b u + c -> LidSpec (y = lidY0 - lidCurv x^2 - lidTilt x in model mm), as geometry.py
    public static (float y0, float c, float t, float rms) LidSpecFromCurve(float A, float B, float C, EyeGeometry.Cam cam, Vector2 euv, Vector2 gz,
                                                                         EyeOptics eye, float halfSpan, float centreU)
    {
        var xs = new List<float>(); var ys = new List<float>();
        for (int k = 0; k < 41; k++)
        {
            float u = centreU - halfSpan + 2 * halfSpan * k / 40f, v = A * u * u + B * u + C;
            var h = EyeGeometry.EyeSurfaceHitSpheres(EyeGeometry.FrameToRay(new Vector2(u, v), cam, euv), gz, eye.scleraR, eye.corneaR, eye.CorneaCentre, 0.02f);
            if (h.HasValue) { xs.Add(h.Value.x); ys.Add(h.Value.y); }
        }
        if (xs.Count < 5) return (float.NaN, float.NaN, float.NaN, float.NaN);
        // least squares y = p0 + p1 (-x^2) + p2 (-x)
        double[,] M = new double[3, 3]; double[] r = new double[3];
        for (int k = 0; k < xs.Count; k++)
        {
            double[] row = { 1, -xs[k] * xs[k], -xs[k] };
            for (int i = 0; i < 3; i++) { r[i] += row[i] * ys[k]; for (int j = 0; j < 3; j++) M[i, j] += row[i] * row[j]; }
        }
        var p = Solve3(M, r); double ss = 0;
        for (int k = 0; k < xs.Count; k++) { double e = p[0] - p[1] * xs[k] * xs[k] - p[2] * xs[k] - ys[k]; ss += e * e; }
        return ((float)p[0], (float)p[1], (float)p[2], (float)Math.Sqrt(ss / xs.Count));
    }

    static double[] Solve3(double[,] A, double[] b)
    {
        double det(double[,] m) => m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0]) + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]);
        double D = det(A); var x = new double[3];
        for (int c = 0; c < 3; c++) { var m = (double[,])A.Clone(); for (int r = 0; r < 3; r++) m[r, c] = b[r]; x[c] = det(m) / D; }
        return x;
    }

    static Out Alloc(int n)
    {
        float[] F() => new float[n];
        return new Out { gazeX = F(), gazeY = F(), eye_u = F(), eye_v = F(), rms_px = F(), lidY0 = F(), lidCurv = F(), lidTilt = F(), lid_rms_mm = F(),
                         pupilR_mm = F(), pred_nu = F(), pred_nv = F(), pred_tu = F(), pred_tv = F(), n_glints = new int[n] };
    }

    static void Nan(Out o, int i)
    {
        foreach (var arr in new[] { o.gazeX, o.gazeY, o.eye_u, o.eye_v, o.rms_px, o.lidY0, o.lidCurv, o.lidTilt, o.lid_rms_mm, o.pupilR_mm, o.pred_nu, o.pred_nv, o.pred_tu, o.pred_tv })
            arr[i] = float.NaN;
    }
}
