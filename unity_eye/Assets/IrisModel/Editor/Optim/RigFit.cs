// RigFit.cs -- the camera + LED fit from glints and limbus (Plan 2, Task 5), shared by FitRigJob and FrameStatesJob.
// Model (rig frame, mm): Le Grand eye (EyeOptics); virtual mirrored camera at distance D from the eye centre with
// fPx = R_limbus_px * (D - LimbusZ) / limbusR (the limbus radius fixes the scale at each D); LEDs on the eye cup's rim:
// L = (rho cos phi, rho sin phi, zRim), rho within [cup aperture, cup radius] (Valentin: the LEDs sit on the cup rim).
// Per frame: gaze (gx, gy) and the eye centre's frame pixel (eu, ev). Observations per frame: the limbus centre (or the
// pupil centre for CL: src "pupil"), and the nasal / temporal main glints when seen. Missing = NaN (sent as <= -1e8).
// Glints fix the LED directions; D is profiled (the glints may not identify it: then the profile is flat).
using System;
using System.Collections.Generic;
using UnityEngine;

public class RigFitData
{
    public int n;
    public float[] cu, cv;            // limbus (or pupil) centre, frame px
    public bool[] srcPupil;
    public float[] nu, nv, tu, tv;    // nasal / temporal glint (NaN = missing)
    public float Rlimb;               // limbus radius px (session)
}

public class RigFitResult
{
    public float D, fPx, cost, rmsPx, medianPx;
    public Vector3 ledN, ledT;
    public float[] gx, gy, eu, ev, resN, resT;
    public int iters;
    public double[] x;                 // the solution vector (warm start for the next D)
    public string[] rejected = new string[0];   // "frame:side" glints dropped as outliers
}

public static class RigFit
{
    public const float Missing = -1e8f;
    public static bool Has(float v) => !float.IsNaN(v) && v > Missing;

    public static Vector3 Led(double phi, double rho, float zRim) => new Vector3((float)(rho * Math.Cos(phi)), (float)(rho * Math.Sin(phi)), zRim);

    public static EyeGeometry.Cam CamFor(float D, float Rlimb, EyeOptics eye) =>
        new EyeGeometry.Cam { fPx = Rlimb * (D - eye.LimbusZ) / eye.limbusR, distMm = D };

    // per-frame residuals (px): centre (2), nasal glint (2), temporal glint (2); missing observations -> 0
    public static void FrameResid(RigFitData d, int i, double gx, double gy, double eu, double ev, Vector3 ledN, Vector3 ledT,
                                  EyeGeometry.Cam cam, EyeOptics eye, double[] r, int k, float glintMissPx = 30f)
    {
        var gz = new Vector2((float)gx, (float)gy); var euv = new Vector2((float)eu, (float)ev);
        var c3 = d.srcPupil[i] ? eye.PupilCentrePos(gz) : eye.LimbusCentrePos(gz);
        var c = EyeGeometry.ModelToFrame(c3, cam, euv);
        r[k] = c.x - d.cu[i]; r[k + 1] = c.y - d.cv[i];
        Glint(d.nu[i], d.nv[i], ledN, cam, euv, gz, eye, r, k + 2, glintMissPx);
        Glint(d.tu[i], d.tv[i], ledT, cam, euv, gz, eye, r, k + 4, glintMissPx);
    }

    static void Glint(float u, float v, Vector3 led, EyeGeometry.Cam cam, Vector2 euv, Vector2 gz, EyeOptics eye, double[] r, int k, float miss)
    {
        if (!Has(u)) { r[k] = r[k + 1] = 0; return; }
        var p = GlintOptics.GlintP1Sphere(led, cam, euv, gz, eye, out _);
        if (p == null) { r[k] = miss; r[k + 1] = miss; return; }
        r[k] = p.Value.x - u; r[k + 1] = p.Value.y - v;
    }

    // fit at a fixed D. x = [phiN, rhoN, phiT, rhoT, (gx, gy, eu, ev) per frame]
    // robust fit: soft-L1, then glints whose residual exceeds max(10 px, 5 x the median) are dropped (recorded in
    // RigFitResult.rejected) and the fit is repeated from there (a swapped / merged glint must not drag the LEDs)
    public static RigFitResult FitAtD(RigFitData d, float D, RigParams p, EyeOptics eye, double[] x0 = null, int maxIter = 60)
    {
        var r1 = FitAtD1(d, D, p, eye, x0, maxIter);
        float thr = Mathf.Max(10f, 5f * r1.medianPx);
        var d2 = new RigFitData { n = d.n, cu = d.cu, cv = d.cv, srcPupil = d.srcPupil, Rlimb = d.Rlimb,
                                  nu = (float[])d.nu.Clone(), nv = (float[])d.nv.Clone(), tu = (float[])d.tu.Clone(), tv = (float[])d.tv.Clone() };
        var rej = new List<string>();
        for (int i = 0; i < d.n; i++)
        {
            if (r1.resN[i] > thr) { d2.nu[i] = d2.nv[i] = float.NaN; rej.Add(i + ":nasal"); }
            if (r1.resT[i] > thr) { d2.tu[i] = d2.tv[i] = float.NaN; rej.Add(i + ":temporal"); }
        }
        if (rej.Count == 0) { r1.rejected = new string[0]; return r1; }
        var r2 = FitAtD1(d2, D, p, eye, r1.x, maxIter);
        // report residuals of ALL observed glints (the rejected ones too) under the final solution
        var cam = CamFor(D, d.Rlimb, eye); var rr = new double[6];
        for (int i = 0; i < d.n; i++)
        {
            FrameResid(d, i, r2.gx[i], r2.gy[i], r2.eu[i], r2.ev[i], r2.ledN, r2.ledT, cam, eye, rr, 0);
            r2.resN[i] = Has(d.nu[i]) ? (float)Math.Sqrt(rr[2] * rr[2] + rr[3] * rr[3]) : float.NaN;
            r2.resT[i] = Has(d.tu[i]) ? (float)Math.Sqrt(rr[4] * rr[4] + rr[5] * rr[5]) : float.NaN;
        }
        r2.rejected = rej.ToArray();
        return r2;
    }

    static RigFitResult FitAtD1(RigFitData d, float D, RigParams p, EyeOptics eye, double[] x0, int maxIter)
    {
        var cam = CamFor(D, d.Rlimb, eye);
        float zRim = p.cupFrontZ + 1.5f, rhoLo = p.cupAperture + 0.5f, rhoHi = p.cupRadius - 1f;
        int n = 4 + 4 * d.n;
        var x = new double[n]; var lo = new double[n]; var hi = new double[n]; var st = new double[n];
        if (x0 != null) Array.Copy(x0, x, n);
        else
        {
            x[0] = Math.PI; x[1] = 12; x[2] = 0; x[3] = 12;
            for (int i = 0; i < d.n; i++) { x[4 + 4 * i] = 0; x[5 + 4 * i] = 0; x[6 + 4 * i] = d.cu[i]; x[7 + 4 * i] = d.cv[i]; }
        }
        lo[0] = Math.PI / 2; hi[0] = 3 * Math.PI / 2; lo[2] = -Math.PI / 2; hi[2] = Math.PI / 2;   // nasal: -x side; temporal: +x side
        lo[1] = lo[3] = rhoLo; hi[1] = hi[3] = rhoHi;
        st[0] = st[2] = 1e-4; st[1] = st[3] = 1e-3;
        for (int i = 0; i < d.n; i++)
        {
            lo[4 + 4 * i] = -40; hi[4 + 4 * i] = 40; lo[5 + 4 * i] = -40; hi[5 + 4 * i] = 40;
            lo[6 + 4 * i] = d.cu[i] - 2000; hi[6 + 4 * i] = d.cu[i] + 2000; lo[7 + 4 * i] = d.cv[i] - 2000; hi[7 + 4 * i] = d.cv[i] + 2000;
            st[4 + 4 * i] = st[5 + 4 * i] = 1e-4; st[6 + 4 * i] = st[7 + 4 * i] = 1e-3;
        }
        // gauge: glints + limbus fix gaze only up to a common offset that trades against the LED directions (PCCR is
        // relative). Prior: the mean gaze over the fit frames is straight ahead (0, 0), as a stiff residual (1 deg = 20 px).
        Func<double[], double[]> res = xx =>
        {
            var r = new double[6 * d.n + 2];
            var lN = Led(xx[0], xx[1], zRim); var lT = Led(xx[2], xx[3], zRim);
            double mx = 0, my = 0; int ng = 0;
            for (int i = 0; i < d.n; i++)
            {
                FrameResid(d, i, xx[4 + 4 * i], xx[5 + 4 * i], xx[6 + 4 * i], xx[7 + 4 * i], lN, lT, cam, eye, r, 6 * i);
                if (Has(d.nu[i]) && Has(d.tu[i])) { mx += xx[4 + 4 * i]; my += xx[5 + 4 * i]; ng++; }   // gaze fixed by glints only
            }
            if (ng > 0) { r[6 * d.n] = 20 * mx / ng; r[6 * d.n + 1] = 20 * my / ng; }
            return r;
        };
        // block-sparse Jacobian: the 4 globals touch every residual; a frame's 4 unknowns touch only its 6 residuals
        Func<double[], double[], double[,]> jac = (xx, r0) =>
        {
            int m = r0.Length; var J = new double[m, n];
            for (int j = 0; j < 4; j++)
            {
                var xp = (double[])xx.Clone(); double h = st[j]; xp[j] += h; if (xp[j] > hi[j]) { xp[j] = xx[j] - h; h = -h; }
                var rp = res(xp); for (int i = 0; i < m; i++) J[i, j] = (rp[i] - r0[i]) / h;
            }
            var lN = Led(xx[0], xx[1], zRim); var lT = Led(xx[2], xx[3], zRim); var rf = new double[6];
            for (int i = 0; i < d.n; i++)
                for (int q = 0; q < 4; q++)
                {
                    int j = 4 + 4 * i + q; var xp = (double[])xx.Clone(); double h = st[j]; xp[j] += h;
                    FrameResid(d, i, xp[4 + 4 * i], xp[5 + 4 * i], xp[6 + 4 * i], xp[7 + 4 * i], lN, lT, cam, eye, rf, 0);
                    for (int k = 0; k < 6; k++) J[6 * i + k, j] = (rf[k] - r0[6 * i + k]) / h;
                    // the gauge rows (mean gaze over frames with both glints)
                    if (q < 2 && Has(d.nu[i]) && Has(d.tu[i])) { int ng = 0; for (int t = 0; t < d.n; t++) if (Has(d.nu[t]) && Has(d.tu[t])) ng++; J[6 * d.n + q, j] = 20.0 / ng; }
                }
            return J;
        };
        var sol = Lm.Solve(res, x, lo, hi, 3.0, maxIter, st, jac);
        var R = new RigFitResult { D = D, fPx = cam.fPx, cost = (float)sol.cost, iters = sol.iters,
                                   ledN = Led(sol.x[0], sol.x[1], zRim), ledT = Led(sol.x[2], sol.x[3], zRim),
                                   gx = new float[d.n], gy = new float[d.n], eu = new float[d.n], ev = new float[d.n],
                                   resN = new float[d.n], resT = new float[d.n] };
        var rr = res(sol.x); var all = new List<float>();
        for (int i = 0; i < d.n; i++)
        {
            R.gx[i] = (float)sol.x[4 + 4 * i]; R.gy[i] = (float)sol.x[5 + 4 * i]; R.eu[i] = (float)sol.x[6 + 4 * i]; R.ev[i] = (float)sol.x[7 + 4 * i];
            R.resN[i] = Has(d.nu[i]) ? (float)Math.Sqrt(rr[6 * i + 2] * rr[6 * i + 2] + rr[6 * i + 3] * rr[6 * i + 3]) : float.NaN;
            R.resT[i] = Has(d.tu[i]) ? (float)Math.Sqrt(rr[6 * i + 4] * rr[6 * i + 4] + rr[6 * i + 5] * rr[6 * i + 5]) : float.NaN;
            if (!float.IsNaN(R.resN[i])) all.Add(R.resN[i]);
            if (!float.IsNaN(R.resT[i])) all.Add(R.resT[i]);
        }
        all.Sort();
        double ss = 0; foreach (var v in all) ss += v * v;
        R.rmsPx = all.Count > 0 ? (float)Math.Sqrt(ss / all.Count) : float.NaN;
        R.medianPx = all.Count > 0 ? all[all.Count / 2] : float.NaN;
        R.x = sol.x;
        return R;
    }

    // per-frame pose with the globals fixed (FrameStatesJob): 4 unknowns
    public static (float gx, float gy, float eu, float ev, float rms) Pose(RigFitData d, int i, Vector3 ledN, Vector3 ledT, EyeGeometry.Cam cam, EyeOptics eye,
                                                                         float gx0 = 0, float gy0 = 0)
    {
        var x0 = new double[] { gx0, gy0, d.cu[i], d.cv[i] };
        var lo = new double[] { -40, -40, d.cu[i] - 2000, d.cv[i] - 2000 }; var hi = new double[] { 40, 40, d.cu[i] + 2000, d.cv[i] + 2000 };
        Func<double[], double[]> res = xx => { var r = new double[6]; FrameResid(d, i, xx[0], xx[1], xx[2], xx[3], ledN, ledT, cam, eye, r, 0); return r; };
        var s = Lm.Solve(res, x0, lo, hi, 3.0, 40, new[] { 1e-4, 1e-4, 1e-3, 1e-3 });
        var rr = res(s.x); double ss = 0; foreach (var v in rr) ss += v * v;
        return ((float)s.x[0], (float)s.x[1], (float)s.x[2], (float)s.x[3], (float)Math.Sqrt(ss / 6));
    }
}


