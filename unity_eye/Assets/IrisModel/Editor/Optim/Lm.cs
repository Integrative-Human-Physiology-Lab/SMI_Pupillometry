// Lm.cs -- Levenberg-Marquardt with box bounds (clamped steps), numeric Jacobian, robust soft-L1 loss via IRLS
// weights (Plan 2, Task 5). residuals(x) -> r; cost = sum rho(r_i^2), rho = soft-L1 with scale f:
// rho(s) = 2 f^2 (sqrt(1 + s/f^2) - 1). Small dense problems (<= a few hundred unknowns).
using System;

public static class Lm
{
    public static double SoftL1(double r2, double f) => 2 * f * f * (Math.Sqrt(1 + r2 / (f * f)) - 1);
    static double W(double r2, double f) => 1.0 / Math.Sqrt(1 + r2 / (f * f));      // IRLS weight = rho'(s)

    public static (double[] x, double cost, int iters) Solve(Func<double[], double[]> residuals, double[] x0, double[] lo, double[] hi,
                                                            double f_scale = 3.0, int maxIter = 200, double[] step = null,
                                                            Func<double[], double[], double[,]> jacobian = null)
    {
        int n = x0.Length; var x = (double[])x0.Clone();
        for (int i = 0; i < n; i++) x[i] = Math.Min(hi[i], Math.Max(lo[i], x[i]));
        var r = residuals(x); int m = r.Length;
        double Cost(double[] rr) { double s = 0; foreach (var v in rr) s += f_scale > 0 ? SoftL1(v * v, f_scale) : v * v; return s; }
        double cost = Cost(r), lambda = 1e-3; int it;
        for (it = 0; it < maxIter; it++)
        {
            // Jacobian (forward differences, or the caller's, e.g. block-sparse)
            var J = jacobian != null ? jacobian(x, r) : new double[m, n];
            for (int j = 0; j < n && jacobian == null; j++)
            {
                double h = step != null ? step[j] : 1e-6 * Math.Max(1, Math.Abs(x[j]));
                var xp = (double[])x.Clone(); xp[j] += h; if (xp[j] > hi[j]) { xp[j] = x[j] - h; h = -h; }
                var rp = residuals(xp);
                for (int i = 0; i < m; i++) J[i, j] = (rp[i] - r[i]) / h;
            }
            var w = new double[m];
            for (int i = 0; i < m; i++) w[i] = f_scale > 0 ? W(r[i] * r[i], f_scale) : 1.0;
            var A = new double[n, n]; var g = new double[n];
            for (int i = 0; i < m; i++)
                for (int a = 0; a < n; a++)
                {
                    if (J[i, a] == 0) continue;
                    g[a] += w[i] * J[i, a] * r[i];
                    for (int b = a; b < n; b++) A[a, b] += w[i] * J[i, a] * J[i, b];
                }
            for (int a = 0; a < n; a++) for (int b = 0; b < a; b++) A[a, b] = A[b, a];
            bool improved = false;
            for (int tries = 0; tries < 12; tries++)
            {
                var M = (double[,])A.Clone();
                for (int a = 0; a < n; a++) M[a, a] += lambda * Math.Max(A[a, a], 1e-12);
                var neg = new double[n]; for (int a = 0; a < n; a++) neg[a] = -g[a];
                var d = Chol(M, neg);
                if (d == null) { lambda *= 10; continue; }
                var xn = new double[n];
                for (int a = 0; a < n; a++) xn[a] = Math.Min(hi[a], Math.Max(lo[a], x[a] + d[a]));
                var rn = residuals(xn); double cn = Cost(rn);
                if (cn < cost)
                {
                    double rel = (cost - cn) / Math.Max(cost, 1e-30);
                    x = xn; r = rn; cost = cn; lambda = Math.Max(lambda / 3, 1e-9); improved = true;
                    if (rel < 1e-10) return (x, cost, it + 1);
                    break;
                }
                lambda *= 4;
            }
            if (!improved) break;
        }
        return (x, cost, it);
    }

    static double[] Chol(double[,] A, double[] b)
    {
        int n = b.Length; var L = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                double s = A[i, j]; for (int k = 0; k < j; k++) s -= L[i, k] * L[j, k];
                if (i == j) { if (s <= 0) return null; L[i, i] = Math.Sqrt(s); }
                else L[i, j] = s / L[j, j];
            }
        var y = new double[n];
        for (int i = 0; i < n; i++) { double s = b[i]; for (int k = 0; k < i; k++) s -= L[i, k] * y[k]; y[i] = s / L[i, i]; }
        var x = new double[n];
        for (int i = n - 1; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < n; k++) s -= L[k, i] * x[k]; x[i] = s / L[i, i]; }
        return x;
    }
}
