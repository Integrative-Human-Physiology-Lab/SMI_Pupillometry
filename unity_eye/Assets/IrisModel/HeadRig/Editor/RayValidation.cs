// RayValidation.cs -- headless check of the SAME ray code the photon trace and camera rays use (ForwardIris.ToIris,
// ForwardIris.Refract/Fresnel, ScanEye.Hit on the scan cornea mesh colliders), on the default real eye
// (Meta scan 080187a6d4be_014): entrance pupil (on/off axis), first Purkinje images (glints), Fresnel transmission.
// Run CPU-only:  Unity.exe -batchmode -nographics -projectPath <proj> -executeMethod RayValidation.Run -quit -logFile <log>
// Writes D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/validation/ray_validation.json (Python makes the table + figure).
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

public static class RayValidation
{
    const float Apex = 13.85f;
    static string F(float v) => v.ToString("0.#####", CultureInfo.InvariantCulture);
    public static void Run()
    {
        string obj = ShadowMatchJob.DefaultScanEye, outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/validation"; Directory.CreateDirectory(outDir);
        float pupilDepth = 3.894f, rp = 3.269f;   // scan's real pupil: margin front-surface depth behind the apex, radius (scan_eye_build numbers.json)
        var eyeGo = new GameObject("ValEye"); var eye = eyeGo.transform;
        var e = new ForwardIris.Eye { eye = eye, apex = Apex, irisZ = Apex - pupilDepth, irisRmm = 6.12f };
        e.scan = ScanEye.Build(eye, obj, "apex", true, Apex, null, null, e); Physics.SyncTransforms();
        var sb = new StringBuilder("{");
        sb.Append($"\"nC\":{F(e.nC)},\"nA\":{F(e.nA)},\"nTear\":{F(e.nTear)},\"pupilDepth\":{F(pupilDepth)},\"rp\":{F(rp)},");
        // pupil-plane radius reached by an air ray (o, d)
        float R(Vector3 o, Vector3 d) => ForwardIris.ToIris(e, o, d, out var p, out _, out _, out _) ? new Vector2(p.x, p.y).magnitude : float.NaN;
        // --- 1a distant on-axis camera (parallel rays): marginal ray height h with r(h) = rp
        float Bis(System.Func<float, float> f, float lo, float hi) { for (int i = 0; i < 60; i++) { float m = 0.5f * (lo + hi); if (f(m) < rp) lo = m; else hi = m; } return 0.5f * (lo + hi); }
        float hInf = Bis(h => R(new Vector3(h, 0, -Apex - 60f), Vector3.forward), 0f, 6f);
        sb.Append($"\"entrance_inf_h\":{F(hInf)},");
        // --- 1b finite on-axis cameras: edge angle alpha(L); tan(alpha) = hE / (L + zE) -> solve with two L
        var edge = new List<string>();
        foreach (float L in new[] { 40f, 86f, 200f, 1000f })
        {
            var C = new Vector3(0, 0, -Apex - L);
            float x = Bis(xx => R(C, new Vector3(xx, 0, L).normalized), 0f, 7f);   // ray from C through (x, 0, -Apex) on the apex plane
            edge.Add($"[{F(L)},{F(x / L)}]");
        }
        sb.Append($"\"entrance_finite\":[{string.Join(",", edge)}],");
        // --- 1d configurations: {scan mesh, analytic Pentacam conic + BackDepth} x {paraxial-ish rp 0.3, real rp}: distant-camera magnification
        // and finite-camera edge angles (for the entrance pupil depth), to separate code vs surfaces vs aperture effects
        var cfg = new List<string>(); var scanSave = e.scan;
        foreach (bool useScan in new[] { true, false })
            foreach (float rr in new[] { 0.3f, rp })
            {
                e.scan = useScan ? scanSave : null;
                float B2(System.Func<float, float> f, float lo, float hi) { for (int i = 0; i < 60; i++) { float m = 0.5f * (lo + hi); if (f(m) < rr) lo = m; else hi = m; } return 0.5f * (lo + hi); }
                float hI = B2(h => R(new Vector3(h, 0, -Apex - 60f), Vector3.forward), 0f, 7f);
                var ed = new List<string>();
                foreach (float L in new[] { 30f, 60f, 120f, 240f }) { var Cc = new Vector3(0, 0, -Apex - L); float x = B2(xx => R(Cc, new Vector3(xx, 0, L).normalized), 0f, 7f); ed.Add($"[{F(L)},{F(x / L)}]"); }
                cfg.Add($"{{\"surfaces\":\"{(useScan ? "scan_mesh" : "analytic_pentacam")}\",\"rp\":{F(rr)},\"h_inf\":{F(hI)},\"edges\":[{string.Join(",", ed)}]}}");
            }
        e.scan = scanSave;
        sb.Append($"\"configs\":[{string.Join(",", cfg)}],");
        // --- 1c off-axis (horizontal, about y): apparent ellipse ratio (tangential / sagittal extent) for a distant camera
        var off = new List<string>();
        foreach (float th in new[] { 0f, 10f, 20f, 30f, 40f })
        {
            float a = th * Mathf.Deg2Rad; var d = new Vector3(Mathf.Sin(a), 0, Mathf.Cos(a)); var e1 = new Vector3(Mathf.Cos(a), 0, -Mathf.Sin(a)); var e2 = Vector3.up;
            var basePt = new Vector3(0, 0, -Apex + 3.0f) - d * 60f;   // aimed at a point near the pupil plane
            System.Func<float, float, float> f = (u, v) => R(basePt + e1 * u + e2 * v, d);
            // centre along u: midpoint of the inside interval (iterate)
            float uc = 0; for (int it = 0; it < 3; it++) { float up = uc, um = uc; for (int i = 0; i < 60; i++) { } float lo = uc, hi = uc + 8f; for (int i = 0; i < 50; i++) { float m = 0.5f * (lo + hi); if (f(m, 0) < rp) lo = m; else hi = m; } up = lo; lo = uc; hi = uc - 8f; for (int i = 0; i < 50; i++) { float m = 0.5f * (lo + hi); if (f(m, 0) < rp) lo = m; else hi = m; } um = lo; uc = 0.5f * (up + um); if (it == 2) { float wv; { float lo2 = 0, hi2 = 8f; for (int i = 0; i < 50; i++) { float m = 0.5f * (lo2 + hi2); if (f(uc, m) < rp) lo2 = m; else hi2 = m; } wv = 2 * lo2; } off.Add($"[{F(th)},{F(up - um)},{F(wv)},{F(uc)}]"); } }
        }
        sb.Append($"\"offaxis\":[{string.Join(",", off)}],");
        // --- 2 glints: point on the front surface where LED -> cornea -> camera (mirror) ; scan mesh and an apex sphere
        var cam = new Vector3(0, 0, -86f);
        var leds = new (string, Vector3)[] { ("nasal", new Vector3(-19.00262f, 0.4269424f, -31.1234f)), ("temporal", new Vector3(26.29478f, -5.806759f, -20.57677f)) };
        float R0 = PlayerPrefs.GetFloat("x", 0) > 0 ? 0 : 7.404f;   // fitted apex radius of the scan front
        var gl = new List<string>();
        foreach (var (nm, Lp) in leds)
        {
            foreach (int mode in new[] { 0, 1 })   // 0 = scan mesh (ScanEye.Hit), 1 = analytic sphere R0
            {
                float bestErr = float.MaxValue; Vector3 bestP = Vector3.zero; float cx = 0, cy = 0, span = 6f;
                for (int lvl = 0; lvl < 6; lvl++)
                {
                    float c0x = cx, c0y = cy;
                    for (int i = -10; i <= 10; i++) for (int j = -10; j <= 10; j++)
                    {
                        float x = c0x + span * i / 10f, y = c0y + span * j / 10f; var tgt = new Vector3(x, y, -Apex); var d = (tgt - cam).normalized;
                        Vector3 P, n;
                        if (mode == 0) { if (!ScanEye.Hit(e, e.scan.front, 0, cam, d, out float t, out n)) continue; P = cam + d * t; }
                        else { var cc = new Vector3(0, 0, -Apex + R0); var oc = cam - cc; float b = Vector3.Dot(oc, d), c = oc.sqrMagnitude - R0 * R0, disc = b * b - c; if (disc < 0) continue; float t = -b - Mathf.Sqrt(disc); P = cam + d * t; n = (P - cc).normalized; }
                        if (Vector3.Dot(n, d) > 0) n = -n;
                        var rfl = d - 2 * Vector3.Dot(d, n) * n; float err = Vector3.Angle(rfl, (Lp - P).normalized);
                        if (err < bestErr) { bestErr = err; bestP = P; cx = x; cy = y; }
                    }
                    span *= 0.25f;
                }
                gl.Add($"{{\"led\":\"{nm}\",\"surface\":\"{(mode == 0 ? "scan_mesh" : "sphere_R0")}\",\"x\":{F(bestP.x)},\"y\":{F(bestP.y)},\"z\":{F(bestP.z)},\"err_deg\":{F(bestErr)}}}");
            }
        }
        sb.Append($"\"glints\":[{string.Join(",", gl)}],\"R0\":{F(R0)},");
        // --- 3 Fresnel: the code's transmission vs angle (air -> cornea, air -> tear)
        var fr = new List<string>();
        for (int k = 0; k <= 17; k++) { float th = 5f * k, c = Mathf.Cos(th * Mathf.Deg2Rad); fr.Add($"[{F(th)},{F(1 - ForwardIris.Fresnel(c, 1f, e.nC))},{F(1 - ForwardIris.Fresnel(c, 1f, e.nTear))}]"); }
        sb.Append($"\"fresnel_T\":[{string.Join(",", fr)}]}}");
        File.WriteAllText(Path.Combine(outDir, "ray_validation.json"), sb.ToString());
        Object.DestroyImmediate(eyeGo);
        Debug.Log("RayValidation: written " + Path.Combine(outDir, "ray_validation.json"));
    }
}
