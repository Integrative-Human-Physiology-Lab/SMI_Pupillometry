// CrossSectionJob.cs -- job "cross_section": set up SMI_Head_Rig for a target frame exactly as ShadowMatchJob does
// (camera fit, lid fit, lashes, lid margin, LEDs on the glint rays, geometric eye with the Le Grand cornea), then
// slice every mesh with vertical planes x = const (Eye frame, mm; sagittal through the pupil centre and offsets) and
// trace LED photons (refracted) and camera lines of sight that reach the iris in those planes. Writes JSON for plotting.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;

public class CrossSectionJob : IIrisJob
{
    [Serializable] class In { public string matchJson = "{}"; public float[] offsetsMm = { 0f, -2f }; public string outFile = ""; public int photons = 400000; }
    public string Kind => "cross_section";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson);
        var mj = JsonUtility.FromJson<ShadowMatchJob.In>(a.matchJson); mj.variants = ""; mj.depth = false;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var eye = st.eye;
        var e = ShadowMatchJob.MakeEyePublic(mj, st);
        var inv = CultureInfo.InvariantCulture; var sb = new StringBuilder("{");
        sb.Append($"\"pupilC\":[{e.pupilC.x.ToString(inv)},{e.pupilC.y.ToString(inv)}],\"pupilR\":{e.pupilR.ToString(inv)},\"irisZ\":{e.irisZ.ToString(inv)},\"irisR\":{e.irisRmm.ToString(inv)},");
        sb.Append($"\"cornea\":{{\"R\":{e.R.ToString(inv)},\"Q\":{e.Q.ToString(inv)},\"apex\":{e.apex.ToString(inv)},\"R2\":{e.R2.ToString(inv)},\"thick\":{e.thick.ToString(inv)}}},");
        sb.Append($"\"margin\":{{\"thick\":{mj.marginThick.ToString(inv)},\"round\":{mj.marginRound.ToString(inv)},\"on\":{(mj.marginOn ? "true" : "false")}}},\"sections\":[");
        // meshes in the Eye frame
        var meshes = new List<(string name, Vector3[] v, int[] t)>();
        void AddMesh(string name, Transform tr, Mesh m) { if (m == null) return; meshes.Add((name, m.vertices.Select(v => eye.InverseTransformPoint(tr.TransformPoint(v))).ToArray(), m.triangles)); }
        var headCol = st.head.GetComponent<MeshCollider>(); AddMesh("head", st.head.transform, headCol != null ? headCol.sharedMesh : null);
        AddMesh("lashes", st.lashes.transform, st.lashes.sharedMesh);
        if (ShadowMatchJob.MarginGo != null) AddMesh("margin", ShadowMatchJob.MarginGo.transform, ShadowMatchJob.MarginGo.GetComponent<MeshFilter>().sharedMesh);
        foreach (var mf in eye.GetComponentsInChildren<MeshFilter>(true))
        {
            if (!mf.gameObject.activeInHierarchy) continue;
            var rn = mf.GetComponent<MeshRenderer>(); if (rn != null && !rn.enabled) continue;
            string n = mf.name.Contains("Sclera") ? "sclera" : mf.name.Contains("Cornea") ? "cornea_front" : mf.name.Contains("Iris") ? "iris" : mf.name.Contains("Pupil") ? "pupil" : null;
            if (n != null) AddMesh(n, mf.transform, mf.sharedMesh);
        }
        var gog = st.transform.Find("Goggles");
        if (gog != null) foreach (var rr in gog.GetComponentsInChildren<MeshRenderer>()) if (rr.enabled && rr.GetComponent<MeshFilter>() != null) AddMesh("goggle", rr.transform, rr.GetComponent<MeshFilter>().sharedMesh);
        var ledsEye = ShadowMatchJob.LastLeds.Select(l => eye.InverseTransformPoint(st.transform.TransformPoint(l.Item2))).ToArray();
        // camera
        var cam = st.virtualCam; var camEye = eye.InverseTransformPoint(cam.transform.position);
        bool first = true;
        foreach (var off in a.offsetsMm)
        {
            float x0 = e.pupilC.x + off;
            if (!first) sb.Append(","); first = false;
            sb.Append($"{{\"x\":{x0.ToString(inv)},\"offset\":{off.ToString(inv)},\"segments\":{{");
            bool fm = true;
            foreach (var m in meshes)
            {
                var segs = new List<string>();
                for (int i = 0; i < m.t.Length; i += 3)
                {
                    var p = new[] { m.v[m.t[i]], m.v[m.t[i + 1]], m.v[m.t[i + 2]] }; var pts = new List<Vector2>();
                    for (int k = 0; k < 3; k++)
                    {
                        var A = p[k]; var B = p[(k + 1) % 3]; float da = A.x - x0, db = B.x - x0;
                        if (da * db < 0) { float t = da / (da - db); var X = A + (B - A) * t; pts.Add(new Vector2(X.z, X.y)); }
                    }
                    if (pts.Count == 2 && Mathf.Abs(pts[0].y) < 25 && pts[0].x > -40 && pts[0].x < 5) segs.Add($"[{pts[0].x.ToString("F3", inv)},{pts[0].y.ToString("F3", inv)},{pts[1].x.ToString("F3", inv)},{pts[1].y.ToString("F3", inv)}]");
                }
                if (!fm) sb.Append(","); fm = false; sb.Append($"\"{m.name}\":[{string.Join(",", segs)}]");
            }
            sb.Append("},\"photons\":[");
            // photons that reach the iris near this plane: S -> Q (cornea front) -> posterior -> iris; blocked ones flagged
            var rng = new System.Random(3); var ph = new List<string>(); int found = 0;
            for (int k = 0; k < a.photons && found < 400; k++)
            {
                int li = k % ledsEye.Length; var L = ledsEye[li];
                float rh = 5.6f * Mathf.Sqrt((float)rng.NextDouble()), ah = (float)(rng.NextDouble() * 2 * Math.PI);
                float qx = rh * Mathf.Cos(ah), qy = rh * Mathf.Sin(ah); if (Mathf.Abs(qx - x0) > 1.2f) continue;
                float s = (e.R - Mathf.Sqrt(Mathf.Max(0, e.R * e.R - (1 + e.Q) * rh * rh))) / (1 + e.Q); var Q = new Vector3(qx, qy, -e.apex + s);
                var d = (Q - L).normalized;
                if (!ForwardIris.ToIris(e, L, d, out var pI, out var T, out _, out var tA)) continue;
                if (Mathf.Abs(pI.x - x0) > 0.12f || pI.y < e.pupilC.y) continue;          // upper iris, in the plane
                float occ = ForwardIris.PathTo(eye.TransformPoint(L), eye.TransformPoint(L + d * tA), true, true, e.lashT, out bool water, out _);
                found++;
                ph.Add($"[{L.z.ToString("F3", inv)},{L.y.ToString("F3", inv)},{(L + d * tA).z.ToString("F3", inv)},{(L + d * tA).y.ToString("F3", inv)},{pI.z.ToString("F3", inv)},{pI.y.ToString("F3", inv)},{occ.ToString("F2", inv)},{li}]");
            }
            sb.Append(string.Join(",", ph)); sb.Append("],\"camera\":[");
            // camera lines of sight in the plane through the cornea to the upper iris
            var cs = new List<string>(); var rt = new RenderTexture(720, 540, 24); cam.targetTexture = rt;
            for (int y = 0; y < 540; y += 2) for (int xx = 0; xx < 720; xx += 2)
                {
                    var ray = cam.ScreenPointToRay(new Vector3(xx + 0.5f, y + 0.5f, 0)); var o = eye.InverseTransformPoint(ray.origin); var dd = eye.InverseTransformDirection(ray.direction).normalized;
                    if (!ForwardIris.ToIris(e, o, dd, out var pI, out _, out _, out var tA)) continue;
                    if (Mathf.Abs(pI.x - x0) > 0.06f || pI.y < e.pupilC.y) continue;
                    var pA = o + dd * tA; float occ = ForwardIris.PathTo(ray.origin, eye.TransformPoint(pA), true, true, e.lashT, out _, out _);
                    cs.Add($"[{pA.z.ToString("F3", inv)},{pA.y.ToString("F3", inv)},{pI.z.ToString("F3", inv)},{pI.y.ToString("F3", inv)},{occ.ToString("F2", inv)},{(pA - dd * 15f).z.ToString("F3", inv)},{(pA - dd * 15f).y.ToString("F3", inv)}]");
                }
            cam.targetTexture = null; rt.Release();
            sb.Append(string.Join(",", cs)); sb.Append("]}");
            yield return null;
        }
        sb.Append($"],\"leds\":[{string.Join(",", ledsEye.Select(l => $"[{l.x.ToString(inv)},{l.y.ToString(inv)},{l.z.ToString(inv)}]"))}],\"camera_pos\":[{camEye.x.ToString(inv)},{camEye.y.ToString(inv)},{camEye.z.ToString(inv)}]}}");
        File.WriteAllText(a.outFile, sb.ToString());
        ctx.Result("{\"file\":\"" + a.outFile.Replace("\\", "/") + "\"}");
    }
}
