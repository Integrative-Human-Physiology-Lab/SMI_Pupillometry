// LidSpotsJob.cs -- job "lid_spots": geometry for the specular spots along the upper-lid margin (tear film / lid wiper).
// Sets the rig up for a target frame exactly like ShadowMatchJob (camera fit, lid fit, lid margin), then for every spot
// (picture px) takes the camera ray through it, finds the lid-margin contact-line point closest to that ray and writes:
// the point, the margin tangent t (along the lid), the globe normal n, the up-along-surface u, the view vector v
// (point -> virtual camera, i.e. the unfolded path through the hot mirror) and the ray miss distance, all in the Eye
// frame (mm). Plus: virtual camera position, LEDs, hot-mirror plane, goggle part bounds. A specular reflection off a
// surface that is a ruled strip along t (meniscus / wet margin) needs the half vector of v and the source direction l
// perpendicular to t:  l . t = - v . t  (solved in python: lid_spots_solve.py).
using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;

public class LidSpotsJob : IIrisJob
{
    [Serializable] class In { public string matchJson = "{}"; public float[] spotsXY = new float[0]; public string outFile = ""; public float picW = 1451, picH = 1080; }
    public string Kind => "lid_spots";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson);
        var mj = JsonUtility.FromJson<ShadowMatchJob.In>(a.matchJson); mj.variants = ""; mj.depth = false; mj.marginOn = true;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var eye = st.eye; var cam = st.virtualCam;
        var cols = LidMargin.LastCols; var inv = CultureInfo.InvariantCulture;
        string V3(Vector3 v) => $"[{v.x.ToString("F4", inv)},{v.y.ToString("F4", inv)},{v.z.ToString("F4", inv)}]";
        var camE = eye.InverseTransformPoint(cam.transform.position);
        var rt = new RenderTexture(mj.width, mj.height, 24); cam.targetTexture = rt;
        var sb = new StringBuilder("{\"spots\":[");
        for (int i = 0; i + 1 < a.spotsXY.Length; i += 2)
        {
            float px = a.spotsXY[i], py = a.spotsXY[i + 1];
            var sc = new Vector3((a.picW - 1 - px) * mj.width / a.picW, (a.picH - py) * mj.height / a.picH, 0);   // mirrored picture -> screen
            var ray = cam.ScreenPointToRay(sc); var o = eye.InverseTransformPoint(ray.origin); var d = eye.InverseTransformDirection(ray.direction).normalized;
            int best = -1; float bd = float.MaxValue;
            for (int k = 0; k < cols.Count; k++) { var q = cols[k].P - o; float dist = (q - d * Vector3.Dot(q, d)).magnitude; if (dist < bd) { bd = dist; best = k; } }
            if (best < 0) continue;
            var c = cols[best]; int k0 = Mathf.Max(0, best - 2), k1 = Mathf.Min(cols.Count - 1, best + 2);
            var t = (cols[k1].P - cols[k0].P).normalized; var v = (camE - c.P).normalized;
            if (i > 0) sb.Append(",");
            sb.Append($"{{\"px\":{px.ToString(inv)},\"py\":{py.ToString(inv)},\"P\":{V3(c.P)},\"t\":{V3(t)},\"n\":{V3(c.n)},\"u\":{V3(c.u)},\"v\":{V3(v)},\"miss\":{bd.ToString("F3", inv)}}}");
        }
        cam.targetTexture = null; rt.Release();
        sb.Append($"],\"camera\":{V3(camE)},\"leds\":[{string.Join(",", ShadowMatchJob.LastLeds.Select(l => V3(eye.InverseTransformPoint(st.transform.TransformPoint(l.Item2)))))}]");
        var gog = st.transform.Find("Goggles");
        if (gog != null)
        {
            var hm = gog.Find("HotMirror");
            if (hm != null) sb.Append($",\"hotMirror\":{{\"c\":{V3(eye.InverseTransformPoint(hm.position))},\"n\":{V3(eye.InverseTransformDirection(hm.forward))}}}");
            sb.Append(",\"goggle\":[");
            bool first = true;
            foreach (var mr in gog.GetComponentsInChildren<MeshRenderer>(true))
            {
                var bnd = mr.bounds; var mn = eye.InverseTransformPoint(bnd.min); var mx = eye.InverseTransformPoint(bnd.max);
                sb.Append((first ? "" : ",") + $"{{\"name\":\"{mr.transform.parent?.name}/{mr.name}\",\"min\":{V3(Vector3.Min(mn, mx))},\"max\":{V3(Vector3.Max(mn, mx))}}}"); first = false;
            }
            sb.Append("]");
        }
        sb.Append("}");
        File.WriteAllText(a.outFile, sb.ToString());
        ctx.Result("{\"file\":\"" + a.outFile.Replace("\\", "/") + "\"}");
    }
}
