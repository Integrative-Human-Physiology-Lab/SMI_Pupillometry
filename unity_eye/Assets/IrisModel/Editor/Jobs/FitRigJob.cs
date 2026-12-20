// FitRigJob.cs -- job "fit_rig" (Plan 2, Task 5): camera + LED positions from the pilot frames' glints and limbus, in the
// full setup (LEDs on the eye-cup rim; glint visibility checked against the Gawain head, lids and lashes).
// Input: per-frame arrays (cu, cv = limbus or pupil centre; src_pupil; nu, nv, tu, tv = glints, missing <= -1e8),
// clip/frame ids, R_limbus_px, dist_bounds, dist_step, out_dir. Output (also <out_dir>/rig_fit.json): cam, leds,
// per-frame pose and glint residuals, the distance profile.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

public class FitRigJob : IIrisJob
{
    [Serializable] public class In
    {
        public float[] cu, cv, nu, nv, tu, tv; public int[] src_pupil; public string[] clip; public int[] frame;
        public float R_limbus_px = 392f; public float[] dist_bounds = { 40f, 120f }; public float dist_step = 5f;
        public string out_dir = ""; public bool head = true; public float led_size = 2f; public int max_iter = 60;
    }
    [Serializable] public class CamOut { public float fPx, distMm; public int w = 1452, h = 1079; }
    [Serializable] public class LedOut { public string name; public float x, y, z, size, azimuth_deg, elevation_deg, angle_from_cam_deg; }
    [Serializable] public class FrameOut { public string clip, src; public int frame; public float gazeX, gazeY, eye_u, eye_v, res_nasal_px, res_temporal_px;
                                           public float pred_nu, pred_nv, pred_tu, pred_tv; public bool occl_nasal, occl_temporal; }
    [Serializable] public class ProfileRow { public float dist, rms_px, median_px, cost; }
    [Serializable] public class Out
    {
        public CamOut cam; public LedOut[] leds; public FrameOut[] frames; public ProfileRow[] dist_profile;
        public float rms_px, median_px, p90_px; public string eye_model = "legrand"; public EyeOptics eye; public float zRim;
        public bool profile_flat; public string note;
    }
    public string Kind => "fit_rig";

    public static RigFitData Data(In a)
    {
        int n = a.cu.Length;
        var d = new RigFitData { n = n, cu = a.cu, cv = a.cv, nu = a.nu, nv = a.nv, tu = a.tu, tv = a.tv, Rlimb = a.R_limbus_px, srcPupil = new bool[n] };
        for (int i = 0; i < n; i++) d.srcPupil[i] = a.src_pupil != null && i < a.src_pupil.Length && a.src_pupil[i] != 0;
        return d;
    }

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson);
        var d = Data(a); var p = new RigParams(); var eye = EyeOptics.LeGrand();
        var prof = new List<ProfileRow>(); RigFitResult best = null; double[] warm = null;
        int nD = Mathf.FloorToInt((a.dist_bounds[1] - a.dist_bounds[0]) / a.dist_step) + 1;
        // start in the middle of the range (the physics value ~78 mm) and walk outward with warm starts
        var Ds = new List<float>(); float mid = 78f;
        for (int k = 0; k < nD; k++) Ds.Add(a.dist_bounds[0] + k * a.dist_step);
        Ds.Sort((x, y) => Mathf.Abs(x - mid).CompareTo(Mathf.Abs(y - mid)));
        var byD = new SortedDictionary<float, RigFitResult>();
        foreach (var D in Ds)
        {
            var near = byD.Count > 0 ? NearestX(byD, D) : null;
            var r = RigFit.FitAtD(d, D, p, eye, near, a.max_iter);
            byD[D] = r;
            if (best == null || r.cost < best.cost) best = r;
            ctx.Progress(byD.Count / (float)nD, $"fit_rig: D {D:F0} mm: glint rms {r.rmsPx:F2} px, median {r.medianPx:F2} px");
            yield return null;
        }
        foreach (var kv in byD) prof.Add(new ProfileRow { dist = kv.Key, rms_px = kv.Value.rmsPx, median_px = kv.Value.medianPx, cost = kv.Value.cost });
        var cam = RigFit.CamFor(best.D, d.Rlimb, eye);
        // glint visibility in the full setup (head, lids, lashes)
        List<Collider> occ = null;
        if (a.head) { var hs = HeadScene.Open(); occ = hs.Occluders(); }
        var o = new Out { cam = new CamOut { fPx = cam.fPx, distMm = cam.distMm }, eye = eye, zRim = p.cupFrontZ + 1.5f, rms_px = best.rmsPx, median_px = best.medianPx };
        var leds = new List<LedOut>();
        foreach (var (nm, L) in new[] { ("LED_nasal", best.ledN), ("LED_temporal", best.ledT) })
        {
            string why = EyeGeometry.InCup(p, L);
            if (why != null) Debug.LogWarning($"fit_rig: {nm} at {L} fails InCup: {why}");
            var cc = eye.CorneaCentrePos(Vector2.zero);
            leds.Add(new LedOut { name = nm, x = L.x, y = L.y, z = L.z, size = a.led_size,
                                  azimuth_deg = Mathf.Atan2(L.x, -L.z) * Mathf.Rad2Deg, elevation_deg = Mathf.Atan2(L.y, new Vector2(L.x, L.z).magnitude) * Mathf.Rad2Deg,
                                  angle_from_cam_deg = Vector3.Angle(L - cc, Vector3.back) });
        }
        o.leds = leds.ToArray();
        var fr = new FrameOut[d.n]; var allRes = new List<float>();
        for (int i = 0; i < d.n; i++)
        {
            var gz = new Vector2(best.gx[i], best.gy[i]); var euv = new Vector2(best.eu[i], best.ev[i]);
            var pn = GlintOptics.GlintP1Sphere(best.ledN, cam, euv, gz, eye, out var Pn);
            var pt = GlintOptics.GlintP1Sphere(best.ledT, cam, euv, gz, eye, out var Pt);
            var camPos = new Vector3(0, 0, -cam.distMm);
            fr[i] = new FrameOut { clip = a.clip != null && i < a.clip.Length ? a.clip[i] : "", frame = a.frame != null && i < a.frame.Length ? a.frame[i] : i,
                                   src = d.srcPupil[i] ? "pupil" : "limbus", gazeX = best.gx[i], gazeY = best.gy[i], eye_u = best.eu[i], eye_v = best.ev[i],
                                   res_nasal_px = best.resN[i], res_temporal_px = best.resT[i],
                                   pred_nu = pn?.x ?? float.NaN, pred_nv = pn?.y ?? float.NaN, pred_tu = pt?.x ?? float.NaN, pred_tv = pt?.y ?? float.NaN,
                                   occl_nasal = pn != null && GlintOptics.Occluded(Pn, best.ledN, camPos, occ),
                                   occl_temporal = pt != null && GlintOptics.Occluded(Pt, best.ledT, camPos, occ) };
            if (!float.IsNaN(best.resN[i])) allRes.Add(best.resN[i]);
            if (!float.IsNaN(best.resT[i])) allRes.Add(best.resT[i]);
        }
        allRes.Sort();
        o.p90_px = allRes.Count > 0 ? allRes[Mathf.Min(allRes.Count - 1, (int)(0.9f * allRes.Count))] : float.NaN;
        o.frames = fr; o.dist_profile = prof.ToArray();
        float cmin = float.MaxValue, cmax = float.MinValue; foreach (var r in prof) { cmin = Mathf.Min(cmin, r.rms_px); cmax = Mathf.Max(cmax, r.rms_px); }
        o.profile_flat = cmax - cmin < 0.25f;
        o.note = o.profile_flat ? "glint rms varies < 0.25 px over the distance range: the camera distance is NOT identifiable from the glints (kept at the best value; see dist_profile)" : "";
        string json = JsonUtility.ToJson(o, true);
        if (!string.IsNullOrEmpty(a.out_dir)) { Directory.CreateDirectory(a.out_dir); JobFiles.WriteAtomic(Path.Combine(a.out_dir, "rig_fit.json"), json); }
        ctx.Result(json);
    }

    static double[] NearestX(SortedDictionary<float, RigFitResult> m, float D)
    {
        RigFitResult b = null; float bd = float.MaxValue;
        foreach (var kv in m) if (Mathf.Abs(kv.Key - D) < bd) { bd = Mathf.Abs(kv.Key - D); b = kv.Value; }
        return b?.x;
    }
}
