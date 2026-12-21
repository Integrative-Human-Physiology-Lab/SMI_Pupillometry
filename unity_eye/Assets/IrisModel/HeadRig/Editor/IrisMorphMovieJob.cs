// IrisMorphMovieJob.cs -- job "iris_morph_movie": the morphing OCT iris in the BN f531 rig, rendered as a turntable while
// the pupil dilates and constricts (frames -> PNG; encoded to MP4 by the caller with ffmpeg). Raster HDRP, path tracing
// off; head, lids, lashes, cornea and sclera hidden so the iris relief is visible; a display fill light added.
// Second segment: the rig's own camera view (VirtualCam, everything visible) while the pupil morphs.
using System;
using System.Collections;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public class IrisMorphMovieJob : IIrisJob
{
    [Serializable] class In { public string model = ""; public string outDir = ""; public int frames = 120, framesFront = 60, width = 1280, height = 720;
        public string profile = ""; public float tStart = -5f, tEnd = 20f, profileGain = 1f; public bool allowExaggeration = false, allowUnchecked = false; }   // gain > 1 is NOT physical: refused unless allowExaggeration (and then labelled); profiles must pass IrisProfileSeries.Check unless allowUnchecked   // measured margin profile (.prf) drives the morph (asymmetric)
    public string Kind => "iris_morph_movie";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson); Directory.CreateDirectory(a.outDir);
        var mj = SectionView.MatchIn("BN"); mj.variants = ""; mj.depth = false; mj.irisMorph = a.model;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var im = st.eye.GetComponentInChildren<IrisMorph>();
        if (im == null) { ctx.Result("{\"error\":\"no IrisMorph\"}"); yield break; }
        var vol = st.transform.GetComponentsInChildren<Volume>().FirstOrDefault(v => v.name == "GlobalVolume");
        if (vol != null && vol.profile.TryGet<PathTracing>(out var pt)) pt.enable.Override(false);
        // display fill
        var fill = new GameObject("MovieFill"); var fl = fill.AddComponent<Light>(); fill.AddComponent<HDAdditionalLightData>(); fl.type = LightType.Point; fl.intensity = 300; fl.range = 1000;
        fill.transform.position = st.eye.TransformPoint(new Vector3(0, 15, -40));
        int n = 0;
        IrisProfileSeries ser = string.IsNullOrEmpty(a.profile) ? null : IrisProfileSeries.Load(a.profile);
        if (a.profileGain > 1f && !a.allowExaggeration) { UnityEngine.Object.DestroyImmediate(fill); ctx.Result("{\"error\":\"profileGain > 1 is an exaggeration (not physical); set allowExaggeration and label the output\"}"); yield break; }
        string chk = "";
        if (ser != null && !ser.Check(out chk) && !a.allowUnchecked) { UnityEngine.Object.DestroyImmediate(fill); ctx.Result("{\"error\":\"profile fails the physiological sanity check: " + chk.Replace("\"", "'") + "\"}"); yield break; }
        if (ser != null) File.WriteAllText(Path.Combine(a.outDir, "profile_check.txt"), chk + (a.profileGain > 1f ? $"\nEXAGGERATED x{a.profileGain:g} (not physical)" : "\ndeviation x1 (measured)"));
        var times = new System.Collections.Generic.List<float>();
        void Drive(float u, bool loop2)   // u in [0,1): radius loop, or the measured profile time series
        {
            if (ser != null) { float tt = Mathf.Lerp(Mathf.Max(a.tStart, ser.t[0]), Mathf.Min(a.tEnd, ser.t[ser.t.Length - 1]), u); im.drive = IrisMorph.Drive.Profile; im.profileGain = a.profileGain; im.profile360 = ser.At(tt); times.Add(tt); }
            else { im.pupilRadius = Mathf.Lerp(im.rpMin, im.rpMax, 0.5f - 0.5f * Mathf.Cos(2 * Mathf.PI * (loop2 ? 2 : 1) * u)); times.Add(im.pupilRadius); }
            im.Rebuild();
        }
        // segment 1: iris only, turntable
        var hidden = st.GetComponentsInChildren<Renderer>().Where(x => x.enabled && x.GetComponent<IrisMorph>() == null).ToList();   // incl. the rig's fixed pupil disc
        var pupT = st.eye.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == "PupilGeo"); var pupS0 = pupT != null ? pupT.localScale : Vector3.one; float rp00 = im.pupilRadius;
        foreach (var x in hidden) x.enabled = false;
        var go = new GameObject("MovieCam"); var cam = go.AddComponent<Camera>(); var hd = go.AddComponent<HDAdditionalCameraData>();
        hd.clearColorMode = HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = new Color(0.05f, 0.05f, 0.06f); cam.fieldOfView = 30; cam.nearClipPlane = 1; cam.farClipPlane = 500;
        var rt = new RenderTexture(a.width, a.height, 24, RenderTextureFormat.ARGBHalf); cam.targetTexture = rt; var tex = new Texture2D(a.width, a.height, TextureFormat.RGB24, false);
        var ft = new Texture2D(a.width, a.height, TextureFormat.RGBAHalf, false); float kExp = -1;
        // HDR readback -> fixed display exposure per segment (first frame's 99th percentile -> 0.9), gamma 2.2; optional mirror
        void Grab(RenderTexture src, bool mirror)
        {
            RenderTexture.active = src; ft.ReadPixels(new Rect(0, 0, a.width, a.height), 0, 0); ft.Apply(); RenderTexture.active = null;
            var px = ft.GetPixels();
            if (kExp < 0) { var l = px.Select(c => c.grayscale).OrderBy(v => v).ToArray(); kExp = 0.9f / Mathf.Max(1e-9f, l[(int)(l.Length * 0.99)]); }
            var o = new Color[px.Length];
            for (int y = 0; y < a.height; y++) for (int x = 0; x < a.width; x++) { var c = px[y * a.width + (mirror ? a.width - 1 - x : x)]; o[y * a.width + x] = new Color(Mathf.Pow(Mathf.Clamp01(c.r * kExp), 1 / 2.2f), Mathf.Pow(Mathf.Clamp01(c.g * kExp), 1 / 2.2f), Mathf.Pow(Mathf.Clamp01(c.b * kExp), 1 / 2.2f)); }
            tex.SetPixels(o); tex.Apply(); File.WriteAllBytes(Path.Combine(a.outDir, $"f{n++:D4}.png"), tex.EncodeToPNG());
        }
        var centre = st.eye.TransformPoint(new Vector3(im.centreOffset.x, im.centreOffset.y, -10.4f));
        void Save() => Grab(rt, false);
        for (int i = 0; i < a.frames; i++)
        {
            float u = i / (float)a.frames; Drive(u, true);
            float az = 2 * Mathf.PI * u, el = 35f * Mathf.Deg2Rad;
            var dirE = new Vector3(Mathf.Sin(el) * Mathf.Cos(az), Mathf.Sin(el) * Mathf.Sin(az), -Mathf.Cos(el));   // from the iris toward the camera (Eye frame)
            cam.transform.position = centre + st.eye.TransformDirection(dirE) * 32f; cam.transform.LookAt(centre, st.eye.TransformDirection(Vector3.up));
            for (int k = 0; k < 2; k++) cam.Render(); Save(); if ((i & 7) == 0) yield return null;
        }
        // segment 2: the SMI camera view (VirtualCam), everything visible
        foreach (var x in hidden) x.enabled = true; UnityEngine.Object.DestroyImmediate(fill); kExp = -1;
        var vc = st.virtualCam; var prev = vc.targetTexture; var rt2 = new RenderTexture(a.width, a.height, 24, RenderTextureFormat.ARGBHalf); vc.targetTexture = rt2;
        for (int i = 0; i < a.framesFront; i++)
        {
            float u = i / (float)a.framesFront; Drive(u, false);
            if (pupT != null) { float mr = 0; foreach (var v in im.lastR) mr += v; mr /= im.lastR.Length; pupT.localScale = pupS0 * (mr / rp00); }          // the rig's pupil disc follows the morph
            for (int k = 0; k < 2; k++) vc.Render();
            Grab(rt2, true); if ((i & 7) == 0) yield return null;                         // mirrored like the SMI picture
        }
        vc.targetTexture = prev; rt.Release(); rt2.Release(); UnityEngine.Object.DestroyImmediate(go);
        File.WriteAllText(Path.Combine(a.outDir, "frame_drive.txt"), string.Join("\n", times.Select(v => v.ToString("F4", System.Globalization.CultureInfo.InvariantCulture))));
        ctx.Result("{\"frames\":" + n + ",\"dir\":\"" + a.outDir.Replace("\\", "/") + "\",\"rpMin\":" + im.rpMin.ToString(System.Globalization.CultureInfo.InvariantCulture) + ",\"rpMax\":" + im.rpMax.ToString(System.Globalization.CultureInfo.InvariantCulture) + "}");
    }
}
