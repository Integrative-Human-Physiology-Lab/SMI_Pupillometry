// AnatomicalEye.cs -- the ANATOMICAL eye in the live Editor scene (same eye the render/fit jobs use by default since
// 2026-12-21): Pentacam population cornea (front R 7.89 Q -0.23 as the raster cap; back R 6.18 Q -0.31, CCT 0.55 and the
// 950 nm indices live in the forward light trace) + the Meta OCT morphing iris (population mean) at the live pupil radius,
// texture on the morph surface. Live controls toggle "anatomical eye (default ON)" calls Apply(); the job
// "anatomical_scene" builds BN f531 with the job pipeline, sets apex-aimed LEDs at the fitted powers and saves
// Assets/Scenes/SMI_Head_Rig_Anatomical.unity (copy; the original scene stays).
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class AnatomicalEye
{
    public const string Pref = "IrisStudy.AnatomicalEye";
    public static bool On { get => EditorPrefs.GetBool(Pref, true); set => EditorPrefs.SetBool(Pref, value); }
    public const float PupilMag = 1.09f;   // apparent / true pupil radius through the cornea (measured on BN/ML/DB renders 2026-12-21)
    public static void Apply(HeadRigState st, bool on)
    {
        if (st == null || st.eye == null) return;
        var morph = st.eye.GetComponentInChildren<IrisMorph>(true);
        var ig = st.eye.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(r => r.name == "IrisGeo");
        var corOld = st.eye.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == "CorneaGeo");
        var corNew = st.eye.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == "CorneaConic");
        if (on)
        {
            if (morph == null)
            {
                var go = new GameObject("IrisMorph"); go.transform.SetParent(st.eye, false);
                var im = go.AddComponent<IrisMorph>(); im.modelPath = ShadowMatchJob.DefaultMorph; im.flipX = true; im.irisRmm = st.irisR;
                im.pupilRadius = st.pupilR / PupilMag; im.refPupilRadius = im.pupilRadius;
                var mr = go.GetComponent<MeshRenderer>() ?? go.AddComponent<MeshRenderer>(); if (ig != null) mr.sharedMaterial = ig.sharedMaterial;
                im.Rebuild();
            }
            if (ig != null) ig.enabled = false;
            if (corNew == null && corOld != null)
            {
                var cor = new GameObject("CorneaConic"); cor.transform.SetParent(st.eye, false);
                cor.AddComponent<MeshFilter>().sharedMesh = ShadowMatchJob.ConicCap(7.89f, -0.23f, 13.85f, st.irisR + 0.35f, 96, 256);
                cor.AddComponent<MeshRenderer>().sharedMaterial = corOld.GetComponent<MeshRenderer>().sharedMaterial;
                corOld.gameObject.SetActive(false);
            }
            else if (corNew != null) { corNew.gameObject.SetActive(true); if (corOld != null) corOld.gameObject.SetActive(false); }
        }
        else
        {
            if (morph != null) Object.DestroyImmediate(morph.gameObject);
            if (ig != null) ig.enabled = true;
            if (corNew != null) corNew.gameObject.SetActive(false);
            if (corOld != null) corOld.gameObject.SetActive(true);
        }
        SceneView.RepaintAll();
    }
}

public class AnatomicalSceneJob : IIrisJob
{
    [System.Serializable] class In { public float cdNasal = 345f, cdTemporal = 150f; public string scenePath = "Assets/Scenes/SMI_Head_Rig_Anatomical.unity"; }
    public string Kind => "anatomical_scene";
    public System.Collections.IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(string.IsNullOrEmpty(ctx.InputJson) ? "{}" : ctx.InputJson) ?? new In();
        var mj = SectionView.MatchIn("BN"); mj.tag = "anatomical_scene"; mj.cdNasal = a.cdNasal; mj.cdTemporal = a.cdTemporal; mj.fwPhotons = 20000;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        var st = Object.FindFirstObjectByType<HeadRigState>();
        // LEDs: apex aim, fitted powers (raster preview lights)
        foreach (var L in Object.FindObjectsByType<Light>(FindObjectsSortMode.None))
        {
            if (!L.name.StartsWith("LED_")) continue;
            L.transform.rotation = Quaternion.LookRotation(st.eye.TransformPoint(new Vector3(0, 0, -13.85f)) - L.transform.position);
            L.intensity = L.name.Contains("nasal") ? a.cdNasal : a.cdTemporal;
        }
        st.overlayOn = false; st.overlayAlpha = 0.45f; st.Apply();
        var scene = EditorSceneManager.GetActiveScene();
        bool ok = EditorSceneManager.SaveScene(scene, a.scenePath, true);
        var im = st.eye.GetComponentInChildren<IrisMorph>(true);
        // cutaway snapshots of the same eye (section plane through the pupil centre; half removed): 3/4 view and side view
        string dir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/anatomy"; System.IO.Directory.CreateDirectory(dir);
        SectionView.State = "BN"; SectionView.Offset = 0; SectionView.Build();
        var l = Object.FindFirstObjectByType<SectionLabels>(); float px = l != null ? l.planeX : 0f;
        foreach (var (nm, pos) in new[] { ("cutaway_34", new Vector3(px + 22f, 12f, -26f)), ("cutaway_side", new Vector3(px + 30f, 2.5f, -13f)) })
        {
            var go = new GameObject("SnapCam"); var cam = go.AddComponent<Camera>(); var hd = go.AddComponent<UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData>();
            cam.transform.position = st.eye.TransformPoint(pos); cam.transform.rotation = Quaternion.LookRotation(st.eye.TransformPoint(new Vector3(px, 0, -9f)) - cam.transform.position, st.eye.TransformDirection(Vector3.up));
            cam.fieldOfView = 30; cam.nearClipPlane = 1f; cam.farClipPlane = 500f; hd.clearColorMode = UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = Color.white;
            var rt = new RenderTexture(1400, 1000, 24, RenderTextureFormat.ARGB32); cam.targetTexture = rt; for (int i = 0; i < 3; i++) cam.Render();
            RenderTexture.active = rt; var tex = new Texture2D(1400, 1000, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, 1400, 1000), 0, 0); tex.Apply(); RenderTexture.active = null;
            System.IO.File.WriteAllBytes($"{dir}/{nm}.png", tex.EncodeToPNG()); cam.targetTexture = null; rt.Release(); Object.DestroyImmediate(go);
        }
        SectionView.Off();
        ctx.Result($"{{\"scene\":\"{a.scenePath}\",\"saved\":{(ok ? "true" : "false")},\"morph\":\"{(im != null ? im.modelPath : "none")}\",\"pupilR\":{(im != null ? im.pupilRadius : -1f)}}}");
    }
}
