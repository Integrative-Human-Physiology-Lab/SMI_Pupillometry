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
    // fine sclera shell about the eye centre whose opening is exactly the corneal edge (r = irisR at the cornea front's depth);
    // vertices in sclT's local frame. Used by ShadowMatchJob (analyticSclera) and the live preview.
    public static Mesh ScleraShell(Transform sclT, Transform eye, float irisR, float corneaR, float corneaQ, out float Rs, float limbusDepth = -1f)
    {
        var eF = new ForwardIris.Eye { R = corneaR, Q = corneaQ };
        float zL = -13.85f + (limbusDepth > 0 ? limbusDepth : ForwardIris.FrontDepth(eF, irisR)); Rs = Mathf.Sqrt(irisR * irisR + zL * zL);
        float th0 = Mathf.Atan2(irisR, -zL); int nt = 160, na = 256, nw = 8; var Vs = new System.Collections.Generic.List<Vector3>(); var Ts = new System.Collections.Generic.List<int>();
        // limbal WALL (scleral spur / angle, opaque in a real eye): from 2.3 mm behind the limbus point up to it, so oblique views
        // cannot look past the corneal edge into the empty angle between the sclera opening and the iris root (dark band)
        for (int i = 0; i < nw; i++) { float u = i / (float)nw, rr = irisR - 0.25f * (1 - u), zz = zL + 2.3f * (1 - u); for (int j = 0; j < na; j++) { float ph = 2 * Mathf.PI * j / na; Vs.Add(sclT.InverseTransformPoint(eye.TransformPoint(new Vector3(rr * Mathf.Cos(ph), rr * Mathf.Sin(ph), zz)))); } }
        for (int i = 0; i <= nt; i++) { float th = Mathf.Lerp(th0, Mathf.PI * 0.85f, i / (float)nt); for (int j = 0; j < na; j++) { float ph = 2 * Mathf.PI * j / na; var pe = new Vector3(Rs * Mathf.Sin(th) * Mathf.Cos(ph), Rs * Mathf.Sin(th) * Mathf.Sin(ph), -Rs * Mathf.Cos(th)); Vs.Add(sclT.InverseTransformPoint(eye.TransformPoint(pe))); } }
        for (int i = 0; i < nt + nw; i++) for (int j = 0; j < na; j++) { int a0 = i * na + j, a1 = i * na + (j + 1) % na, b0 = a0 + na, b1 = a1 + na; Ts.AddRange(new[] { a0, a1, b0, a1, b1, b0 }); }
        var ms = new Mesh { name = "AnatomicalSclera", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 }; ms.SetVertices(Vs); ms.SetTriangles(Ts, 0); ms.RecalculateNormals(); ms.RecalculateBounds(); return ms;
    }
    // DISPLAY-ONLY look for the Editor preview (the photon trace uses its own albedo; jobs rebuild the eye and its materials):
    // iris texture visible (albedo x2.5), cornea a clear thin glaze (no screen-space refraction, which darkens the iris in the
    // raster preview), sclera = the anatomical shell
    public static void PreviewLook(HeadRigState st)
    {
        if (st == null || st.eye == null) return;
        var im = st.eye.GetComponentInChildren<IrisMorph>(true);
        if (im != null)
        {   // iris preview material: the CURRENT iris texture file (a saved scene embeds whatever texture it was saved with,
            // e.g. the superseded radial one with its bright outer rings) at a display albedo of 0.5 x the texture (the detail
            // texture is normalised to mean ~0.47; the photon trace uses its own NIR albedo, unaffected)
            var imr = im.GetComponent<MeshRenderer>(); var texPath = System.IO.Path.Combine(Application.dataPath, "ThirdParty/Reference/iris_BN.png");
            if (imr != null && imr.sharedMaterial != null && System.IO.File.Exists(texPath))
            {
                var tx = new Texture2D(2, 2, TextureFormat.RGBA32, true) { name = "iris_BN (preview)" }; tx.LoadImage(System.IO.File.ReadAllBytes(texPath));
                var m = new Material(imr.sharedMaterial) { name = "IrisPreview (display only)" }; m.SetTexture("_BaseColorMap", tx); m.SetColor("_BaseColor", new Color(0.5f, 0.5f, 0.5f, 1f));
                UnityEngine.Rendering.HighDefinition.HDMaterial.ValidateMaterial(m); imr.sharedMaterial = m;
            }
            foreach (var r in st.eye.GetComponentsInChildren<MeshRenderer>(true)) if (r.name == "PupilGeo") r.enabled = false;
            var old = st.eye.Find("PupilBackdrop (display only)"); if (old != null) Object.DestroyImmediate(old.gameObject);
            var bd = new GameObject("PupilBackdrop (display only)"); bd.transform.SetParent(st.eye, false);
            var V = new System.Collections.Generic.List<Vector3> { Vector3.zero }; var T = new System.Collections.Generic.List<int>(); float rb = im.pupilRadius + 0.6f;
            for (int k = 0; k < 96; k++) { float ph = 2 * Mathf.PI * k / 96; V.Add(new Vector3(rb * Mathf.Cos(ph), rb * Mathf.Sin(ph), 0)); T.AddRange(new[] { 0, 1 + k, 1 + (k + 1) % 96 }); }
            var dm = new Mesh { name = "PupilBackdrop" }; dm.SetVertices(V); dm.SetTriangles(T, 0); dm.RecalculateNormals();
            bd.AddComponent<MeshFilter>().sharedMesh = dm; var br = bd.AddComponent<MeshRenderer>(); br.sharedMaterial = HdrpUtil.Unlit(Color.black, true); br.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            var P = im.centreOffset; bd.transform.localPosition = new Vector3(P.x, P.y, -im.apexMm + 4.6f);   // behind the iris back surface (~4.25 mm)
        }
        // raster preview: HDRP's screen-space refraction handles ONE refracting surface; drawing the scan cornea's back surface
        // as a second refractive layer samples outside the iris near the corneal edge (dark band). The back surface stays
        // in the photon trace / camera rays (its collider); only its preview renderer is hidden.
        var seRoot = st.eye.Find("ScanEye"); if (seRoot != null) { var bk = seRoot.Find("cornea_back"); if (bk != null && bk.GetComponent<MeshRenderer>() != null) bk.GetComponent<MeshRenderer>().enabled = false; }
        // cornea front in the preview: a NON-refractive clear glaze (HDRP's screen-space refraction distorts and darkens the
        // iris and pupil behind it); the true refraction is in the photon trace and the analysis camera rays
        foreach (var t in st.eye.GetComponentsInChildren<Transform>(true))
        {
            if (t.name != "CorneaConic" && t.name != "cornea_front") continue; var r = t.GetComponent<MeshRenderer>(); if (r == null) continue;
            var c = HdrpUtil.Lit(new Color(0.95f, 0.97f, 1f, 0.05f), 0.95f); c.name = "CorneaGlaze (display only)";
            UnityEngine.Rendering.HighDefinition.HDMaterial.SetSurfaceType(c, true); c.SetFloat("_RefractionModel", 0f); c.SetFloat("_DoubleSidedEnable", 0f);
            UnityEngine.Rendering.HighDefinition.HDMaterial.ValidateMaterial(c); r.sharedMaterial = c; r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        }
        var scl = st.eye.GetComponentsInChildren<MeshFilter>(true).FirstOrDefault(m => m.name == "ScleraGeo");
        if (scl != null && (scl.sharedMesh == null || scl.sharedMesh.name != "AnatomicalSclera"))
        {
            scl.sharedMesh = ScleraShell(scl.transform, st.eye, st.irisR, 7.89f, -0.23f, out _, st.eye.Find("ScanEye") != null ? ShadowMatchJob.DefaultLimbusDepth : -1f);
            var sr = scl.GetComponent<MeshRenderer>(); if (sr != null && sr.sharedMaterial != null) { var sm = new Material(sr.sharedMaterial); sm.SetFloat("_DoubleSidedEnable", 1f); UnityEngine.Rendering.HighDefinition.HDMaterial.ValidateMaterial(sm); sr.sharedMaterial = sm; }
        }
        LookFixes.ApplyPreview(st);   // 2026-12-24: clear glaze (no diffuse veil), pupil fundus return, limbal zone (UNITY_HELP/look_fixes.md)
        SceneView.RepaintAll();
    }
    static Texture2D Brightened(Texture2D src, float targetMean)
    {
        Color[] px; try { px = src.GetPixels(); } catch { return src; }   // not readable: use as is
        float mean = 0; foreach (var c in px) mean += c.r; mean /= Mathf.Max(1, px.Length); float g = Mathf.Clamp(targetMean / Mathf.Max(1e-3f, mean), 1f, 6f);
        for (int i = 0; i < px.Length; i++) { var c = px[i] * g; c.a = 1; px[i] = c; }
        var t = new Texture2D(src.width, src.height, TextureFormat.RGBA32, true) { name = src.name + "_preview", wrapMode = src.wrapMode }; t.SetPixels(px); t.Apply(true); return t;
    }
    // diagnostics: what is where (eye frame), for the preview check
    public static string Diag(HeadRigState st)
    {
        var sb = new System.Text.StringBuilder();
        foreach (var r in st.eye.GetComponentsInChildren<Renderer>(true))
        {
            if (!(r.name.Contains("Iris") || r.name.Contains("Pupil") || r.name.Contains("Cornea") || r.name.Contains("Sclera"))) continue;
            var b = r.bounds; var c = st.eye.InverseTransformPoint(b.center); var ext = st.eye.InverseTransformVector(b.extents);
            sb.Append($"{r.name}: {(r.enabled && r.gameObject.activeInHierarchy ? "ON" : "off")} centre ({c.x:F2},{c.y:F2},{c.z:F2}) half-size ({Mathf.Abs(ext.x):F2},{Mathf.Abs(ext.y):F2},{Mathf.Abs(ext.z):F2}) mat {(r.sharedMaterial != null ? r.sharedMaterial.name : "-")}; ");
        }
        // anything else inside the globe (e.g. a box seen through the pupil)
        foreach (var r in Object.FindObjectsByType<Renderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
        {
            if (!r.enabled || r.transform.IsChildOf(st.eye)) continue; var c = st.eye.InverseTransformPoint(r.bounds.center);
            if (c.magnitude < 14f) { var ext = st.eye.InverseTransformVector(r.bounds.extents); sb.Append($"[inside globe, not eye child] {r.name} ({r.GetType().Name}) centre ({c.x:F1},{c.y:F1},{c.z:F1}) half ({Mathf.Abs(ext.x):F1},{Mathf.Abs(ext.y):F1},{Mathf.Abs(ext.z):F1}); "); }
        }
        var im = st.eye.GetComponentInChildren<IrisMorph>(true); if (im != null) sb.Append($"IrisMorph centreOffset ({im.centreOffset.x:F2},{im.centreOffset.y:F2}) pupil r {im.pupilRadius:F2} irisRmm {im.irisRmm:F2}; ");
        return sb.ToString();
    }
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
                var im = go.AddComponent<IrisMorph>(); im.modelPath = System.IO.File.Exists(ShadowMatchJob.DefaultMorphRaw) ? ShadowMatchJob.DefaultMorphRaw : ShadowMatchJob.DefaultMorph; im.flipX = true; im.irisRmm = st.irisR;
                im.pupilRadius = st.pupilR / PupilMag; im.refPupilRadius = im.pupilRadius;
                var mr = go.GetComponent<MeshRenderer>() ?? go.AddComponent<MeshRenderer>(); if (ig != null) mr.sharedMaterial = ig.sharedMaterial;
                im.Rebuild();
            }
            if (ig != null) ig.enabled = false;
            // the SAME real eye's cornea (scan meshes) when available, else the Pentacam population conic cap
            if (System.IO.File.Exists(ShadowMatchJob.DefaultScanEye) && st.eye.Find("ScanEye") == null && corOld != null)
            {
                var cm = corOld.GetComponent<MeshRenderer>().sharedMaterial; ScanEye.Build(st.eye, ShadowMatchJob.DefaultScanEye, "apex", true, 13.85f, cm, null, new ForwardIris.Eye { eye = st.eye, irisRmm = st.irisR });
                corOld.gameObject.SetActive(false); if (corNew != null) corNew.gameObject.SetActive(false);
            }
            else if (st.eye.Find("ScanEye") != null) { if (corOld != null) corOld.gameObject.SetActive(false); if (corNew != null) corNew.gameObject.SetActive(false); }
            else if (corNew == null && corOld != null)
            {
                var cor = new GameObject("CorneaConic"); cor.transform.SetParent(st.eye, false);
                cor.AddComponent<MeshFilter>().sharedMesh = ShadowMatchJob.ConicCap(7.89f, -0.23f, 13.85f, st.irisR + 0.35f, 96, 256);
                cor.AddComponent<MeshRenderer>().sharedMaterial = corOld.GetComponent<MeshRenderer>().sharedMaterial;
                corOld.gameObject.SetActive(false);
            }
            else if (corNew != null) { corNew.gameObject.SetActive(true); if (corOld != null) corOld.gameObject.SetActive(false); }
            PreviewLook(st);
        }
        else
        {
            if (morph != null) Object.DestroyImmediate(morph.gameObject);
            if (ig != null) ig.enabled = true;
            if (corNew != null) corNew.gameObject.SetActive(false);
            var se = st.eye.Find("ScanEye"); if (se != null) Object.DestroyImmediate(se.gameObject);
            if (corOld != null) corOld.gameObject.SetActive(true);
        }
        SceneView.RepaintAll();
    }
}

// Keeps the anatomical PREVIEW after every domain reload (script recompile) and scene open: runtime-built meshes/materials
// of the preview (scan cornea, glaze, black pupil backdrop, iris preview material) do not survive a reload, so the raw
// refractive cornea came back ("black glossy ball"). Idempotent; Editor only (never in batch mode / the render server).
[InitializeOnLoad]
public static class AnatomicalPreviewKeeper
{
    static int wait;
    static AnatomicalPreviewKeeper()
    {
        if (Application.isBatchMode) return;
        Schedule();
        EditorSceneManager.sceneOpened += (scene, mode) => Schedule();
    }
    // run a few Editor update ticks AFTER the reload / scene open (scene objects, materials and HeadRigState are loaded by then)
    public static void Schedule() { wait = 3; EditorApplication.update -= Tick; EditorApplication.update += Tick; }
    static void Tick() { if (--wait > 0) return; EditorApplication.update -= Tick; Reapply(); }
    // EXACTLY what 'anatomical_eye off' + 'anatomical_eye on' does (the sequence that is known to give the right preview)
    public static void Reapply()
    {
        if (Application.isBatchMode || !AnatomicalEye.On || EditorApplication.isPlayingOrWillChangePlaymode) return;
        var st = Object.FindFirstObjectByType<HeadRigState>(); if (st == null || st.eye == null) return;
        AnatomicalEye.Apply(st, false); AnatomicalEye.Apply(st, true);   // display-only objects rebuilt; nothing saved
        Debug.Log("AnatomicalPreviewKeeper: anatomical preview re-applied (off -> on)");
    }
}

public class AnatomicalSceneJob : IIrisJob
{
    [System.Serializable] class In { public float cdNasal = 345f, cdTemporal = 150f; public string scenePath = "Assets/Scenes/SMI_Head_Rig_Anatomical.unity";
        // LID MARGIN STRIP (the lid touching the globe): the reference frame's measured border (picture px; BN f531 = Valentin's
        // spline through his clicks) + pupil column + px/mm; empty borderX = no strip
        public float[] borderX = new float[0], borderY = new float[0]; public float pupilX = 594f, pxPerMm = 66.8f; public string screenshot = ""; }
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
        // VIEWABLE in the Editor: the rig job adds a PathTracing override for its own renders - switch it off (the plain rig
        // scene has none), and a display-only soft fill (not part of any measurement; delete it before any analysis render)
        foreach (var vol in Object.FindObjectsByType<UnityEngine.Rendering.Volume>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            foreach (var prof in new[] { vol.sharedProfile, vol.HasInstantiatedProfile() ? vol.profile : null })   // the serialized one AND any runtime instance
                if (prof != null && prof.TryGet<UnityEngine.Rendering.HighDefinition.PathTracing>(out var pt)) { pt.enable.Override(false); pt.active = false; EditorUtility.SetDirty(prof); }
        AnatomicalEye.PreviewLook(st);
        var oldFill = GameObject.Find("ViewFill (display only)"); if (oldFill != null) Object.DestroyImmediate(oldFill);
        var fillGo = new GameObject("ViewFill (display only)"); fillGo.transform.SetParent(st.transform, false);
        var fill = fillGo.AddComponent<Light>(); fillGo.AddComponent<UnityEngine.Rendering.HighDefinition.HDAdditionalLightData>(); fill.type = LightType.Point; fill.intensity = 60f; fill.range = 300f;
        fillGo.transform.position = st.eye.TransformPoint(new Vector3(0, 10f, -45f));
        var ledInfo = string.Join(";", Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None).Where(L => L.name.StartsWith("LED_")).Select(L => {
            L.gameObject.SetActive(true); L.enabled = true; L.transform.rotation = Quaternion.LookRotation(st.eye.TransformPoint(new Vector3(0, 0, -13.85f)) - L.transform.position);
            L.lightUnit = UnityEngine.Rendering.LightUnit.Candela; L.intensity = L.name.Contains("nasal") ? a.cdNasal : a.cdTemporal; return $"{L.name} {L.intensity:F0} cd"; }));
        string stripInfo = "none";
        if (a.borderX != null && a.borderX.Length >= 4)
        {
            var old = GameObject.Find("LidMarginStrip"); if (old != null) Object.DestroyImmediate(old);
            var cam = st.virtualCam; var rt0 = cam.targetTexture; var rtS = new RenderTexture(1451, 1080, 24); cam.targetTexture = rtS;
            var baked = new Mesh(); st.head.BakeMesh(baked, false); var tmpGo = new GameObject("tmpHeadCol"); tmpGo.transform.SetPositionAndRotation(st.head.transform.position, st.head.transform.rotation); tmpGo.transform.localScale = st.head.transform.lossyScale;
            var hc = tmpGo.AddComponent<MeshCollider>(); hc.sharedMesh = baked; Physics.SyncTransforms();
            System.Func<float, RaycastHit?> headEdge = x => {
                float yb = LidMarginStrip.Interp(a.borderX, a.borderY, x) + 1.5f * a.pxPerMm;
                for (float y = yb; y > yb - 6f * a.pxPerMm; y -= 1f) { var sc = LidMarginStrip.PicToScreen(new Vector2(x, y), 1451, 1080); if (hc.Raycast(cam.ScreenPointToRay(new Vector3(sc.x, sc.y, 0)), out var h, 500f)) return h; }
                return null; };
            var R = LidMarginStrip.Build(cam, st.eye, st.transform, a.borderX, a.borderY, a.pupilX, 1.25f * 6.12f * a.pxPerMm, 1451, 1080, LidMarginStrip.WetMarginMaterial(st.head.sharedMaterials[0]), headEdge);
            Object.DestroyImmediate(tmpGo); cam.targetTexture = rt0; rtS.Release();
            if (R.go != null)
            {   // persist the strip mesh as an asset so the saved scene keeps it; no collider in the scene
                Object.DestroyImmediate(R.col); var mf = R.go.GetComponent<MeshFilter>(); System.IO.Directory.CreateDirectory("Assets/IrisModel/HeadRig/Generated");
                string ap = "Assets/IrisModel/HeadRig/Generated/LidMarginStrip_ref.asset"; AssetDatabase.DeleteAsset(ap); AssetDatabase.CreateAsset(mf.sharedMesh, ap);
                string mp = "Assets/IrisModel/HeadRig/Generated/LidMarginStrip_wetSkin.mat"; var smr = R.go.GetComponent<MeshRenderer>(); AssetDatabase.DeleteAsset(mp); AssetDatabase.CreateAsset(smr.sharedMaterial, mp); AssetDatabase.SaveAssets();
                stripInfo = $"{R.xs.Count} columns";
            }
        }
        var scene = EditorSceneManager.GetActiveScene();
        bool ok = EditorSceneManager.SaveScene(scene, a.scenePath, true);
        if (!string.IsNullOrEmpty(a.screenshot))
        {   // camera view (the rig's virtual camera, 1451 x 1080) of the saved scene
            var cam = st.virtualCam; var rt0 = cam.targetTexture; var rtS = new RenderTexture(1451, 1080, 24, RenderTextureFormat.ARGB32); cam.targetTexture = rtS;
            for (int i = 0; i < 4; i++) cam.Render();
            var prev = RenderTexture.active; RenderTexture.active = rtS; var tex = new Texture2D(1451, 1080, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, 1451, 1080), 0, 0); tex.Apply(); RenderTexture.active = prev;
            System.IO.File.WriteAllBytes(a.screenshot, tex.EncodeToPNG()); cam.targetTexture = rt0; rtS.Release(); Object.DestroyImmediate(tex);
        }
        var im = st.eye.GetComponentInChildren<IrisMorph>(true); string morphInfo = im != null ? $"{im.modelPath} r {im.pupilRadius:F2}" : "none";
        // cutaway snapshots of the same eye (section plane through the pupil centre; half removed): 3/4 view and side view
        string dir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/anatomy"; System.IO.Directory.CreateDirectory(dir);
        SectionView.State = "BN"; SectionView.Offset = 0; SectionView.Build();
        st = Object.FindFirstObjectByType<HeadRigState>();   // the section set-up re-runs the rig job (scene objects are rebuilt)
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
        ctx.Result($"{{\"scene\":\"{a.scenePath}\",\"saved\":{(ok ? "true" : "false")},\"strip\":\"{stripInfo}\",\"morph\":\"{morphInfo}\",\"leds\":\"{ledInfo}\"}}");
    }
}

// Clean cutaway of the anatomical eye ONLY (no head, lids, lashes or section-tool overlays): the rig is built for BN f531
// with the default anatomical eye, then the sclera shell, the cornea (front + back surfaces as used by the light trace)
// and the IrisMorph mesh are copied into the eye frame with the upper-temporal QUARTER (x > 0, y > 0) removed, shaded flat
// by face orientation (unlit, so no exposure dependence), and rendered on layer 31 only from a 3/4 and a side viewpoint.
public class EyeCutawayJob : IIrisJob
{
    [System.Serializable] class In { public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/anatomy"; public int width = 1600, height = 1200; }
    public string Kind => "eye_cutaway";
    const int Layer = 31;
    static readonly Vector3 Ldir = new Vector3(0.5f, 0.6f, -0.62f).normalized;
    public System.Collections.IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(string.IsNullOrEmpty(ctx.InputJson) ? "{}" : ctx.InputJson) ?? new In();
        var mj = SectionView.MatchIn("BN"); mj.tag = "eye_cutaway"; mj.fwPhotons = 20000;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        var st = Object.FindFirstObjectByType<HeadRigState>(); var eye = st.eye;
        var root = new GameObject("EyeCutaway"); root.transform.SetParent(eye, false); root.layer = Layer;
        var info = new System.Text.StringBuilder();
        // sclera + iris from the built rig
        foreach (var mr in eye.GetComponentsInChildren<MeshRenderer>(true))
        {
            if (mr.transform.IsChildOf(root.transform)) continue;
            Color c; if (mr.name == "ScleraGeo") c = new Color(0.93f, 0.91f, 0.86f); else if (mr.name == "IrisMorph") c = new Color(0.45f, 0.27f, 0.13f); else continue;
            var mf = mr.GetComponent<MeshFilter>(); if (mf == null || mf.sharedMesh == null) continue;
            Add(root.transform, mr.name, mf.sharedMesh, v => eye.InverseTransformPoint(mr.transform.TransformPoint(v)), c); info.Append(mr.name + " ");
        }
        // cornea front + back, exactly the trace's surfaces (revolved), out to the limbus
        var e = new ForwardIris.Eye();
        float lim = st.irisR;
        Add(root.transform, "CorneaFront", Revolve(rr => -e.apex + ForwardIris.FrontDepth(e, rr), lim + 0.3f), v => v, new Color(0.55f, 0.75f, 0.95f));
        Add(root.transform, "CorneaBack", Revolve(rr => -e.apex + ForwardIris.BackDepth(e, rr), lim + 0.1f), v => v, new Color(0.35f, 0.55f, 0.85f));
        // nothing else in the pictures: path tracing off (it ignores the culling mask and accumulates noise), every other
        // renderer hidden for the snapshots
        foreach (var vol in Object.FindObjectsByType<UnityEngine.Rendering.Volume>(FindObjectsSortMode.None))
            if (vol.profile != null && vol.profile.TryGet<UnityEngine.Rendering.HighDefinition.PathTracing>(out var pt)) pt.enable.Override(false);
        var hidden = new System.Collections.Generic.List<Renderer>(); int onLayer = 0;
        foreach (var rd in Object.FindObjectsByType<Renderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
        {
            if (rd.transform.IsChildOf(root.transform)) continue;
            if (rd.gameObject.layer == Layer) { rd.gameObject.layer = 0; onLayer++; }   // nothing else may share the cutaway layer
            if (rd.enabled) { rd.enabled = false; hidden.Add(rd); }
        }
        foreach (var L in Object.FindObjectsByType<Light>(FindObjectsSortMode.None)) L.enabled = false;   // unlit materials: lights not needed
        info.Append($"(hidden {hidden.Count} renderers, {onLayer} moved off layer {Layer}) ");
        // cameras
        var shots = new[] { ("cutaway_eye_34", new Vector3(20f, 16f, -30f)), ("cutaway_eye_side", new Vector3(34f, 2f, -9f)), ("cutaway_eye_front", new Vector3(10f, 8f, -40f)) };
        foreach (var (nm, pos) in shots)
        {
            var go = new GameObject("CutCam"); var cam = go.AddComponent<Camera>(); var hd = go.AddComponent<UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData>();
            cam.transform.position = eye.TransformPoint(pos); cam.transform.rotation = Quaternion.LookRotation(eye.TransformPoint(new Vector3(0, 0, -9f)) - cam.transform.position, eye.TransformDirection(Vector3.up));
            cam.fieldOfView = 32; cam.nearClipPlane = 1f; cam.farClipPlane = 500f; cam.cullingMask = 1 << Layer;
            hd.clearColorMode = UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = Color.white;
            var rt = new RenderTexture(a.width, a.height, 24, RenderTextureFormat.ARGB32); cam.targetTexture = rt; for (int i = 0; i < 4; i++) { cam.Render(); yield return null; }
            RenderTexture.active = rt; var tex = new Texture2D(a.width, a.height, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, a.width, a.height), 0, 0); tex.Apply(); RenderTexture.active = null;
            System.IO.Directory.CreateDirectory(a.outDir); System.IO.File.WriteAllBytes($"{a.outDir}/{nm}.png", tex.EncodeToPNG());
            // label anchors on the horizontal cut face (y = 0, x > 0) and the mm scale at the iris plane
            var e2 = new ForwardIris.Eye(); float Z(float d) => -e2.apex + d;
            var im2 = eye.GetComponentInChildren<IrisMorph>(true); float rp = im2 != null ? im2.pupilRadius : 3.3f;
            var anchors = new (string, Vector3)[] {
                ("cornea front", new Vector3(2.6f, 0, Z(ForwardIris.FrontDepth(e2, 2.6f)))), ("cornea back", new Vector3(2.2f, 0, Z(ForwardIris.BackDepth(e2, 2.2f)))),
                ("aqueous", new Vector3(1.6f, 0, Z(0.5f * (ForwardIris.BackDepth(e2, 1.6f) + 3.4f)))), ("pupil margin", new Vector3(rp, 0, Z(3.62f))),
                ("iris front", new Vector3(4.6f, 0, Z(3.52f))), ("iris back", new Vector3(4.6f, 0, Z(4.26f))), ("limbus", new Vector3(lim, 0, Z(ForwardIris.FrontDepth(e2, lim)))),
                ("sclera", new Vector3(8.5f, 0, -Mathf.Sqrt(144f - 72.25f))) };
            var sb = new System.Text.StringBuilder("{\"labels\":[");
            for (int k = 0; k < anchors.Length; k++) { var sp = cam.WorldToScreenPoint(eye.TransformPoint(anchors[k].Item2)); sb.Append($"{(k > 0 ? "," : "")}{{\"name\":\"{anchors[k].Item1}\",\"x\":{sp.x:F1},\"y\":{a.height - sp.y:F1},\"z\":{sp.z:F2}}}"); }
            var s0 = cam.WorldToScreenPoint(eye.TransformPoint(new Vector3(0, -2, -9f))); var s1 = cam.WorldToScreenPoint(eye.TransformPoint(new Vector3(0, -2, -9f) + Vector3.Cross(eye.InverseTransformDirection(cam.transform.forward), Vector3.up).normalized));
            sb.Append($"],\"px_per_mm\":{Vector2.Distance(s0, s1):F2}}}"); System.IO.File.WriteAllText($"{a.outDir}/{nm}.json", sb.ToString());
            cam.targetTexture = null; rt.Release(); Object.DestroyImmediate(go);
        }
        foreach (var rd in hidden) if (rd != null) rd.enabled = true;
        Object.DestroyImmediate(root);
        ctx.Result($"{{\"dir\":\"{a.outDir}\",\"limbusMm\":{lim},\"parts\":\"{info}CorneaFront CorneaBack\"}}");
    }
    static Mesh Revolve(System.Func<float, float> z, float rMax, int nr = 80, int na = 180)
    {
        var V = new System.Collections.Generic.List<Vector3>(); var T = new System.Collections.Generic.List<int>();
        for (int i = 0; i <= nr; i++) { float rr = rMax * i / nr; for (int j = 0; j < na; j++) { float ph = 2 * Mathf.PI * j / na; V.Add(new Vector3(rr * Mathf.Cos(ph), rr * Mathf.Sin(ph), z(rr))); } }
        for (int i = 0; i < nr; i++) for (int j = 0; j < na; j++) { int a0 = i * na + j, a1 = i * na + (j + 1) % na, b0 = a0 + na, b1 = a1 + na; T.AddRange(new[] { a0, b0, a1, a1, b0, b1 }); }
        var m = new Mesh { indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 }; m.SetVertices(V); m.SetTriangles(T, 0); return m;
    }
    // copy a mesh into the eye frame without the upper-temporal quarter, split into 8 flat-shade bins (unlit, double-sided)
    static void Add(Transform parent, string name, Mesh src, System.Func<Vector3, Vector3> toEye, Color c)
    {
        var v = src.vertices; var V = new Vector3[v.Length]; for (int i = 0; i < v.Length; i++) V[i] = toEye(v[i]);
        var bins = new System.Collections.Generic.List<int>[8]; for (int b = 0; b < 8; b++) bins[b] = new System.Collections.Generic.List<int>();
        for (int sm = 0; sm < src.subMeshCount; sm++)
        {
            var t = src.GetTriangles(sm);
            for (int i = 0; i + 2 < t.Length; i += 3)
            {
                Vector3 p0 = V[t[i]], p1 = V[t[i + 1]], p2 = V[t[i + 2]], cc = (p0 + p1 + p2) / 3f;
                if (cc.x > 0 && cc.y > 0) continue;   // the removed quarter
                var n = Vector3.Cross(p1 - p0, p2 - p0); if (n.sqrMagnitude < 1e-14f) continue; n.Normalize();
                float s = 0.35f + 0.65f * Mathf.Abs(Vector3.Dot(n, Ldir)); int b = Mathf.Clamp(Mathf.FloorToInt(s * 8f) - 1, 0, 7);
                bins[b].AddRange(new[] { t[i], t[i + 1], t[i + 2] });
            }
        }
        var m = new Mesh { indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 }; m.vertices = V; m.subMeshCount = 8;
        var mats = new Material[8];
        for (int b = 0; b < 8; b++) { m.SetTriangles(bins[b], b); float s = (b + 1.5f) / 8f; mats[b] = HdrpUtil.Unlit(new Color(c.r * s, c.g * s, c.b * s, 1f), true); }
        var go = new GameObject(name); go.layer = Layer; go.transform.SetParent(parent, false);
        go.AddComponent<MeshFilter>().sharedMesh = m; var mr = go.AddComponent<MeshRenderer>(); mr.sharedMaterials = mats; mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
    }
}

// Reproduce the Editor preview offline before anything is synced to Valentin: open the anatomical scene, render the Game view
// (VirtualCam) and an iris-only front view, before and after PreviewLook, with diagnostics (eye-frame positions/bounds).
public class PreviewTestJob : IIrisJob
{
    [System.Serializable] class In { public string scene = "Assets/Scenes/SMI_Head_Rig_Anatomical.unity"; public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/anatomy/preview_test";
        public float[] exposures = { -3f, -4.5f }; public string[] models = { "population_mean" }; public float[] pupils = { 3.29f }; public string texture = ""; public bool realEye = false; }
    public string Kind => "preview_test";
    static void SetExposure(float ev)
    {
        foreach (var vol in Object.FindObjectsByType<UnityEngine.Rendering.Volume>(FindObjectsSortMode.None))
            foreach (var prof in new[] { vol.sharedProfile, vol.HasInstantiatedProfile() ? vol.profile : null })
                if (prof != null && prof.TryGet<UnityEngine.Rendering.HighDefinition.Exposure>(out var ex)) { ex.mode.Override(UnityEngine.Rendering.HighDefinition.ExposureMode.Fixed); ex.fixedExposure.Override(ev); }
    }
    public System.Collections.IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(string.IsNullOrEmpty(ctx.InputJson) ? "{}" : ctx.InputJson) ?? new In();
        EditorSceneManager.OpenScene(a.scene, OpenSceneMode.Single); yield return null;
        var st = Object.FindFirstObjectByType<HeadRigState>(); System.IO.Directory.CreateDirectory(a.outDir);
        var log = new System.Text.StringBuilder("BEFORE: " + AnatomicalEye.Diag(st) + "\n");
        SetExposure(-3f); Shot(st.virtualCam, $"{a.outDir}/game_before_ev-3.png", 1451, 1080); FrontIrisOnly(st, $"{a.outDir}/front_before_ev-3.png");
        if (a.realEye) { st.irisR = ShadowMatchJob.DefaultLimbusMm; foreach (var m0 in st.eye.GetComponentsInChildren<IrisMorph>(true)) m0.irisRmm = st.irisR; AnatomicalEye.Apply(st, true); yield return null; log.Append("REAL EYE (scan cornea): " + AnatomicalEye.Diag(st) + "\n"); }
        var im = st.eye.GetComponentInChildren<IrisMorph>(true);
        if (!string.IsNullOrEmpty(a.texture) && System.IO.File.Exists(a.texture) && im != null)
        {   // the scene embeds the texture it was saved with: put the regenerated one on (a copy of) the iris material
            var tex = new Texture2D(2, 2); tex.LoadImage(System.IO.File.ReadAllBytes(a.texture)); var mr = im.GetComponent<MeshRenderer>(); var m = new Material(mr.sharedMaterial); m.SetTexture("_BaseColorMap", tex); mr.sharedMaterial = m;
            log.Append($"texture {a.texture}\n");
        }
        for (int k = 0; k < a.models.Length; k++)
        {
            if (im != null)
            {
                im.modelPath = $"D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models/{a.models[k]}.irm"; im.Load();
                im.pupilRadius = k < a.pupils.Length && a.pupils[k] > 0 ? a.pupils[k] : im.pupilRadius; im.Rebuild();
            }
            AnatomicalEye.PreviewLook(st); yield return null;
            log.Append($"{a.models[k]}: " + AnatomicalEye.Diag(st) + "\n");
            foreach (var ev in a.exposures)
            {
                SetExposure(ev); string tag = $"{a.models[k]}_ev{ev:0.#}";
                Shot(st.virtualCam, $"{a.outDir}/game_{tag}.png", 1451, 1080); FrontIrisOnly(st, $"{a.outDir}/front_{tag}.png"); BelowView(st, $"{a.outDir}/below_{tag}.png");
            }
        }
        System.IO.File.WriteAllText($"{a.outDir}/diag.txt", log.ToString());
        EditorSceneManager.OpenScene(a.scene, OpenSceneMode.Single);   // discard: nothing saved
        ctx.Result("{\"dir\":\"" + a.outDir + "\"}");
    }
    static void Shot(Camera cam, string path, int w, int h)
    {
        var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32); var old = cam.targetTexture; cam.targetTexture = rt;
        for (int i = 0; i < 3; i++) cam.Render();
        RenderTexture.active = rt; var tex = new Texture2D(w, h, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, w, h), 0, 0); tex.Apply(); RenderTexture.active = null;
        System.IO.File.WriteAllBytes(path, tex.EncodeToPNG()); cam.targetTexture = old; rt.Release(); Object.DestroyImmediate(tex);
    }
    static void BelowView(HeadRigState st, string path)
    {   // like Valentin's Scene view: close, pivot at the eye, ~15 deg below the axis, everything visible
        var go = new GameObject("BelowCam"); var cam = go.AddComponent<Camera>(); var hd = go.AddComponent<UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData>();
        var tgt = st.eye.TransformPoint(new Vector3(0, 0, -11f)); cam.transform.position = st.eye.TransformPoint(new Vector3(0, -7.5f, -11f - 28f));
        cam.transform.rotation = Quaternion.LookRotation(tgt - cam.transform.position, st.eye.TransformDirection(Vector3.up));
        cam.fieldOfView = 30; cam.nearClipPlane = 0.5f; cam.farClipPlane = 500f; hd.clearColorMode = UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = new Color(0.3f, 0.3f, 0.35f);
        Shot(cam, path, 1200, 900); Object.DestroyImmediate(go);
    }
    static void FrontIrisOnly(HeadRigState st, string path)
    {
        var hidden = new System.Collections.Generic.List<Renderer>();
        foreach (var rd in Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None)) if (rd.enabled && !rd.transform.IsChildOf(st.eye)) { rd.enabled = false; hidden.Add(rd); }
        var go = new GameObject("FrontCam"); var cam = go.AddComponent<Camera>(); var hd = go.AddComponent<UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData>();
        cam.transform.position = st.eye.TransformPoint(new Vector3(0, 0, -45f)); cam.transform.rotation = Quaternion.LookRotation(st.eye.TransformDirection(Vector3.forward), st.eye.TransformDirection(Vector3.up));
        cam.fieldOfView = 20; cam.nearClipPlane = 1f; cam.farClipPlane = 500f; hd.clearColorMode = UnityEngine.Rendering.HighDefinition.HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = new Color(0.3f, 0.3f, 0.35f);
        Shot(cam, path, 1000, 1000); Object.DestroyImmediate(go);
        foreach (var rd in hidden) if (rd != null) rd.enabled = true;
    }
}
