// HeadRigBuilder.cs -- ONE scene with the SMI goggle rig AND a real head: Assets/Scenes/SMI_Head_Rig.unity.
// Menu IrisStudy/Head rig/Build SMI head rig scene, or headless:
//   Unity.exe -batchmode -force-d3d12 -projectPath unity_eye -executeMethod HeadRigBuilder.Build -quit -logFile <log>
// Contents: the rig of RigBuilder (our eye: HDRP eye with the IOR-1.376 cornea shader, VirtualCam, goggles with the
// hot mirror, eye cup and SideCam, rim LEDs; optional lens-side LED via RigParams.ledAtLens), the rig's own lid
// shell hidden and replaced by Gawain's cropped left orbit (skin, lids with blendshapes, lashes, brow, tearline,
// caruncle), a depth-of-field volume for the M12 board lens, the BN_070622 L f531 picture as an optional overlay
// in VirtualCam, and HeadRigState holding the live parameters (edit them in IrisStudy/Head rig/Live controls).
// Gawain-derived assets live in Assets/ThirdParty/Gawain (git-ignored, licence); the scene is rebuilt from code.
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class HeadRigBuilder
{
    public const string ScenePath = "Assets/Scenes/SMI_Head_Rig.unity";
    const int GogglesLayer = 8, DofLayer = 9;

    [MenuItem("IrisStudy/Head rig/Build SMI head rig scene")]
    public static void Build()
    {
        if (!GawainHead.HaveAssets) GawainHead.ImportAssets();
        if (!GawainHead.HaveAssets) throw new System.Exception("Gawain assets missing (see GawainHead.Src)");
        var p = new RigParams { lidVisible = false };
        bool rt = HdrpUtil.RayTracingAvailable(out var why);
        if (!rt) Debug.LogWarning("HeadRigBuilder: no ray tracing (" + why + ")");
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var root = RigBuilder.Build(p, rt);
        root.name = "SMI_Head_Rig";
        var g = RigBuilder.Last;
        var vol = HdrpUtil.MakeVolume(p, root.transform);
        var lid = root.transform.Find("Lid"); if (lid != null) lid.gameObject.SetActive(false);    // Gawain's lids replace it
        var cam = root.transform.Find("VirtualCam").GetComponent<Camera>();
        HdrpUtil.SetCameraRayTracing(cam, rt);
        // SideCam at the temple sees the eye in the hot mirror: planar reflection probe on the plate (as RenderHarness "side")
        var goggles = root.transform.Find("Goggles");
        GoggleBuilder.AddMirrorProbe(p, goggles.Find("HotMirror"), rt);
        var sideCam = goggles.Find("SideCam").GetComponent<Camera>();
        HdrpUtil.SetCameraRayTracing(sideCam, rt);
        cam.tag = "MainCamera";
        foreach (var t in root.transform.Find("Goggles").GetComponentsInChildren<Transform>(true)) t.gameObject.layer = GogglesLayer;
        cam.cullingMask &= ~(1 << GogglesLayer);   // VirtualCam is the mirror image of SideCam: it stands outside the goggles

        var eye = root.transform.Find("Eye").gameObject;
        if (PrefabUtility.IsPartOfPrefabInstance(eye)) PrefabUtility.UnpackPrefabInstance(eye, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);

        // Gawain's cropped left orbit, aligned so his corneal apex is on our eye's apex ...
        var head = GawainHead.Build(root.transform, g.apexR);
        // ... then fitted to OUR eye: his eye centre onto ours and scaled about it so his lids rest on our 12 mm globe
        // (his lids were modelled around a larger eyeball and floated ~2 mm off ours), then a push-out pass so no lid
        // vertex is closer to our eye than half the tear-film gap. The cushion then seals on his skin.
        var eyeR = eye.GetComponentInChildren<MeshRenderer>();
        FitHeadToEye(head, eyeR, g.apexR, p.lidGap, out headScale, out headMedianGap);
        var faceCol = BakeCollider(head.head);
        var oldCup = goggles.Find("EyeCup"); if (oldCup != null) Object.DestroyImmediate(oldCup.gameObject);
        var cup = GoggleBuilder.BuildEyeCup(p, goggles, xy => FaceZ(faceCol, xy, p.cupFaceZ));
        foreach (var t in cup.GetComponentsInChildren<Transform>(true)) t.gameObject.layer = GogglesLayer;
        // LEDs must not sit inside his face: slide each one inward along its own direction from the cornea's centre of
        // curvature (keeps its glint) until it is 1.5 mm in front of the skin
        var cc = new Vector3(0, 0, -6f);
        foreach (var L in root.transform.Find("LEDs").GetComponentsInChildren<Light>(true))
        {
            var pos = L.transform.position; var d = (pos - cc).normalized; float dist = (pos - cc).magnitude;
            float skin = float.MaxValue;     // face skin only: hits more than 11 mm out (past the lids and canthus)
            foreach (var h in Physics.RaycastAll(new Ray(cc, d), dist + 1.5f)) if (h.collider == faceCol && h.distance > 11f) skin = Mathf.Min(skin, h.distance);
            if (skin < float.MaxValue && skin - 1.5f < dist)
            {
                L.transform.position = cc + d * (skin - 1.5f);
                Debug.Log($"HeadRigBuilder: {L.name} moved out of the skin: {pos} -> {L.transform.position}");
            }
        }
        Object.DestroyImmediate(faceCol.gameObject);

        // physical camera (1/3" sensor, M12 lens) + manual-range DOF (the scene is in mm: HDRP's physical DOF assumes metres)
        cam.usePhysicalProperties = true; cam.sensorSize = new Vector2(4.8f, 3.6f); cam.gateFit = Camera.GateFitMode.Vertical;
        float vf = p.camFovDeg; cam.focalLength = cam.sensorSize.y / 2f / Mathf.Tan(vf * Mathf.Deg2Rad / 2f);
        var dofGo = new GameObject("DOF (thin lens, manual ranges)"); dofGo.transform.SetParent(root.transform, false);
        dofGo.layer = DofLayer;                     // only the rig cameras (VirtualCam, SideCam) get the lens DOF, not the Scene view
        var dofVol = dofGo.AddComponent<Volume>(); dofVol.isGlobal = true; dofVol.priority = 1001;
        foreach (var c in root.GetComponentsInChildren<Camera>(true))
        {
            var hd = c.GetComponent<HDAdditionalCameraData>();
            if (hd != null) hd.volumeLayerMask |= 1 << DofLayer;
        }
        var dprof = ScriptableObject.CreateInstance<VolumeProfile>(); dprof.name = "HeadRigDOF"; dofVol.sharedProfile = dprof;
        var dof = dprof.Add<DepthOfField>(true); dof.focusMode.Override(DepthOfFieldMode.Manual);

        // reference overlay: BN f531 picture on a quad in front of VirtualCam (mirrored: VirtualCam is unflipped)
        Renderer overlay = null;
        var refTex = AssetDatabase.LoadAssetAtPath<Texture2D>(GawainHead.RefDst);
        if (refTex != null)
        {
            var q = GameObject.CreatePrimitive(PrimitiveType.Quad); Object.DestroyImmediate(q.GetComponent<Collider>());
            q.name = "ReferenceOverlay (BN_070622 L f531)"; q.transform.SetParent(cam.transform, false);
            float d = 2f, hgt = 2f * d * Mathf.Tan(vf * Mathf.Deg2Rad / 2f), wid = hgt * refTex.width / refTex.height;
            q.transform.localPosition = new Vector3(0, 0, d); q.transform.localScale = new Vector3(-wid, hgt, 1);   // negative x: mirror
            var m = new Material(Shader.Find("HDRP/Unlit")) { name = "ReferenceOverlay" };
            m.SetTexture("_UnlitColorMap", refTex); m.SetColor("_UnlitColor", new Color(1, 1, 1, 0.5f));
            m.SetFloat("_SurfaceType", 1f); m.SetFloat("_BlendMode", 0f); m.SetFloat("_DoubleSidedEnable", 1f);
            HDMaterial.ValidateMaterial(m);
            var r = q.GetComponent<MeshRenderer>(); r.sharedMaterial = m; r.shadowCastingMode = ShadowCastingMode.Off; r.enabled = false;
            overlay = r;
        }

        var st = root.AddComponent<HeadRigState>();
        st.head = head.head; st.lashes = head.lashes; st.headRoot = head.root; st.HeadRootBase = head.root.localPosition;
        st.eye = eye.transform; st.ledRoot = root.transform.Find("LEDs"); st.virtualCam = cam; st.overlay = overlay; st.dofVolume = dofVol;
        st.eyeMaterial = eye.GetComponentInChildren<MeshRenderer>().sharedMaterial; st.irisR = g.irisR; st.pupilR = p.pupilR;
        st.focusMm = p.camDist - g.irisZ;   // virtual camera -> iris plane (irisZ: iris plane in front of the eye centre, toward the camera)
        st.lashRest = head.lashRest; st.lashNearest = head.lashNearest;
        st.Apply();

        Persist(root, new[] { vol, dofVol });
        Directory.CreateDirectory("Assets/Scenes");
        var sv = SceneView.lastActiveSceneView;
        if (sv != null) { sv.pivot = Vector3.zero; sv.rotation = Quaternion.Euler(0, 0, 0); sv.size = 40f; sv.Repaint(); }
        Selection.activeGameObject = root;
        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
        Debug.Log($"HeadRigBuilder: saved {ScenePath}; head triangles {head.trisBefore} -> {head.trisAfter}, lashes {head.lashTris}");
        File.WriteAllText(Path.Combine(Application.dataPath, "../Logs/head_rig_build.json"),
            $"{{\"headScale\":{headScale},\"headMedianGapBefore\":{headMedianGap},\"trisBefore\":{head.trisBefore},\"trisAfter\":{head.trisAfter},\"lashTris\":{head.lashTris},\"apexR\":{g.apexR},\"irisR\":{g.irisR},\"irisZ\":{g.irisZ},\"rayTracing\":{(rt ? "true" : "false")}}}");
    }

    static float headScale = 1f, headMedianGap = float.NaN;

    // Gawain's eye centre in the rig frame (rig = 1000 * Rot180Y(gawain - E), E = his apex placed on ours)
    public static Vector3 GawainEyeCentre(float apexR) => new Vector3(0, 0, GawainHead.GApexL.z * 1000f - GawainHead.GEyeL.z * 1000f - apexR);

    // move his eye centre onto ours and scale the head about it so his lids REST on our eye: the scale is chosen so
    // that the median lid gap -- the first head surface beyond our eye surface (from 3 mm inside to 5 mm outside) along
    // rays from our eye centre over the front of the eye, the definition of the lid_gap job -- equals the tear film.
    // Scaling about the common centre keeps rays: with his centre at ours, a head point hit at distance t along a ray
    // is at s*t after scaling. Then lid vertices closer to our eye than gap/2 are pushed out to the tear film.
    static void FitHeadToEye(GawainHead.Built head, MeshRenderer eyeR, float apexR, float gap, out float scale, out float medianGapBefore)
    {
        var surf = new EyeSurface(eyeR);
        var cg = GawainEyeCentre(apexR);
        head.root.localScale = Vector3.one; head.root.localPosition = -cg;              // his centre at ours, unscaled
        var col = BakeCollider(head.head);
        var rays = new List<(float re, float[] t)>();
        for (float el = -40; el <= 40; el += 1f)
            for (float az = -45; az <= 45; az += 1f)
            {
                var d = Quaternion.Euler(-el, az, 0) * Vector3.back;
                float re = surf.Radius(d);
                if (float.IsNaN(re)) continue;
                var ts = Physics.RaycastAll(Vector3.zero, d, 40f).Where(h => h.collider == col).Select(h => h.distance).OrderBy(x => x).ToArray();
                if (ts.Length > 0) rays.Add((re, ts));
            }
        Object.DestroyImmediate(col.gameObject);
        float MedianGap(float s)
        {
            var g = new List<float>();
            foreach (var (re, ts) in rays)
                foreach (var t in ts) { float r = s * t; if (r > re - 3f && r < re + 5f) { g.Add(r - re); break; } }
            g.Sort();
            return g.Count > 20 ? g[g.Count / 2] : float.NaN;
        }
        medianGapBefore = MedianGap(1f);
        scale = 1f; float bestErr = float.MaxValue;
        for (float s = 0.75f; s <= 1.10f; s += 0.0025f)
        {
            float m = MedianGap(s);
            if (!float.IsNaN(m) && Mathf.Abs(m - gap) < bestErr) { bestErr = Mathf.Abs(m - gap); scale = s; }
        }
        head.root.localScale = Vector3.one * scale;
        head.root.localPosition = -scale * cg;
        Debug.Log($"HeadRigBuilder: head fitted to our eye: scale {scale:F4} (median lid gap {medianGapBefore:F3} mm at scale 1 with the centres matched -> {MedianGap(scale):F3} mm), {rays.Count} rays");

        // drape: every vertex in the contact zone over our eye (from 3 mm inside to 1.5 mm outside our eye surface) is
        // snapped to our surface + the tear film -- in the base mesh AND in each blendshape's full-weight shape, so the
        // lids rest on OUR globe in every lid state (his lids follow his own, larger globe). Blendshape deltas are
        // rewritten as (snapped shape - snapped base).
        var mesh = head.head.sharedMesh; var v = mesh.vertices; int n = v.Length;
        var M = head.root.localToWorldMatrix; var Mi = head.root.worldToLocalMatrix;
        Vector3 Snap(Vector3 local, out bool hit)
        {
            var w = M.MultiplyPoint3x4(local); hit = false;
            float re = surf.Radius(w.normalized);
            if (float.IsNaN(re)) return local;
            float r = w.magnitude;
            // + 0.06 mm: the flat lid triangles between snapped vertices dip slightly into the round eye
            if (r > re - 6f && r < re + 1.5f) { hit = true; return Mi.MultiplyPoint3x4(w.normalized * (re + gap + 0.06f)); }
            return local;
        }
        var vb = new Vector3[n]; int snapped = 0;
        for (int i = 0; i < n; i++) { vb[i] = Snap(v[i], out bool h); if (h) snapped++; }
        int shapes = mesh.blendShapeCount;
        var names = new string[shapes]; var frames = new List<(float w, Vector3[] dv, Vector3[] dn, Vector3[] dt)>[shapes];
        for (int sIdx = 0; sIdx < shapes; sIdx++)
        {
            names[sIdx] = mesh.GetBlendShapeName(sIdx); frames[sIdx] = new List<(float, Vector3[], Vector3[], Vector3[])>();
            // the last frame (full weight) is resampled into 10 frames (10 %, 20 %, ... 100 % of its weight), each
            // snapped: a linear blend between two snapped frames would cut a chord through our globe
            int last = mesh.GetBlendShapeFrameCount(sIdx) - 1;
            var dv0 = new Vector3[n]; var dn0 = new Vector3[n]; var dt0 = new Vector3[n];
            mesh.GetBlendShapeFrameVertices(sIdx, last, dv0, dn0, dt0);
            float wFull = mesh.GetBlendShapeFrameWeight(sIdx, last);
            for (int k = 1; k <= 10; k++)
            {
                float a = k / 10f;
                var dv = new Vector3[n]; var dn = new Vector3[n]; var dt = new Vector3[n];
                for (int i = 0; i < n; i++)
                {
                    dn[i] = dn0[i] * a; dt[i] = dt0[i] * a;
                    if (dv0[i] != Vector3.zero) dv[i] = Snap(v[i] + dv0[i] * a, out _) - vb[i];
                }
                frames[sIdx].Add((wFull * a, dv, dn, dt));
            }
        }
        mesh.vertices = vb;
        mesh.ClearBlendShapes();
        for (int sIdx = 0; sIdx < shapes; sIdx++) foreach (var fr in frames[sIdx]) mesh.AddBlendShapeFrame(names[sIdx], fr.w, fr.dv, fr.dn, fr.dt);
        mesh.RecalculateBounds();
        Debug.Log($"HeadRigBuilder: draped {snapped} head vertices onto our eye (+ the lid blendshapes)");
    }

    static MeshCollider BakeCollider(SkinnedMeshRenderer smr)
    {
        // bake WITHOUT scale and give the collider the renderer's full world transform: BakeMesh(useScale: true) does
        // not include the parents' scale (the head root is scaled to fit our eye)
        var baked = new Mesh(); smr.BakeMesh(baked, false);
        var go = new GameObject("tmpHeadCollider");
        go.transform.SetPositionAndRotation(smr.transform.position, smr.transform.rotation);
        go.transform.localScale = smr.transform.lossyScale;
        var c = go.AddComponent<MeshCollider>(); c.sharedMesh = baked;
        Physics.queriesHitBackfaces = true;
        Physics.SyncTransforms();
        return c;
    }

    // the face behind the cushion at (x, y): first skin hit looking back (+z) from in front; fallback the flat plane
    static float FaceZ(MeshCollider face, Vector2 xy, float fallback)
    {
        if (face.Raycast(new Ray(new Vector3(xy.x, xy.y, -80f), Vector3.forward), out var h, 200f)) return Mathf.Min(h.point.z - 0.3f, -2f);
        return fallback;
    }

    // generated meshes / materials / profiles referenced by the scene -> assets under the git-ignored Generated folder
    static void Persist(GameObject root, Volume[] vols)
    {
        var done = new HashSet<Object>(); int n = 0; string dir = GawainHead.Gen + "/Rig";
        if (Directory.Exists(dir)) AssetDatabase.DeleteAsset(dir);
        Directory.CreateDirectory(dir); AssetDatabase.Refresh();
        string Safe(string s) { foreach (var c in Path.GetInvalidFileNameChars()) s = s.Replace(c, '_'); return s.Replace(' ', '_'); }
        foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
            if (mf.sharedMesh != null && !AssetDatabase.Contains(mf.sharedMesh) && done.Add(mf.sharedMesh))
                AssetDatabase.CreateAsset(mf.sharedMesh, $"{dir}/{Safe(mf.name)}_{n++}.asset");
        foreach (var r in root.GetComponentsInChildren<Renderer>(true))
            foreach (var m in r.sharedMaterials)
            {
                if (m == null || AssetDatabase.Contains(m) || !done.Add(m)) continue;
                foreach (var prop in m.GetTexturePropertyNames())
                {
                    var t = m.GetTexture(prop);
                    if (t != null && !AssetDatabase.Contains(t) && done.Add(t)) AssetDatabase.CreateAsset(t, $"{dir}/{Safe(r.name)}_{Safe(prop)}_{n++}.asset");
                }
                AssetDatabase.CreateAsset(m, $"{dir}/{Safe(r.name)}_{n++}.mat");
            }
        foreach (var v in vols)
        {
            var prof = v.sharedProfile;
            if (prof == null || AssetDatabase.Contains(prof)) continue;
            AssetDatabase.CreateAsset(prof, $"{dir}/{Safe(v.name)}_profile_{n++}.asset");
            foreach (var c in prof.components) AssetDatabase.AddObjectToAsset(c, prof);
        }
    }

    // proxy for the interactive frame rate: VirtualCam renders at 1440x1080 (ray-traced shadows), ms per frame
    public static void Benchmark()
    {
        EditorSceneManager.OpenScene(ScenePath);
        var cam = GameObject.Find("VirtualCam").GetComponent<Camera>();
        var rt = new RenderTexture(1440, 1080, 24, RenderTextureFormat.ARGBHalf); cam.targetTexture = rt;
        for (int i = 0; i < 10; i++) cam.Render();
        var sw = System.Diagnostics.Stopwatch.StartNew(); int N = 60;
        for (int i = 0; i < N; i++) { cam.Render(); if (i % 10 == 9) { RenderTexture.active = rt; var t = new Texture2D(4, 4); t.ReadPixels(new Rect(0, 0, 4, 4), 0, 0); RenderTexture.active = null; } }
        double ms = sw.Elapsed.TotalMilliseconds / N;
        var st = Object.FindFirstObjectByType<HeadRigState>();
        var w0 = st.blinkL; var sw2 = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < 20; i++) { st.blinkL = i * 2f; st.Apply(); }
        double msApply = sw2.Elapsed.TotalMilliseconds / 20; st.blinkL = w0; st.Apply();
        cam.targetTexture = null; rt.Release();
        string json = "{\"msPerFrame\":" + ms.ToString("F2") + ",\"fps\":" + (1000 / ms).ToString("F1") + ",\"msPerLidSliderApply\":" + msApply.ToString("F2") + "}";
        File.WriteAllText(Path.Combine(Application.dataPath, "../Logs/head_rig_bench.json"), json);
        Debug.Log($"HeadRigBuilder.Benchmark: {ms:F1} ms/frame ({1000 / ms:F0} fps), lid slider apply {msApply:F1} ms");
    }

    // quick look (raster + ray-traced shadows, a few frames, light GPU load): VirtualCam with and without the reference
    // overlay, SideCam, and an outside view of head + goggles. PNGs into <project>/Logs/head_rig_preview_*.png
    public static void Preview()
    {
        EditorSceneManager.OpenScene(ScenePath);
        var st = Object.FindFirstObjectByType<HeadRigState>(); st.Apply();
        string dir = Path.Combine(Application.dataPath, "../Logs");
        void Shot(Camera c, string name, int w, int h, bool flip)
        {
            var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB); c.targetTexture = rt;
            for (int i = 0; i < 4; i++) c.Render();
            RenderTexture.active = rt; var t = new Texture2D(w, h, TextureFormat.RGB24, false); t.ReadPixels(new Rect(0, 0, w, h), 0, 0); t.Apply(); RenderTexture.active = null;
            c.targetTexture = null; rt.Release();
            if (flip) { var px = t.GetPixels32(); var o = new Color32[px.Length]; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) o[y * w + x] = px[y * w + (w - 1 - x)]; t.SetPixels32(o); t.Apply(); }
            File.WriteAllBytes(Path.Combine(dir, $"head_rig_preview_{name}.png"), t.EncodeToPNG());
        }
        var vc = st.virtualCam;
        Shot(vc, "virtualcam_mirrored_like_SMI", 960, 720, true);
        st.overlayOn = true; st.overlayAlpha = 0.5f; st.Apply();
        Shot(vc, "virtualcam_with_BN_overlay_mirrored", 960, 720, true);
        st.overlayOn = false; st.Apply();
        var side = GameObject.Find("SideCam")?.GetComponent<Camera>();
        if (side != null) Shot(side, "sidecam", 960, 720, false);
        var ov = new GameObject("tmp_overview").AddComponent<Camera>(); ov.gameObject.AddComponent<HDAdditionalCameraData>();
        ov.nearClipPlane = 1f; ov.farClipPlane = 2000f; ov.fieldOfView = 40f;
        ov.transform.position = new Vector3(-140f, 70f, -170f); ov.transform.LookAt(new Vector3(0, 0, -15f));
        var fl = new GameObject("tmp_light").AddComponent<Light>(); fl.type = LightType.Directional; fl.gameObject.AddComponent<HDAdditionalLightData>();
        fl.intensity = 3f; fl.transform.rotation = Quaternion.Euler(30, 30, 0);
        Shot(ov, "outside_view", 1200, 800, false);
        Object.DestroyImmediate(ov.gameObject); Object.DestroyImmediate(fl.gameObject);
        Debug.Log("HeadRigBuilder.Preview: wrote " + dir);
    }
}
