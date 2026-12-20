// ShadowMatchJob.cs -- render-server job "shadow_match": the LID + LASH shadow of SMI_Head_Rig vs BN_070622 L f531.
// Opens SMI_Head_Rig.unity (not saved back), then, in the rig frame (mm, eye centre at the origin, gaze -z,
// x = subject's LEFT, VirtualCam unflipped; the SMI picture is VirtualCam flipped left-right):
//  1. framing: VirtualCam at eye height 73 mm in front; FOV and aim fitted so the limbus (iris radius, iris plane)
//     projects to R 392 px and the pupil centre to picture (566, 506) in a 1451 x 1080 frame;
//  2. eye: geometric (SpikeBuilder: opaque sclera, refracting cornea IOR 1.376, iris disc) + a pupil disc;
//  3. lid: eye_blink_2 (or upr_lid_up_1) weight bisected so the lid's occluding edge crosses the pupil-centre column
//     at picture y = 225 (physics raycast against the baked head mesh);
//  4. lashes: upper lash cards rotated down/forward about their roots, lengthened, duplicated with jitter; NIR albedo,
//     semi-transparent (thin hair transmits NIR);
//  5. LEDs: emissive spheres (r 1 mm) on the rays that reflect the camera rays through BN's two glint pixels off the
//     cornea sphere (centre (0,0,-6) mm, R 7.85 mm), at distance d along each ray;
//  6. path tracing in short slices (per-frame 1 spp, chunks with different seeds); variants full / nolash / nolid.
// Outputs <outDir>/<tag>_<variant>.f32 (linear luminance, Unity order), <tag>_depth.f32 (ray distance, m), <tag>_geom.json.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public class ShadowMatchJob : IIrisJob
{
    [Serializable] public class In
    {
        public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/shadow_match";
        public string tag = "sm";
        public int width = 1451, height = 1080, spp = 1024, chunk = 32;
        public float dNasal = 20f, dTemporal = 20f, ledR = 1f;      // mm
        public float cdNasal = 45f, cdTemporal = 150f;              // LED intensity, candela (nasal ~0.3x: BN glint fit)
        public float cupAlbedo = 0.08f;                             // foam eye cup NIR reflectance (bounce light)
        public float lidTargetY = 225f;                             // picture y at the pupil-centre column; <= 0: Gawain's neutral lid
        public float lashTiltDeg = 20f, lashLength = 1.0f, lashJitterDeg = 8f, lashAlpha = 0.6f, lashGray = 0.1f;
        public int lashDup = 1;
        public float irisAlbedo = 0.3f, scleraAlbedo = 0.55f, skinAlbedo = 0.6f, pupilAlbedo = 0.03f;
        public float pupilFrac = 0.57f;                             // physical pupil / iris radius (cornea magnifies ~1.13x)
        public string variants = "full,nolash,nolid";
        public bool depth = true;
    }
    [Serializable] class Out { public string tag; public float fovDeg, lidWeight, lidY; public string lidShape; public Vector3 ledNasal, ledTemporal; public float dNasal, dTemporal, dMaxNasal, dMaxTemporal; public int lashCards, lashCardsAfter; public float seconds; public string files; }

    public string Kind => "shadow_match";
    const int GogglesLayer = 8;
    const float W0 = 1451f, H0 = 1080f;
    static readonly Vector2 PupilPic = new Vector2(566.04f, 505.91f);
    static readonly Vector2[] GlintPic = { new Vector2(772.54f, 520.01f), new Vector2(293.37f, 549.02f) };   // nasal, temporal (mirrored picture)
    static readonly Vector3 CorneaC = new Vector3(0, 0, -6f); const float CorneaR = 7.85f;

    // picture (mirrored, y down, 1451 x 1080) -> unmirrored Unity screen (y up) at the render size
    static Vector2 PicToScreen(Vector2 p, int w, int h) => new Vector2((W0 - 1 - p.x) * w / W0, (H0 - p.y) * h / H0);

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        var o = new Out { tag = a.tag }; double t0 = JobFiles.Now();
        Directory.CreateDirectory(a.outDir);
        EditorSceneManager.OpenScene(HeadRigBuilder.ScenePath);
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>();
        st.overlayOn = false; st.dofOn = false; st.gazeX = st.gazeY = 0; st.Apply();
        var root = st.transform; var cam = st.virtualCam;
        var p = new RigParams();
        var g = RigBuilder.Last;   // may be null after a domain reload: use the build info instead
        float irisZ = 11.84824f, irisR = st.irisR;
        var bi = Path.Combine(Application.dataPath, "../Logs/head_rig_build.json");
        if (File.Exists(bi)) { var b = JsonUtility.FromJson<BuildInfo>(File.ReadAllText(bi)); if (b != null && b.irisZ > 0) irisZ = b.irisZ; }

        // ---- 2. geometric eye + pupil ----
        var eyeR = st.eye.GetComponentInChildren<MeshRenderer>();
        SpikeBuilder.GeometricEye(p, eyeR, false);
        var irisGeo = eyeR.transform.Find("IrisGeo"); irisGeo.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(a.irisAlbedo));
        var scl = eyeR.transform.Find("ScleraGeo"); scl.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(a.scleraAlbedo), 0.5f);
        var pup = GameObject.CreatePrimitive(PrimitiveType.Quad); UnityEngine.Object.DestroyImmediate(pup.GetComponent<Collider>());
        pup.name = "PupilGeo"; pup.transform.SetParent(eyeR.transform, false);
        pup.GetComponent<MeshFilter>().sharedMesh = irisGeo.GetComponent<MeshFilter>().sharedMesh;
        pup.transform.localPosition = irisGeo.localPosition + new Vector3(0, 0, 0.0005f); pup.transform.localScale = Vector3.one * a.pupilFrac;
        pup.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(a.pupilAlbedo));
        foreach (var r in new[] { irisGeo, scl, pup.transform }) if (!r.GetComponent<MeshCollider>()) r.gameObject.AddComponent<MeshCollider>();
        // the path tracer's shadow (NEE) rays do not refract: let them pass the cornea (camera rays still refract)
        eyeR.transform.Find("CorneaGeo").GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;
        // goggles: keep the foam eye cup (bounce light, its aperture frames the view), drop the plate and housing
        // (VirtualCam is the unfolded optical path through the hot mirror)
        var gog = root.Find("Goggles");
        foreach (var r in gog.GetComponentsInChildren<Renderer>(true)) if (r.GetComponentInParent<Transform>().name != "Foam" && !r.transform.IsChildOf(gog.Find("EyeCup"))) r.enabled = false;
        foreach (var r in gog.Find("EyeCup").GetComponentsInChildren<Renderer>(true)) r.sharedMaterial = HdrpUtil.Lit(Gray(a.cupAlbedo), 0.2f, 0f, true);

        // ---- materials (NIR, flat albedos so the profile normalisation means something) ----
        var skin = st.head.sharedMaterial = new Material(st.head.sharedMaterial);
        skin.SetTexture("_BaseColorMap", null); skin.SetColor("_BaseColor", Gray(a.skinAlbedo)); HDMaterial.ValidateMaterial(skin);
        foreach (var r in st.headRoot.GetComponentsInChildren<MeshRenderer>())
            if (r.name == "Brow" || r.name == "Tearline" || r.name == "Caruncle") { var m = new Material(r.sharedMaterial); m.SetColor("_BaseColor", Gray(r.name == "Brow" ? a.lashGray : a.skinAlbedo * 0.8f)); HDMaterial.ValidateMaterial(m); r.sharedMaterial = m; }

        // ---- 1. framing ----
        cam.usePhysicalProperties = false;
        cam.transform.localPosition = new Vector3(0, 0, -73f); cam.transform.localRotation = Quaternion.identity;
        var rtFit = new RenderTexture(a.width, a.height, 24); cam.targetTexture = rtFit;
        var irisC = root.TransformPoint(new Vector3(0, 0, -irisZ));
        var tgt = PicToScreen(PupilPic, a.width, a.height); float limbTgt = 392f * a.height / H0;
        for (int it = 0; it < 15; it++)
        {
            var s0 = cam.WorldToScreenPoint(irisC); float r = 0;
            for (int k = 0; k < 16; k++) { float an = k * Mathf.PI / 8; r += ((Vector2)cam.WorldToScreenPoint(irisC + root.TransformVector(new Vector3(Mathf.Cos(an), Mathf.Sin(an), 0) * irisR)) - (Vector2)s0).magnitude / 16; }
            cam.fieldOfView = 2 * Mathf.Atan(Mathf.Tan(cam.fieldOfView * Mathf.Deg2Rad / 2) * r / limbTgt) * Mathf.Rad2Deg;
            var sp = cam.WorldToScreenPoint(irisC); float f = a.height / 2f / Mathf.Tan(cam.fieldOfView * Mathf.Deg2Rad / 2);
            cam.transform.Rotate(Vector3.up, Mathf.Atan((sp.x - tgt.x) / f) * Mathf.Rad2Deg, Space.Self);
            cam.transform.Rotate(Vector3.right, -Mathf.Atan((sp.y - tgt.y) / f) * Mathf.Rad2Deg, Space.Self);
        }
        o.fovDeg = cam.fieldOfView;
        yield return null;

        // ---- 3. lid: bisect the blendshape weight on the occluding edge at the pupil-centre column ----
        var headCol = st.head.gameObject.GetComponent<MeshCollider>(); if (headCol == null) headCol = st.head.gameObject.AddComponent<MeshCollider>();
        var baked = new Mesh();
        float LidY(float w)
        {
            st.blinkL = Mathf.Max(0, w); st.upperLidUpL = Mathf.Max(0, -w); st.Apply();
            st.head.BakeMesh(baked, true); headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms();
            for (float y = tgt.y; y < a.height; y += 0.5f)
            {
                var ray = cam.ScreenPointToRay(new Vector3(tgt.x, y, 0));
                if (Physics.Raycast(ray, out var hit, 500f) && hit.collider == headCol) return (a.height - y) * H0 / a.height;
            }
            return -1f;
        }
        float lo = -100, hi = 100, wgt = 0, ly = 0;
        if (a.lidTargetY > 0) for (int it = 0; it < 16; it++) { wgt = (lo + hi) / 2; ly = LidY(wgt); if (ly < 0 || ly > a.lidTargetY) hi = wgt; else lo = wgt; }
        o.lidWeight = Mathf.Abs(wgt); o.lidShape = wgt >= 0 ? "eye_blink_2" : "upr_lid_up_1"; o.lidY = LidY(wgt);
        ctx.Progress(0.1f, $"lid {o.lidShape} {o.lidWeight:F1} -> y {o.lidY:F1}");
        yield return null;

        // ---- 4. lashes ----
        var lashMf = st.lashes; var lashMesh = UnityEngine.Object.Instantiate(lashMf.sharedMesh);
        st.lashRest = null;                                             // freeze the lid-followed lashes
        LashEdit(lashMesh, a, out o.lashCards, out o.lashCardsAfter);
        lashMf.sharedMesh = lashMesh;
        var lm = new Material(lashMf.GetComponent<MeshRenderer>().sharedMaterial);
        HDMaterial.SetSurfaceType(lm, true); lm.SetFloat("_BlendMode", 0f); HDMaterial.SetAlphaClipping(lm, true); HDMaterial.SetAlphaCutoff(lm, 0.15f);
        lm.SetColor("_BaseColor", new Color(a.lashGray, a.lashGray, a.lashGray, a.lashAlpha)); HDMaterial.ValidateMaterial(lm);
        lashMf.GetComponent<MeshRenderer>().sharedMaterial = lm;
        if (!lashMf.GetComponent<MeshCollider>()) lashMf.gameObject.AddComponent<MeshCollider>().sharedMesh = lashMesh;
        Physics.SyncTransforms();

        // ---- 5. LEDs: emitters on the glint reflection rays ----
        foreach (var L in st.ledRoot.GetComponentsInChildren<Light>()) L.gameObject.SetActive(false);
        var leds = new List<(string, Vector3)>();
        for (int i = 0; i < 2; i++)
        {
            var s = PicToScreen(GlintPic[i], a.width, a.height);
            var rayW = cam.ScreenPointToRay(new Vector3(s.x, s.y, 0));
            var oL = root.InverseTransformPoint(rayW.origin); var dL = root.InverseTransformDirection(rayW.direction).normalized;
            var oc = oL - CorneaC; float bq = Vector3.Dot(oc, dL), cq = oc.sqrMagnitude - CorneaR * CorneaR, disc = bq * bq - cq;
            if (disc < 0) throw new Exception("glint ray misses the cornea sphere");
            var P = oL + (-bq - Mathf.Sqrt(disc)) * dL; var N = (P - CorneaC).normalized; var R = Vector3.Reflect(dL, N);
            // the LED must sit inside the foam eye cup (in front of the face, behind the cup's front wall, inside the tube)
            float dMax = 0; for (float dd = 1; dd < 60; dd += 0.1f) { var q = P + R * dd; if (q.z < p.cupFrontZ + 1.5f || new Vector2(q.x, q.y).magnitude > p.cupRadius - 1f) break; dMax = dd; }
            float d = i == 0 ? a.dNasal : a.dTemporal; if (d <= 0 || d > dMax) d = dMax;
            if (i == 0) { o.dMaxNasal = dMax; o.dNasal = d; } else { o.dMaxTemporal = dMax; o.dTemporal = d; }
            var pos = P + R * d;
            leds.Add((i == 0 ? "nasal" : "temporal", pos));
            // spherical light (radius ledR): next-event estimation in the path tracer -> penumbrae + multi-bounce GI
            HdrpUtil.PointLight("LED_" + leds[i].Item1, pos, i == 0 ? a.cdNasal : a.cdTemporal, a.ledR, true, root);
        }
        o.ledNasal = leds[0].Item2; o.ledTemporal = leds[1].Item2;

        // ---- geometry + depth for the post-render optics ----
        cam.targetTexture = null; rtFit.Release();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        string V(Vector3 v) => string.Format(inv, "[{0},{1},{2}]", v.x / 1000f, v.y / 1000f, v.z / 1000f);   // metres (optics.py)
        string Vd(Vector3 v) => string.Format(inv, "[{0},{1},{2}]", v.x, v.y, v.z);
        File.WriteAllText(Path.Combine(a.outDir, a.tag + "_geom.json"),
            "{" + $"\"W\":{a.width},\"H\":{a.height},\"vfov\":{cam.fieldOfView.ToString(inv)},\"cam_pos\":{V(root.InverseTransformPoint(cam.transform.position))}," +
            $"\"cam_fwd\":{Vd(root.InverseTransformDirection(cam.transform.forward))},\"cam_up\":{Vd(root.InverseTransformDirection(cam.transform.up))},\"cam_right\":{Vd(root.InverseTransformDirection(cam.transform.right))}," +
            $"\"cornea_c\":{V(CorneaC)},\"cornea_r\":{(CorneaR / 1000f).ToString(inv)},\"eye_c\":[0,0,0],\"apex\":{V(new Vector3(0, 0, -13.85f))},\"iris_z_mm\":{irisZ.ToString(inv)},\"zCap\":0.0," +
            $"\"leds\":[{{\"name\":\"LED_nasal\",\"pos\":{V(o.ledNasal)},\"r\":{(a.ledR / 1000f).ToString(inv)}}},{{\"name\":\"LED_temporal\",\"pos\":{V(o.ledTemporal)},\"r\":{(a.ledR / 1000f).ToString(inv)}}}]" + "}");
        if (a.depth)
        {
            headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms();
            var buf = new byte[a.width * a.height * 4]; var rtD = new RenderTexture(a.width, a.height, 24); cam.targetTexture = rtD;
            for (int y = 0; y < a.height; y++)
            {
                for (int x = 0; x < a.width; x++)
                {
                    var ray = cam.ScreenPointToRay(new Vector3(x + 0.5f, y + 0.5f, 0));
                    float dd = Physics.Raycast(ray, out var hit, 500f) ? hit.distance / 1000f : 1f;
                    BitConverter.GetBytes(dd).CopyTo(buf, (y * a.width + x) * 4);
                }
                if (y % 120 == 0) yield return null;
            }
            cam.targetTexture = null; rtD.Release();
            File.WriteAllBytes(Path.Combine(a.outDir, a.tag + "_depth.f32"), buf);
        }

        // ---- 6. path tracing ----
        var vol = root.GetComponentsInChildren<Volume>().First(v => v.name == "GlobalVolume");
        vol.sharedProfile = UnityEngine.Object.Instantiate(vol.sharedProfile);
        SpikeBuilder.EnablePathTracing(vol, a.chunk);
        vol.sharedProfile.TryGet<PathTracing>(out var pt);
        pt.maximumDepth.Override(6);                    // multi-bounce: occlusion of inter-reflected light under the lid
        pt.seedMode.Override(SeedMode.Custom); pt.maximumIntensity.Override(50f);
        cam.cullingMask |= 1 << GogglesLayer;
        HdrpUtil.SetCameraRayTracing(cam, true);
        var files = new List<string>();
        var lidRenderers = st.head.GetComponentsInChildren<Renderer>();
        foreach (var variant in a.variants.Split(','))
        {
            lashMf.GetComponent<MeshRenderer>().enabled = variant != "nolash" && variant != "nolid";
            st.head.enabled = variant != "nolid";
            var acc = new float[a.width * a.height]; int nChunks = Mathf.Max(1, a.spp / a.chunk);
            var rt = new RenderTexture(a.width, a.height, 24, UnityEngine.Experimental.Rendering.GraphicsFormat.R32G32B32A32_SFloat); rt.Create(); cam.targetTexture = rt;
            cam.Render();
            var hdrp = RenderPipelineManager.currentPipeline as HDRenderPipeline;
            for (int c = 0; c < nChunks; c++)
            {
                if (ctx.CancelRequested) throw new OperationCanceledException("shadow_match cancelled");
                pt.customSeed.Override(1000 + 7919 * c);
                hdrp.ResetPathTracing(); hdrp.BeginRecording(a.chunk, 1f, 0f, 1f);
                for (int i = 0; i < a.chunk + 1; i++) { hdrp.PrepareNewSubFrame(); cam.Render(); }
                hdrp.EndRecording();
                RenderTexture.active = rt; var tc = new Texture2D(a.width, a.height, TextureFormat.RGBAFloat, false, true);
                tc.ReadPixels(new Rect(0, 0, a.width, a.height), 0, 0); tc.Apply(); RenderTexture.active = null;
                var px = tc.GetPixels(); UnityEngine.Object.DestroyImmediate(tc);
                for (int i = 0; i < px.Length; i++) acc[i] += 0.2126f * px[i].r + 0.7152f * px[i].g + 0.0722f * px[i].b;
                ctx.Progress(0.2f + 0.8f * (files.Count + (c + 1f) / nChunks) / a.variants.Split(',').Length, $"{variant}: chunk {c + 1}/{nChunks}");
                yield return null;
            }
            cam.targetTexture = null; rt.Release();
            var buf = new byte[acc.Length * 4];
            for (int i = 0; i < acc.Length; i++) BitConverter.GetBytes(acc[i] / nChunks).CopyTo(buf, i * 4);
            var fn = Path.Combine(a.outDir, $"{a.tag}_{variant}.f32"); File.WriteAllBytes(fn, buf); files.Add(fn);
        }
        o.files = string.Join(";", files); o.seconds = (float)(JobFiles.Now() - t0);
        ctx.Result(JsonUtility.ToJson(o));
    }

    [Serializable] class BuildInfo { public float irisZ, irisR, apexR; }
    static Color Gray(float v) => new Color(v, v, v, 1);

    // lash cards = connected components of the lash mesh. Upper-lid cards (root above the eye centre): rotated toward
    // -y (down) about the axis cross(dir, down) by tiltDeg, scaled by lashLength about the root, duplicated lashDup
    // times with random tilt/twist jitter and a small shift along the lid. Lower lashes unchanged.
    static void LashEdit(Mesh m, In a, out int nCards, out int nAfter)
    {
        var v = m.vertices; var uv = m.uv; var n = m.normals; var t = m.triangles;
        var parent = Enumerable.Range(0, v.Length).ToArray();
        int Find(int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
        for (int i = 0; i < t.Length; i += 3) { int r0 = Find(t[i]); parent[Find(t[i + 1])] = r0; parent[Find(t[i + 2])] = r0; }
        // weld coincident positions too (cards may be split by UV seams)
        var groups = Enumerable.Range(0, v.Length).GroupBy(Find).Select(gr => gr.ToArray()).ToList();
        nCards = groups.Count;
        var V = new List<Vector3>(); var UV = new List<Vector2>(); var N = new List<Vector3>(); var T = new List<int>();
        var rng = new System.Random(7);
        var triByGroup = new Dictionary<int, List<int>>();
        for (int i = 0; i < t.Length; i += 3) { int gr = Find(t[i]); if (!triByGroup.TryGetValue(gr, out var l)) triByGroup[gr] = l = new List<int>(); l.Add(i); }
        int cards = 0;
        foreach (var gr in groups)
        {
            int key = Find(gr[0]); if (!triByGroup.ContainsKey(key)) continue;
            var root = gr.OrderBy(i => v[i].magnitude).First();          // the lash base is the card point nearest the eye centre
            Vector3 r0 = v[root]; var tip = gr.OrderByDescending(i => (v[i] - r0).sqrMagnitude).First();
            bool upper = r0.y > 1.0f;
            int copies = upper ? 1 + a.lashDup : 1;
            for (int c = 0; c < copies; c++)
            {
                Quaternion q = Quaternion.identity; float s = 1f; Vector3 shift = Vector3.zero;
                if (upper)
                {
                    var dir = (v[tip] - r0).normalized; var axis = Vector3.Cross(dir, Vector3.down);
                    if (axis.sqrMagnitude < 1e-6f) axis = Vector3.right; axis.Normalize();
                    float jt = c == 0 ? 0 : (float)(rng.NextDouble() * 2 - 1) * a.lashJitterDeg;
                    float tw = c == 0 ? 0 : (float)(rng.NextDouble() * 2 - 1) * a.lashJitterDeg;
                    q = Quaternion.AngleAxis(tw, dir) * Quaternion.AngleAxis(a.lashTiltDeg + jt, axis);
                    s = a.lashLength * (c == 0 ? 1f : 0.85f + 0.3f * (float)rng.NextDouble());
                    if (c > 0) shift = new Vector3((float)(rng.NextDouble() * 2 - 1) * 0.35f, 0, 0);
                }
                var map = new Dictionary<int, int>();
                foreach (var i in gr) { map[i] = V.Count; V.Add(r0 + shift + q * ((v[i] - r0) * s)); UV.Add(uv.Length == v.Length ? uv[i] : Vector2.zero); N.Add(n.Length == v.Length ? q * n[i] : Vector3.up); }
                foreach (var ti in triByGroup[key]) { T.Add(map[t[ti]]); T.Add(map[t[ti + 1]]); T.Add(map[t[ti + 2]]); }
                cards++;
            }
        }
        nAfter = cards;
        m.Clear(); m.indexFormat = IndexFormat.UInt32; m.SetVertices(V); m.SetUVs(0, UV); m.SetNormals(N); m.SetTriangles(T, 0); m.RecalculateBounds(); m.RecalculateTangents();
    }
}
