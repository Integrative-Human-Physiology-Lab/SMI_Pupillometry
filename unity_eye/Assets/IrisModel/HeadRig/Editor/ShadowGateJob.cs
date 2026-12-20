// ShadowGateJob.cs -- render-server job "shadow_gate": the PERMANENT check that lid and lash shadows land ON the eye
// (the model exists for them). Runs on a saved scene (SMI_Rig or SMI_Head_Rig), in the ray-traced real-time renderer
// or the path tracer, with the eye shader or the geometric eye (refracting cornea mesh + iris disc + sclera):
//   (a) lid: the lid (SMI_Rig: our shell lid; SMI_Head_Rig: Gawain's head + lashes, upper lid lowered over the iris
//       top) on vs hidden, lit by a TEST light above-front of the eye (scene LEDs off): the iris band within 1 mm
//       below the margin, 3.6 mm left/right of the centre (beside the pupil), must be darker with the lid. The same
//       band with the scene's own LEDs is reported as information (rim LEDs at eye level hardly shadow it);
//   (b) a lash card (alpha-clipped stripes) half-way between the nasal LED and a point on the iris;
//   (c) the same for a point on the sclera.
// It reports the intensity drops; the Python gate asserts them. Input:
//   {"kind":"shadow_gate","scene":"Assets/Scenes/SMI_Head_Rig.unity","renderer":"raytraced"|"pathtraced",
//    "eye":"shader"|"geometric","outDir":"...","width":720,"height":540,"blink":35,"ptSamples":512}
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public class ShadowGateJob : IIrisJob
{
    [Serializable] class In
    {
        public string scene = "Assets/Scenes/SMI_Rig.unity", renderer = "raytraced", eye = "shader";
        public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/shadow_gate";
        public int width = 720, height = 540, ptSamples = 512; public float blink = 35f, emitterRadiance = 30f;
        public string camera = "rig";   // "rig": VirtualCam as built (custom frame settings); "default": a plain HDRP camera at
                                        // the same pose with the project's DEFAULT frame settings (what the Scene/Game views use)
    }
    [Serializable] public class Out
    {
        public string scene, renderer, eye;
        public float lidBandWith, lidBandWithout, lidDrop; public int lidBandPixels, marginRow;
        public float sceneLedLidDrop;    // the same band with the scene's own LEDs (information: rim LEDs at eye level
                                         // light the iris below the margin from the side, under the lid)
        public float lashIrisWith, lashIrisWithout, lashIrisDrop, lashScleraWith, lashScleraWithout, lashScleraDrop;
        public string ledUsed; public List<string> images = new List<string>();
    }
    public string Kind => "shadow_gate";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        Directory.CreateDirectory(a.outDir);
        EditorSceneManager.OpenScene(a.scene, OpenSceneMode.Single);
        UnityEditor.ShaderUtil.allowAsyncCompilation = false;
        var o = new Out { scene = a.scene, renderer = a.renderer, eye = a.eye };
        string tag = $"{Path.GetFileNameWithoutExtension(a.scene)}_{a.renderer}_{a.eye}_{a.camera}";

        // ---- the scene's parts ----
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>();
        var cams = UnityEngine.Object.FindObjectsByType<Camera>(FindObjectsInactive.Include);
        var cam = cams.First(c => c.name == "VirtualCam");
        cam.usePhysicalProperties = false;                                   // plain pinhole for the gate
        if (a.camera == "default")
        {
            var g = new GameObject("GateDefaultCam"); var c2 = g.AddComponent<Camera>();
            g.transform.SetPositionAndRotation(cam.transform.position, cam.transform.rotation);
            c2.fieldOfView = cam.fieldOfView; c2.nearClipPlane = cam.nearClipPlane; c2.farClipPlane = cam.farClipPlane; c2.cullingMask = cam.cullingMask;
            var hd = g.AddComponent<HDAdditionalCameraData>(); hd.clearColorMode = HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = Color.black;
            g.transform.SetParent(cam.transform.parent, true);
            cam = c2;
        }
        var rigRoot = cam.transform.parent;
        var eyeR = rigRoot.Find("Eye").GetComponentInChildren<MeshRenderer>();
        var leds = rigRoot.Find("LEDs").GetComponentsInChildren<Light>().Where(l => l.enabled).ToList();
        var nasal = leds.FirstOrDefault(l => l.name.Contains("nasal")) ?? leds[0];
        o.ledUsed = nasal.name;
        var gog = rigRoot.Find("Goggles");
        if (gog != null)                                                     // the virtual view: no plate, no housing
            foreach (var r in gog.GetComponentsInChildren<Renderer>(true))
                if (!r.transform.IsChildOf(gog.Find("EyeCup") ?? gog)) r.enabled = false;
        if (st != null && st.overlay != null) st.overlay.enabled = false;
        if (st != null && st.dofVolume != null) st.dofVolume.enabled = false;  // no lens blur in the gate
        bool rt = HdrpUtil.RayTracingAvailable(out _);
        if (a.camera != "default") HdrpUtil.SetCameraRayTracing(cam, rt);
        // lid parts: SMI_Head_Rig = Gawain's head + lashes (+ brow, tearline, caruncle); SMI_Rig = our shell lid
        var lidRenderers = new List<Renderer>();
        if (st != null && st.headRoot != null) lidRenderers.AddRange(st.headRoot.GetComponentsInChildren<Renderer>(true));
        var shellLid = rigRoot.Find("Lid");
        if (shellLid != null && shellLid.gameObject.activeSelf) lidRenderers.AddRange(shellLid.GetComponentsInChildren<Renderer>(true));
        if (st != null) { st.blinkL = a.blink; st.upperLidUpL = 0; st.Apply(); }   // upper lid over the iris top

        // ---- variants ----
        var p = new RigParams { emitterRadiance = a.emitterRadiance, ptSamples = a.ptSamples };
        if (a.eye == "geometric") SpikeBuilder.GeometricEye(p, eyeR, false);
        if (a.renderer == "pathtraced")
        {
            if (!rt) throw new Exception("path tracing needs DXR");
            SpikeBuilder.EmissiveLeds(p, rigRoot.Find("LEDs"));
            var vol = UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsInactive.Exclude).OrderByDescending(v => v.priority).First();
            SpikeBuilder.EnablePathTracing(vol, a.ptSamples);
        }
        Color[] Render(string name)
        {
            var px = a.renderer == "pathtraced" ? HdrpUtil.RenderPathTraced(cam, a.width, a.height, a.ptSamples)
                                                : HdrpUtil.RenderFloat(cam, a.width, a.height, 8);
            var f = Path.Combine(a.outDir, $"{tag}_{name}.png"); HdrpUtil.SavePng(px, a.width, a.height, f); o.images.Add(f);
            return px;
        }
        float Lum(Color c) => (c.r + c.g + c.b) / 3f;

        // ---- (a) lid band, lit by a TEST light above and in front of the eye (the lid must shadow the iris below the
        //      margin for it); the scene's LEDs off. Then the same band with the scene's LEDs, for information. ----
        var sceneLights = rigRoot.Find("LEDs").GetComponentsInChildren<Light>(true).Where(l => l.enabled).ToList();
        var sceneEmitters = rigRoot.Find("LEDs").GetComponentsInChildren<MeshRenderer>(true).Where(r => r.enabled).ToList();
        var gatePos = rigRoot.TransformPoint(new Vector3(2f, 9f, -26f));
        GameObject gateLight;
        if (a.renderer == "pathtraced")
        {
            gateLight = GameObject.CreatePrimitive(PrimitiveType.Sphere); UnityEngine.Object.DestroyImmediate(gateLight.GetComponent<Collider>());
            gateLight.transform.position = gatePos; gateLight.transform.localScale = Vector3.one * 1.5f;
            gateLight.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Unlit(Color.white * a.emitterRadiance);
            gateLight.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;
        }
        else gateLight = HdrpUtil.PointLight("GateLidLight", gatePos, 150f, 0.5f, rt && a.camera != "default" || rt, null).gameObject;
        foreach (var l in sceneLights) l.enabled = false;
        foreach (var r in sceneEmitters) r.enabled = false;
        ctx.Progress(0.05f, "shadow_gate: lid on");
        var withLid = Render("lid_on");
        yield return null;
        // margin row: seg of the lid (unlit) at the pupil-centre column, from the projected eye centre upward
        var saved = lidRenderers.Select(r => (r, r.sharedMaterial, r.enabled)).ToList();
        var eyeSaved = new List<(Renderer, Material)>();
        var white = HdrpUtil.Unlit(Color.white); var black = HdrpUtil.Unlit(Color.black);
        foreach (var r in lidRenderers) r.sharedMaterial = white;
        foreach (var r in rigRoot.GetComponentsInChildren<Renderer>()) if (!lidRenderers.Contains(r) && r.enabled) { eyeSaved.Add((r, r.sharedMaterial)); r.sharedMaterial = black; }
        var seg = HdrpUtil.RenderFloat(cam, a.width, a.height, 1);
        foreach (var (r, m, on) in saved) { r.sharedMaterial = m; r.enabled = on; }
        foreach (var (r, m) in eyeSaved) r.sharedMaterial = m;
        var eyeC = cam.WorldToScreenPoint(eyeR.transform.parent.position);    // Eye root = eye centre
        int col0 = Mathf.RoundToInt(eyeC.x), row0 = Mathf.RoundToInt(eyeC.y); // Unity screen: y up = texture row index
        foreach (var r in lidRenderers) r.enabled = false;
        ctx.Progress(0.3f, "shadow_gate: lid hidden");
        var noLid = Render("lid_off");
        foreach (var (r, m, on) in saved) r.enabled = on;
        yield return null;
        float pxPerMm = a.height / 2f / Mathf.Tan(cam.fieldOfView * Mathf.Deg2Rad / 2f) / Vector3.Distance(cam.transform.position, eyeR.transform.parent.position);
        int band = Mathf.Max(3, Mathf.RoundToInt(pxPerMm * 1f)), half = Mathf.Max(3, Mathf.RoundToInt(pxPerMm * 0.4f));
        double sw = 0, sn = 0; int npx = 0, margin = -1;
        // the band is taken on the IRIS beside the pupil (3.6 mm left and right of the centre): the pupil is black
        foreach (int sgn in new[] { -1, 1 })
        {
            int col = col0 + sgn * Mathf.RoundToInt(3.6f * pxPerMm);
            int m = -1;
            for (int y = row0 - Mathf.RoundToInt(3f * pxPerMm); y < a.height; y++) if (Lum(seg[y * a.width + col]) > 0.5f) { m = y; break; }
            if (m < 0) continue;
            margin = Mathf.Max(margin, m);
            for (int y = m - band; y < m - 1; y++)                          // rows BELOW the margin (texture rows go up)
                for (int x = col - half; x <= col + half; x++)
                {
                    if (Lum(seg[y * a.width + x]) > 0.5f) continue;
                    sw += Lum(withLid[y * a.width + x]); sn += Lum(noLid[y * a.width + x]); npx++;
                }
        }
        o.marginRow = margin;
        // ---- (b, c) lash card between the TEST light and a point on the iris / the sclera (scene LEDs stay off) ----
        var surf = new EyeSurface(eyeR);
        foreach (var r in lidRenderers) r.enabled = false;                   // only the card shadows
        var basePx = Render("lash_base");
        var eyeRoot = eyeR.transform.parent;
        float Probe(Vector3 dirLocal, string name, out float without)
        {
            var d = (eyeRoot.rotation * dirLocal).normalized;
            float re = surf.Radius(d); if (float.IsNaN(re)) re = 12f;
            var target = eyeRoot.position + d * re;
            var toL = (gatePos - target).normalized;
            var card = GameObject.CreatePrimitive(PrimitiveType.Quad); UnityEngine.Object.DestroyImmediate(card.GetComponent<Collider>());
            card.name = "GateLashCard"; card.transform.position = target + toL * 5f;      // 5 mm in front of the target
            card.transform.rotation = Quaternion.LookRotation(-toL, Vector3.up);
            card.transform.localScale = new Vector3(2.5f, 2.5f, 1f);
            card.GetComponent<MeshRenderer>().sharedMaterial = LashMaterial();
            card.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.TwoSided;
            var px = Render(name);
            UnityEngine.Object.DestroyImmediate(card);
            var sp = cam.WorldToScreenPoint(target); int cx = Mathf.RoundToInt(sp.x), cy = Mathf.RoundToInt(sp.y);
            double w = 0, n = 0;
            int hw = a.renderer == "pathtraced" ? 4 : 2, cnt = (2 * hw + 1) * (2 * hw + 1);   // path tracing: a larger window (noise)
            for (int y = cy - hw; y <= cy + hw; y++) for (int x = cx - hw; x <= cx + hw; x++) { w += Lum(px[y * a.width + x]); n += Lum(basePx[y * a.width + x]); }
            without = (float)(n / cnt); return (float)(w / cnt);
        }
        ctx.Progress(0.6f, "shadow_gate: lash on iris");
        o.lashIrisWith = Probe(new Vector3(0.05f, 0.15f, -1f), "lash_iris", out o.lashIrisWithout);
        yield return null;
        ctx.Progress(0.75f, "shadow_gate: lash on sclera");
        o.lashScleraWith = Probe(new Vector3(-0.45f, 0.1f, -0.88f), "lash_sclera", out o.lashScleraWithout);
        foreach (var (r, m, on) in saved) r.enabled = on;
        o.lashIrisDrop = o.lashIrisWithout > 0 ? 1f - o.lashIrisWith / o.lashIrisWithout : float.NaN;
        o.lashScleraDrop = o.lashScleraWithout > 0 ? 1f - o.lashScleraWith / o.lashScleraWithout : float.NaN;

        // scene LEDs: the same lid band (information)
        UnityEngine.Object.DestroyImmediate(gateLight);
        foreach (var l in sceneLights) l.enabled = true;
        foreach (var r in sceneEmitters) r.enabled = true;
        {
            var w2 = Render("lid_on_sceneleds");
            foreach (var r in lidRenderers) r.enabled = false;
            var n2 = Render("lid_off_sceneleds");
            foreach (var (r, m, on) in saved) r.enabled = on;
            double a2 = 0, b2 = 0;
            foreach (int sgn in new[] { -1, 1 })
            {
                int col = col0 + sgn * Mathf.RoundToInt(3.6f * pxPerMm), m = -1;
                for (int y = row0 - Mathf.RoundToInt(3f * pxPerMm); y < a.height; y++) if (Lum(seg[y * a.width + col]) > 0.5f) { m = y; break; }
                if (m < 0) continue;
                for (int y = m - band; y < m - 1; y++) for (int x = col - half; x <= col + half; x++)
                    if (Lum(seg[y * a.width + x]) <= 0.5f) { a2 += Lum(w2[y * a.width + x]); b2 += Lum(n2[y * a.width + x]); }
            }
            o.sceneLedLidDrop = b2 > 0 ? 1f - (float)(a2 / b2) : float.NaN;
        }
        o.lidBandPixels = npx; o.lidBandWith = npx > 0 ? (float)(sw / npx) : float.NaN; o.lidBandWithout = npx > 0 ? (float)(sn / npx) : float.NaN;
        o.lidDrop = npx > 0 && sn > 0 ? 1f - (float)(sw / sn) : float.NaN;

        var json = JsonUtility.ToJson(o, true);
        File.WriteAllText(Path.Combine(a.outDir, tag + ".json"), json);
        ctx.Progress(1f, "shadow_gate: done");
        ctx.Result(json);
    }

    static Material LashMaterial()
    {
        int n = 64; var t = new Texture2D(n, 4, TextureFormat.RGBA32, false) { wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Point };
        var c = new Color[n * 4];
        for (int y = 0; y < 4; y++) for (int x = 0; x < n; x++) c[y * n + x] = (x % 10) < 6 ? new Color(0.1f, 0.1f, 0.1f, 1f) : new Color(0, 0, 0, 0);
        t.SetPixels(c); t.Apply();
        var m = new Material(Shader.Find("HDRP/Lit"));
        m.SetTexture("_BaseColorMap", t); m.SetColor("_BaseColor", Color.white); m.SetFloat("_Smoothness", 0.2f);
        HDMaterial.SetAlphaClipping(m, true); HDMaterial.SetAlphaCutoff(m, 0.5f); m.SetFloat("_DoubleSidedEnable", 1f);
        HDMaterial.ValidateMaterial(m);
        return m;
    }
}
