// LookFixes.cs -- the live Editor scene's look vs the real BN f531 frame (2026-12-24, UNITY_HELP/look_fixes.md):
//   (a) pupil   : the display cornea glaze had a DIFFUSE base (alpha 0.05, lit by the LEDs) = a grey veil over the black pupil.
//                 The cornea is clear: glaze alpha 0 (specular only, HDRP 'preserve specular'). The pupil backdrop gets the fundus
//                 return of the batch path (ShadowMatchJob pupilAlbedo, 12-21) as an unlit radiance, calibrated so the pupil floor
//                 grey matches the real one in the same region (look_fixes.md).
//   (b) limbus  : the batch trace blends iris -> sclera albedo over +-limbusSoftMm about irisR + limbusSoftCentreMm (12-21); the live
//                 scene had a hard edge plus a dark ring (the limbal wall / iris rim seen between the iris and the sclera opening).
//                 Port: 'LimbalZone' annulus on the corneoscleral surface (translucent limbus over the iris root): opaque from just
//                 inside irisR (hides the ring), colour ramp iris-edge -> sclera albedo about irisR + centre, Lit like the sclera.
//   (c) glints  : HDRP's sphere-light highlight is an isotropic lobe (round glints). The real glint is the LED FACE seen in the corneal
//                 mirror (anisotropic Jacobian). The specular twins become rectangle area lights with an elliptical cookie of the
//                 LED face size (GLINT_SHAPE 2a), same on-axis cd.
//   (d) faint reflections: P2_T, P2_N, P4_N, P4_T (predicted by the Le Grand trace) and the goggle-fixed S spot (+tail) and N2
//                 (measured), each as an EQUIVALENT front-surface source (specular-only area light): the raster has one reflecting
//                 surface. Inputs UNITY_VIEW2/look_fix_input.json (analysis/eyemodel/rig_refit/unity/make_look_input.py).
// Live: look_fix probe | info | glaze <alpha> | pupil <linear radiance> | iris <display base colour> | limbus on|off [centreMm halfMm innerFrac gain] |
//       glints face|sphere | reflections on|off [name,name...] | all on|off
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class LookFixes
{
    const string P = "IrisStudy.LookFix.";
    public static float GlazeAlpha { get => EditorPrefs.GetFloat(P + "glazeAlpha", 0f); set => EditorPrefs.SetFloat(P + "glazeAlpha", value); }
    public static float PupilRadiance { get => EditorPrefs.GetFloat(P + "pupilRad", 0.044f); set => EditorPrefs.SetFloat(P + "pupilRad", value); }
    public static bool LimbusOn { get => EditorPrefs.GetBool(P + "limbusOn", true); set => EditorPrefs.SetBool(P + "limbusOn", value); }
    public static float LimbCentre { get => EditorPrefs.GetFloat(P + "limbC", 0.15f); set => EditorPrefs.SetFloat(P + "limbC", value); }
    public static float LimbHalf { get => EditorPrefs.GetFloat(P + "limbH", 0.30f); set => EditorPrefs.SetFloat(P + "limbH", value); }
    public static float LimbInner { get => EditorPrefs.GetFloat(P + "limbI", 0.65f); set => EditorPrefs.SetFloat(P + "limbI", value); }
    // display iris base colour (PreviewLook sets 0.5). With the glaze veil gone the raster iris is darker than the real one: the raster has
    // no corneal refraction, which in the real eye (and the photon trace) concentrates the LED light on the iris and magnifies it x1.12
    // the zone is lit less than the shell at the same place (it sits in the corneal opening, at the corneal depth): display gain on its colour
    // the cornea + tear film is optically smooth: HDRP's GGX tails at smoothness 0.95 spread an over-exposed glint by ~6 px per side
    public static float GlazeSmooth { get => EditorPrefs.GetFloat(P + "glazeS", 0.99f); set => EditorPrefs.SetFloat(P + "glazeS", value); }
    public static float LimbGain { get => EditorPrefs.GetFloat(P + "limbG", 1.23f); set => EditorPrefs.SetFloat(P + "limbG", value); }
    public static float IrisBase { get => EditorPrefs.GetFloat(P + "irisBase", 0.70f); set => EditorPrefs.SetFloat(P + "irisBase", value); }
    public const string ZoneName = "LimbalZone (display only)", FaceSuffix = " (glint face)", ReflPrefix = "Reflection ";
    static string InputPath => Path.GetFullPath(Path.Combine(Application.dataPath, "../../look_fix_input.json"));

    [Serializable] class Src { public string name = "", kind = "", note = ""; public float[] pos, axis, up; public float w, h, cd; }
    [Serializable] class In { public Src[] sources = new Src[0]; }

    static HeadRigState St() => UnityEngine.Object.FindFirstObjectByType<HeadRigState>() ?? throw new Exception("no HeadRigState in the open scene");
    static IEnumerable<Light> AllLights() => UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None);
    static Vector3 V3(float[] v) => new Vector3(v[0], v[1], v[2]);

    // ---------------- (a) + (b): called at the end of AnatomicalEye.PreviewLook, so every rebuild keeps them ----------------
    public static void ApplyPreview(HeadRigState st)
    {
        if (st == null || st.eye == null) return;
        foreach (var r in st.eye.GetComponentsInChildren<MeshRenderer>(true))
        {
            if (r.sharedMaterial == null || !r.sharedMaterial.name.StartsWith("CorneaGlaze")) continue;
            var c = r.sharedMaterial.GetColor("_BaseColor"); r.sharedMaterial.SetColor("_BaseColor", new Color(c.r, c.g, c.b, GlazeAlpha));
            r.sharedMaterial.SetFloat("_EnableBlendModePreserveSpecularLighting", 1f); r.sharedMaterial.SetFloat("_Smoothness", GlazeSmooth); HDMaterial.ValidateMaterial(r.sharedMaterial);
        }
        var imr = st.eye.GetComponentInChildren<IrisMorph>(true)?.GetComponent<MeshRenderer>();
        if (imr != null && imr.sharedMaterial != null && imr.sharedMaterial.name.StartsWith("IrisPreview")) { imr.sharedMaterial.SetColor("_BaseColor", new Color(IrisBase, IrisBase, IrisBase, 1f)); HDMaterial.ValidateMaterial(imr.sharedMaterial); }
        var bd = st.eye.Find("PupilBackdrop (display only)");
        if (bd != null) { var m = HdrpUtil.Unlit(new Color(PupilRadiance, PupilRadiance, PupilRadiance, 1f), true); m.name = "PupilFundus (display only)"; bd.GetComponent<MeshRenderer>().sharedMaterial = m; }
        BuildZone(st);
    }

    static void BuildZone(HeadRigState st)
    {
        var old = st.eye.Find(ZoneName); if (old != null) UnityEngine.Object.DestroyImmediate(old.gameObject);
        // raster without corneal refraction: the straight LED -> peripheral-iris ray passes the shell at the limbus, so the shell shadows the
        // iris (real light is refracted inward by the cornea). The shell's own shadow has no other receiver (lids are in front of it): off.
        var sclShadow = st.eye.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(m => m.name == "ScleraGeo"); if (sclShadow != null) sclShadow.shadowCastingMode = ShadowCastingMode.Off;
        if (!LimbusOn) return;
        var sclR = st.eye.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(m => m.name == "ScleraGeo"); if (sclR == null) return;
        var corneaF = st.eye.GetComponentsInChildren<MeshRenderer>(true).Where(r => r.enabled && r.gameObject.activeInHierarchy && r.name == "cornea_front").Select(r => r.transform).FirstOrDefault();
        // the visible anterior cornea (BN's when 'cornea bn', else the scan's); its depth at r from the BnCornea input when BN is on
        var eF = new ForwardIris.Eye { R = 7.89f, Q = -0.23f }; try { var bnIn = Path.GetFullPath(Path.Combine(Application.dataPath, "../../cornea_bn_input.json")); if (corneaF != null && corneaF.parent != null && corneaF.parent.name != "ScanEye" && File.Exists(bnIn)) { var j = JsonUtility.FromJson<BnIn>(File.ReadAllText(bnIn)); eF.R = j.Rx; eF.Q = j.Q; } } catch { }
        float iR = st.irisR, limbD = st.eye.Find("ScanEye") != null ? ShadowMatchJob.DefaultLimbusDepth : ForwardIris.FrontDepth(eF, iR);
        float zL = -13.85f + limbD, Rs = Mathf.Sqrt(iR * iR + zL * zL);
        {   // the shell actually in the scene (its opening / radius can differ from this formula): outermost vertex radius just outside the opening
            var mf = sclR.GetComponent<MeshFilter>(); var vs = mf != null && mf.sharedMesh != null ? mf.sharedMesh.vertices : new Vector3[0]; float best = 0f;
            foreach (var v in vs) { var pe = st.eye.InverseTransformPoint(sclR.transform.TransformPoint(v)); float rc = new Vector2(pe.x, pe.y).magnitude; if (pe.z < 0 && rc > iR && rc < iR + 1.2f) best = Mathf.Max(best, pe.magnitude); }
            if (best > 0) Rs = best;
        }
        float r0 = iR - 0.25f, a1 = iR - 0.12f, c0 = iR + LimbCentre - LimbHalf, c1 = iR + LimbCentre + LimbHalf, rEnd = c1 + 0.3f;
        int nr = 48, na = 360; var V = new List<Vector3>(); var N = new List<Vector3>(); var UV = new List<Vector2>(); var T = new List<int>();
        for (int i = 0; i <= nr; i++)
        {
            float r = Mathf.Lerp(r0, rEnd, i / (float)nr); float z;
            if (r <= iR) { float zf = -13.85f + ForwardIris.FrontDepth(eF, r) + 0.03f; z = Mathf.Lerp(zf, zL - 0.01f, Mathf.InverseLerp(r0, iR, r)); z = Mathf.Max(z, zf); }
            else z = -Mathf.Sqrt(Mathf.Max(0f, (Rs + 0.03f) * (Rs + 0.03f) - r * r));
            float u = (r - r0) / (rEnd - r0);
            for (int j = 0; j < na; j++)
            {
                float ph = 2 * Mathf.PI * j / na; var p = new Vector3(r * Mathf.Cos(ph), r * Mathf.Sin(ph), z);
                V.Add(p); N.Add(p.normalized); UV.Add(new Vector2(u, j / (float)na));
            }
        }
        for (int i = 0; i < nr; i++) for (int j = 0; j < na; j++) { int a0 = i * na + j, b0 = i * na + (j + 1) % na, a2 = a0 + na, b2 = b0 + na; T.AddRange(new[] { a0, b0, a2, b0, b2, a2 }); /* front faces toward the camera */ }
        var ms = new Mesh { name = "LimbalZone", indexFormat = IndexFormat.UInt32 }; ms.SetVertices(V); ms.SetNormals(N); ms.SetUVs(0, UV); ms.SetTriangles(T, 0); ms.RecalculateBounds();
        // texture along u: alpha 0 -> 1 over [r0, a1] (covers the dark ring), colour iris-edge (LimbInner x sclera) -> sclera over [c0, c1]
        const int W = 256; var tex = new Texture2D(W, 1, TextureFormat.RGBA32, false, false) { wrapMode = TextureWrapMode.Clamp, name = "LimbalZoneRamp" }; var px = new Color[W];
        for (int k = 0; k < W; k++)
        {
            float r = Mathf.Lerp(r0, rEnd, (k + 0.5f) / W); float a = Mathf.SmoothStep(0, 1, Mathf.InverseLerp(r0, a1, r)) * (1f - Mathf.SmoothStep(0, 1, Mathf.InverseLerp(c1 - 0.05f, rEnd, r)));   /* hand over to the shell's own shading outside c1 */ float s = Mathf.SmoothStep(0, 1, Mathf.InverseLerp(c0, c1, r));
            float g = Mathf.Lerp(LimbInner, 1f, s); px[k] = new Color(g, g, g, a);
        }
        tex.SetPixels(px); tex.Apply();
        var baseM = sclR.sharedMaterial; var mat = new Material(baseM) { name = "LimbalZone (display only)" };
        var sc = baseM.HasProperty("_BaseColor") ? baseM.GetColor("_BaseColor") : Color.white; mat.SetColor("_BaseColor", new Color(sc.r * LimbGain, sc.g * LimbGain, sc.b * LimbGain, 1f)); mat.SetTexture("_BaseColorMap", tex);
        HDMaterial.SetSurfaceType(mat, true); mat.SetFloat("_BlendMode", 0f); mat.SetFloat("_DoubleSidedEnable", 1f); mat.SetFloat("_DoubleSidedNormalMode", 2f);   // seen from either side, normal kept (= the globe normal, lit like the sclera) mat.SetFloat("_EnableBlendModePreserveSpecularLighting", 1f); HDMaterial.ValidateMaterial(mat);
        var go = new GameObject(ZoneName); go.transform.SetParent(st.eye, false);
        go.AddComponent<MeshFilter>().sharedMesh = ms; var mr = go.AddComponent<MeshRenderer>(); mr.sharedMaterial = mat; mr.shadowCastingMode = ShadowCastingMode.Off;
    }
    [Serializable] class BnIn { public float Rx = 7.8f, Ry = 7.8f, Q = -0.19f; }

    // ---------------- (c) glint faces, (d) reflections: specular-only rectangle area lights with an elliptical cookie ----------------
    static Texture2D EllipseCookie()
    {
        const int N = 128; var t = new Texture2D(N, N, TextureFormat.RGBA32, true, true) { wrapMode = TextureWrapMode.Clamp, name = "EllipseCookie (look_fix)" }; var c = new Color[N * N];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++)
            {   // uniform face, 1-texel soft edge (the real glint's soft edge is the camera PSF, ~1 px)
                float u = (x + 0.5f) / N * 2 - 1, v = (y + 0.5f) / N * 2 - 1, r = Mathf.Sqrt(u * u + v * v); float g = Mathf.Clamp01((1f - r) * N / 2f + 0.5f); c[y * N + x] = new Color(g, g, g, 1);
            }
        t.SetPixels(c); t.Apply(true); return t;
    }
    const float CookieFill = Mathf.PI / 4f;   // mean cookie value over the rectangle

    static Light AreaLight(string name, Vector3 posRig, Vector3 axisRig, Vector3 upRig, float w, float h, float cd, Transform rig, Transform parent, Texture2D ck)
    {
        var g = new GameObject(name); g.transform.SetParent(parent, false); g.transform.position = rig.TransformPoint(posRig);
        g.transform.rotation = Quaternion.LookRotation(rig.TransformDirection(axisRig), rig.TransformDirection(upRig));
        var hd = g.AddHDLight(LightType.Rectangle); var L = g.GetComponent<Light>();
        L.lightUnit = LightUnit.Nits; L.areaSize = new Vector2(w, h); L.intensity = cd / (w * h * CookieFill); L.range = 5000f; L.shadows = LightShadows.None;
        hd.affectDiffuse = false; hd.affectSpecular = true; hd.areaLightCookie = ck; hd.maxSmoothness = 1f;
        Undo.RegisterCreatedObjectUndo(g, "look_fix light"); return L;
    }

    static In Load() { if (!File.Exists(InputPath)) throw new Exception("no " + InputPath + " (run analysis/eyemodel/rig_refit/unity/make_look_input.py)"); return JsonUtility.FromJson<In>(File.ReadAllText(InputPath)); }

    public static string Glints(bool face)
    {
        var st = St(); var rig = st.transform; var log = new System.Text.StringBuilder();
        foreach (var L in AllLights().Where(l => l.name.EndsWith(FaceSuffix)).ToList()) Undo.DestroyObjectImmediate(L.gameObject);
        var twins = AllLights().Where(l => l.name.Contains(RigRefitDemo.Tag) && l.name.EndsWith(RigRefitDemo.GlintSuffix)).ToList();
        if (twins.Count == 0) throw new Exception("no rig_refit glint twins (rig_refit on first)");
        foreach (var t in twins) { Undo.RecordObject(t, "look_fix glints"); t.enabled = !face; }
        if (!face) { SceneView.RepaintAll(); return $"sphere glint twins back ON ({twins.Count})"; }
        var a = Load(); var ck = EllipseCookie();
        foreach (var s in a.sources.Where(q => q.kind == "led_twin"))
        {
            var led = s.name.Replace(" face", ""); var twin = twins.FirstOrDefault(t => t.name.StartsWith(led)); if (twin == null) { log.Append($"no twin for {led}; "); continue; }
            var L = AreaLight(led + RigRefitDemo.Tag + FaceSuffix, V3(s.pos), V3(s.axis), V3(s.up), s.w, s.h, s.cd, rig, twin.transform.parent, ck);
            log.Append($"{L.name}: {s.w:F2} x {s.h:F2} mm ellipse, {s.cd:F0} cd = {L.intensity:F1} nits, specular only; ");
        }
        SceneView.RepaintAll(); return log.ToString().TrimEnd(' ', ';');
    }

    public static string Reflections(bool on, string only)
    {
        var st = St(); var rig = st.transform; var log = new System.Text.StringBuilder();
        foreach (var L in AllLights().Where(l => l.name.StartsWith(ReflPrefix)).ToList()) Undo.DestroyObjectImmediate(L.gameObject);
        if (!on) { SceneView.RepaintAll(); return "reflections removed"; }
        var keep = string.IsNullOrEmpty(only) ? null : only.Split(',').Select(x => x.Trim()).ToArray();
        var a = Load(); var ck = EllipseCookie(); var parent = st.transform;
        foreach (var s in a.sources.Where(q => q.kind == "purkinje" || q.kind == "measured"))
        {
            if (keep != null && !keep.Contains(s.name)) continue;
            var L = AreaLight(ReflPrefix + s.name, V3(s.pos), V3(s.axis), V3(s.up), s.w, s.h, s.cd, rig, parent, ck);
            log.Append($"{L.name}: {s.w:F2} x {s.h:F2} mm, {s.cd:G3} cd ({L.intensity:G3} nits); ");
        }
        SceneView.RepaintAll(); return log.ToString().TrimEnd(' ', ';');
    }

    public static string Probe()
    {
        var st = St(); var sb = new System.Text.StringBuilder();
        foreach (var v in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
        {
            sb.Append($"Volume {v.name} global {v.isGlobal} prio {v.priority} w {v.weight}: ");
            var prof = v.HasInstantiatedProfile() ? v.profile : v.sharedProfile; if (prof == null) { sb.Append("no profile; "); continue; }
            foreach (var c in prof.components) if (c.active) sb.Append(c.GetType().Name + (c is Exposure ex ? $"(mode {ex.mode.value} EV {ex.fixedExposure.value})" : c is Tonemapping tm ? $"({tm.mode.value})" : c is VisualEnvironment ve ? $"(sky {ve.skyType.value})" : c is Fog fg ? $"(enabled {fg.enabled.value})" : c is Bloom bl ? $"({bl.intensity.value})" : "") + " ");
            sb.Append("; ");
        }
        sb.Append($"ambient {RenderSettings.ambientMode} {RenderSettings.ambientLight}; skybox {(RenderSettings.skybox != null ? RenderSettings.skybox.name : "-")}; ");
        foreach (var L in AllLights().Where(l => l.enabled && l.gameObject.activeInHierarchy)) { var hd = L.GetComponent<HDAdditionalLightData>(); sb.Append($"[light {L.name} {L.type} {L.intensity:G3} {L.lightUnit} diff {(hd != null && hd.affectDiffuse)} spec {(hd != null && hd.affectSpecular)}] "); }
        foreach (var r in st.eye.GetComponentsInChildren<MeshRenderer>(true).Where(r => r.enabled && r.gameObject.activeInHierarchy))
        {
            var m = r.sharedMaterial; if (m == null) continue;
            sb.Append($"[{r.name}: {m.name} {m.shader.name}{(m.HasProperty("_BaseColor") ? " base " + m.GetColor("_BaseColor") : "")}{(m.HasProperty("_UnlitColor") ? " unlit " + m.GetColor("_UnlitColor") : "")}{(m.HasProperty("_SurfaceType") ? " surf " + m.GetFloat("_SurfaceType") : "")}] ");
        }
        var cam = st.virtualCam; var hdc = cam != null ? cam.GetComponent<HDAdditionalCameraData>() : null;
        if (hdc != null) sb.Append($"VirtualCam clear {hdc.clearColorMode} bg {hdc.backgroundColorHDR} custom {hdc.customRenderingSettings} skyRefl {hdc.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.SkyReflection)} SSR {hdc.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.SSR)} volumetrics {hdc.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.Volumetrics)} tonemap? postFX {hdc.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.Postprocess)}; ");
        return sb.ToString();
    }

    public static string Info() => $"glaze alpha {GlazeAlpha:F3} smooth {GlazeSmooth:F3}, iris base {IrisBase:F2}, pupil radiance {PupilRadiance:G4}, limbal zone {(LimbusOn ? "ON" : "off")} (centre +{LimbCentre:F2} mm, half {LimbHalf:F2} mm, inner {LimbInner:F2}, gain {LimbGain:F2}); glint faces {AllLights().Count(l => l.name.EndsWith(FaceSuffix))}; reflections {string.Join(", ", AllLights().Where(l => l.name.StartsWith(ReflPrefix)).Select(l => l.name.Substring(ReflPrefix.Length)))}";

    public static string Command(string sub, string[] r)
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture; float Fl(int i, float d) => r.Length > i && float.TryParse(r[i], System.Globalization.NumberStyles.Float, inv, out var v) ? v : d;
        bool On(int i) => r.Length > i && (r[i] == "on" || r[i] == "1" || r[i] == "true");
        var st = St();
        switch ((sub ?? "").ToLowerInvariant())
        {
            case "probe": return Probe();
            case "info": return Info();
            case "glaze": GlazeAlpha = Fl(0, 0f); ApplyPreview(st); SceneView.RepaintAll(); return Info();
            case "pupil": PupilRadiance = Fl(0, 0f); ApplyPreview(st); SceneView.RepaintAll(); return Info();
            case "glaze_smooth": GlazeSmooth = Fl(0, 0.95f); ApplyPreview(st); SceneView.RepaintAll(); return Info();
            case "scale": { var L = AllLights().FirstOrDefault(l => l.name == ReflPrefix + (r.Length > 0 ? r[0] : "") || l.name.StartsWith((r.Length > 0 ? r[0] : "#") + RigRefitDemo.Tag + FaceSuffix)) ?? throw new Exception("no light " + (r.Length > 0 ? r[0] : "")); Undo.RecordObject(L, "look_fix scale"); L.intensity *= Fl(1, 1f); SceneView.RepaintAll(); return $"{L.name}: {L.intensity:G4} nits"; }
            case "iris": IrisBase = Fl(0, 0.5f); ApplyPreview(st); SceneView.RepaintAll(); return Info();
            case "limbus": LimbusOn = On(0); if (r.Length > 1) LimbCentre = Fl(1, LimbCentre); if (r.Length > 2) LimbHalf = Fl(2, LimbHalf); if (r.Length > 3) LimbInner = Fl(3, LimbInner); if (r.Length > 4) LimbGain = Fl(4, LimbGain); ApplyPreview(st); SceneView.RepaintAll(); return Info();
            case "glints": return Glints(r.Length == 0 || r[0] != "sphere");
            case "reflections": return Reflections(On(0), r.Length > 1 ? r[1] : null);
            case "all":
                if (On(0)) { ApplyPreview(st); return Glints(true) + " | " + Reflections(true, null) + " | " + Info(); }
                else { LimbusOn = false; ApplyPreview(st); return Glints(false) + " | " + Reflections(false, null) + " | " + Info(); }
            default: throw new Exception("look_fix probe|info|glaze a|pupil rad|limbus on|off [c h inner]|glints face|sphere|reflections on|off [names]|all on|off");
        }
    }
}
