// RigRefitDemo.cs -- the RIG_REFIT goggle rig (D:/Komisaruk_Lab/Iris Study/RIG_REFIT, 2026-12-23) live in the open scene for
// BN_070622 LEFT f531, so the VirtualCam's glints land where they are in the real frame.
//   frame    : the refit's goggle frame (geom_bn / light_model: globe centre origin, mm, +y up, -z toward the camera, +x temporal
//              for the left eye) = the Unity rig frame (SMI_Head_Rig local, mm): identity. The refit camera basis is left-handed
//              like Unity's (right = up x forward); its picture is x-flipped, so the unflipped VirtualCam image = real picture
//              mirrored (x_unity = 1450 - x_picture).
//   camera   : geom_bn camera (pos, fwd, up, vfov 12.933 = f 4764 px at 1080 rows); BN_070622_L has m 1, image roll 0.
//   eye      : globe centre moved by the f531 pose T (joint limbus + both main glints; dz(t) at f531), gaze (Unity convention).
//              The head, lids and lashes stay (they were placed from the measured lid border in the image).
//   LEDs     : the shared LEFT-unit LEDs (temporal az -44.9 el -4.1 r 33.1, nasal az +45.3 el +1.1 r 89.9 mm), as SPOT lights aimed at
//              the corneal apex with an LED beam I(theta) = cos^n theta, half power at beamHalfDeg (cookie over a +-80 deg cone).
//              The scene's original LEDs are disabled (not moved). Intensity scaled by (d_new / d_old)^2 to the apex, so the eye's
//              irradiance stays what it was.
//   plate    : HotMirror front surface through C0 + D FW (D = lens-to-plate 20 mm along the camera axis, medium.py convention),
//              outline shifted in its own plane by plateShiftU (-6 mm: the medium-glint path crosses 3.8 mm beyond a centred plate),
//              eye-side normal (sin 45, 0, cos 45); back-surface glass ('MirrorBack', 4 %) OFF (coating faces the eye: no NIR ghost);
//              RoomParams.hotMirrorNIRTransmission 4e-4.
//   images   : each LED's mirror image in the plate as a spot light at the image position with the MIRRORED beam (axis reflected),
//              intensity R x I_LED: the eye sits ~50 deg off the mirrored beam axis, so the cookie gives cos^n(theta) there (0.04) and
//              the 'medium glint' is weak, and the skin is not lit by an on-axis image. Emitter radius imageRadiusMm (0.02: HDRP's
//              sphere-light lobe would spread its glint ~100x, make_input.py). Only for an LED on the eye side of the
//              plate whose apex path crosses the plate inside its 42 x 48 mm outline.
//   off      : restores every changed object exactly (rig_refit_restore.json in _live): camera, eye pose, original LEDs (enabled),
//              other demos' mirror-image lights (enabled), plate pose + renderers, ViewFill, room transmission.
// Inputs: UNITY_VIEW2/rig_refit_input.json (analysis/eyemodel/rig_refit/unity/make_input.py).
// Live commands (LiveCommand.cs): rig_refit on|off, mirror_leds on|off (this demo's images while it is on). Menu IrisStudy/Rig refit demo.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class RigRefitDemo
{
    public const string Tag = " [refit]", ImageSuffix = " (mirror image)", GlintSuffix = " (glint)";
    static readonly string[] LedNames = { "LED_temporal", "LED_nasal" };
    static string InputPath => Path.GetFullPath(Path.Combine(Application.dataPath, "../../rig_refit_input.json"));
    static string RestorePath => Path.Combine(LiveCommand.Dir, "rig_refit_restore.json");
    const string CookieDir = "Assets/IrisModel/HeadRig/Generated";
    const float CookieHalfDeg = 80f, PlateHalfW = 21f, PlateHalfH = 24f;

    [Serializable] class In
    {
        public string source = ""; public float[] glintRadiusMm = new float[0], ledCd = new float[0], camPos, camFwd, camUp, eyeT, ledTemporal, ledNasal, platePoint, plateNormal;
        public float camVfov = 12.93346f, gazeX, gazeY, plateD = 20f, plateShiftU = 0f, imageRadiusMm = -1f, ledRadiusMm = -1f, beamHalfDeg = 25f, mirrorR = 0.995f, nirTransmission = 4e-4f;
    }
    [Serializable] class Restore
    {
        public Vector3 camPos; public Quaternion camRot; public float camFov, camFocal; public bool camPhysical;
        public Vector3 eyeLocalPos; public Quaternion eyeLocalRot; public float gazeX, gazeY;
        public string[] lightPaths; public bool[] lightEnabled;
        public Vector3 mirrorLocalPos; public Quaternion mirrorLocalRot; public string[] mirrorRendererPaths; public bool[] mirrorRendererEnabled; public int[] mirrorRendererShadow;
        public float nirT = -1f;
    }

    static HeadRigState St() => UnityEngine.Object.FindFirstObjectByType<HeadRigState>() ?? throw new Exception("no HeadRigState in the open scene");
    static IEnumerable<Light> AllLights() => UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None);
    static Light Named(string n) => AllLights().FirstOrDefault(l => l.name == n);
    static Transform Mirror(HeadRigState st) => st.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == "HotMirror") ?? throw new Exception("no HotMirror in the rig");
    static string PathOf(Transform t) => t.parent == null ? t.name : PathOf(t.parent) + "/" + t.name;
    static Transform ByPath(string p) => UnityEngine.Object.FindObjectsByType<Transform>(FindObjectsInactive.Include, FindObjectsSortMode.None).FirstOrDefault(t => PathOf(t) == p);
    static Vector3 V3(float[] v) => new Vector3(v[0], v[1], v[2]);
    public static IEnumerable<Light> Mine() => AllLights().Where(l => l.name.Contains(Tag));
    public static bool IsOn() => File.Exists(RestorePath) && Mine().Any();
    static string F(Vector3 v) => $"({v.x:F2},{v.y:F2},{v.z:F2})";

    // LED beam I(theta)/I(0) = cos^n theta, half power at halfDeg
    static float Beam(float cosT, float halfDeg) => cosT <= 0 ? 0f : Mathf.Pow(cosT, Mathf.Log(0.5f) / Mathf.Log(Mathf.Cos(halfDeg * Mathf.Deg2Rad)));

    static Texture2D Cookie(float halfDeg)
    {
        string path = $"{CookieDir}/RigRefit_LedBeam_cos_half{halfDeg:F0}deg.asset";
        var ck = AssetDatabase.LoadAssetAtPath<Texture2D>(path); if (ck != null) return ck;
        const int N = 256; ck = new Texture2D(N, N, TextureFormat.RGBA32, false, true) { wrapMode = TextureWrapMode.Clamp };
        float tA = Mathf.Tan(CookieHalfDeg * Mathf.Deg2Rad); var cols = new Color[N * N];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++)
            {
                var d = new Vector3(((x + 0.5f) / N * 2 - 1) * tA, ((y + 0.5f) / N * 2 - 1) * tA, 1f).normalized; float g = Beam(d.z, halfDeg);
                cols[y * N + x] = new Color(g, g, g, 1f);   // linear texture: cookie value = relative intensity
            }
        ck.SetPixels(cols); ck.Apply();
        if (!AssetDatabase.IsValidFolder(CookieDir)) AssetDatabase.CreateFolder("Assets/IrisModel/HeadRig", "Generated");
        AssetDatabase.CreateAsset(ck, path); return ck;
    }

    static Light SpotLed(string name, Vector3 posRig, Vector3 axisRig, float cd, Light like, Texture2D cookie, Transform rig, Transform parent)
    {
        var hdL = like.GetComponent<HDAdditionalLightData>(); bool rt = hdL != null && hdL.useRayTracedShadows;
        var L = HdrpUtil.PointLight(name, posRig, cd, like.shapeRadius, rt, rig);
        L.transform.SetParent(parent, true);
        L.type = LightType.Spot; L.spotAngle = 2 * CookieHalfDeg; L.innerSpotAngle = 2 * CookieHalfDeg - 0.5f; L.cookie = cookie;
        L.transform.rotation = Quaternion.LookRotation(rig.TransformDirection(axisRig));
        L.shadows = like.shadows;
        // glint = the sphere light's own image in the cornea: NO GGX roughness floor (LedBuilder.GlintSize's floor, 1 - sqrt(0.5 r / d),
        // spreads a 0.5 mm LED's glint into a ~50 px FWHM blob ~100x dimmer than its true ~10 px image, which hides the medium glint)
        L.GetComponent<HDAdditionalLightData>().maxSmoothness = 1f;
        Undo.RegisterCreatedObjectUndo(L.gameObject, "rig refit LED");
        return L;
    }

    public static string Build()
    {
        if (IsOn()) Remove();
        var st = St(); var rig = st.transform; var cam = st.virtualCam ?? throw new Exception("no VirtualCam"); var eye = st.eye ?? throw new Exception("no eye");
        if (!File.Exists(InputPath)) throw new Exception("no input " + InputPath + " (run analysis/eyemodel/rig_refit/unity/make_input.py)");
        var a = JsonUtility.FromJson<In>(File.ReadAllText(InputPath));
        var mirror = Mirror(st); var origLeds = LedNames.Select(n => Named(n) ?? throw new Exception("no " + n)).ToArray();
        var otherImages = AllLights().Where(l => l.name.EndsWith(ImageSuffix) && !l.name.Contains(Tag)).ToArray();
        var fill = Named("ViewFill (display only)");
        var mrs = mirror.GetComponentsInChildren<MeshRenderer>(true).ToArray();
        var room = UnityEngine.Object.FindFirstObjectByType<RoomParams>();
        var log = new System.Text.StringBuilder();

        // 0. state before (every object this demo changes)
        var toggled = origLeds.Concat(otherImages).Concat(fill != null ? new[] { fill } : new Light[0]).ToArray();
        var rs = new Restore
        {
            camPos = cam.transform.position, camRot = cam.transform.rotation, camFov = cam.fieldOfView, camFocal = cam.focalLength, camPhysical = cam.usePhysicalProperties,
            eyeLocalPos = eye.localPosition, eyeLocalRot = eye.localRotation, gazeX = st.gazeX, gazeY = st.gazeY,
            lightPaths = toggled.Select(l => PathOf(l.transform)).ToArray(), lightEnabled = toggled.Select(l => l.enabled).ToArray(),
            mirrorLocalPos = mirror.localPosition, mirrorLocalRot = mirror.localRotation,
            mirrorRendererPaths = mrs.Select(r => PathOf(r.transform)).ToArray(), mirrorRendererEnabled = mrs.Select(r => r.enabled).ToArray(), mirrorRendererShadow = mrs.Select(r => (int)r.shadowCastingMode).ToArray(),
            nirT = room != null ? room.hotMirrorNIRTransmission : -1f,
        };
        File.WriteAllText(RestorePath, JsonUtility.ToJson(rs, true));
        var rec = new List<UnityEngine.Object> { cam.transform, cam, eye, st, mirror }; rec.AddRange(toggled); rec.AddRange(mrs); if (room != null) rec.Add(room);
        Undo.RecordObjects(rec.ToArray(), "rig refit demo");
        log.Append($"input {Path.GetFileName(InputPath)} ({a.source}); ");

        // 1. camera (refit = geom_bn camera; BN_070622_L m 1, roll 0)
        cam.transform.SetPositionAndRotation(rig.TransformPoint(V3(a.camPos)), Quaternion.LookRotation(rig.TransformDirection(V3(a.camFwd)), rig.TransformDirection(V3(a.camUp))));
        if (cam.usePhysicalProperties) cam.focalLength = 0.5f * cam.sensorSize.y / Mathf.Tan(0.5f * a.camVfov * Mathf.Deg2Rad);
        cam.fieldOfView = a.camVfov;
        log.Append($"camera rig {F(V3(a.camPos))} vfov {cam.fieldOfView:F4}; ");

        // 2. eye pose at f531 (globe centre T, gaze); head and lids unchanged
        var eyeParent = eye.parent;
        eye.position = rig.TransformPoint(V3(a.eyeT));
        st.gazeX = a.gazeX; st.gazeY = a.gazeY; eye.localRotation = Quaternion.Euler(st.gazeY, -st.gazeX, 0);   // as HeadRigState.Apply
        var apexRig = rig.InverseTransformPoint(eye.TransformPoint(new Vector3(0, 0, -13.85f)));
        log.Append($"eye centre rig {F(V3(a.eyeT))} (was {F(rig.InverseTransformPoint(eyeParent != null ? eyeParent.TransformPoint(rs.eyeLocalPos) : rs.eyeLocalPos))}), gaze {a.gazeX:F3}/{a.gazeY:F3} deg (was {rs.gazeX:F3}/{rs.gazeY:F3}); ");

        // 3. plate
        var c = V3(a.platePoint); var n = V3(a.plateNormal).normalized; var u = Vector3.Cross(Vector3.up, n).normalized;
        var pc = c + a.plateShiftU * u;   // in-plane shift of the outline only (the reflecting plane is unchanged)
        mirror.position = rig.TransformPoint(pc); mirror.rotation = Quaternion.LookRotation(rig.TransformDirection(n), rig.TransformDirection(Vector3.up));
        foreach (var r in mrs)
        {
            if (r.name.StartsWith("MirrorBack")) r.enabled = false;               // no back-surface NIR reflection (coating faces the eye)
            r.shadowCastingMode = ShadowCastingMode.Off;                         // a mirror image's light comes THROUGH the plate plane
        }
        if (room != null) room.hotMirrorNIRTransmission = a.nirTransmission;
        if (fill != null) fill.enabled = false;                                   // display-only fill: an unphysical glint near the pupil top
        log.Append($"plate front surface through rig {F(c)} (lens-to-plate D {a.plateD:F0} mm), n {F(n)}, centre shifted {a.plateShiftU:F1} mm in-plane (u) to {F(pc)}, MirrorBack off, NIR T {a.nirTransmission:G2}{(room == null ? " (no RoomParams)" : "")}; ViewFill off; ");

        // 4. LEDs (spot, beam cos^n) + their mirror images
        var ck = Cookie(a.beamHalfDeg);
        foreach (var o in otherImages) o.enabled = false;
        var pos = new[] { V3(a.ledTemporal), V3(a.ledNasal) };
        for (int i = 0; i < 2; i++)
        {
            var O = origLeds[i]; var P = pos[i]; var oldP = rig.InverseTransformPoint(O.transform.position);
            float dOld = (oldP - apexRig).magnitude, dNew = (P - apexRig).magnitude; float cd = O.intensity * (dNew / dOld) * (dNew / dOld);
            if (a.ledCd != null && a.ledCd.Length > i && a.ledCd[i] > 0) cd = a.ledCd[i];   // fixed intensity (input), not tied to wherever the scene's LEDs are
            var axis = (apexRig - P).normalized;
            var L = SpotLed(O.name + Tag, P, axis, cd, O, ck, rig, O.transform.parent);
            O.enabled = false;
            if (a.ledRadiusMm > 0) L.shapeRadius = a.ledRadiusMm;
            log.Append($"{L.name} rig {F(P)}, {cd:F0} cd (was {O.intensity:F0} cd at {dOld:F1} mm, now {dNew:F1} mm from the apex), beam half-power {a.beamHalfDeg:F0} deg, emitter r {L.shapeRadius:F2} mm; ");
            float gR = a.glintRadiusMm != null && a.glintRadiusMm.Length > i ? a.glintRadiusMm[i] : -1f;
            if (gR > 0)
            {   // two roles: this light = diffuse + shadows (physical emitter radius: penumbrae); a twin = specular only (the glint), radius set
                // so HDRP's glint matches the real glint's saturated footprint (HDRP spreads a sphere light's highlight far beyond its true image)
                L.GetComponent<HDAdditionalLightData>().affectSpecular = false;
                var Gl = SpotLed(O.name + Tag + GlintSuffix, P, axis, cd, O, ck, rig, O.transform.parent); Gl.shapeRadius = gR;
                var hg = Gl.GetComponent<HDAdditionalLightData>(); hg.affectDiffuse = false; hg.affectSpecular = true; Gl.shadows = LightShadows.None;   // no extra ray-traced shadow pass (GPU load; Editor crashed twice on D3D12 device removal)
                log.Append($"{Gl.name}: specular only, r {Gl.shapeRadius:F3} mm; ");
            }

            float side = Vector3.Dot(P - c, n);
            var img = P - 2f * side * n; var axImg = axis - 2f * Vector3.Dot(axis, n) * n;
            // where the image -> glint ray crosses the plate (must be inside the pentagon); glint point on the r 7.89 cornea sphere
            // (centre 5.96 mm in front of the globe centre), normal bisecting camera and image directions
            var cc = rig.InverseTransformPoint(eye.TransformPoint(new Vector3(0, 0, -5.96f))); var camRig = V3(a.camPos);
            var S = cc + 7.89f * ((camRig - cc).normalized + (img - cc).normalized).normalized;
            var dir = S - img; float t = Vector3.Dot(c - img, n) / Vector3.Dot(dir, n); var X = img + t * dir;
            float xu = Vector3.Dot(X - pc, u), yv = Vector3.Dot(X - pc, Vector3.up);
            bool inside = side > 0 && t > 0 && t < 1 && InPlate(xu, yv);
            float th = Vector3.Angle(axImg, S - img); float rel = Beam(Mathf.Cos(th * Mathf.Deg2Rad), a.beamHalfDeg);
            if (!inside) { log.Append($"{O.name}: no mirror image ({(side <= 0 ? "LED behind the plate plane" : $"apex path crosses the plate at ({xu:F1},{yv:F1}) mm, outside the outline")}); "); continue; }
            var M = SpotLed(O.name + Tag + ImageSuffix, img, axImg, a.mirrorR * cd, O, ck, rig, O.transform.parent);
            if (a.imageRadiusMm > 0) M.shapeRadius = a.imageRadiusMm;
            M.shadows = LightShadows.None;   // 0.4 % light: its shadows are invisible; saves a ray-traced shadow pass   // near-point emitter: HDRP would spread its glint ~100x (make_input.py)
            log.Append($"{M.name} rig {F(img)}, plate hit ({xu:F1},{yv:F1}) mm, glint direction {th:F1} deg off the mirrored beam -> {rel:E2} x on-axis, {a.mirrorR:F3} x {cd:F0} cd, emitter radius {M.shapeRadius:F2} mm; ");
        }
        SceneView.RepaintAll();
        return log.ToString().TrimEnd(' ', ';');
    }

    // GoggleBuilder.Plate pentagon (42 x 48, local x = up x n), as hot_mirror/hm_optics.plate_outline
    static bool InPlate(float a, float b)
    {
        float hw = PlateHalfW, hh = PlateHalfH, W = 2 * hw, H = 2 * hh;
        var uv = new[] { new Vector2(-hw, -hh), new Vector2(hw, -hh), new Vector2(hw, hh - 0.24f * H), new Vector2(-hw + 0.36f * W, hh), new Vector2(-hw, hh - 0.14f * H) };
        bool inside = false;
        for (int i = 0; i < uv.Length; i++) { var p1 = uv[i]; var p2 = uv[(i + 1) % uv.Length]; if ((p1.y > b) != (p2.y > b) && a < (p2.x - p1.x) * (b - p1.y) / (p2.y - p1.y + 1e-12f) + p1.x) inside = !inside; }
        return inside;
    }

    public static string Remove()
    {
        var st = St(); string msg = "";
        foreach (var L in Mine().ToList()) { string nm = L.name; Undo.DestroyObjectImmediate(L.gameObject); msg += "removed " + nm + "; "; }
        if (!File.Exists(RestorePath)) return msg + "nothing to restore";
        var rs = JsonUtility.FromJson<Restore>(File.ReadAllText(RestorePath)); var cam = st.virtualCam; var eye = st.eye; var mirror = Mirror(st);
        var lights = rs.lightPaths.Select(ByPath).Select(t => t != null ? t.GetComponent<Light>() : null).ToArray();
        var mrs = rs.mirrorRendererPaths.Select(ByPath).Select(t => t != null ? t.GetComponent<MeshRenderer>() : null).ToArray();
        var room = UnityEngine.Object.FindFirstObjectByType<RoomParams>();
        var rec = new List<UnityEngine.Object> { cam.transform, cam, eye, st, mirror }; rec.AddRange(lights.Where(l => l != null)); rec.AddRange(mrs.Where(r => r != null)); if (room != null) rec.Add(room);
        Undo.RecordObjects(rec.ToArray(), "rig refit restore");
        cam.transform.SetPositionAndRotation(rs.camPos, rs.camRot); if (rs.camPhysical) cam.focalLength = rs.camFocal; cam.fieldOfView = rs.camFov;
        eye.localPosition = rs.eyeLocalPos; eye.localRotation = rs.eyeLocalRot; st.gazeX = rs.gazeX; st.gazeY = rs.gazeY;
        for (int i = 0; i < lights.Length; i++) if (lights[i] != null) lights[i].enabled = rs.lightEnabled[i]; else msg += "missing " + rs.lightPaths[i] + "; ";
        mirror.localPosition = rs.mirrorLocalPos; mirror.localRotation = rs.mirrorLocalRot;
        for (int i = 0; i < mrs.Length; i++) if (mrs[i] != null) { mrs[i].enabled = rs.mirrorRendererEnabled[i]; mrs[i].shadowCastingMode = (ShadowCastingMode)rs.mirrorRendererShadow[i]; }
        if (room != null && rs.nirT >= 0) room.hotMirrorNIRTransmission = rs.nirT;
        File.Delete(RestorePath); SceneView.RepaintAll();
        return msg + "camera, eye pose, LEDs, mirror-image lights, plate, ViewFill and room transmission restored";
    }

    // live command: rig_refit on | off | info
    public static string Command(string sub, string[] rest)
    {
        switch ((sub ?? "").ToLowerInvariant())
        {
            case "off": return Remove();
            case "info": return Info();
            case "": case "on": return Build();
            default: throw new Exception("rig_refit on|off|info");
        }
    }

    // LED / image light parameters (glint size and brightness checks)
    public static string Info()
    {
        var sb = new System.Text.StringBuilder(); var st = St(); var rig = st.transform;
        foreach (var L in AllLights().Where(l => l.name.StartsWith("LED_")))
        {
            var hd = L.GetComponent<HDAdditionalLightData>();
            sb.Append($"{L.name}: {(L.enabled ? "on" : "off")} {L.type} {L.intensity:F1} {L.lightUnit} r {L.shapeRadius:F2} mm maxSmooth {(hd != null ? hd.maxSmoothness : -1):F3} spot {L.spotAngle:F0}/{L.innerSpotAngle:F1} cookie {(L.cookie != null ? L.cookie.name : "-")} shadows {L.shadows}{(hd != null && hd.useRayTracedShadows ? " RT" : "")} rig {F(rig.InverseTransformPoint(L.transform.position))} aim {F(rig.InverseTransformDirection(L.transform.forward))}\n");
        }
        foreach (var r in st.eye.GetComponentsInChildren<MeshRenderer>(true).Where(r => r.enabled && r.name.Contains("cornea")))
        {
            var m = r.sharedMaterial; sb.Append($"{PathOf(r.transform)}: {(m != null ? m.name + " smooth " + (m.HasProperty("_Smoothness") ? m.GetFloat("_Smoothness").ToString("F3") : "?") : "-")}\n");
        }
        return sb.ToString().TrimEnd();
    }

    public static string SetImages(bool on)
    {
        int k = 0; foreach (var L in Mine().Where(l => l.name.EndsWith(ImageSuffix))) { Undo.RecordObject(L, "rig refit mirror images"); L.enabled = on; k++; }
        SceneView.RepaintAll(); return $"{k} refit mirror-image LED(s) {(on ? "ON" : "OFF")}";
    }

    const string Menu = "IrisStudy/Rig refit demo (BN f531)/";
    static void Report(Func<string> f) { try { Debug.Log("RigRefitDemo: " + f()); } catch (Exception e) { Debug.LogError("RigRefitDemo: " + e.Message); } }
    [MenuItem(Menu + "Refit rig ON", false, 1)] static void MOn() => Report(Build);
    [MenuItem(Menu + "Refit rig OFF (restore previous state)", false, 2)] static void MOff() => Report(Remove);
    [MenuItem(Menu + "Mirror-image LEDs", false, 20)] static void MImg() => Report(() => SetImages(!Mine().Any(l => l.name.EndsWith(ImageSuffix) && l.enabled)));
    [MenuItem(Menu + "Mirror-image LEDs", true)] static bool MImgV() { Menu_SetChecked(Menu + "Mirror-image LEDs", Mine().Any(l => l.name.EndsWith(ImageSuffix) && l.enabled)); return IsOn(); }
    static void Menu_SetChecked(string p, bool v) => UnityEditor.Menu.SetChecked(p, v);
}
