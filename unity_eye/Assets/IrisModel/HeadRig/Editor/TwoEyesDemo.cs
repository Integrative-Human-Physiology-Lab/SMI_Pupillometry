// TwoEyesDemo.cs -- both eyes and both goggle units in the open scene (TWO_EYES, 2026-12-24): toggle 'two_eyes on|off'.
// Physics (analysis/eyemodel/two_eyes, D:/Komisaruk_Lab/Iris Study/TWO_EYES/RESULTS.md): the 'N2' glint 64 px nasal of the nasal glint
// is the OTHER unit's nasal LED, seen across the nose bridge. Units 64 mm apart (IOD prior), nasal LEDs ~36 mm from each eye (not 90),
// symmetric hardware, the right camera turned by R_rel (from the LED fits).
// Frames: Unity rig frame = the LEFT unit's RIG_REFIT frame (mm, -z to the camera, +x temporal for the left eye). Input:
// UNITY_VIEW2/two_eyes_input.json (analysis/eyemodel/two_eyes/make_unity_input.py + f531_pose.py).
// What 'on' does (needs rig_refit on; builds it if off):
//   1. LEFT unit: the [refit] LEDs move to the two-eye rig (temporal + nasal from the input; nasal at its N2 distance). With aim
//      'back' the nasal LEDs face +z (straight back): an apex-aimed nasal LED sends ~0 light to the other eye, but N2 is 1-5 % of N.
//      cd rescaled so each LED's glint keeps its brightness (I(theta to the apex) / d^2 conserved). Eye pose = f531 re-solved.
//   2. RIGHT side under 'TwoEyes [two-eye]': the eye and the Gawain face MIRRORED about Gawain's midline (the demo subject has his
//      face), the right unit's LEDs (diffuse + glint twins) and hot-mirror plate MIRRORED about the goggle midplane x = -SEP/2, and
//      a right VirtualCam (disabled; rendered by 'two_eyes shot').
//   3. 'two_eyes crossshadow on|off': the cross LED's specular twins ((glint) / (glint face)) cast (ray-traced) shadows or not. On = the nose can block the
//      cross glint (subjects without N2: LU, DB, WT); off = the glint passes (BN, ML, NS, KC: a flatter bridge than Gawain's).
// 'off' removes the root and restores the left LEDs and eye pose (two_eyes_restore.json in _live). Lash jobs refuse to run while
// two_eyes is on (ONE-EYE GUARD in LashMultiFrameJob).
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;

public static class TwoEyesDemo
{
    public const string RootName = "TwoEyes [two-eye]", Tag = " [two-eye]";
    static string InputPath => Path.GetFullPath(Path.Combine(Application.dataPath, "../../two_eyes_input.json"));
    static string RestorePath => Path.Combine(LiveCommand.Dir, "two_eyes_restore.json");
    const string CookieDir = "Assets/IrisModel/HeadRig/Generated";
    const float CookieHalfDeg = 80f;
    // every RIG_REFIT light of the left unit: the diffuse / shadow spot, the specular twins ((glint) spot, (glint face) rectangle) and
    // the temporal LED's mirror image; grouped by LED
    static Light[] LeftLights(HeadRigState st) => AllLights().Where(l => l.name.StartsWith("LED_") && l.name.Contains("[refit]") && (Root(st) == null || !l.transform.IsChildOf(Root(st)))).ToArray();
    [Serializable] class In
    {
        public string source = "", aim = "back"; public float sep = 64f, hardwareMirrorX = -32f, faceMirrorX = -34.1f, rnMm = 36f, camVfov = 12.93346f, beamHalfDeg = 25f, nasalBeamHalfDeg = 45f, nasalAimDeg = 47f, gazeX, gazeY;
        public float[] leftNasal, leftTemporal, rightNasal, rightTemporal, rightCamPos, rightCamFwd, rightCamUp, eyeT;
    }
    [Serializable] class Restore
    {
        public string[] names; public Vector3[] pos; public Quaternion[] rot; public float[] cd; public int[] shadows; public Vector2[] area;
        public Vector3 eyeLocalPos; public Quaternion eyeLocalRot; public float gazeX, gazeY; public string[] offNames; public string[] cookies; public bool[] enabled;
    }

    static HeadRigState St() => UnityEngine.Object.FindFirstObjectByType<HeadRigState>() ?? throw new Exception("no HeadRigState in the open scene");
    static IEnumerable<Light> AllLights() => UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None);
    static Light Named(string n) => AllLights().FirstOrDefault(l => l.name == n);
    static Transform Root(HeadRigState st) => st.transform.Find(RootName);
    public static bool IsOn() { var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); return st != null && Root(st) != null; }
    static Vector3 V3(float[] v) => new Vector3(v[0], v[1], v[2]);
    static string F(Vector3 v) => $"({v.x:F2},{v.y:F2},{v.z:F2})";
    static float Beam(float cosT, float halfDeg) => cosT <= 0 ? 0f : Mathf.Pow(cosT, Mathf.Log(0.5f) / Mathf.Log(Mathf.Cos(halfDeg * Mathf.Deg2Rad)));

    // LED beam cookie cos^n theta, half power at halfDeg, over a +-80 deg spot (same format as RigRefitDemo's)
    static Texture2D Cookie(float halfDeg)
    {
        string path = $"{CookieDir}/RigRefit_LedBeam_cos_half{halfDeg:F0}deg.asset";
        var ck = AssetDatabase.LoadAssetAtPath<Texture2D>(path); if (ck != null) return ck;
        const int N = 256; ck = new Texture2D(N, N, TextureFormat.RGBA32, false, true) { wrapMode = TextureWrapMode.Clamp };
        float tA = Mathf.Tan(CookieHalfDeg * Mathf.Deg2Rad); var cols = new Color[N * N];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { var d = new Vector3(((x + 0.5f) / N * 2 - 1) * tA, ((y + 0.5f) / N * 2 - 1) * tA, 1f).normalized; float g = Beam(d.z, halfDeg); cols[y * N + x] = new Color(g, g, g, 1f); }
        ck.SetPixels(cols); ck.Apply(); AssetDatabase.CreateAsset(ck, path); return ck;
    }

    // mirror of a rig-local TRS about the plane x = m (reflection diag(-1,1,1)): rotation (x,-y,-z,w), scale x negated
    static void MirrorInto(Transform src, Transform dst, Transform rig, float m)
    {
        var p = rig.InverseTransformPoint(src.position); var q = Quaternion.Inverse(rig.rotation) * src.rotation; var s = src.lossyScale;
        dst.SetParent(rig.Find(RootName), false);
        dst.localPosition = new Vector3(2 * m - p.x, p.y, p.z); dst.localRotation = new Quaternion(q.x, -q.y, -q.z, q.w); dst.localScale = new Vector3(-s.x, s.y, s.z);
    }
    static GameObject MirrorCopy(Transform src, Transform rig, float m, string name)
    {
        var go = UnityEngine.Object.Instantiate(src.gameObject); go.name = name; MirrorInto(src, go.transform, rig, m);
        foreach (var pr in go.GetComponentsInChildren<PlanarReflectionProbe>(true)) { if (pr.gameObject == go) UnityEngine.Object.DestroyImmediate(pr); else UnityEngine.Object.DestroyImmediate(pr.gameObject); }   // no second planar probe (GPU)
        foreach (var hs in go.GetComponentsInChildren<HeadRigState>(true)) UnityEngine.Object.DestroyImmediate(hs);
        foreach (var c in go.GetComponentsInChildren<Camera>(true)) UnityEngine.Object.DestroyImmediate(c.gameObject);
        foreach (var l in go.GetComponentsInChildren<Light>(true)) UnityEngine.Object.DestroyImmediate(l.gameObject);
        Undo.RegisterCreatedObjectUndo(go, "two eyes"); return go;
    }
    static Light Led(string name, Vector3 posRig, Vector3 axisRig, Light like, Transform rig, Transform parent)
    {
        var hdL = like.GetComponent<HDAdditionalLightData>(); bool rt = hdL != null && hdL.useRayTracedShadows;
        var L = HdrpUtil.PointLight(name, posRig, like.intensity, like.shapeRadius, rt, rig); L.transform.SetParent(parent, true);
        L.type = LightType.Spot; L.spotAngle = like.spotAngle; L.innerSpotAngle = like.innerSpotAngle; L.cookie = like.cookie;
        L.transform.rotation = Quaternion.LookRotation(rig.TransformDirection(axisRig)); L.shadows = like.shadows;
        var hd = L.GetComponent<HDAdditionalLightData>(); var hl = like.GetComponent<HDAdditionalLightData>();
        hd.maxSmoothness = 1f; if (hl != null) { hd.affectDiffuse = hl.affectDiffuse; hd.affectSpecular = hl.affectSpecular; }
        Undo.RegisterCreatedObjectUndo(L.gameObject, "two eyes LED"); return L;
    }

    public static string Build()
    {
        var st = St(); var rig = st.transform; var log = new System.Text.StringBuilder();
        if (IsOn()) Remove();
        if (!RigRefitDemo.IsOn()) log.Append("rig_refit was off -> " + RigRefitDemo.Build().Split(';')[0] + "; ");
        if (!File.Exists(InputPath)) throw new Exception("no input " + InputPath + " (run analysis/eyemodel/two_eyes/make_unity_input.py, f531_pose.py)");
        var a = JsonUtility.FromJson<In>(File.ReadAllText(InputPath));
        var left = LeftLights(st); if (left.Length == 0) throw new Exception("no [refit] LED lights (rig_refit on)");
        var eye = st.eye ?? throw new Exception("no eye");
        var rs = new Restore
        {
            names = left.Select(l => l.name).ToArray(), pos = left.Select(l => l.transform.position).ToArray(), rot = left.Select(l => l.transform.rotation).ToArray(), cd = left.Select(l => l.intensity).ToArray(),
            shadows = left.Select(l => (int)l.shadows).ToArray(), area = left.Select(l => l.areaSize).ToArray(), cookies = left.Select(l => l.cookie != null ? AssetDatabase.GetAssetPath(l.cookie) : "").ToArray(), enabled = left.Select(l => l.enabled).ToArray(),
            offNames = AllLights().Where(l => l.enabled && l.name == "Reflection N2").Select(l => l.name).ToArray(), eyeLocalPos = eye.localPosition, eyeLocalRot = eye.localRotation, gazeX = st.gazeX, gazeY = st.gazeY,
        };
        File.WriteAllText(RestorePath, JsonUtility.ToJson(rs, true));
        var rec = new List<UnityEngine.Object> { eye, st }; rec.AddRange(left.Select(l => (UnityEngine.Object)l.transform)); rec.AddRange(left); Undo.RecordObjects(rec.ToArray(), "two eyes");

        foreach (var n in rs.offNames) { var L = Named(n); Undo.RecordObject(L, "two eyes"); L.enabled = false; log.Append($"{n} (look_fix's equivalent N2 source) OFF: the cross LED makes N2 now; "); }
        var ckN = Cookie(a.nasalBeamHalfDeg);
        // 1. eye pose (f531 re-solved with the two-eye rig)
        if (a.eyeT != null && a.eyeT.Length == 3) { eye.position = rig.TransformPoint(V3(a.eyeT)); st.gazeX = a.gazeX; st.gazeY = a.gazeY; eye.localRotation = Quaternion.Euler(st.gazeY, -st.gazeX, 0); }
        var apex = rig.InverseTransformPoint(eye.TransformPoint(new Vector3(0, 0, -13.85f)));
        log.Append($"eye rig {F(rig.InverseTransformPoint(eye.position))} gaze {st.gazeX:F2}/{st.gazeY:F2}; ");

        // 2. left LEDs to the two-eye rig (mirror images stay: the plate and the temporal LED are unchanged). Spots: cd so that
        //    I(theta_apex) / d^2 is kept. Glint faces (specular-only rectangles): turned with the LED->apex direction, size x d_new/d_old
        //    (a mirror image keeps radiance; its angular size, i.e. the glint size, scales as area / d^2)
        foreach (var L in left.Where(l => !l.name.Contains("(mirror image)")))
        {
            bool nasal = L.name.StartsWith("LED_nasal"); var P = V3(nasal ? a.leftNasal : a.leftTemporal);
            var oldP = rig.InverseTransformPoint(L.transform.position); var oldAx = rig.InverseTransformDirection(L.transform.forward);
            float dOld = (apex - oldP).magnitude, dNew = (apex - P).magnitude;
            if (L.type == LightType.Spot || L.type == LightType.Point)
            {
                var toApex = (apex - P).normalized;
                var ax = !nasal ? toApex : a.aim == "back" ? Vector3.RotateTowards(toApex, Vector3.forward, a.nasalAimDeg * Mathf.Deg2Rad, 0f) : toApex;
                float hNew = nasal && a.aim == "back" ? a.nasalBeamHalfDeg : a.beamHalfDeg;
                float bOld = L.type == LightType.Spot ? Beam(Vector3.Dot(oldAx, (apex - oldP).normalized), a.beamHalfDeg) : 1f, bNew = Beam(Vector3.Dot(ax, toApex), hNew);
                if (nasal && L.type == LightType.Spot) L.cookie = ckN;
                L.intensity = L.intensity * (dNew * dNew) / (dOld * dOld) * bOld / Mathf.Max(bNew, 1e-4f);
                L.transform.SetPositionAndRotation(rig.TransformPoint(P), Quaternion.LookRotation(rig.TransformDirection(ax)));
                log.Append($"{L.name} -> rig {F(P)} aim {F(ax)} ({Vector3.Angle(ax, toApex):F0} deg off the apex), half-power {hNew:F0} deg, {L.intensity:F0} cd (beam to apex {bNew:F3}); ");
            }
            else
            {
                var q = Quaternion.FromToRotation(rig.TransformDirection((apex - oldP).normalized), rig.TransformDirection((apex - P).normalized));
                L.transform.SetPositionAndRotation(rig.TransformPoint(P), q * L.transform.rotation); L.areaSize = L.areaSize * (dNew / dOld);
                log.Append($"{L.name} ({L.type}) -> rig {F(P)}, size x{dNew / dOld:F3}; ");
            }
        }

        // 3. right side
        var root = new GameObject(RootName); root.transform.SetParent(rig, false); Undo.RegisterCreatedObjectUndo(root, "two eyes");
        var reye = MirrorCopy(eye, rig, a.faceMirrorX, "RightEye" + Tag);
        log.Append($"right eye rig {F(reye.transform.localPosition)} (mirror of the left about Gawain's midline x {a.faceMirrorX:F1}); ");
        var head = rig.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name.StartsWith("GawainHead"));
        if (head != null) { var rh = MirrorCopy(head, rig, a.faceMirrorX, "RightFace (mirrored Gawain)" + Tag); log.Append($"face mirrored ({rh.GetComponentsInChildren<Renderer>(true).Length} renderers); "); }
        else log.Append("NO Gawain head in the scene (no nose: the cross glint is never blocked); ");
        var plate = rig.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == "HotMirror" && !t.IsChildOf(root.transform));
        if (plate != null) { MirrorCopy(plate, rig, a.hardwareMirrorX, "HotMirror_right" + Tag); log.Append("right plate mirrored about x " + a.hardwareMirrorX.ToString("F1") + "; "); }
        foreach (var L in left)
        {   // the right unit's lights = mirror images of the left unit's about the goggle midplane (symmetric hardware)
            var go = UnityEngine.Object.Instantiate(L.gameObject); go.name = L.name.Replace("[refit]", "[right unit]") + Tag; MirrorInto(L.transform, go.transform, rig, a.hardwareMirrorX);
            go.transform.localScale = Vector3.one; Undo.RegisterCreatedObjectUndo(go, "two eyes LED"); var R = go.GetComponent<Light>();
            log.Append($"{R.name} rig {F(go.transform.localPosition)} {R.intensity:F1} {R.lightUnit}{(R.enabled ? "" : " (off)")}; ");
        }
        // the cross glint: the "(glint face)" rectangles face their own eye (the other eye is behind them), so the RIGHT unit's specular-only
        // spot twin "(glint)" (point emitter r 0.2 mm, the LED beam cookie, same cd as the diffuse spot) is switched ON: it makes the right
        // nasal LED's glint on the LEFT eye with the beam-weighted intensity. (It also adds a highlight on the right eye's own nasal glint,
        // which blooms in the right view; the left unit's twin stays off so the left view's own N is unchanged.)
        foreach (var L in AllLights().Where(l => l.name.StartsWith("LED_nasal [right unit] (glint)")))
        { Undo.RecordObject(L, "two eyes"); L.enabled = true; log.Append($"{L.name} ON (cross glint); "); }
        // right camera (disabled; 'two_eyes shot' renders it)
        var cam = st.virtualCam; var rc = UnityEngine.Object.Instantiate(cam.gameObject, root.transform); rc.name = "VirtualCam_right" + Tag;
        foreach (Transform ch in rc.transform.Cast<Transform>().ToList()) UnityEngine.Object.DestroyImmediate(ch.gameObject);
        rc.transform.SetPositionAndRotation(rig.TransformPoint(V3(a.rightCamPos)), Quaternion.LookRotation(rig.TransformDirection(V3(a.rightCamFwd)), rig.TransformDirection(V3(a.rightCamUp))));
        var c2 = rc.GetComponent<Camera>(); c2.enabled = false; c2.fieldOfView = a.camVfov; c2.targetTexture = null;
        log.Append($"right VirtualCam rig {F(V3(a.rightCamPos))}; ");
        SceneView.RepaintAll(); return log.ToString().TrimEnd(' ', ';');
    }

    public static string Remove()
    {
        var st = St(); string msg = ""; var root = Root(st);
        if (root != null) { Undo.DestroyObjectImmediate(root.gameObject); msg += "removed " + RootName + "; "; }
        if (!File.Exists(RestorePath)) return msg + "nothing to restore";
        var rs = JsonUtility.FromJson<Restore>(File.ReadAllText(RestorePath));
        for (int i = 0; i < rs.names.Length; i++)
        {
            var L = AllLights().FirstOrDefault(l => l.name == rs.names[i] && (Root(st) == null || !l.transform.IsChildOf(Root(st)))); if (L == null) { msg += "missing " + rs.names[i] + "; "; continue; }
            Undo.RecordObjects(new UnityEngine.Object[] { L.transform, L }, "two eyes restore"); L.transform.SetPositionAndRotation(rs.pos[i], rs.rot[i]); L.intensity = rs.cd[i]; L.shadows = (LightShadows)rs.shadows[i]; if (rs.area != null && rs.area.Length > i) L.areaSize = rs.area[i]; if (rs.enabled != null && rs.enabled.Length > i) L.enabled = rs.enabled[i]; if (rs.cookies != null && rs.cookies.Length > i) L.cookie = rs.cookies[i] == "" ? null : AssetDatabase.LoadAssetAtPath<Texture2D>(rs.cookies[i]);
        }
        if (rs.offNames != null) foreach (var n in rs.offNames) { var L = Named(n); if (L != null) { Undo.RecordObject(L, "two eyes restore"); L.enabled = true; } }
        Undo.RecordObjects(new UnityEngine.Object[] { st.eye, st }, "two eyes restore");
        st.eye.localPosition = rs.eyeLocalPos; st.eye.localRotation = rs.eyeLocalRot; st.gazeX = rs.gazeX; st.gazeY = rs.gazeY;
        File.Delete(RestorePath); SceneView.RepaintAll(); return msg + "left LEDs and eye pose restored";
    }

    public static string CrossShadow(bool on)
    {
        var Ls = AllLights().Where(l => l.name.StartsWith("LED_nasal [right unit] (glint")).ToArray(); if (Ls.Length == 0) throw new Exception("two_eyes is off");
        foreach (var L in Ls) { Undo.RecordObject(L, "cross shadow"); L.shadows = on ? LightShadows.Soft : LightShadows.None; var hd = L.GetComponent<HDAdditionalLightData>(); if (hd != null && on) hd.useRayTracedShadows = true; }
        SceneView.RepaintAll();
        return "cross glint twin shadows " + (on ? "ON (the nose can block N2)" : "OFF");
    }

    // render the right VirtualCam to _live/game_right.png
    public static string Shot(int w = 1451, int h = 1080)
    {
        var st = St(); var root = Root(st) ?? throw new Exception("two_eyes is off");
        var cam = root.GetComponentsInChildren<Camera>(true).First(); var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32);
        cam.enabled = true; cam.targetTexture = rt;
        try { for (int i = 0; i < 2; i++) cam.Render(); RenderTexture.active = rt; var tex = new Texture2D(w, h, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, w, h), 0, 0); tex.Apply(); File.WriteAllBytes(Path.Combine(LiveCommand.Dir, "game_right.png"), tex.EncodeToPNG()); UnityEngine.Object.DestroyImmediate(tex); }
        finally { RenderTexture.active = null; cam.targetTexture = null; cam.enabled = false; rt.Release(); UnityEngine.Object.DestroyImmediate(rt); }
        return $"game_right.png {w}x{h} written";
    }

    public static string Info()
    {
        var st = St(); var rig = st.transform; var sb = new System.Text.StringBuilder(IsOn() ? "two_eyes ON\n" : "two_eyes off\n");
        foreach (var L in AllLights().Where(l => l.name.StartsWith("LED_") && l.enabled))
            sb.Append($"{L.name}: {L.intensity:F0} cd rig {F(rig.InverseTransformPoint(L.transform.position))} aim {F(rig.InverseTransformDirection(L.transform.forward))} shadows {L.shadows}\n");
        return sb.ToString().TrimEnd();
    }

    // live command: two_eyes on | off | info | shot | crossshadow on|off
    public static string Command(string sub, string[] rest)
    {
        switch ((sub ?? "").ToLowerInvariant())
        {
            case "": case "on": return Build();
            case "off": return Remove();
            case "info": return Info();
            case "shot": return Shot();
            case "crossshadow": return CrossShadow(rest.Length > 0 && rest[0].ToLowerInvariant() == "on");
            default: throw new Exception("two_eyes on|off|info|shot|crossshadow on|off");
        }
    }

    const string Menu = "IrisStudy/Two eyes (both units)/";
    static void Report(Func<string> f) { try { Debug.Log("TwoEyesDemo: " + f()); } catch (Exception e) { Debug.LogError("TwoEyesDemo: " + e.Message); } }
    [MenuItem(Menu + "Two eyes ON", false, 1)] static void MOn() => Report(Build);
    [MenuItem(Menu + "Two eyes OFF", false, 2)] static void MOff() => Report(Remove);
}
