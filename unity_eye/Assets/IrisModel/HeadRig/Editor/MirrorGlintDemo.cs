// MirrorGlintDemo.cs -- the hot-mirror result (D:/Komisaruk_Lab/Iris Study/HOT_MIRROR/RESULTS.md, 2026-12-23) live in the open
// scene: (1) the rim LEDs moved to the glint-refit positions (light_model PROPOSED_RIG_LEDS + HOT_MIRROR distances),
// (2) the HotMirror plate moved to the fitted plate-to-eye distance (lens-to-plate 20-40 mm, not 48), (3) each LED's image
// in the plate's IR-reflecting front surface added as a light: the rasteriser does not bounce LED light off the plate, so the
// LED -> mirror -> eye path (the 'medium glint' between the two big ones) is modelled by a point light at the mirror image.
// Frame: rig root (HeadRigState transform) local, mm, globe centre at the origin, -z toward the virtual camera, +x temporal
// (left eye), the same frame LashLightDemo uses. Originals are saved in _live/mirror_glint_restore.json; 'off' restores.
// Live commands (LiveCommand.cs): mirror_glint_demo <plateToEyeMm>|off, mirror_leds on|off, get_pos <path|name>.
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;

public static class MirrorGlintDemo
{
    public const string ImageSuffix = " (mirror image)";
    static string RestorePath => Path.Combine(LiveCommand.Dir, "mirror_glint_restore.json");

    // glint-refit LED positions (mm, rig frame). Temporal: HOT_MIRROR PROPOSED_MIRROR_PARAMS pos_mm_if_plate_28 (from the medium
    // glint). Nasal: refit direction az +45.2 el +1.1 (PROPOSED_RIG_LEDS); its distance is NOT identified by the glints, so it is
    // set to the temporal LED's 29 mm (it must sit in front of the plate: <= 28-34 mm path for lens-to-plate 20-28 mm).
    static readonly Vector3 TemporalPos = new Vector3(19.8f, -2.1f, -21.4f);
    static readonly Vector3 NasalPos = 29f * new Vector3(-Mathf.Sin(45.2f * Mathf.Deg2Rad) * Mathf.Cos(1.1f * Mathf.Deg2Rad), Mathf.Sin(1.1f * Mathf.Deg2Rad), -Mathf.Cos(45.2f * Mathf.Deg2Rad) * Mathf.Cos(1.1f * Mathf.Deg2Rad));
    const float MirrorR = 0.995f;   // NIR reflectance of the coated front surface (HOT_MIRROR: 0.98-1.0)

    [Serializable] class Restore { public string[] names; public Vector3[] localPos; public Vector3 mirrorLocalPos; public string mirrorPath; }

    static HeadRigState St() => UnityEngine.Object.FindFirstObjectByType<HeadRigState>() ?? throw new Exception("no HeadRigState in the open scene");
    static Light Led(string n) => UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None).FirstOrDefault(l => l.name == n);
    static Transform Mirror(HeadRigState st) => st.GetComponentsInChildren<Transform>(true).FirstOrDefault(t => t.name == "HotMirror") ?? throw new Exception("no HotMirror in the rig");

    public static string Build(float plateToEyeMm)
    {
        var st = St(); var rig = st.transform; var mirror = Mirror(st);
        var T = Led("LED_temporal") ?? throw new Exception("no LED_temporal"); var N = Led("LED_nasal") ?? throw new Exception("no LED_nasal");
        if (!File.Exists(RestorePath))
        {
            var rs = new Restore { names = new[] { T.name, N.name }, localPos = new[] { rig.InverseTransformPoint(T.transform.position), rig.InverseTransformPoint(N.transform.position) }, mirrorLocalPos = mirror.localPosition, mirrorPath = mirror.name };
            File.WriteAllText(RestorePath, JsonUtility.ToJson(rs, true));
        }
        Undo.RecordObjects(new UnityEngine.Object[] { T.transform, N.transform, mirror }, "mirror glint demo");
        T.transform.position = rig.TransformPoint(TemporalPos);
        N.transform.position = rig.TransformPoint(NasalPos);

        // plate: keep its orientation and lateral position, move its centre to plateToEye in front of the globe centre
        var cLocal = rig.InverseTransformPoint(mirror.position); cLocal.z = -plateToEyeMm;
        mirror.position = rig.TransformPoint(cLocal);
        var n = rig.InverseTransformDirection(mirror.forward).normalized;   // eye-side normal (GoggleBuilder: LookRotation(n))

        string log = $"plate centre rig ({cLocal.x:F1},{cLocal.y:F1},{cLocal.z:F1}) n ({n.x:F3},{n.y:F3},{n.z:F3}); ";
        foreach (var L in new[] { T, N })
        {
            var P = rig.InverseTransformPoint(L.transform.position);
            float side = Vector3.Dot(P - cLocal, n);
            var img = P - 2f * side * n;
            var name = L.name + ImageSuffix;
            var old = Led(name); if (old != null) Undo.DestroyObjectImmediate(old.gameObject);
            var hdSrc = L.GetComponent<HDAdditionalLightData>();
            var M = HdrpUtil.PointLight(name, img, MirrorR * L.intensity, L.shapeRadius, hdSrc != null && hdSrc.useRayTracedShadows, rig);
            M.transform.SetParent(L.transform.parent, true);
            float d = Mathf.Max(1f, (img - new Vector3(0, 0, -13.85f)).magnitude);
            M.GetComponent<HDAdditionalLightData>().maxSmoothness = Mathf.Clamp01(1f - Mathf.Sqrt(0.5f * L.shapeRadius / d));   // as LedBuilder.GlintSize
            Undo.RegisterCreatedObjectUndo(M.gameObject, "mirror image LED");
            log += $"{L.name} at ({P.x:F1},{P.y:F1},{P.z:F1}) {(side > 0 ? "in front of" : "BEHIND")} the plate, image ({img.x:F1},{img.y:F1},{img.z:F1}) {M.intensity:F0} cd; ";
        }
        SceneView.RepaintAll();
        return log + "(LED beam pattern toward the plate unknown: image intensity = 0.995 x LED on-axis)";
    }

    public static string Remove()
    {
        var st = St(); var rig = st.transform; string msg = "";
        foreach (var L in UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None).Where(l => l.name.EndsWith(ImageSuffix)).ToList())
        { Undo.DestroyObjectImmediate(L.gameObject); msg += "removed " + L.name + "; "; }
        if (File.Exists(RestorePath))
        {
            var rs = JsonUtility.FromJson<Restore>(File.ReadAllText(RestorePath));
            for (int i = 0; i < rs.names.Length; i++) { var L = Led(rs.names[i]); if (L != null) { Undo.RecordObject(L.transform, "restore"); L.transform.position = rig.TransformPoint(rs.localPos[i]); } }
            var m = Mirror(st); Undo.RecordObject(m, "restore"); m.localPosition = rs.mirrorLocalPos;
            File.Delete(RestorePath); msg += "LEDs and plate restored";
        }
        SceneView.RepaintAll(); return msg;
    }

    public static string SetImages(bool on)
    {
        int k = 0; foreach (var L in UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None).Where(l => l.name.EndsWith(ImageSuffix))) { Undo.RecordObject(L, "mirror images"); L.enabled = on; k++; }
        SceneView.RepaintAll(); return $"{k} mirror-image LEDs {(on ? "ON" : "OFF")}";
    }

    public static string GetPos(GameObject g)
    {
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>();
        var p = g.transform.position; var r = st != null ? st.transform.InverseTransformPoint(p) : p;
        return $"{g.name}: world ({p.x:F2},{p.y:F2},{p.z:F2}) rig ({r.x:F2},{r.y:F2},{r.z:F2})";
    }

    [MenuItem("IrisStudy/Mirror glint demo/Build (plate 55 mm from the eye)")] static void MenuBuild() => Debug.Log(Build(55f));
    [MenuItem("IrisStudy/Mirror glint demo/Remove (restore LEDs and plate)")] static void MenuRemove() => Debug.Log(Remove());
}
