// GoggleBuilder.cs -- the SMI goggle rig around the eye (Plan 1, Task 3): a rough housing (box shell, open at the
// eye-cup side), the HOT MIRROR (thin vertical glass plate, yawed about y, its centre mirrorDist mm in front of the
// eye), and SideCam at the temple looking at the mirror. The hot mirror reflects infrared ~100 % on its front
// surface (eye side); its back surface keeps ~4 % glass reflection (for the baby-glint check, Plan 3).
// The plate casts no shadows: it reflects the LEDs' infrared, it does not absorb it.
//
// Geometry: mirror normal (eye side) n = (sin yaw, 0, cos yaw); SideCam = reflection of the virtual camera in the
// mirror plane, so the side image equals the virtual image flipped left-right. In "side" mode the reflection is
// rendered with an HDRP planar reflection probe on the mirror.
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class GoggleBuilder
{
    public const float MirrorW = 30f, MirrorH = 30f;       // plate size, mm
    // housing interior box (mm): nasal x, temporal x, bottom y, top y, front z, back z (eye-cup side, open)
    public static readonly Vector3 HousingMin = new Vector3(-25f, -22f, -42f);
    public static readonly Vector3 HousingMax = new Vector3(52f, 22f, 6f);

    public static Vector3 MirrorCentre(RigParams p) => new Vector3(0, 0, -p.mirrorDist);
    public static Vector3 MirrorNormal(RigParams p)
    {
        float a = p.mirrorYawDeg * Mathf.Deg2Rad;
        return new Vector3(Mathf.Sin(a), 0, Mathf.Cos(a));
    }
    public static Vector3 Reflect(RigParams p, Vector3 x)
    {
        var c = MirrorCentre(p); var n = MirrorNormal(p);
        return x - 2f * Vector3.Dot(x - c, n) * n;
    }
    public static Vector3 ReflectDir(RigParams p, Vector3 d)
    {
        var n = MirrorNormal(p);
        return d - 2f * Vector3.Dot(d, n) * n;
    }

    public static GameObject Build(RigParams p, Transform root, out Camera sideCam)
    {
        var g = new GameObject("Goggles");
        g.transform.SetParent(root, false);

        // housing: 5 walls (no wall on the eye-cup side), matte black
        var black = HdrpUtil.Lit(new Color(0.02f, 0.02f, 0.02f));
        var housing = new GameObject("Housing");
        housing.transform.SetParent(g.transform, false);
        Vector3 lo = HousingMin, hi = HousingMax, mid = (lo + hi) / 2f, size = hi - lo;
        const float w = 1.5f;
        Wall("Front", new Vector3(mid.x, mid.y, lo.z - w / 2), new Vector3(size.x, size.y, w), black, housing.transform);
        Wall("Top", new Vector3(mid.x, hi.y + w / 2, mid.z), new Vector3(size.x, w, size.z), black, housing.transform);
        Wall("Bottom", new Vector3(mid.x, lo.y - w / 2, mid.z), new Vector3(size.x, w, size.z), black, housing.transform);
        Wall("Nasal", new Vector3(lo.x - w / 2, mid.y, mid.z), new Vector3(w, size.y, size.z), black, housing.transform);
        Wall("Temporal", new Vector3(hi.x + w / 2, mid.y, mid.z), new Vector3(w, size.y, size.z), black, housing.transform);

        // hot mirror: frame with +z = n (toward the eye and the side camera)
        var n = MirrorNormal(p);
        var mirror = new GameObject("HotMirror");
        mirror.transform.SetParent(g.transform, false);
        mirror.transform.localPosition = MirrorCentre(p);
        mirror.transform.localRotation = Quaternion.LookRotation(n, Vector3.up);
        var front = GameObject.CreatePrimitive(PrimitiveType.Quad);       // quad normal is local -z
        front.name = "MirrorFront";
        Object.DestroyImmediate(front.GetComponent<Collider>());
        front.transform.SetParent(mirror.transform, false);
        front.transform.localRotation = Quaternion.Euler(0, 180, 0);       // face +z (= n)
        front.transform.localScale = new Vector3(MirrorW, MirrorH, 1);
        front.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Color.white, 1f, 1f);   // IR mirror ~100 %
        var back = GameObject.CreatePrimitive(PrimitiveType.Quad);
        back.name = "MirrorBack";
        Object.DestroyImmediate(back.GetComponent<Collider>());
        back.transform.SetParent(mirror.transform, false);
        back.transform.localPosition = new Vector3(0, 0, -p.mirrorThick);  // faces -n: plain glass, ~4 % Fresnel
        back.transform.localScale = new Vector3(MirrorW, MirrorH, 1);
        back.GetComponent<MeshRenderer>().sharedMaterial = Glass();
        foreach (var r in mirror.GetComponentsInChildren<MeshRenderer>())
        {
            r.shadowCastingMode = ShadowCastingMode.Off;
            // rendering layer 1 only: the LEDs (layer 0) do not light the plate directly. HDRP's analytic specular of
            // a near light on a smoothness-1 plate is a wide clamped-roughness glow over the whole mirror, not the
            // LED's sharp mirror image; the reflection (planar probe) is unaffected.
            r.renderingLayerMask = 1u << 1;
        }

        // side camera: reflection of the virtual camera (at (0,0,-camDist) looking +z) in the mirror plane
        sideCam = HdrpUtil.MakeCamera("SideCam", p.camFovDeg, g.transform);
        var vpos = new Vector3(0, 0, -p.camDist);
        sideCam.transform.localPosition = Reflect(p, vpos);
        sideCam.transform.localRotation = Quaternion.LookRotation(ReflectDir(p, Vector3.forward), Vector3.up);
        return g;
    }

    // planar reflection probe on the mirror's front surface (used by camMode "side")
    public static void AddMirrorProbe(RigParams p, Transform mirror, bool rayTraced)
    {
        var probeGo = new GameObject("MirrorProbe");
        probeGo.transform.SetParent(mirror, false);
        var probe = probeGo.AddComponent<PlanarReflectionProbe>();
        probe.mode = ProbeSettings.Mode.Realtime;
        probe.realtimeMode = ProbeSettings.RealtimeMode.EveryFrame;
        probe.influenceVolume.shape = InfluenceShape.Box;
        probe.influenceVolume.boxSize = new Vector3(MirrorW + 2, MirrorH + 2, 2f);
        ref var s = ref probe.settingsRaw;
        s.proxySettings.mirrorPositionProxySpace = Vector3.zero;
        s.proxySettings.mirrorRotationProxySpace = Quaternion.identity;    // mirror normal = probe forward = n
        s.resolutionScalable.useOverride = true;
        s.resolutionScalable.@override = PlanarReflectionAtlasResolution.Resolution4096;
        s.lighting.lightLayer = UnityEngine.Rendering.HighDefinition.RenderingLayerMask.RenderingLayer2;              // applies to the plate (rendering layer 1)
        // capture like the main cameras: black background, no SSS (mm scene), same shadows
        s.cameraSettings.bufferClearing.clearColorMode = HDAdditionalCameraData.ClearColorMode.Color;
        s.cameraSettings.bufferClearing.backgroundColorHDR = Color.black;
        s.cameraSettings.customRenderingSettings = true;
        ProbeFS(ref s.cameraSettings, FrameSettingsField.SubsurfaceScattering, false);
        ProbeFS(ref s.cameraSettings, FrameSettingsField.SSAO, false);
        ProbeFS(ref s.cameraSettings, FrameSettingsField.ContactShadows, false);
        ProbeFS(ref s.cameraSettings, FrameSettingsField.Volumetrics, false);
        ProbeFS(ref s.cameraSettings, FrameSettingsField.RayTracing, rayTraced);
        ProbeFS(ref s.cameraSettings, FrameSettingsField.ScreenSpaceShadows, rayTraced);
    }

    static void ProbeFS(ref CameraSettings c, FrameSettingsField f, bool on)
    {
        c.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)f] = true;
        c.renderingPathCustomFrameSettings.SetEnabled(f, on);
    }

    // inside the eye cup: inside the housing, in front of the eye (z < 0), outside the eyeball, not behind the
    // mirror plate (behind its plane AND within the plate's outline)
    public static string CheckInCup(RigParams p, Vector3 x)
    {
        if (x.x < HousingMin.x || x.x > HousingMax.x || x.y < HousingMin.y || x.y > HousingMax.y || x.z < HousingMin.z || x.z > HousingMax.z)
            return $"outside the goggle housing {HousingMin}..{HousingMax}";
        if (x.z >= 0f) return "behind the eye (z >= 0)";
        if (x.magnitude <= p.eyeR + 0.5f) return "inside the eyeball";
        var c = MirrorCentre(p); var n = MirrorNormal(p);
        float d = Vector3.Dot(x - c, n);
        if (d < 0f)
        {
            var q = x - d * n - c;
            var t = Vector3.Cross(Vector3.up, n).normalized;
            if (Mathf.Abs(Vector3.Dot(q, t)) <= MirrorW / 2 && Mathf.Abs(q.y) <= MirrorH / 2) return "behind the hot mirror";
        }
        return null;
    }

    static void Wall(string name, Vector3 pos, Vector3 size, Material m, Transform parent)
    {
        var c = GameObject.CreatePrimitive(PrimitiveType.Cube);
        c.name = name;
        Object.DestroyImmediate(c.GetComponent<Collider>());
        c.transform.SetParent(parent, false);
        c.transform.localPosition = pos;
        c.transform.localScale = size;
        c.GetComponent<MeshRenderer>().sharedMaterial = m;
    }

    static Material Glass()
    {
        var m = new Material(Shader.Find("HDRP/Lit"));
        m.SetColor("_BaseColor", new Color(1, 1, 1, 0f));
        m.SetFloat("_Smoothness", 1f);
        m.SetFloat("_Metallic", 0f);
        HDMaterial.SetSurfaceType(m, true);
        HDMaterial.ValidateMaterial(m);
        return m;
    }
}
