using System.Collections.Generic;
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
    // housing interior box (mm): nasal x, temporal x, bottom y, top y, front z, back z (eye-cup side, open)
    public static readonly Vector3 HousingMin = new Vector3(-36f, -32f, -64f);
    public static readonly Vector3 HousingMax = new Vector3(50f, 32f, 6f);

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
        var refl = Mathf.Clamp01(p.mirrorReflectivity);
        Plate("MirrorFront", p, 0f, +1f, HdrpUtil.Lit(new Color(refl, refl, refl), 1f, 1f), mirror.transform);   // IR mirror
        Plate("MirrorBack", p, -p.mirrorThick, -1f, Glass(), mirror.transform);                                     // plain glass, ~4 %
        foreach (var r in mirror.GetComponentsInChildren<MeshRenderer>())
        {
            r.shadowCastingMode = ShadowCastingMode.Off;
            // rendering layer 1 only: the LEDs (layer 0) do not light the plate directly. HDRP's analytic specular of
            // a near light on a smoothness-1 plate is a wide clamped-roughness glow over the whole mirror, not the
            // LED's sharp mirror image; the reflection (planar probe) is unaffected.
            r.renderingLayerMask = 1u << 1;
        }

        // foam eye cup around the eye, from the face to its front wall (with the aperture the eye's mirror image passes)
        BuildEyeCup(p, g.transform);

        // side camera: the reflection of the virtual camera (lens at camHeight, pitch camPitchDeg) in the mirror plane
        sideCam = HdrpUtil.MakeCamera("SideCam", p.camFovDeg, g.transform);
        var vrot = Quaternion.Euler(-p.camPitchDeg, 0, 0);
        sideCam.transform.localPosition = Reflect(p, new Vector3(0, p.camHeight, -p.camDist));
        sideCam.transform.localRotation = Quaternion.LookRotation(ReflectDir(p, vrot * Vector3.forward), ReflectDir(p, vrot * Vector3.up));
        return g;
    }

    // the plate: a tall rectangle mirrorW x mirrorH with its nasal-bottom corner cut, in the HotMirror frame
    // (local +z = n toward the eye; local +x = up x n points temporal-forward, so nasal = -x)
    static void Plate(string name, RigParams p, float z, float facing, Material m, Transform parent)
    {
        float hw = p.mirrorW / 2, hh = p.mirrorH / 2, c = Mathf.Clamp(p.mirrorCutCorner, 0f, Mathf.Min(p.mirrorW, p.mirrorH) * 0.9f);
        var outline = new List<Vector3> {
            new Vector3(-hw + c, -hh, z), new Vector3(hw, -hh, z), new Vector3(hw, hh, z), new Vector3(-hw, hh, z), new Vector3(-hw, -hh + c, z) };
        var V = new List<Vector3> { new Vector3(0, 0, z) }; V.AddRange(outline);
        var T = new List<int>();
        for (int i = 0; i < outline.Count; i++) { int a = 1 + i, b = 1 + (i + 1) % outline.Count; T.AddRange(new[] { 0, a, b }); }
        var mesh = new Mesh(); mesh.SetVertices(V); mesh.SetTriangles(T, 0); mesh.RecalculateNormals();
        if (Mathf.Sign(mesh.normals[0].z) != Mathf.Sign(facing))
        {
            for (int i = 0; i < T.Count; i += 3) { int x = T[i + 1]; T[i + 1] = T[i + 2]; T[i + 2] = x; }
            mesh.SetTriangles(T, 0); mesh.RecalculateNormals();
        }
        mesh.RecalculateBounds();
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.AddComponent<MeshFilter>().sharedMesh = mesh;
        go.AddComponent<MeshRenderer>().sharedMaterial = m;
    }

    // thick foam eye cup: a tube (inner radius cupRadius, cupWall thick) from the face (cupFaceZ) to cupFrontZ, closed
    // by a front wall with a circular aperture (radius cupAperture). Matte black, opaque.
    static void BuildEyeCup(RigParams p, Transform parent)
    {
        var cup = new GameObject("EyeCup");
        cup.transform.SetParent(parent, false);
        var foam = HdrpUtil.Lit(new Color(0.015f, 0.015f, 0.015f), 0f, 0f, true);
        int n = 128;
        float r0 = p.cupRadius, r1 = p.cupRadius + p.cupWall, za = p.cupFrontZ, zb = p.cupFaceZ;
        var V = new List<Vector3>(); var T = new List<int>();
        void Quad(Vector3 a, Vector3 b, Vector3 c, Vector3 d) { int k = V.Count; V.Add(a); V.Add(b); V.Add(c); V.Add(d); T.AddRange(new[] { k, k + 1, k + 2, k, k + 2, k + 3 }); }
        for (int i = 0; i < n; i++)
        {
            float a0 = 2 * Mathf.PI * i / n, a1 = 2 * Mathf.PI * (i + 1) / n;
            Vector3 u0 = new Vector3(Mathf.Cos(a0), Mathf.Sin(a0), 0), u1 = new Vector3(Mathf.Cos(a1), Mathf.Sin(a1), 0);
            Vector3 Z(float z) => new Vector3(0, 0, z);
            Quad(u0 * r0 + Z(za), u1 * r0 + Z(za), u1 * r0 + Z(zb), u0 * r0 + Z(zb));             // inner tube
            Quad(u0 * r1 + Z(za), u0 * r1 + Z(zb), u1 * r1 + Z(zb), u1 * r1 + Z(za));             // outer tube
            Quad(u0 * p.cupAperture + Z(za), u0 * r1 + Z(za), u1 * r1 + Z(za), u1 * p.cupAperture + Z(za));   // front wall
            float zf = za + 1.5f;                                                                  // front wall back face
            Quad(u0 * p.cupAperture + Z(zf), u1 * p.cupAperture + Z(zf), u1 * r0 + Z(zf), u0 * r0 + Z(zf));
            Quad(u0 * p.cupAperture + Z(za), u1 * p.cupAperture + Z(za), u1 * p.cupAperture + Z(zf), u0 * p.cupAperture + Z(zf));  // aperture rim
        }
        var mesh = new Mesh { indexFormat = IndexFormat.UInt32 };
        mesh.SetVertices(V); mesh.SetTriangles(T, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
        var go = new GameObject("Foam");
        go.transform.SetParent(cup.transform, false);
        go.AddComponent<MeshFilter>().sharedMesh = mesh;
        var r = go.AddComponent<MeshRenderer>();
        r.sharedMaterial = foam;
        r.shadowCastingMode = ShadowCastingMode.TwoSided;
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
        probe.influenceVolume.boxSize = new Vector3(p.mirrorW + 2, p.mirrorH + 2, 2f);
        ref var s = ref probe.settingsRaw;
        s.proxySettings.mirrorPositionProxySpace = Vector3.zero;
        s.proxySettings.mirrorRotationProxySpace = Quaternion.identity;    // mirror normal = probe forward = n
        s.resolutionScalable.useOverride = true;
        s.resolutionScalable.@override = PlanarReflectionAtlasResolution.Resolution2048;   // 4096 was heavy on an 8 GB GPU shared by several Unity instances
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
        ProbeFS(ref s.cameraSettings, FrameSettingsField.DirectSpecularLighting, true);   // glints in the mirror image
    }

    static void ProbeFS(ref CameraSettings c, FrameSettingsField f, bool on)
    {
        c.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)f] = true;
        c.renderingPathCustomFrameSettings.SetEnabled(f, on);
    }

    // inside the eye cup: inside the housing, in front of the eye (z < 0), outside the eyeball, not behind the
    // mirror plate (behind its plane AND within the plate's outline)
    // inside the eye cup: in front of the eye (z < 0), behind the cup's front wall and in front of the face, inside
    // the cup's tube, outside the eyeball, and not behind the mirror plate
    public static string CheckInCup(RigParams p, Vector3 x)
    {
        if (x.x < HousingMin.x || x.x > HousingMax.x || x.y < HousingMin.y || x.y > HousingMax.y || x.z < HousingMin.z || x.z > HousingMax.z)
            return $"outside the goggle housing {HousingMin}..{HousingMax}";
        if (x.z >= 0f) return "behind the eye (z >= 0)";
        if (x.z < p.cupFrontZ) return $"in front of the eye cup's front wall (z < {p.cupFrontZ})";
        if (new Vector2(x.x, x.y).magnitude > p.cupRadius) return $"outside the eye cup's tube (radius {p.cupRadius})";
        if (x.magnitude <= p.eyeR + 0.5f) return "inside the eyeball";
        var c = MirrorCentre(p); var n = MirrorNormal(p);
        float d = Vector3.Dot(x - c, n);
        if (d < 0f)
        {
            var q = x - d * n - c;
            var t = Vector3.Cross(Vector3.up, n).normalized;
            if (Mathf.Abs(Vector3.Dot(q, t)) <= p.mirrorW / 2 && Mathf.Abs(q.y) <= p.mirrorH / 2) return "behind the hot mirror";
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
        c.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;   // all lights are inside the housing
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
