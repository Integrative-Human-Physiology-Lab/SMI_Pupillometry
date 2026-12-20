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
    public static readonly Vector3 HousingMax = new Vector3(95f, 40f, 6f);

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
        // no front wall: the recordings were made with the goggle's cover/visor off (open front)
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
        // pivot bracket at the plate's bottom (the plate rotates on it into two positions for the eye spacing; the two
        // angles are not documented: mirrorYawDeg is the fitted one)
        Wall("PivotBracket", new Vector3(-p.mirrorW / 2 + 0.3f * p.mirrorW, -p.mirrorH / 2 + 3f, -p.mirrorThick / 2), new Vector3(14f, 9f, 7f),
             HdrpUtil.Lit(new Color(0.02f, 0.02f, 0.02f), 0.3f), mirror.transform);
        foreach (var r in mirror.GetComponentsInChildren<MeshRenderer>())
        {
            r.shadowCastingMode = ShadowCastingMode.Off;
            // rendering layer 1 only: the LEDs (layer 0) do not light the plate directly. HDRP's analytic specular of
            // a near light on a smoothness-1 plate is a wide clamped-roughness glow over the whole mirror, not the
            // LED's sharp mirror image; the reflection (planar probe) is unaffected.
            r.renderingLayerMask = 1u << 1;
        }

        // goggle frame: the black plastic shell along its outline (both eyes, nose cut-out), open in front of the eye
        BuildEyeCup(p, g.transform, null);

        // side camera: the reflection of the virtual camera (lens at camHeight, pitch camPitchDeg) in the mirror plane
        sideCam = HdrpUtil.MakeCamera("SideCam", p.camFovDeg, g.transform);
        var vrot = Quaternion.Euler(-p.camPitchDeg, 0, 0);
        sideCam.transform.localPosition = Reflect(p, new Vector3(0, p.camHeight, -p.camDist));
        sideCam.transform.localRotation = Quaternion.LookRotation(ReflectDir(p, vrot * Vector3.forward), ReflectDir(p, vrot * Vector3.up));
        BuildTempleBox(p, g.transform, sideCam.transform);
        return g;
    }

    // the plate: a tall rectangle mirrorW x mirrorH with its nasal-bottom corner cut, in the HotMirror frame
    // (local +z = n toward the eye; local +x = up x n points temporal-forward, so nasal = -x)
    static void Plate(string name, RigParams p, float z, float facing, Material m, Transform parent)
    {
        // the 2D-VOG / VN15 mirror spare part (evidENT 62000011 photo): a pentagon -- vertical inner (nasal) and outer
        // (temporal, local +x) edges, the top rising from the inner edge (14 % below the peak) to a peak at 36 % of the
        // width, then the long cut down to the outer edge (24 % below the peak): the "upper outer corner cut"
        float hw = p.mirrorW / 2, hh = p.mirrorH / 2, W = p.mirrorW, H = p.mirrorH;
        var outline = new List<Vector3> {
            new Vector3(-hw, -hh, z), new Vector3(hw, -hh, z), new Vector3(hw, hh - 0.24f * H, z),
            new Vector3(-hw + 0.36f * W, hh, z), new Vector3(-hw, hh - 0.14f * H, z) };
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

    // centre line of the shell (scene frame, mm, x/y on the face): a rounded rectangle frameW x frameH (outer) minus
    // the gasket width, centred on the nose, with the nose cut-out (an inverted U) in the middle of the bottom edge.
    // Closed, counter-clockwise seen from the front (-z).
    public static List<Vector2> GasketLine(RigParams p)
    {
        float hw = (p.frameW - p.cupWall) / 2f, hh = (p.frameH - p.cupWall) / 2f, rc = Mathf.Min(18f, hh * 0.9f);
        float cx = p.frameCentreX, nb = p.noseNotchW / 2f + p.cupWall / 2f, nt = 0.45f * nb;
        var pts = new List<Vector2>();
        void Arc(Vector2 c, float a0, float a1, int n) { for (int i = 0; i <= n; i++) { float t = Mathf.Lerp(a0, a1, (float)i / n) * Mathf.Deg2Rad; pts.Add(c + rc * new Vector2(Mathf.Cos(t), Mathf.Sin(t))); } }
        // start at the bottom edge right of the notch, go counter-clockwise (temporal side first: +x)
        pts.Add(new Vector2(cx + nb, -hh));
        Arc(new Vector2(cx + hw - rc, -hh + rc), -90, 0, 12);          // bottom-right corner (temporal, left eye side)
        Arc(new Vector2(cx + hw - rc, hh - rc), 0, 90, 12);            // top-right
        Arc(new Vector2(cx - hw + rc, hh - rc), 90, 180, 12);          // top-left (the right eye's side)
        Arc(new Vector2(cx - hw + rc, -hh + rc), 180, 270, 12);        // bottom-left
        pts.Add(new Vector2(cx - nb, -hh));
        // nose notch: up the right eye's side of the nose, over the top, down the left eye's side
        for (int i = 1; i <= 16; i++)
        {
            float t = Mathf.PI * i / 17f;                                // half-ellipse from the left foot to the right foot
            float x = cx - Mathf.Lerp(nb, nt, Mathf.Sin(t)) * Mathf.Cos(t) / Mathf.Max(0.2f, Mathf.Abs(Mathf.Cos(t)) + 1e-3f) * Mathf.Abs(Mathf.Cos(t));
            float y = -hh + (p.noseNotchTopY + hh) * Mathf.Sin(t);
            pts.Add(new Vector2(x, y));
        }
        return pts;
    }

    static List<Vector2> Offset(List<Vector2> line, float d)            // d > 0: outward (to the right of CCW travel)
    {
        var o = new List<Vector2>(); int n = line.Count;
        for (int i = 0; i < n; i++)
        {
            var t = (line[(i + 1) % n] - line[(i - 1 + n) % n]).normalized;
            o.Add(line[i] + d * new Vector2(t.y, -t.x));
        }
        return o;
    }

    public static bool InsideGasketOpening(RigParams p, Vector2 xy)
    {
        var inner = Offset(GasketLine(p), -p.cupWall / 2f);
        bool inside = false;
        for (int i = 0, j = inner.Count - 1; i < inner.Count; j = i++)
            if ((inner[i].y > xy.y) != (inner[j].y > xy.y) && xy.x < (inner[j].x - inner[i].x) * (xy.y - inner[i].y) / (inner[j].y - inner[i].y) + inner[i].x)
                inside = !inside;
        return inside;
    }

    // the goggle's black moulded PLASTIC shell along its outline ("EyeCup/Shell", one piece for both eyes, nose
    // cut-out; photo_02: it rests on the cheeks and the nose bridge; there is no foam around the eyes) and the rigid
    // frame band at its front edge ("EyeCup/Frame"). faceZ(x, y): where the face is behind it (null: the flat plane
    // cupFaceZ). The name EyeCup is kept for compatibility.
    public static GameObject BuildEyeCup(RigParams p, Transform parent, System.Func<Vector2, float> faceZ)
    {
        var cup = new GameObject("EyeCup");
        cup.transform.SetParent(parent, false);
        var foam = HdrpUtil.Lit(new Color(p.cupReflectance, p.cupReflectance, p.cupReflectance), 0.45f, 0f, true); foam.name = "ShellPlastic";
        var line = GasketLine(p);
        var inner = Offset(line, -p.cupWall / 2f); var outer = Offset(line, p.cupWall / 2f);
        int n = line.Count, m = 14;
        var V = new List<Vector3>(); var T = new List<int>();
        for (int i = 0; i <= n; i++)
        {
            int k = i % n;
            float zb = faceZ != null ? faceZ(line[k]) : p.cupFaceZ;
            // the plastic shell rests on the cheeks (bottom edge) and the nose bridge (notch); along the top edge and the
            // sides it does not touch the face (the headband foam is above, optically irrelevant): >= 3 mm off there
            float hh = (p.frameH - p.cupWall) / 2f;
            bool rests = line[k].y < -0.6f * hh || Mathf.Abs(line[k].x - p.frameCentreX) < p.noseNotchW / 2f + p.cupWall;
            if (!rests && faceZ != null) zb = Mathf.Min(zb - 3f, p.cupFaceZ);
            float zf = Mathf.Min(p.cupFrontZ, zb - 6f);
            for (int j = 0; j < m; j++)
            {
                float t = 2 * Mathf.PI * j / m, ct = Mathf.Cos(t), st = Mathf.Sin(t);
                float u = 0.5f + 0.5f * Mathf.Sign(ct) * Mathf.Pow(Mathf.Abs(ct), 0.6f);
                float w = 0.5f + 0.5f * Mathf.Sign(st) * Mathf.Pow(Mathf.Abs(st), 0.6f);
                var xy = Vector2.Lerp(inner[k], outer[k], u);
                V.Add(new Vector3(xy.x, xy.y, Mathf.Lerp(zf, zb, w)));
            }
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
            {
                int a0 = i * m + j, b0 = i * m + (j + 1) % m, c0 = (i + 1) * m + j, d0 = (i + 1) * m + (j + 1) % m;
                T.AddRange(new[] { a0, b0, c0, b0, d0, c0 });
            }
        Part("Shell", V, T, foam, cup.transform);
        var frameMat = HdrpUtil.Lit(new Color(0.03f, 0.03f, 0.03f), 0.2f, 0f, true); frameMat.name = "Frame";
        V = new List<Vector3>(); T = new List<int>();
        var fi = Offset(line, -p.cupWall / 2f + 1f); var fo = Offset(line, p.cupWall / 2f + 2f);
        for (int i = 0; i <= n; i++)
        {
            int k = i % n; float z0 = p.cupFrontZ - 2f, z1 = p.cupFrontZ;
            V.Add(new Vector3(fi[k].x, fi[k].y, z0)); V.Add(new Vector3(fo[k].x, fo[k].y, z0));
            V.Add(new Vector3(fi[k].x, fi[k].y, z1)); V.Add(new Vector3(fo[k].x, fo[k].y, z1));
        }
        for (int i = 0; i < n; i++)
        {
            int k = 4 * i, l = 4 * (i + 1);
            T.AddRange(new[] { k, l, k + 1, k + 1, l, l + 1, k + 2, k + 3, l + 2, k + 3, l + 3, l + 2, k, k + 2, l, k + 2, l + 2, l });
        }
        Part("Frame", V, T, frameMat, cup.transform);
        return cup;
    }

    // the temple box: the camera body's box beside the eye at eye level, forward of the face; the lens sits in its
    // inner wall (facing nasally at the plate) inside a barrel that limits the camera's view cone. Matte black.
    static void BuildTempleBox(RigParams p, Transform parent, Transform cam)
    {
        var box = new GameObject("TempleBox");
        box.transform.SetParent(parent, false);
        var black = HdrpUtil.Lit(new Color(0.02f, 0.02f, 0.02f), 0f, 0f, true); black.name = "TempleBox";   // double-sided: seen from inside the barrel
        var c = cam.localPosition;
        // ~34 mm wide (lateral) x 61 mm tall (front photo of the side-mount goggle), ~44 mm deep
        float x0 = c.x + 0.2f, x1 = c.x + 34f, y0 = c.y - 30f, y1 = c.y + 30f, z0 = c.z - 22f, z1 = c.z + 22f;
        float wl = 1.5f, hole = p.lensBarrelRadius;
        Wall("Outer", new Vector3(x1, c.y, (z0 + z1) / 2), new Vector3(wl, y1 - y0, z1 - z0), black, box.transform);
        Wall("Top", new Vector3((x0 + x1) / 2, y1, (z0 + z1) / 2), new Vector3(x1 - x0, wl, z1 - z0), black, box.transform);
        Wall("Bottom", new Vector3((x0 + x1) / 2, y0, (z0 + z1) / 2), new Vector3(x1 - x0, wl, z1 - z0), black, box.transform);
        Wall("Front", new Vector3((x0 + x1) / 2, c.y, z0), new Vector3(x1 - x0, y1 - y0, wl), black, box.transform);
        Wall("Back", new Vector3((x0 + x1) / 2, c.y, z1), new Vector3(x1 - x0, y1 - y0, wl), black, box.transform);
        // inner wall (x = x0) with a square hole for the lens
        Wall("InnerTop", new Vector3(x0, (c.y + hole + y1) / 2, (z0 + z1) / 2), new Vector3(wl, y1 - c.y - hole, z1 - z0), black, box.transform);
        Wall("InnerBottom", new Vector3(x0, (y0 + c.y - hole) / 2, (z0 + z1) / 2), new Vector3(wl, c.y - hole - y0, z1 - z0), black, box.transform);
        Wall("InnerFront", new Vector3(x0, c.y, (z0 + c.z - hole) / 2), new Vector3(wl, 2 * hole, c.z - hole - z0), black, box.transform);
        Wall("InnerBack", new Vector3(x0, c.y, (c.z + hole + z1) / 2), new Vector3(wl, 2 * hole, z1 - c.z - hole), black, box.transform);
        // lens barrel: a tube along the camera axis, from the lens forward (nasally) lensBarrelLength mm
        if (p.lensBarrelLength > 0f)
        {
            var V = new List<Vector3>(); var T = new List<int>(); int n = 48;
            var fwd = cam.localRotation * Vector3.forward; var up = cam.localRotation * Vector3.up; var right = Vector3.Cross(up, fwd);
            for (int i = 0; i <= n; i++)
            {
                float a = 2 * Mathf.PI * i / n; var r = (Mathf.Cos(a) * right + Mathf.Sin(a) * up) * p.lensBarrelRadius;
                V.Add(c + r); V.Add(c + r + fwd * p.lensBarrelLength);
            }
            for (int i = 0; i < n; i++) { int k = 2 * i; T.AddRange(new[] { k, k + 1, k + 2, k + 1, k + 3, k + 2 }); }
            Part("LensBarrel", V, T, black, box.transform);
        }
        foreach (var r in box.GetComponentsInChildren<MeshRenderer>()) r.shadowCastingMode = ShadowCastingMode.Off;
    }

    static void Part(string name, List<Vector3> V, List<int> T, Material m, Transform parent)
    {
        var mesh = new Mesh { indexFormat = IndexFormat.UInt32 };
        mesh.SetVertices(V); mesh.SetTriangles(T, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.AddComponent<MeshFilter>().sharedMesh = mesh;
        var r = go.AddComponent<MeshRenderer>();
        r.sharedMaterial = m;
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

    // inside the goggle: in front of the eye (z < 0), between the face and the goggle frame (cupFrontZ - 2 mm), inside
    // the frame's opening (within the gasket's inner edge), outside the eyeball, and not behind the mirror plate
    public static string CheckInCup(RigParams p, Vector3 x)
    {
        if (x.x < HousingMin.x || x.x > HousingMax.x || x.y < HousingMin.y || x.y > HousingMax.y || x.z < HousingMin.z || x.z > HousingMax.z)
            return $"outside the goggle housing {HousingMin}..{HousingMax}";
        if (x.z >= 0f) return "behind the eye (z >= 0)";
        if (x.z < p.cupFrontZ - 2.5f) return $"in front of the goggle frame (z < {p.cupFrontZ - 2.5f})";
        if (!InsideGasketOpening(p, new Vector2(x.x, x.y))) return "outside the goggle frame's opening (gasket)";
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
