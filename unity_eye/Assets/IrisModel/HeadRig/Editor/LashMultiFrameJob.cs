// LashMultiFrameJob.cs -- per-person 3D upper-lash model rendered over MANY frames of one clip (BN_070622 L Scratch first).
// The rig is built once (ShadowMatchJob, BN, anatomical eye, Gawain upper lashes removed: lashStrands = 0 keeps the lower
// cards). Per frame: gaze from the pupil displacement, upper-lid blink/lid-up weight fitted so the head's occluding lid
// edge meets the frame's measured lid contour at the pupil column, then ONE lash set is (re)built on the lid as it is in
// that frame: every lash has its OWN root (Valentin: "the root sits where it sits"): along-lid position = irregular
// (jittered) spacing, depth across the anterior lid margin drawn from a follicle band (0..bandDepth mm inward from the
// lid edge seen by the camera), so roots are neither on one curve nor in neat rows. Lash shape per lid segment
// (5 segments, image-left = temporal for the left eye): length, take-off (elevation above the local lid-surface normal),
// tip curl, nasal yaw, width; all with per-lash jitter. Renders per frame (thin-lens DOF ON, raster, ray-traced LED
// shadows): full | no-lash (shadow ratio) | lash MASK (unlit white lashes only, same DOF) -> PNG, + roots json.
// The seed fixes the per-lash randomness, so a parameter change moves the same lashes.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public class LashMultiFrameJob : IIrisJob
{
    [Serializable] public class Frame { public int frame; public float pupilX, pupilY; public float[] lidX, lidY; }
    [Serializable] public class In
    {
        public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/model";
        public Frame[] frames;
        public int width = 363, height = 270, seed = 0; public int[] seeds = { 0 };   // Monte Carlo: several random lash populations per job (low-res statistics renders)
        public bool dof = true; public float fNumber = 2f, focusMm = 69f;
        public float refPupilX = 563.0f, refPupilY = 518.9f, pxPerMm = 67.3f;   // BN f531 = the rig's framing reference
        // per segment (5, temporal -> nasal in image left -> right): density (lashes / mm of lid), length (mm), take-off (deg
        // above the outward lid normal, + = up), tip curl (deg added by the tip), yaw (deg, + = toward image right), width (mm)
        public float[] density = { 5f, 6f, 6.5f, 6f, 5f }, length = { 7f, 8.5f, 9f, 8.5f, 7f }, takeoff = { 10f, 10f, 10f, 5f, -5f },
                       curl = { 35f, 35f, 35f, 30f, 20f }, yaw = { -25f, -10f, 0f, 10f, 25f }, lashWidth = { 0.08f, 0.09f, 0.09f, 0.09f, 0.08f };
        public float[] hangFrac = { 0.05f, 0f, 0f, 0.1f, 0.15f };   // measured: segments 1, 4, 5 strands point DOWN in the image (BN, event-gated maps)   // fraction of lashes hanging (take-off drawn ~ -40 deg) per segment
        public bool ledShadows = true, ledRtShadows = true; public string noShadowFrom = "";   // diagnostics: comma list of object-name substrings whose renderers stop casting shadows   // diagnostics: LED shadows off / shadow maps instead of ray tracing
        public float bandDepthMm = 1.2f, alongJitter = 0.45f, lengthJitter = 0.18f, angleJitterDeg = 8f, albedo = 0.05f;
    }
    public string Kind => "lash_multiframe";
    const float W0 = 1451f, H0 = 1080f; const int MaskLayer = 29; static float refNormalElev = float.NaN;
    static Vector2 PicToScreen(Vector2 p, int w, int h) => new Vector2((W0 - 1 - p.x) * w / W0, (H0 - p.y) * h / H0);

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson); Directory.CreateDirectory(a.outDir);
        // 1. rig once: BN, anatomical eye, no Gawain upper lashes
        var mj = SectionView.MatchIn("BN"); mj.tag = "lash_multiframe"; mj.lashStrands = 0; mj.fwPhotons = 20000; mj.width = a.width; mj.height = a.height;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var cam = st.virtualCam;
        foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None))
            foreach (var prof in new[] { vol.sharedProfile, vol.HasInstantiatedProfile() ? vol.profile : null })
                if (prof != null && prof.TryGet<PathTracing>(out var pt)) { pt.enable.Override(false); pt.active = false; }
        st.dofOn = a.dof; st.fNumber = a.fNumber; st.focusMm = a.focusMm; st.Apply();
        // the rig job leaves no LED lights when it renders no variants: the two LEDs at their fitted positions, apex-aimed
        // point emitters (1.4 mm) at the fitted powers, ray-traced shadows (lash shadows on the eye)
        var ledGos = new List<GameObject>();
        foreach (var (nm, pos) in ShadowMatchJob.LastLeds)
        {
            var L = HdrpUtil.PointLight("LashJob_LED_" + nm, pos, nm.Contains("nasal") ? mj.cdNasal : mj.cdTemporal, 1.4f, a.ledRtShadows, st.transform); ledGos.Add(L.gameObject);
            // a wide spot aimed at the corneal apex (smooth falloff), so skin around the eye is lit as in the real frames
            L.type = LightType.Spot; L.spotAngle = 150f; L.innerSpotAngle = 40f; L.transform.localRotation = Quaternion.LookRotation(st.transform.InverseTransformPoint(st.eye.TransformPoint(new Vector3(0, 0, -13.85f))) - pos);
            if (!a.ledShadows) L.shadows = LightShadows.None;
        }
        var shadowLog = new System.Text.StringBuilder();
        if (!string.IsNullOrEmpty(a.noShadowFrom))
            foreach (var rd in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                foreach (var key in a.noShadowFrom.Split(','))
                    if (key.Length > 0 && (key[0] == '=' ? rd.name == key.Substring(1) : (rd.name.Contains(key) || (rd.transform.parent != null && rd.transform.parent.name.Contains(key))))) { rd.shadowCastingMode = ShadowCastingMode.Off; shadowLog.Append(rd.name + " "); }
        // camera rays (lid fit, roots, reflections) must use the render size: a render target of that size on the camera
        var rtCam = new RenderTexture(a.width, a.height, 24, RenderTextureFormat.ARGB32); var camRt0 = cam.targetTexture; cam.targetTexture = rtCam;
        var headCol = st.head.gameObject.GetComponent<MeshCollider>() ?? st.head.gameObject.AddComponent<MeshCollider>(); var baked = new Mesh();
        float sq0 = st.squintL;
        // the skinned head's ray-traced shadows black out the upper lid/brow skin (stale skinned pose in the ray-tracing
        // structure; diagnosed 2026-12-22: Head shadow casting off -> skin lit). Shadows come from a static proxy of the head in
        // the CURRENT (fitted) pose instead, rebuilt every frame (so the lid still shadows the eye)
        var headSc0 = st.head.shadowCastingMode; st.head.shadowCastingMode = ShadowCastingMode.Off;
        var proxyGo = new GameObject("HeadShadowProxy"); proxyGo.transform.SetParent(st.head.transform, false);
        var pmf = proxyGo.AddComponent<MeshFilter>(); var pmr = proxyGo.AddComponent<MeshRenderer>(); pmr.sharedMaterials = st.head.sharedMaterials; pmr.shadowCastingMode = ShadowCastingMode.ShadowsOnly; var proxyMesh = new Mesh();
        // lash objects: lit (visible) and unlit-white mask copy on its own layer
        var lashGo = new GameObject("LashModel"); lashGo.transform.SetParent(st.transform, false);
        var lmf = lashGo.AddComponent<MeshFilter>(); var lmr = lashGo.AddComponent<MeshRenderer>(); lmr.sharedMaterial = HdrpUtil.Lit(new Color(a.albedo, a.albedo, a.albedo), 0.3f, 0f, true); lmr.shadowCastingMode = ShadowCastingMode.TwoSided;
        var maskGo = new GameObject("LashMask"); maskGo.transform.SetParent(st.transform, false); maskGo.layer = MaskLayer;
        var kmf = maskGo.AddComponent<MeshFilter>(); var kmr = maskGo.AddComponent<MeshRenderer>(); kmr.sharedMaterial = HdrpUtil.Unlit(Color.white, true); kmr.shadowCastingMode = ShadowCastingMode.Off;
        int mainMask = cam.cullingMask & ~(1 << MaskLayer);
        var lashCol = lashGo.AddComponent<MeshCollider>();
        var log = new System.Text.StringBuilder("["); refNormalElev = float.NaN; float prevW = -38f;
        var seedList = a.seeds != null && a.seeds.Length > 0 ? a.seeds : new[] { a.seed }; string outRoot = a.outDir;
        foreach (var seed in seedList)
        foreach (var fr in a.frames)
        {
            a.seed = seed; a.outDir = $"{outRoot}/seed{seed:00}"; Directory.CreateDirectory(a.outDir);
            // 2a gaze from the pupil displacement (px -> mm -> deg about the eye centre, pupil ~10.5 mm in front of it)
            float dxmm = (fr.pupilX - a.refPupilX) / a.pxPerMm, dymm = (fr.pupilY - a.refPupilY) / a.pxPerMm;
            if (!float.IsNaN(fr.pupilX)) { st.gazeX = Mathf.Asin(Mathf.Clamp(dxmm / 10.5f, -0.9f, 0.9f)) * Mathf.Rad2Deg; st.gazeY = -Mathf.Asin(Mathf.Clamp(dymm / 10.5f, -0.9f, 0.9f)) * Mathf.Rad2Deg; }
            st.squintL = sq0; st.Apply();
            // 2b lid weight: occluding lid edge at the pupil column on the measured contour
            var colX = float.IsNaN(fr.pupilX) ? a.refPupilX : fr.pupilX; float yT = Interp(fr.lidX, fr.lidY, colX);
            float LidY(float w)
            {
                st.blinkL = Mathf.Max(0, w); st.upperLidUpL = Mathf.Max(0, -w); st.Apply();
                st.head.BakeMesh(baked, false); headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms();
                var sc = PicToScreen(new Vector2(colX, a.refPupilY + 2.2f * a.pxPerMm), a.width, a.height);   // start below the lid, search up
                for (float y = sc.y; y < a.height; y += 0.5f)
                    if (Physics.Raycast(cam.ScreenPointToRay(new Vector3(sc.x, y, 0)), out var hit, 500f) && hit.collider == headCol) return (a.height - y) * H0 / a.height;
                return -1f;
            }
            // ROBUST lid weight: scan the weight range, take the bracket where the occluding-edge height crosses the target that is
            // nearest to the previous frame's weight (the edge ray can jump across the lash fringe / lid fold), then bisect in it
            float wgt = 0; { var ws = new List<float>(); var ys = new List<float>(); for (float w = -100; w <= 100.1f; w += 5f) { ws.Add(w); ys.Add(LidY(w)); }
              float best = float.MaxValue, blo = float.NaN, bhi = float.NaN;
              for (int q = 0; q + 1 < ws.Count; q++) { if (ys[q] < 0 || ys[q + 1] < 0) continue; if ((ys[q] - yT) * (ys[q + 1] - yT) > 0) continue; float mid = 0.5f * (ws[q] + ws[q + 1]); float dd = Mathf.Abs(mid - prevW); if (dd < best) { best = dd; blo = ws[q]; bhi = ws[q + 1]; } }
              if (float.IsNaN(blo)) { int qb = 0; float eb = float.MaxValue; for (int q = 0; q < ws.Count; q++) if (ys[q] >= 0 && Mathf.Abs(ys[q] - yT) < eb) { eb = Mathf.Abs(ys[q] - yT); qb = q; } wgt = ws[qb]; }
              else { float lo = blo, hi = bhi, ylo = LidY(lo); for (int it = 0; it < 14; it++) { wgt = 0.5f * (lo + hi); float yy = LidY(wgt); if ((yy - yT) * (ylo - yT) > 0) { lo = wgt; ylo = yy; } else hi = wgt; } }
              prevW = wgt; }
            float yFit = LidY(wgt);
            st.head.BakeMesh(proxyMesh, false); pmf.sharedMesh = null; pmf.sharedMesh = proxyMesh;
            // lid rotation from the fitted blink weight relative to the first (open) frame: 0 on open frames (|dw| < 15), else
            // ~0.55 deg per weight unit (eye_blink_2 100 ~ a closed lid, ~55 deg rotation of the margin)
            if (float.IsNaN(refNormalElev)) refNormalElev = wgt;
            float dw = wgt - refNormalElev, lidRot = Mathf.Abs(dw) < 15f ? 0f : -0.55f * dw;
            // 2c roots on the measured contour (ray from the camera onto the lid just above the contour) + per-lash scatter
            var rng = new System.Random(1000 + a.seed);   // same lashes every frame / every parameter set
            float xMin = fr.lidX.Min(), xMax = fr.lidX.Max(); var lashes = new List<(Vector3 root, Vector3 n, int seg, float u)>();
            for (int s = 0; s < 5; s++)
            {
                float xa = Mathf.Lerp(xMin, xMax, s / 5f), xb = Mathf.Lerp(xMin, xMax, (s + 1) / 5f); float segMm = (xb - xa) / a.pxPerMm;
                int n = Mathf.Max(1, Mathf.RoundToInt(a.density[s] * segMm)); float step = (xb - xa) / n;
                for (int k = 0; k < n; k++)
                {
                    float x = xa + (k + 0.5f + a.alongJitter * (float)(rng.NextDouble() * 2 - 1)) * step; float y = Interp(fr.lidX, fr.lidY, x) - 1.5f;
                    var sc = PicToScreen(new Vector2(x, y), a.width, a.height);
                    var hits = Physics.RaycastAll(cam.ScreenPointToRay(new Vector3(sc.x, sc.y, 0)), 500f).Where(h => h.collider == headCol).OrderBy(h => h.distance).ToArray();
                    if (hits.Length == 0) { rng.NextDouble(); rng.NextDouble(); continue; }
                    var hit = hits[0];
                    // follicle band: inward across the margin = toward the eye (eye-frame +z) projected on the lid surface
                    var inward = Vector3.ProjectOnPlane(st.eye.TransformDirection(Vector3.forward), hit.normal).normalized;
                    var root = hit.point + inward * (a.bandDepthMm * (float)rng.NextDouble()) * st.eye.lossyScale.x;
                    lashes.Add((root, hit.normal, s, (float)rng.NextDouble()));
                }
            }
            BuildLashes(lmf, kmf, lashes, a, st, cam, rng, lidRot); lashCol.sharedMesh = null; lashCol.sharedMesh = lmf.sharedMesh; Physics.SyncTransforms();
            // 2d renders: full (lashes) | no lashes | mask
            cam.cullingMask = mainMask; lmr.enabled = true; kmr.enabled = false; Shot(cam, $"{a.outDir}/f{fr.frame:D5}_full.png", a.width, a.height, false);
            lmr.enabled = false; Shot(cam, $"{a.outDir}/f{fr.frame:D5}_nolash.png", a.width, a.height, false);
            lmr.enabled = false; kmr.enabled = true; int cm = cam.cullingMask; cam.cullingMask = 1 << MaskLayer; Shot(cam, $"{a.outDir}/f{fr.frame:D5}_mask.png", a.width, a.height, true); cam.cullingMask = mainMask; kmr.enabled = false; lmr.enabled = true;
            // 2e corneal REFLECTION of lashes / lid (tear-film mirror, exact Fresnel): camera ray -> cornea front -> reflected
            // ray -> lash collider / head; map value = Fresnel R x (1 for lash hits = dark streak marker; lid/skin hits stored
            // separately) on a coarse grid over the cornea
            ReflectionMaps(a, st, cam, lashCol, headCol, $"{a.outDir}/f{fr.frame:D5}_refl.png");
            var rootsPic = lashes.Select(l => { var sp = cam.WorldToScreenPoint(l.root); return $"[{W0 - 1 - sp.x * W0 / a.width:F1},{H0 - sp.y * H0 / a.height:F1},{l.seg}]"; });
            log.Append((log.Length > 1 ? "," : "") + $"{{\"seed\":{seed},\"frame\":{fr.frame},\"lidWeight\":{wgt:F2},\"lidTarget\":{yT:F1},\"lidFit\":{yFit:F1},\"gazeX\":{st.gazeX:F2},\"gazeY\":{st.gazeY:F2},\"lashes\":{lashes.Count},\"roots\":[{string.Join(",", rootsPic)}]}}");
            yield return null;
        }
        a.outDir = outRoot; File.WriteAllText($"{a.outDir}/frames.json", log + "]");
        UnityEngine.Object.DestroyImmediate(lashGo); UnityEngine.Object.DestroyImmediate(maskGo); foreach (var g in ledGos) UnityEngine.Object.DestroyImmediate(g);
        cam.targetTexture = camRt0; rtCam.Release(); UnityEngine.Object.DestroyImmediate(proxyGo); st.head.shadowCastingMode = headSc0;
        ctx.Result($"{{\"dir\":\"{a.outDir}\",\"frames\":{a.frames.Length},\"noShadow\":\"{shadowLog}\",\"casters\":\"{string.Join(" ", UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None).Where(r => r.enabled && r.shadowCastingMode != ShadowCastingMode.Off).Select(r => r.name).Distinct().Take(40))}\"}}");
    }

    // reflection maps (R channel: lash seen in the corneal mirror, G: lid/skin seen in it, B: Fresnel R x 1000), w x h grid
    static void ReflectionMaps(In a, HeadRigState st, Camera cam, MeshCollider lashCol, MeshCollider headCol, string path)
    {
        var scan = ShadowMatchJob.Scan; var e = new ForwardIris.Eye { eye = st.eye, apex = 13.85f, scan = scan, irisRmm = st.irisR };
        var tex = new Texture2D(a.width, a.height, TextureFormat.RGB24, false); var px = new Color32[a.width * a.height];
        for (int y = 0; y < a.height; y++)
            for (int x = 0; x < a.width; x++)
            {
                var ray = cam.ScreenPointToRay(new Vector3(x + 0.5f, y + 0.5f, 0)); var o = st.eye.InverseTransformPoint(ray.origin); var d = st.eye.InverseTransformDirection(ray.direction).normalized;
                if (!ForwardIris.HitAnterior(e, o, d, out float t, out var n)) continue;
                var p = o + d * t; if (new Vector2(p.x, p.y).magnitude > st.irisR + 0.3f) continue;
                if (Vector3.Dot(n, d) > 0) n = -n; var rd = d - 2 * Vector3.Dot(d, n) * n; float R = ForwardIris.Fresnel(-Vector3.Dot(d, n), 1f, e.nTear);
                var wo = st.eye.TransformPoint(p + rd * 0.01f); var wd = st.eye.TransformDirection(rd);
                byte lr = 0, lg = 0;
                if (lashCol.sharedMesh != null && lashCol.Raycast(new Ray(wo, wd), out _, 500f)) lr = 255;
                else if (headCol.Raycast(new Ray(wo, wd), out _, 500f)) lg = 255;
                px[y * a.width + x] = new Color32(lr, lg, (byte)Mathf.Clamp(R * 1000f, 0, 255), 255);
            }
        tex.SetPixels32(px); tex.Apply(); File.WriteAllBytes(path, tex.EncodeToPNG()); UnityEngine.Object.DestroyImmediate(tex);
    }
    static float Interp(float[] xs, float[] ys, float x)
    {
        if (x <= xs[0]) return ys[0]; for (int i = 1; i < xs.Length; i++) if (x <= xs[i]) return Mathf.Lerp(ys[i - 1], ys[i], Mathf.InverseLerp(xs[i - 1], xs[i], x)); return ys[ys.Length - 1];
    }
    // each lash: a camera-facing tapered ribbon along a curve leaving the lid along its outward normal tilted by the
    // take-off, bending by the tip curl, with yaw; per-lash jitter of length and angles
    static void BuildLashes(MeshFilter lit, MeshFilter mask, List<(Vector3 root, Vector3 n, int seg, float u)> lashes, In a, HeadRigState st, Camera cam, System.Random rng, float lidRot)
    {
        var V = new List<Vector3>(); var T = new List<int>(); float sc = st.eye.lossyScale.x; var up = st.eye.up; const int segs = 10;
        foreach (var (root, n0, s, u) in lashes)
        {
            float L = a.length[s] * (1 + a.lengthJitter * (float)(rng.NextDouble() * 2 - 1)) * sc, w = a.lashWidth[s] * sc;
            bool hang = rng.NextDouble() < (a.hangFrac != null && s < a.hangFrac.Length ? a.hangFrac[s] : 0f);
            float to = ((hang ? -40f : a.takeoff[s]) + a.angleJitterDeg * (float)(rng.NextDouble() * 2 - 1)) * Mathf.Deg2Rad, cu = (a.curl[s] + a.angleJitterDeg * (float)(rng.NextDouble() * 2 - 1)) * Mathf.Deg2Rad;
            float yw = (a.yaw[s] + a.angleJitterDeg * (float)(rng.NextDouble() * 2 - 1));
            // lash frame: forward = toward the camera (eye -z), up = eye up, both rotated with the lid (lidRot about the eye's x axis);
            // elevation angles (take-off, curl) are measured from that forward axis, + = up
            var rotQ = Quaternion.AngleAxis(-lidRot, st.eye.right); var n = rotQ * (-st.eye.forward); var upT = rotQ * up;
            var yawQ = Quaternion.AngleAxis(-yw, upT);   // picture is mirrored: + yaw toward image right
            var p = root; int b = V.Count;
            for (int i = 0; i <= segs; i++)
            {
                float t = i / (float)segs, ang = to + cu * Mathf.Pow(t, 1.5f);
                var dir = yawQ * (Mathf.Cos(ang) * n + Mathf.Sin(ang) * upT);
                if (i > 0) p += dir * (L / segs);
                var view = (cam.transform.position - p).normalized; var wv = Vector3.Cross(dir, view).normalized * (0.5f * w * (1 - 0.75f * t));
                V.Add(p - wv); V.Add(p + wv);
                if (i > 0) { int q = b + 2 * (i - 1); T.AddRange(new[] { q, q + 1, q + 2, q + 1, q + 3, q + 2 }); }
            }
        }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V.Select(v => lit.transform.InverseTransformPoint(v)).ToList()); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds();
        lit.sharedMesh = m; mask.sharedMesh = m;
    }
    static void Shot(Camera cam, string path, int w, int h, bool black)
    {
        var hd = cam.GetComponent<HDAdditionalCameraData>(); var oldMode = hd != null ? hd.clearColorMode : HDAdditionalCameraData.ClearColorMode.Sky; var oldBg = hd != null ? hd.backgroundColorHDR : Color.black;
        if (black && hd != null) { hd.clearColorMode = HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = Color.black; }
        var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32); var old = cam.targetTexture; cam.targetTexture = rt;
        for (int i = 0; i < 3; i++) cam.Render();
        RenderTexture.active = rt; var tex = new Texture2D(w, h, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, w, h), 0, 0); tex.Apply(); RenderTexture.active = null;
        File.WriteAllBytes(path, tex.EncodeToPNG()); cam.targetTexture = old; rt.Release(); UnityEngine.Object.DestroyImmediate(tex);
        if (black && hd != null) { hd.clearColorMode = oldMode; hd.backgroundColorHDR = oldBg; }
    }
}
