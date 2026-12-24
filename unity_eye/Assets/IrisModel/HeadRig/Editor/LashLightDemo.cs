// LashLightDemo.cs -- the lash job's state for ONE BN frame built INTO THE OPEN SCENE (Valentin's viewing copy,
// UNITY_VIEW2), browsable and toggleable (2026-12-23). Same logic as LashMultiFrameJob (kind lash_multiframe), without
// re-running the rig job (ShadowMatchJob would open SMI_Head_Rig.unity over the open scene):
//   camera   = the lash job's render camera (rig frame, after goggleShiftMm 3 + aim); the scene LEDs move with it (goggle shift)
//   lid      = gaze from the pupil displacement, upper-lid pose fixed (f531: the raster job's fit) or fitted as the job does
//              (blink/lid-up weight bisected at the pupil column + squint grid against the measured border)
//   head     = static proxy of the posed head (HeadProxy), lid vertices below the measured border pulled up along the globe
//   margin   = LidMarginStrip from the frame's measured (corrected) border (posterior edge on the globe, anterior 1.36 mm out)
//   lashes   = the MEASURED own-frame 3D lashes (LASH_MATCH/light_src/lashes_own_g0.45.json, per-lash widths), tubes, tinted dark
//              red; optional FILL placeholders (copies of BN's own measured lashes re-rooted to ~5 / mm), tinted dark blue, off by default
//   light    = the solved lash-shadow source: goggle-fixed point light, az -1 el +10 about the globe centre, 364 mm, radius 1 mm,
//              ray-traced shadows, cd = frac x 345 cd x (364/33)^2 (frac = share of the nasal LED irradiance at the eye, 0.05),
//              HDRP maxShadowDistance raised to 5000 mm (the 150 mm default dropped its shadows); goggle / room parts do not cast
//              shadows (as the job's basisNoShadowFrom)
//   Gawain's generic upper lashes are hidden (lower lash cards kept), the old LidMargin block is hidden.
// Inputs: UNITY_VIEW2/lash_light_demo_input.json (TOOLS/unity_live/make_demo_input.py). State before the first build is kept
// in _live/lash_light_demo_restore.json; Remove() puts it back. Live commands: see LiveCommand.cs; menu IrisStudy/Lash light demo.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[InitializeOnLoad]
public static class LashLightDemo
{
    public const string RootPrefix = "LashLightDemo", LightPrefix = "LashShadowLight", LashName = "MeasuredLashes", ProxyName = "LashLightDemo_HeadProxy", LowerName = "LashLightDemo_GawainLowerLashes", FillName = "FillLashes";
    public const float FillPerMm = 5f;
    // display tints so measured and placeholder lashes can be told apart (albedo ~0.05 like the job's lashes; 'lash_tint off' = neutral)
    static readonly Color MeasuredTint = new Color(0.30f, 0.02f, 0.02f), FillTint = new Color(0.02f, 0.06f, 0.32f), Neutral = new Color(0.05f, 0.05f, 0.05f);
    const float W0 = 1451f, H0 = 1080f; const int Wpx = 1451, Hpx = 1080;
    public static string InputPath => Path.GetFullPath(Path.Combine(Application.dataPath, "../../lash_light_demo_input.json"));
    static string RestorePath => Path.Combine(LiveCommand.Dir, "lash_light_demo_restore.json");

    [Serializable] public class DemoFrame { public int frame; public float pupilX, pupilY; public float[] lidX, lidY; public float pupilRmm = -1f, squint = -1f, weight = -999f; }
    [Serializable] public class DemoIn
    {
        public float refPupilX, refPupilY, pxPerMm; public float[] camPos, camFwd, camUp; public float camVfov = -1f; public string lashesFile = ""; public DemoFrame[] frames;
        public float lightAzDeg = -1f, lightElDeg = 10f, lightRmm = 364f, lightRadiusMm = 1f, lightFrac = 0.05f, nasalLedCd = 345f, ledDistMm = 33f, maxShadowDistanceMm = 5000f;
        public string noShadowFrom = "";
    }
    [Serializable] class Restore
    {
        public Vector3 camPos; public Quaternion camRot; public float camFov, camFocal; public bool camPhysical; public string[] ledNames; public Vector3[] ledPos; public Quaternion[] ledRot;
        public float blinkL, upperLidUpL, squintL, gazeX, gazeY; public string[] shadowOff = new string[0];
        public float[] shadowDist = new float[0]; public bool[] shadowDistOv = new bool[0];
    }

    static LashLightDemo() { if (!Application.isBatchMode) { EditorSceneManager.sceneOpened += (s, m) => Reassert(); EditorApplication.delayCall += Reassert; } }

    public static GameObject Root() => UnityEngine.Object.FindObjectsByType<Transform>(FindObjectsInactive.Include, FindObjectsSortMode.None).Select(t => t.gameObject).FirstOrDefault(g => g.name.StartsWith(RootPrefix + " ("));
    static HeadRigState St() => UnityEngine.Object.FindFirstObjectByType<HeadRigState>() ?? throw new Exception("no HeadRigState in the open scene");
    static Transform Child(Transform t, string name) => t == null ? null : t.GetComponentsInChildren<Transform>(true).FirstOrDefault(c => c.name == name);
    static Renderer GawainLashes(HeadRigState st) { var g = st.head != null ? st.head.transform.parent : null; var t = g != null ? g.Find("Lashes") : null; return t != null ? t.GetComponent<Renderer>() : null; }
    static GameObject OldMargin(HeadRigState st) { var t = st.transform.Find("LidMargin"); return t != null ? t.gameObject : null; }
    static IEnumerable<Light> Leds() => UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None).Where(l => l.name == "LED_nasal" || l.name == "LED_temporal");
    static Vector2 PicToScreen(Vector2 p) => new Vector2(W0 - 1 - p.x, H0 - p.y);   // the job's mapping at 1451 x 1080

    // after a domain reload / scene open: HeadRigState.Apply rebuilds the DontSave HeadGlobeFixed copy; with the demo in the
    // scene the visible head is the demo's proxy, so the skinned head, its globe-fixed copy, Gawain's upper lashes and the old
    // margin block stay hidden
    public static void Reassert()
    {
        try
        {
            if (Root() == null) return; var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); if (st == null || st.head == null) return;
            st.head.enabled = false; var gf = st.head.transform.Find("HeadGlobeFixed"); if (gf != null) gf.GetComponent<MeshRenderer>().enabled = false;
            var gl = GawainLashes(st); if (gl != null && Child(st.transform, LowerName) != null) gl.enabled = false;
            var om = OldMargin(st); if (om != null && Child(Root().transform, "LidMarginStrip") != null) om.SetActive(false);
        }
        catch (Exception e) { Debug.LogWarning("LashLightDemo.Reassert: " + e.Message); }
    }

    // ---------------------------------------------------------------- build
    public static string Build(int frameNo, float frac = -1f)
    {
        var st = St(); var cam = st.virtualCam ?? throw new Exception("no VirtualCam");
        if (!File.Exists(InputPath)) throw new Exception("no demo input " + InputPath + " (run TOOLS/unity_live/make_demo_input.py)");
        var a = JsonUtility.FromJson<DemoIn>(File.ReadAllText(InputPath));
        var fr = a.frames.FirstOrDefault(f => f.frame == frameNo) ?? throw new Exception($"frame {frameNo} not in the demo input (have {string.Join(",", a.frames.Select(f => f.frame))})");
        if (frac < 0) frac = a.lightFrac;
        var log = new System.Text.StringBuilder();

        // 0. state before the FIRST build (kept across rebuilds for other frames)
        Restore rs;
        if (File.Exists(RestorePath) && Root() != null) rs = JsonUtility.FromJson<Restore>(File.ReadAllText(RestorePath));
        else
        {
            var leds = Leds().ToArray();
            rs = new Restore { camPos = cam.transform.position, camRot = cam.transform.rotation, camFov = cam.fieldOfView, camFocal = cam.focalLength, camPhysical = cam.usePhysicalProperties, ledNames = leds.Select(l => l.name).ToArray(), ledPos = leds.Select(l => l.transform.position).ToArray(), ledRot = leds.Select(l => l.transform.rotation).ToArray(),
                               blinkL = st.blinkL, upperLidUpL = st.upperLidUpL, squintL = st.squintL, gazeX = st.gazeX, gazeY = st.gazeY };
            File.WriteAllText(RestorePath, JsonUtility.ToJson(rs, true));
        }
        TearDown(st);   // previous frame's objects (keeps camera / LED / volume changes)
        st.head.enabled = true;

        var root = new GameObject($"{RootPrefix} (BN f{frameNo})"); root.transform.SetParent(st.transform, false);
        Undo.RegisterCreatedObjectUndo(root, "Lash light demo");

        // 1. camera = the lash job's render camera (rig frame); LEDs moved by the same goggle shift and re-aimed at the apex (as the job)
        var t = st.transform; Vector3 V3(float[] v) => new Vector3(v[0], v[1], v[2]);
        cam.transform.SetPositionAndRotation(t.TransformPoint(V3(a.camPos)), Quaternion.LookRotation(t.TransformDirection(V3(a.camFwd)), t.TransformDirection(V3(a.camUp))));
        // the job's vertical FOV at 1451 x 1080 (the rig job re-fits it so BN's limbus renders at its real size; the scene camera kept
        // an older framing: 12.37 vs 12.93 deg = the eye 4.6 % too large). Physical camera: focal length from the sensor height.
        if (a.camVfov > 0f)
        {
            if (cam.usePhysicalProperties) cam.focalLength = 0.5f * cam.sensorSize.y / Mathf.Tan(0.5f * a.camVfov * Mathf.Deg2Rad);
            cam.fieldOfView = a.camVfov;
        }
        var gShift = cam.transform.position - rs.camPos; var apexW = st.eye.TransformPoint(new Vector3(0, 0, -13.85f));
        foreach (var L in Leds()) { int i = Array.IndexOf(rs.ledNames, L.name); if (i < 0) continue; L.transform.position = rs.ledPos[i] + gShift; L.transform.rotation = Quaternion.LookRotation(apexW - L.transform.position); }
        log.Append($"camera = job camera (vfov {cam.fieldOfView:F3}, physical {cam.usePhysicalProperties}, goggle shift {gShift.magnitude / st.eye.lossyScale.x:F2} mm, LEDs moved with it); ");

        var rt = new RenderTexture(Wpx, Hpx, 24); var rt0 = cam.targetTexture; cam.targetTexture = rt;
        var colGo = new GameObject("LashLightDemo_tmpHeadCol"); colGo.transform.SetPositionAndRotation(st.head.transform.position, st.head.transform.rotation); colGo.transform.localScale = st.head.transform.lossyScale;
        var headCol = colGo.AddComponent<MeshCollider>(); var baked = new Mesh { indexFormat = IndexFormat.UInt32 };
        MeshCollider stripCol = null; LidMarginStrip.Result strip = null;
        try
        {
            // 2. gaze from the pupil displacement (job 2a)
            float dxmm = (fr.pupilX - a.refPupilX) / a.pxPerMm, dymm = (fr.pupilY - a.refPupilY) / a.pxPerMm;
            st.gazeX = Mathf.Asin(Mathf.Clamp(dxmm / 10.5f, -0.9f, 0.9f)) * Mathf.Rad2Deg; st.gazeY = -Mathf.Asin(Mathf.Clamp(dymm / 10.5f, -0.9f, 0.9f)) * Mathf.Rad2Deg; st.Apply();
            // 3. lid pose (job 2b): fixed when given, else the job's robust weight scan + bisection + squint grid
            float colX = fr.pupilX, yT = LidMarginStrip.Interp(fr.lidX, fr.lidY, colX);
            void Pose(float w) { st.blinkL = Mathf.Max(0, w); st.upperLidUpL = Mathf.Max(0, -w); st.Apply(); st.head.BakeMesh(baked, false); headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms(); }
            float EdgeAt(float x, out RaycastHit eh)
            {
                eh = default; var sc = PicToScreen(new Vector2(x, Mathf.Min(a.refPupilY + 2.2f * a.pxPerMm, LidMarginStrip.Interp(fr.lidX, fr.lidY, x) + 1.5f * a.pxPerMm)));
                for (float y = sc.y; y < Hpx; y += 0.5f)
                {
                    var ry = cam.ScreenPointToRay(new Vector3(sc.x, y, 0)); bool hh = headCol.Raycast(ry, out var hit, 500f);
                    if (stripCol != null && stripCol.Raycast(ry, out var hs, 500f) && (!hh || hs.distance < hit.distance)) { hit = hs; hh = true; }
                    if (hh) { eh = hit; return Hpx - y; }
                }
                return -1f;
            }
            float LidY(float w) { Pose(w); return EdgeAt(colX, out _); }
            float wgt;
            if (fr.squint >= 0 && fr.weight > -500f) { st.squintL = fr.squint; wgt = fr.weight; Pose(wgt); log.Append($"lid pose fixed (squint {fr.squint:F0}, weight {wgt:F2}); "); }
            else
            {
                float prevW = -38f;
                var ws = new List<float>(); var ys = new List<float>(); for (float w = -100; w <= 100.1f; w += 5f) { ws.Add(w); ys.Add(LidY(w)); }
                float best = float.MaxValue, blo = float.NaN, bhi = float.NaN; wgt = 0;
                for (int q = 0; q + 1 < ws.Count; q++) { if (ys[q] < 0 || ys[q + 1] < 0 || (ys[q] - yT) * (ys[q + 1] - yT) > 0) continue; float dd = Mathf.Abs(0.5f * (ws[q] + ws[q + 1]) - prevW); if (dd < best) { best = dd; blo = ws[q]; bhi = ws[q + 1]; } }
                if (float.IsNaN(blo)) { int qb = 0; float eb = float.MaxValue; for (int q = 0; q < ws.Count; q++) if (ys[q] >= 0 && Mathf.Abs(ys[q] - yT) < eb) { eb = Mathf.Abs(ys[q] - yT); qb = q; } wgt = ws[qb]; }
                else { float lo = blo, hi = bhi, ylo = LidY(lo); for (int it = 0; it < 14; it++) { wgt = 0.5f * (lo + hi); float yy = LidY(wgt); if ((yy - yT) * (ylo - yT) > 0) { lo = wgt; ylo = yy; } else hi = wgt; } }
                prevW = wgt;
                float bestSq = st.squintL, bestW = wgt, bestErr = float.MaxValue, cxs = fr.lidX.Min(), cxe = fr.lidX.Max();
                foreach (var sq in new[] { 20f, 40f, 60f, 80f, 100f })
                {
                    st.squintL = sq; float w2 = wgt;
                    float bl = float.NaN, bh = float.NaN, pv = LidY(prevW - 30f); for (float w = prevW - 25f; w <= prevW + 30.1f; w += 5f) { float yv = LidY(w); if (pv >= 0 && yv >= 0 && (pv - yT) * (yv - yT) <= 0) { bl = w - 5f; bh = w; break; } pv = yv; }
                    if (float.IsNaN(bl)) continue;
                    { float l2 = bl, h2 = bh, yl = LidY(l2); for (int it = 0; it < 12; it++) { w2 = 0.5f * (l2 + h2); float yy = LidY(w2); if ((yy - yT) * (yl - yT) > 0) { l2 = w2; yl = yy; } else h2 = w2; } }
                    Pose(w2); float err = 0; int ne = 0;
                    for (int c = 1; c <= 9; c++) { float x = Mathf.Lerp(cxs, cxe, c / 10f), ym = EdgeAt(x, out _); if (ym > 0) { err += Mathf.Abs(ym - LidMarginStrip.Interp(fr.lidX, fr.lidY, x)); ne++; } }
                    if (ne >= 6 && err / ne < bestErr) { bestErr = err / ne; bestSq = sq; bestW = w2; }
                }
                st.squintL = bestSq; wgt = bestW; Pose(wgt); log.Append($"lid pose fitted (squint {bestSq:F0}, weight {wgt:F2}, shape err {bestErr:F1} px); ");
            }
            log.Append($"lid edge at the pupil column {EdgeAt(colX, out _):F1} px vs measured {yT:F1}; ");

            // 4. static head proxy of the posed head, upper-lid vertices below the measured border pulled up along the globe (job 'stripPullUp')
            var proxyMesh = new Mesh { name = $"HeadProxy_f{frameNo}", indexFormat = IndexFormat.UInt32 }; st.head.BakeMesh(proxyMesh, false);
            {
                var ht = st.head.transform; var ec = st.eye.position; var axis = st.eye.right; float pxmm = a.pxPerMm;
                var tp = st.eye.TransformPoint(new Vector3(0, 6f, -10f)); var tq = Quaternion.AngleAxis(1f, axis) * (tp - ec) + ec;
                float sgnDown = (cam.WorldToScreenPoint(tq).y < cam.WorldToScreenPoint(tp).y) ? 1f : -1f;
                float pY0 = fr.pupilY, lx0 = fr.lidX.Min(), lx1 = fr.lidX.Max(); int moved = 0;
                for (int pass = 0; pass < 3; pass++)
                {
                    var vv = proxyMesh.vertices;
                    for (int i = 0; i < vv.Length; i++)
                    {
                        var wp = ht.TransformPoint(vv[i]); if ((wp - ec).magnitude > 17f * st.eye.lossyScale.x) continue;
                        var sp = cam.WorldToScreenPoint(wp); if (sp.z <= 0) continue; float X = W0 - 1 - sp.x, Yp = H0 - sp.y;
                        if (X < lx0 || X > lx1 || Yp > pY0 - 0.5f * pxmm) continue;
                        float below = (Yp - LidMarginStrip.Interp(fr.lidX, fr.lidY, X)) / pxmm; if (below <= 0f || below > 3f) continue;
                        var rel = wp - ec; float rAx = (rel - axis * Vector3.Dot(rel, axis)).magnitude;
                        float ang = -sgnDown * (below + 0.1f) * st.eye.lossyScale.x / Mathf.Max(rAx, 3f * st.eye.lossyScale.x) * Mathf.Rad2Deg;
                        vv[i] = ht.InverseTransformPoint(Quaternion.AngleAxis(ang, axis) * (wp - ec) + ec); if (pass == 0) moved++;
                    }
                    proxyMesh.vertices = vv;
                }
                proxyMesh.RecalculateNormals(); proxyMesh.RecalculateBounds(); headCol.sharedMesh = null; headCol.sharedMesh = proxyMesh; Physics.SyncTransforms();
                var pg = new GameObject(ProxyName); pg.transform.SetParent(st.head.transform, false); pg.layer = st.head.gameObject.layer;
                pg.AddComponent<MeshFilter>().sharedMesh = proxyMesh; var pmr = pg.AddComponent<MeshRenderer>(); pmr.sharedMaterials = st.head.sharedMaterials; pmr.shadowCastingMode = ShadowCastingMode.On;
                st.head.enabled = false; var gf = st.head.transform.Find("HeadGlobeFixed"); if (gf != null) gf.GetComponent<MeshRenderer>().enabled = false;
                log.Append($"head proxy ({moved} lid vertices pulled up to the border); ");
            }

            // 5. lid-margin strip from the frame's measured border (job: LidMarginStrip.Build, skin = the submesh the head edge hits)
            Material skin = st.head.sharedMaterials[0];
            if (EdgeAt(colX, out var eh0) >= 0 && eh0.triangleIndex >= 0)
            { var mh = headCol.sharedMesh; int tIdx = eh0.triangleIndex * 3; for (int sm = 0; sm < mh.subMeshCount; sm++) { var d = mh.GetSubMesh(sm); if (tIdx >= d.indexStart && tIdx < d.indexStart + d.indexCount) { skin = st.head.sharedMaterials[Mathf.Min(sm, st.head.sharedMaterials.Length - 1)]; break; } } }
            strip = LidMarginStrip.Build(cam, st.eye, st.transform, fr.lidX, fr.lidY, fr.pupilX, 99999f, Wpx, Hpx, LidMarginStrip.WetMarginMaterial(skin), x => EdgeAt(x, out var hx) >= 0 ? hx : (RaycastHit?)null);
            if (strip.go == null) throw new Exception("margin strip: fewer than 2 columns hit the globe");
            stripCol = strip.col; strip.go.transform.SetParent(root.transform, true);
            var om = OldMargin(st); if (om != null) om.SetActive(false);
            log.Append($"margin strip {strip.xs.Count} columns (old LidMargin block hidden); ");

            // 6. measured own-frame lashes (job: BuildLashes3D, tubes, per-lash width / tip width / transmission)
            var lf = JsonUtility.FromJson<LashMultiFrameJob.Lash3DFile>(File.ReadAllText(a.lashesFile));
            var l3 = lf.lashes.Where(q => q.frame == frameNo && q.x != null && q.x.Length >= 2).ToList();
            var lashGo = new GameObject($"{LashName}_f{frameNo} ({l3.Count})"); lashGo.transform.SetParent(root.transform, false);
            var lmf = lashGo.AddComponent<MeshFilter>(); var lmr = lashGo.AddComponent<MeshRenderer>(); var lashMat = HdrpUtil.Lit(MeasuredTint, 0.3f, 0f, true); lashMat.name = "MeasuredLash"; lmr.sharedMaterial = lashMat; lmr.shadowCastingMode = ShadowCastingMode.TwoSided;
            var maskGo = new GameObject("tmpMask"); var kmf = maskGo.AddComponent<MeshFilter>(); var kmr = maskGo.AddComponent<MeshRenderer>();
            var jin = new LashMultiFrameJob.In { width = Wpx, height = Hpx, tubes = true, tubeSides = 6 };
            string lashInfo = LashMultiFrameJob.BuildLashes3D(lmf, kmf, lmr, kmr, l3, string.IsNullOrEmpty(lf.space) ? "rig" : lf.space, jin, st, cam, strip, lashMat, HdrpUtil.Unlit(Color.white, true), new Dictionary<int, Material>());
            UnityEngine.Object.DestroyImmediate(maskGo); lmf.sharedMesh.name = $"MeasuredLashes_f{frameNo}";
            log.Append($"lashes: {lashInfo}; ");

            // 6b. FILL (placeholder) lashes, OFF by default ('fill_lashes on'): the detected lashes are a lower bound (merged / blurred /
            // out-of-focus ones are missed: 0.35-1.5 detected / mm vs ~5 / mm anatomically). Positions every 1/FillPerMm mm along the
            // lash line (strip top row) where no measured root lies within half a spacing; each one is a COPY of a measured BN
            // own-frame lash (its own 3D shape and linear-light width; picked at random among the 6 whose root is nearest in rig x,
            // i.e. same lid segment) re-rooted there. Dropped if any projected point lies > 4 px below the measured border inside
            // the fissure (the lashes_own.py rule: no lash crosses the visible eye). Never part of a fit. BN's own lashes only.
            {
                var pool = lf.lashes.Where(q => q.x != null && q.x.Length >= 2).ToList(); var rng = new System.Random(1000 + frameNo);
                var mRoots = l3.Select(q => new Vector3(q.x[0], q.y[0], q.z[0])).ToList();   // rig frame
                var line = new List<(float x, Vector3 w)>(); for (float x = strip.xs[0]; x <= strip.xs[strip.xs.Count - 1]; x += 1f) if (LidMarginStrip.AnteriorAt(strip, cam, x, out var aw, out _)) line.Add((x, aw));
                float sp = 1f / FillPerMm, acc = 0f; var fill = new List<LashMultiFrameJob.Lash3D>(); int rejected = 0, skipped = 0; float lineMm = 0f;
                for (int i = 1; i < line.Count; i++)
                {
                    float seg = (line[i].w - line[i - 1].w).magnitude / st.eye.lossyScale.x; acc += seg; lineMm += seg; if (acc < sp) continue; acc -= sp;
                    var rRig = t.InverseTransformPoint(line[i].w);
                    if (mRoots.Any(m => (m - rRig).magnitude < 0.5f * sp)) { skipped++; continue; }
                    var near = pool.OrderBy(q => Mathf.Abs(q.x[0] - rRig.x)).Take(6).OrderBy(_ => rng.Next()).ToList();
                    foreach (var src in near)
                    {
                        var d = rRig - new Vector3(src.x[0], src.y[0], src.z[0]); int n = src.x.Length; bool bad = false;
                        var c = new LashMultiFrameJob.Lash3D { frame = frameNo, id = "fill_" + src.id, x = new float[n], y = new float[n], z = new float[n], width = src.width, widthTip = src.widthTip, transmit = src.transmit };
                        for (int k = 0; k < n; k++)
                        {
                            c.x[k] = src.x[k] + d.x; c.y[k] = src.y[k] + d.y; c.z[k] = src.z[k] + d.z;
                            var s = cam.WorldToScreenPoint(t.TransformPoint(new Vector3(c.x[k], c.y[k], c.z[k]))); float X = W0 - 1 - s.x, Y = H0 - s.y;
                            if (X > fr.lidX.Min() && X < fr.lidX.Max() && Y > LidMarginStrip.Interp(fr.lidX, fr.lidY, X) + 4f) { bad = true; break; }
                        }
                        if (bad) { rejected++; continue; }
                        fill.Add(c); break;
                    }
                }
                var fillGo = new GameObject($"{FillName}_f{frameNo} ({fill.Count}, placeholder)"); fillGo.transform.SetParent(root.transform, false);
                var fmf = fillGo.AddComponent<MeshFilter>(); var fmr = fillGo.AddComponent<MeshRenderer>(); var fillMat = HdrpUtil.Lit(FillTint, 0.3f, 0f, true); fillMat.name = "FillLash (placeholder)"; fmr.sharedMaterial = fillMat; fmr.shadowCastingMode = ShadowCastingMode.TwoSided;
                var mg2 = new GameObject("tmpMask2"); var kmf2 = mg2.AddComponent<MeshFilter>(); var kmr2 = mg2.AddComponent<MeshRenderer>();
                if (fill.Count > 0) LashMultiFrameJob.BuildLashes3D(fmf, kmf2, fmr, kmr2, fill, "rig", jin, st, cam, null, fillMat, HdrpUtil.Unlit(Color.white, true), new Dictionary<int, Material>());
                UnityEngine.Object.DestroyImmediate(mg2); if (fmf.sharedMesh != null) fmf.sharedMesh.name = $"FillLashes_f{frameNo}"; fmr.enabled = false;
                log.Append($"fill lashes (placeholder, OFF): {fill.Count} placed along {lineMm:F1} mm of lash line at {FillPerMm}/mm ({l3.Count} measured, {skipped} slots next to a measured root, {rejected} copies rejected for crossing the eye); ");
            }

            // 7. Gawain's generic upper lashes off, its lower lash cards kept (the job's lashStrands = 0: card groups rooted below y 1)
            var gl = GawainLashes(st);
            if (gl != null && gl.GetComponent<MeshFilter>() != null && gl.GetComponent<MeshFilter>().sharedMesh != null)
            {
                var m = gl.GetComponent<MeshFilter>().sharedMesh; var v = m.vertices; var tr = m.triangles; var par = Enumerable.Range(0, v.Length).ToArray();
                int Find(int x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; }
                for (int i = 0; i < tr.Length; i += 3) { int r0 = Find(tr[i]); par[Find(tr[i + 1])] = r0; par[Find(tr[i + 2])] = r0; }
                var rootY = Enumerable.Range(0, v.Length).GroupBy(Find).ToDictionary(g => g.Key, g => v[g.OrderBy(i => v[i].magnitude).First()].y);
                var keep = new List<int>(); for (int i = 0; i < tr.Length; i += 3) if (rootY[Find(tr[i])] <= 1.0f) keep.AddRange(new[] { tr[i], tr[i + 1], tr[i + 2] });
                var lm = new Mesh { name = "GawainLowerLashes", indexFormat = IndexFormat.UInt32 }; lm.SetVertices(v); if (m.uv != null && m.uv.Length == v.Length) lm.SetUVs(0, m.uv); lm.SetTriangles(keep, 0); lm.RecalculateNormals(); lm.RecalculateBounds();
                var lg = new GameObject(LowerName); lg.transform.SetParent(gl.transform.parent, false); lg.transform.localPosition = gl.transform.localPosition; lg.transform.localRotation = gl.transform.localRotation; lg.transform.localScale = gl.transform.localScale;
                lg.AddComponent<MeshFilter>().sharedMesh = lm; var lr = lg.AddComponent<MeshRenderer>(); lr.sharedMaterials = gl.sharedMaterials; lr.shadowCastingMode = gl.shadowCastingMode; gl.enabled = false;
                log.Append($"Gawain upper lashes hidden (lower cards kept: {keep.Count / 3} of {tr.Length / 3} triangles); ");
            }

            // 8. the solved lash-shadow light (goggle-fixed point source, ray-traced shadows)
            float az = a.lightAzDeg * Mathf.Deg2Rad, el = a.lightElDeg * Mathf.Deg2Rad;
            var P = a.lightRmm * new Vector3(-Mathf.Sin(az) * Mathf.Cos(el), Mathf.Sin(el), -Mathf.Cos(az) * Mathf.Cos(el));   // rig frame, globe centre at the origin (make_input.py sdir)
            var Lx = HdrpUtil.PointLight($"{LightPrefix} (az {a.lightAzDeg:F0} el {a.lightElDeg:F0} r {a.lightRmm:F0} mm)", P, 1f, a.lightRadiusMm, true, st.transform);
            Lx.transform.SetParent(root.transform, true); Lx.range = 5000f; SetFrac(Lx, frac, a);
            log.Append($"light at rig ({P.x:F1},{P.y:F1},{P.z:F1}) mm, {Lx.intensity:F0} cd = {frac:F3} x nasal LED; ");

            // 9. shadow distance cap raised in every volume (job maxShadowDistanceMm); goggle / room parts cast no shadows (job basisNoShadowFrom)
            var sd = new List<float>(); var so = new List<bool>(); bool firstVol = rs.shadowDist == null || rs.shadowDist.Length == 0;
            foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsInactive.Include, FindObjectsSortMode.None).OrderBy(v => v.name))
            {
                var prof = vol.sharedProfile; if (prof == null) continue;
                if (!prof.TryGet<HDShadowSettings>(out var hs)) hs = prof.Add<HDShadowSettings>();
                sd.Add(hs.maxShadowDistance.value); so.Add(hs.maxShadowDistance.overrideState); hs.maxShadowDistance.Override(a.maxShadowDistanceMm); EditorUtility.SetDirty(prof);
            }
            if (firstVol) { rs.shadowDist = sd.ToArray(); rs.shadowDistOv = so.ToArray(); }
            var off = new List<string>(rs.shadowOff ?? new string[0]);
            foreach (var rd in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None))
                foreach (var key in a.noShadowFrom.Split(','))
                    if (key.Length > 0 && rd.shadowCastingMode != ShadowCastingMode.Off && (rd.name.Contains(key) || (rd.transform.parent != null && rd.transform.parent.name.Contains(key)) || (rd.transform.parent != null && rd.transform.parent.parent != null && rd.transform.parent.parent.name.Contains(key))))
                    { off.Add(PathOf(rd.transform) + "|" + (int)rd.shadowCastingMode); rd.shadowCastingMode = ShadowCastingMode.Off; break; }
            rs.shadowOff = off.ToArray(); File.WriteAllText(RestorePath, JsonUtility.ToJson(rs, true));
            log.Append($"shadow distance {a.maxShadowDistanceMm:F0} mm in {sd.Count} volume(s); {off.Count} goggle/room renderers cast no shadows");
            UnityEngine.Object.DestroyImmediate(strip.col); stripCol = null;
        }
        finally
        {
            cam.targetTexture = rt0; rt.Release(); UnityEngine.Object.DestroyImmediate(rt); UnityEngine.Object.DestroyImmediate(colGo);
        }
        EditorSceneManager.MarkSceneDirty(st.gameObject.scene); SceneView.RepaintAll();
        Debug.Log("[lash_light_demo] " + log);
        return log.ToString();
    }

    static void SetFrac(Light L, float frac, DemoIn a)
    {
        float r = a.lightRmm; L.lightUnit = LightUnit.Candela; L.intensity = Mathf.Max(0f, frac) * a.nasalLedCd * (r / a.ledDistMm) * (r / a.ledDistMm);
    }

    // objects of the current demo frame (root, head proxy, lower-lash copy); the camera / LED / volume / caster changes stay
    static void TearDown(HeadRigState st)
    {
        var r = Root(); if (r != null) UnityEngine.Object.DestroyImmediate(r);
        var p = Child(st.head != null ? st.head.transform : null, ProxyName); if (p != null) UnityEngine.Object.DestroyImmediate(p.gameObject);
        var lo = Child(st.transform, LowerName); if (lo != null) UnityEngine.Object.DestroyImmediate(lo.gameObject);
    }

    // ---------------------------------------------------------------- remove (back to the scene as it was before the first build)
    public static string Remove()
    {
        var st = St(); TearDown(st); string msg = "demo objects removed";
        st.head.enabled = true; st.Apply();   // HeadGlobeFixed comes back through Apply (globe fix)
        var gl = GawainLashes(st); if (gl != null) gl.enabled = true; var om = OldMargin(st); if (om != null) om.SetActive(true);
        if (File.Exists(RestorePath))
        {
            var rs = JsonUtility.FromJson<Restore>(File.ReadAllText(RestorePath)); var cam = st.virtualCam;
            cam.transform.SetPositionAndRotation(rs.camPos, rs.camRot); if (rs.camFov > 0f) { if (rs.camPhysical) cam.focalLength = rs.camFocal; cam.fieldOfView = rs.camFov; }
            foreach (var L in Leds()) { int i = Array.IndexOf(rs.ledNames, L.name); if (i >= 0) L.transform.SetPositionAndRotation(rs.ledPos[i], rs.ledRot[i]); L.enabled = true; }
            st.blinkL = rs.blinkL; st.upperLidUpL = rs.upperLidUpL; st.squintL = rs.squintL; st.gazeX = rs.gazeX; st.gazeY = rs.gazeY; st.Apply();
            int k = 0;
            foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsInactive.Include, FindObjectsSortMode.None).OrderBy(v => v.name))
            {
                var prof = vol.sharedProfile; if (prof == null || k >= rs.shadowDist.Length) continue;
                if (prof.TryGet<HDShadowSettings>(out var hs)) { hs.maxShadowDistance.value = rs.shadowDist[k]; hs.maxShadowDistance.overrideState = rs.shadowDistOv[k]; EditorUtility.SetDirty(prof); }
                k++;
            }
            var all = UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Include, FindObjectsSortMode.None);
            foreach (var s in rs.shadowOff) { var parts = s.Split('|'); var rd = all.FirstOrDefault(x => PathOf(x.transform) == parts[0]); if (rd != null) rd.shadowCastingMode = (ShadowCastingMode)int.Parse(parts[1]); }
            File.Delete(RestorePath); msg += "; camera, LEDs, lid pose, gaze, shadow distance and shadow casters restored";
        }
        EditorSceneManager.MarkSceneDirty(st.gameObject.scene); SceneView.RepaintAll(); return msg;
    }

    // ---------------------------------------------------------------- toggles
    static Light DemoLight() => Root()?.GetComponentsInChildren<Light>(true).FirstOrDefault(l => l.name.StartsWith(LightPrefix));
    public static string SetLight(bool on) { var L = DemoLight() ?? throw new Exception("no demo light (run lash_light_demo first)"); Undo.RecordObject(L, "lash light"); L.enabled = on; SceneView.RepaintAll(); return $"lash-shadow light {(on ? "ON" : "OFF")} ({L.intensity:F0} cd)"; }
    public static string SetIntensity(float frac)
    {
        var L = DemoLight() ?? throw new Exception("no demo light (run lash_light_demo first)"); var a = JsonUtility.FromJson<DemoIn>(File.ReadAllText(InputPath));
        Undo.RecordObject(L, "lash light intensity"); SetFrac(L, frac, a); SceneView.RepaintAll(); return $"lash-shadow light {frac:F3} x the nasal LED = {L.intensity:F0} cd";
    }
    public static float Frac() { var L = DemoLight(); if (L == null || !File.Exists(InputPath)) return float.NaN; var a = JsonUtility.FromJson<DemoIn>(File.ReadAllText(InputPath)); return L.intensity / (a.nasalLedCd * (a.lightRmm / a.ledDistMm) * (a.lightRmm / a.ledDistMm)); }
    public static string SetLashes(bool on) { var r = Root()?.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(x => x.name.StartsWith(LashName)) ?? throw new Exception("no measured lashes (run lash_light_demo first)"); r.enabled = on; SceneView.RepaintAll(); return $"measured lashes {(on ? "ON" : "OFF")}"; }
    public static string SetFill(bool on) { var r = Root()?.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(x => x.name.StartsWith(FillName)) ?? throw new Exception("no fill lashes (run lash_light_demo first)"); r.enabled = on; SceneView.RepaintAll(); return $"fill (placeholder) lashes {(on ? "ON" : "OFF")}: {r.name}"; }
    public static string SetTint(bool on)
    {
        var r = Root() ?? throw new Exception("run lash_light_demo first"); int n = 0;
        foreach (var mr in r.GetComponentsInChildren<MeshRenderer>(true))
        {
            bool m = mr.name.StartsWith(LashName), f = mr.name.StartsWith(FillName); if (!m && !f) continue;
            foreach (var mt in mr.sharedMaterials) { if (mt == null) continue; var c = on ? (m ? MeasuredTint : FillTint) : Neutral; var a0 = mt.GetColor("_BaseColor").a; mt.SetColor("_BaseColor", new Color(c.r, c.g, c.b, a0)); n++; }
        }
        SceneView.RepaintAll(); return on ? "lash tint ON (measured = dark red, fill placeholders = dark blue)" : "lash tint OFF (all lashes neutral grey 0.05)";
    }
    public static string SetLeds(bool on) { int n = 0; foreach (var L in Leds()) { Undo.RecordObject(L, "LEDs"); L.enabled = on; n++; } SceneView.RepaintAll(); return $"{n} LEDs {(on ? "ON" : "OFF")}"; }
    public static string SetStrip(bool on) { var r = Root()?.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(x => x.name == "LidMarginStrip") ?? throw new Exception("no margin strip (run lash_light_demo first)"); r.enabled = on; SceneView.RepaintAll(); return $"lid-margin strip {(on ? "ON" : "OFF")}"; }
    public static bool IsOn(string what)
    {
        var r = Root(); if (r == null) return false;
        switch (what)
        {
            case "light": { var L = DemoLight(); return L != null && L.enabled; }
            case "lashes": { var x = r.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(q => q.name.StartsWith(LashName)); return x != null && x.enabled; }
            case "strip": { var x = r.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(q => q.name == "LidMarginStrip"); return x != null && x.enabled; }
            case "leds": return Leds().Any(l => l.enabled);
            case "fill": { var x = r.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(q => q.name.StartsWith(FillName)); return x != null && x.enabled; }
        }
        return false;
    }

    // REFRACTED IRIS (raster): the iris, pupil backdrop and limbal wall drawn at their virtual image through the cornea, exact for
    // the VirtualCam (LashMultiFrameJob.RefractInterior; scan surfaces if a rig job ran in this session, else the analytic cornea).
    // Undone by 'off' and by any iris rebuild (pupil change, domain reload).
    public static string SetRefractIris(bool on)
    {
        var st = St(); var im = st.eye.GetComponentInChildren<IrisMorph>(true) ?? throw new Exception("no IrisMorph (anatomical_eye on first)");
        if (!on) { im.Rebuild(); var mf = im.GetComponent<MeshFilter>(); if (mf != null && im.mesh != null) mf.sharedMesh = im.mesh; AnatomicalEye.PreviewLook(st); SceneView.RepaintAll(); return "refracted iris OFF (true iris geometry)"; }
        var cam = st.virtualCam; var rt = new RenderTexture(Wpx, Hpx, 24); var rt0 = cam.targetTexture; cam.targetTexture = rt;
        try { var info = LashMultiFrameJob.RefractInterior(st, cam); SceneView.RepaintAll(); return "refracted iris ON (virtual image for the VirtualCam): " + info + (ShadowMatchJob.Scan == null ? " [analytic cornea]" : " [scan cornea]"); }
        finally { cam.targetTexture = rt0; rt.Release(); UnityEngine.Object.DestroyImmediate(rt); }
    }

    // The cornea as a refracting dielectric for the HDRP PATH TRACER (as LashMultiFrameJob.ptRefractCornea). Verified 2026-12-23
    // (UNITY_HELP/pt_cornea_fix.md): PT pupil / unrefracted = 1.121-1.126 vs the ray trace 1.113 and the raster virtual image 1.123 (BN f531, scan cornea, IOR 1.3375).
    // 'on' (1) puts the iris back at its TRUE place if the raster 'refracted iris' virtual image was on (else the iris is refracted
    // twice: x1.11 virtual image seen through the refracting cornea again = x1.24), (2) makes the iris and pupil backdrop
    // DYNAMIC GEOMETRY in the ray-tracing structure: IrisMorph rebuilds its mesh IN PLACE (pupil, iris model), and a renderer in
    // DynamicTransform mode keeps its first BLAS, so the path tracer drew a stale iris (person_fe0de3e85a7a swapped in live: iris
    // gone, pupil a black blob, until the iris was DynamicGeometry), (3) swaps the cornea material and switches path tracing on.
    // 'off' restores the display cornea, the ray-tracing modes, the refracted iris if it was on, and raster.
    static readonly List<(Renderer r, UnityEngine.Experimental.Rendering.RayTracingMode m)> ptModes = new List<(Renderer, UnityEngine.Experimental.Rendering.RayTracingMode)>();
    static bool ptHadRefractIris;
    public static string SetPtCornea(bool on)
    {
        var st = St(); int n = 0; var im = st.eye.GetComponentInChildren<IrisMorph>(true);
        if (on)
        {
            string note = "";
            if (ptModes.Count == 0)
            {
                var mf = im != null ? im.GetComponent<MeshFilter>() : null; ptHadRefractIris = mf != null && im.mesh != null && mf.sharedMesh != im.mesh;
                if (ptHadRefractIris) { SetRefractIris(false); note = "refracted iris (virtual image) OFF -> true iris; "; }
                foreach (var r in new Renderer[] { im != null ? im.GetComponent<MeshRenderer>() : null, st.eye.Find("PupilBackdrop (display only)")?.GetComponent<MeshRenderer>() })
                    if (r != null) { ptModes.Add((r, r.rayTracingMode)); r.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.DynamicGeometry; }
            }
            foreach (var t in st.eye.GetComponentsInChildren<Transform>(true))
            { if (t.name != "cornea_front" && t.name != "CorneaConic") continue; var r = t.GetComponent<MeshRenderer>(); if (r == null || !r.enabled) continue; r.sharedMaterial = LidMarginStrip.WaterMaterial(1.3375f); r.shadowCastingMode = ShadowCastingMode.Off; n++; }
            SetPathTracing(true); SceneView.RepaintAll(); return $"refracting cornea ON ({n} surface(s), IOR 1.3375) + path tracing ON; {note}iris + backdrop dynamic geometry in the PT";
        }
        foreach (var (r, m) in ptModes) if (r != null) r.rayTracingMode = m; ptModes.Clear();
        SetPathTracing(false); AnatomicalEye.PreviewLook(st);
        string back = ""; if (ptHadRefractIris) { ptHadRefractIris = false; SetRefractIris(true); back = ", refracted iris back ON"; }
        SceneView.RepaintAll(); return "refracting cornea OFF (display cornea restored), path tracing OFF (raster)" + back;
    }
    static void SetPathTracing(bool on)
    {
        foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None))
        {
            if (vol.profile == null) continue;
            if (vol.profile.TryGet<PathTracing>(out var pt)) { pt.active = on; pt.enable.Override(on); }
            else if (on && vol.isGlobal) { pt = vol.profile.Add<PathTracing>(true); pt.enable.Override(true); }
        }
    }
    static string PathOf(Transform t) => t.parent == null ? t.name : PathOf(t.parent) + "/" + t.name;

    // ---------------------------------------------------------------- menu (IrisStudy/Lash light demo/...)
    const string M = "IrisStudy/Lash light demo/";
    [MenuItem(M + "Build BN f531", false, 1)] static void MB531() => Report(() => Build(531));
    [MenuItem(M + "Build BN f95 (10 measured lashes, wide-open lid)", false, 2)] static void MB95() => Report(() => Build(95));
    [MenuItem(M + "Lash-shadow light", false, 20)] static void ML() => Report(() => SetLight(!IsOn("light")));
    [MenuItem(M + "Lash-shadow light", true)] static bool MLv() { Menu.SetChecked(M + "Lash-shadow light", IsOn("light")); return Root() != null; }
    [MenuItem(M + "Measured lashes", false, 21)] static void MLa() => Report(() => SetLashes(!IsOn("lashes")));
    [MenuItem(M + "Measured lashes", true)] static bool MLav() { Menu.SetChecked(M + "Measured lashes", IsOn("lashes")); return Root() != null; }
    [MenuItem(M + "Fill lashes (placeholder, blue)", false, 24)] static void MF() => Report(() => SetFill(!IsOn("fill")));
    [MenuItem(M + "Fill lashes (placeholder, blue)", true)] static bool MFv() { Menu.SetChecked(M + "Fill lashes (placeholder, blue)", IsOn("fill")); return Root() != null; }
    [MenuItem(M + "Lash tint (measured red, fill blue)/On", false, 25)] static void MT1() => Report(() => SetTint(true));
    [MenuItem(M + "Lash tint (measured red, fill blue)/Off (neutral grey)", false, 26)] static void MT0() => Report(() => SetTint(false));
    [MenuItem(M + "LEDs (nasal + temporal)", false, 22)] static void MLe() => Report(() => SetLeds(!IsOn("leds")));
    [MenuItem(M + "LEDs (nasal + temporal)", true)] static bool MLev() { Menu.SetChecked(M + "LEDs (nasal + temporal)", IsOn("leds")); return true; }
    [MenuItem(M + "Lid-margin strip", false, 23)] static void MS() => Report(() => SetStrip(!IsOn("strip")));
    [MenuItem(M + "Lid-margin strip", true)] static bool MSv() { Menu.SetChecked(M + "Lid-margin strip", IsOn("strip")); return Root() != null; }
    [MenuItem(M + "Light intensity/0.05 x nasal LED (solved)", false, 40)] static void MI5() => Report(() => SetIntensity(0.05f));
    [MenuItem(M + "Light intensity/0.076 x nasal LED (upper fit)", false, 41)] static void MI7() => Report(() => SetIntensity(0.076f));
    [MenuItem(M + "Light intensity/0.25 x (display only, exaggerated)", false, 42)] static void MI25() => Report(() => SetIntensity(0.25f));
    [MenuItem(M + "Refracted iris (raster, virtual image)/On", false, 60)] static void MR1() => Report(() => SetRefractIris(true));
    [MenuItem(M + "Refracted iris (raster, virtual image)/Off", false, 61)] static void MR0() => Report(() => SetRefractIris(false));
    [MenuItem(M + "PT refracting cornea (path tracer, IOR 1.3375)/On", false, 62)] static void MP1() => Report(() => SetPtCornea(true));
    [MenuItem(M + "PT refracting cornea (path tracer, IOR 1.3375)/Off", false, 63)] static void MP0() => Report(() => SetPtCornea(false));
    [MenuItem(M + "Remove demo (restore scene)", false, 80)] static void MRm() => Report(Remove);
    static void Report(Func<string> f) { try { var s = f(); Debug.Log("[lash_light_demo] " + s); } catch (Exception e) { Debug.LogError("[lash_light_demo] " + e.Message); EditorUtility.DisplayDialog("Lash light demo", e.Message, "OK"); } }
}
