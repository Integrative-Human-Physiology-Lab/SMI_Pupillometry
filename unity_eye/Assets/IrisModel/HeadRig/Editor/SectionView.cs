// SectionView.cs -- IrisStudy/Section view: the sagittal cross-section of SMI_Head_Rig (cross_section.png) as real
// objects in the scene, to orbit in the Editor (Valentin, 2026-12-21).
//   Lid state: BN f531 / ML f324  -> sets the rig up exactly as the shadow-match renders do (ShadowMatchJob with no
//                                    render variants: camera fit, fitted lid blendshape, lashes, lid margin 1.88/0.60,
//                                    no meniscus, LEDs d 24 / aim 3 on the glint rays, Le Grand eye, ACD 3.3)
//   On / Off, Plane: pupil centre / 2 mm nasal, Frame section; the plane slider is in Head rig/Live controls.
// "SectionView" (child of the Eye, units mm): every relevant mesh cut at x = plane (the temporal half, x > plane, is
// removed; x = subject's LEFT, nasal = -x), the cut CAPPED with flat faces coloured like the png (cornea blue, aqueous
// light-blue transparent, iris brown; cut surfaces flat light tints so they read in the dark rig, skin/lid beige, lid margin dark red, sclera grey, goggle blue); the Le Grand cornea
// front (R 7.8, Q -0.25) and back (R 6.5, 0.55 mm) as meshes; iris disc + pupil; camera lines of sight that land on the
// upper iris near the plane (green = reach it, red = blocked by the lid), refracted LED photons (orange = lit; purple =
// stopped at the occluder); dimension lines + labels. The originals are hidden while it is on.
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class SectionView
{
    const string RootName = "SectionView";
    public static string State { get => EditorPrefs.GetString("IrisStudy.Section.State", "BN"); set => EditorPrefs.SetString("IrisStudy.Section.State", value); }
    public static float Offset { get => EditorPrefs.GetFloat("IrisStudy.Section.Offset", 0f); set => EditorPrefs.SetFloat("IrisStudy.Section.Offset", value); }
    public static bool IsOn => UnityEngine.Object.FindFirstObjectByType<SectionLabels>() != null;
    public static string Info = "";
    static string prepared;   // lid state the scene is set up for (static: a domain reload forces a new setup)

    [MenuItem("IrisStudy/Section view/On")] public static void On() => Build();
    [MenuItem("IrisStudy/Section view/Off")] public static void Off()
    {
        foreach (var l in UnityEngine.Object.FindObjectsByType<SectionLabels>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            foreach (var r in l.hidden) if (r != null) r.enabled = true;
            UnityEngine.Object.DestroyImmediate(l.gameObject);
        }
        SceneView.RepaintAll();
    }
    [MenuItem("IrisStudy/Section view/Lid state: BN f531")] public static void StateBN() { State = "BN"; prepared = null; Build(); }
    [MenuItem("IrisStudy/Section view/Lid state: ML f324")] public static void StateML() { State = "ML"; prepared = null; Build(); }
    [MenuItem("IrisStudy/Section view/Plane: pupil centre")] public static void PlaneCentre() { Offset = 0; Build(); }
    [MenuItem("IrisStudy/Section view/Plane: 2 mm nasal")] public static void PlaneNasal2() { Offset = -2; Build(); }
    public static bool ShowRays { get => EditorPrefs.GetBool("IrisStudy.Section.Rays", false); set => EditorPrefs.SetBool("IrisStudy.Section.Rays", value); }   // camera/LED ray bundles: default OFF
    [MenuItem("IrisStudy/Section view/Toggle rays")] public static void ToggleRays()
    {
        ShowRays = !ShowRays; var l = UnityEngine.Object.FindFirstObjectByType<SectionLabels>(); if (l == null) return;
        foreach (var t in l.GetComponentsInChildren<Transform>(true)) if (t.name == "camera_rays" || t.name == "led_photons") t.gameObject.SetActive(ShowRays);
        SceneView.RepaintAll();
    }
    [MenuItem("IrisStudy/Section view/Frame section")] public static void Frame()
    {
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var l = UnityEngine.Object.FindFirstObjectByType<SectionLabels>();
        if (st == null) return; float x0 = l != null ? l.planeX : 0;
        var sv = SceneView.lastActiveSceneView ?? EditorWindow.GetWindow<SceneView>();
        var piv = st.eye.TransformPoint(new Vector3(x0, 0.5f, -11f));   // the whole anterior segment: apex (-13.85) to iris root, both lids
        sv.orthographic = false;
        // look from the removed (temporal, +x) side toward -x, onto the cut faces
        sv.LookAt(piv, Quaternion.LookRotation(st.eye.TransformDirection(Vector3.left), st.eye.TransformDirection(Vector3.up)), 15f);
        sv.Repaint();
    }

    // ---- the rig state (same inputs as the cross_section / shadow_margin runs) ----
    public static ShadowMatchJob.In MatchIn(string s)
    {
        const string B = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE";
        string T = Application.dataPath + "/ThirdParty/Reference";
        var a = new ShadowMatchJob.In
        {
            tag = "section_" + s, outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor", variants = "", depth = false, skinSssMm = 0,
            width = 720, height = 540, ledSource = "glints", clampToCup = false, dNasal = 24, dTemporal = 24, aimUpMm = 3, ledR = 1.4f, lashTransmission = 0.9f,
            marginOn = true, marginThick = 1.88f, marginRound = 0.6f, menOn = false, fwPhotons = 100000,
            cdNasal = 345f, cdTemporal = 150f,   /* apex-aim fit (BN 2.30) */ marginAlbedo = 0.15f, marginSmooth = 0.9f   // LED balance fitted to the real sclera (2026-12-21)
        };
        if (s == "ML")
        {
            a.targetJson = B + "/target_ML_f324.json"; a.targetPng = B + "/target_ML_f324_picture.png"; a.irisTexture = T + "/iris_ML.png";
            a.limbusR = 398.9f; a.limbusX = 757.3f; a.limbusY = 338.9f; a.lidTargetY = 100; a.pupilFrac = 0.423f;   /* real-frame geometry 2026-12-21 (lateral-arc limbus, pupil ellipse / 1.09) */ a.lashStrandLen = 10; a.lashDroopDeg = 36; a.lashStrands = 130;
        }
        else
        {
            a.targetJson = B + "/target_BN_f531.json"; a.targetPng = B + "/target_BN_f531_picture.png"; a.irisTexture = T + "/iris_BN.png";
            a.pupilFrac = 0.5625f; a.limbusR = 393.7f; a.limbusX = 551.8f; a.limbusY = 508.2f;   /* real-frame geometry 2026-12-21 (lateral-arc limbus; pupil 241.4 / 1.09 apparent mag.; framing offset in the rig) */ a.lashStrandLen = 7; a.lashDroopDeg = 42; a.lashStrands = 180;   // pupil re-measured 2026-12-21 (centre 563/519, R 241.4); limbus centre kept at the calibrated position
        }
        return a;
    }
    static void Prepare()
    {
        if (prepared == State && ShadowMatchJob.IrisT != null) return;
        if (!Application.isBatchMode) EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo();
        var ctx = new JobContext
        {
            Id = "section", InputJson = JsonUtility.ToJson(MatchIn(State)),
            OnProgress = (f, m) => { if (!Application.isBatchMode) EditorUtility.DisplayProgressBar("Section view", $"setting up the {State} lid state: {m}", f); }
        };
        try { var r = new JobRunner(new ShadowMatchJob().Run(ctx)); while (!r.Done) r.Step(60); }
        finally { if (!Application.isBatchMode) EditorUtility.ClearProgressBar(); }
        prepared = State;
    }

    // ---- build ----
    public static void Build()
    {
        Prepare();
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); if (st == null) { Debug.LogError("Section view: no HeadRigState"); return; }
        Off();
        var a = MatchIn(State); var e = ShadowMatchJob.MakeEyePublic(a, st); var eye = st.eye;
        float x0 = e.pupilC.x + Offset;
        var root = new GameObject(RootName); root.transform.SetParent(eye, false);
        var L = root.AddComponent<SectionLabels>(); L.state = State; L.planeX = x0; L.offset = Offset;
        foreach (var r in st.GetComponentsInChildren<Renderer>()) if (r.enabled && r != st.overlay) { r.enabled = false; L.hidden.Add(r); }
        var segAll = new Dictionary<string, List<(Vector2, Vector2)>>();

        // mesh copies, cut + capped
        Mesh headMesh = st.FixedHeadMesh; if (headMesh == null) { headMesh = new Mesh { indexFormat = IndexFormat.UInt32 }; st.head.BakeMesh(headMesh, false); }
        CutMesh(root, "skin", headMesh, st.head.transform, eye, x0, Unlit(new Color(.93f, .82f, .70f)), Unlit(new Color(.79f, .64f, .49f)), Cap.Auto, 0.35f, segAll);
        CutMesh(root, "lashes", st.lashes.sharedMesh, st.lashes.transform, eye, x0, Unlit(new Color(.15f, .15f, .15f)), Unlit(new Color(.2f, .2f, .2f)), Cap.Ribbon, 0.06f, segAll);
        if (ShadowMatchJob.MarginGo != null)
            CutMesh(root, "margin", ShadowMatchJob.MarginGo.GetComponent<MeshFilter>().sharedMesh, ShadowMatchJob.MarginGo.transform, eye, x0, Unlit(new Color(.85f, .45f, .40f)), Unlit(new Color(.69f, .23f, .18f)), Cap.Auto, 0.2f, segAll);
        var scl = eye.GetComponentsInChildren<MeshFilter>(true).FirstOrDefault(m => m.name == "ScleraGeo");
        if (scl != null) CutMesh(root, "sclera", scl.sharedMesh, scl.transform, eye, x0, Unlit(new Color(.80f, .80f, .78f, .35f), true), Unlit(new Color(.45f, .48f, .48f)), Cap.Inward, 0.6f, segAll);   // outer surface see-through: the cut profile reads
        var gog = st.transform.Find("Goggles");
        if (gog != null)
            foreach (var r in gog.GetComponentsInChildren<MeshRenderer>(true))
                if (L.hidden.Contains(r) && r.GetComponent<MeshFilter>() != null)
                    CutMesh(root, "goggle", r.GetComponent<MeshFilter>().sharedMesh, r.transform, eye, x0, Unlit(new Color(.65f, .80f, .92f)), Unlit(new Color(.18f, .53f, .76f)), Cap.Auto, 0.5f, segAll);

        // analytic eye (the forward-trace eye): cornea front/back surfaces, caps (cornea, aqueous, iris), iris disc, pupil
        float R = e.R, Q = e.Q, apex = e.apex, R2 = e.R2, th = e.thick, irisZ = e.irisZ, irisR = e.irisRmm, pR = e.pupilR; var pc = e.pupilC;
        float zB0 = -apex + th + R2;                                         // centre of the posterior sphere
        float FrontZ(float r) => -apex + (R - Mathf.Sqrt(Mathf.Max(0, R * R - (1 + Q) * r * r))) / (1 + Q);
        float Q2 = e.Q2; float BackZ(float r) => -apex + ForwardIris.BackDepth(e, r);   // posterior: Pentacam conic, blended to peripheral pachymetry
        float rF = 5.9f, rB = 0.01f; for (float rr = 0.01f; rr < 7f; rr += 0.01f) { if (BackZ(rr) > -irisZ) break; rB = rr; }   // the back surface meets the iris plane at rB
        var blueT = Unlit(new Color(.12f, .38f, .55f, .28f), true);
        // imported anterior segment (ScanEye): its surfaces are cut + drawn instead of the analytic ones
        var scan = ShadowMatchJob.Scan; bool sF = scan != null && scan.front != null, sB = scan != null && scan.back != null, sI = scan != null && scan.iris != null;
        if (sF) CutMesh(root, "scan_cornea_front", scan.front.sharedMesh, scan.front.transform, eye, x0, blueT, Unlit(new Color(.12f, .38f, .55f)), Cap.Ribbon, 0.08f, segAll);
        else AddMesh(root, "cornea_front", Revolve(x0, 0, rF, r => FrontZ(r)), blueT);
        if (sB) CutMesh(root, "scan_cornea_back", scan.back.sharedMesh, scan.back.transform, eye, x0, blueT, Unlit(new Color(.12f, .38f, .55f)), Cap.Ribbon, 0.08f, segAll);
        else AddMesh(root, "cornea_back", Revolve(x0, 0, rB, r => BackZ(r)), blueT);
        var morphMf = eye.GetComponentsInChildren<IrisMorph>(true).Select(m => m.GetComponent<MeshFilter>()).FirstOrDefault(m => m != null && m.sharedMesh != null);
        if (morphMf != null) CutMesh(root, "iris_morph", morphMf.sharedMesh, morphMf.transform, eye, x0, irisMatOr(), Unlit(new Color(.43f, .17f, 0f)), Cap.Auto, 0.12f, segAll);   // closed mesh: front AND back profile at the cut
        else if (sI) CutMesh(root, "scan_iris", scan.iris.sharedMesh, scan.iris.transform, eye, x0, irisMatOr(), Unlit(new Color(.43f, .17f, 0f)), Cap.Ribbon, 0.12f, segAll);
        Material irisMatOr() { var im = ShadowMatchJob.IrisT != null ? ShadowMatchJob.IrisT.GetComponent<MeshRenderer>().sharedMaterial : null; return im != null ? Mat(im) : Unlit(new Color(.43f, .17f, 0f)); }
        float yF = Mathf.Sqrt(Mathf.Max(0, rF * rF - x0 * x0)), yB = Mathf.Sqrt(Mathf.Max(0, rB * rB - x0 * x0));
        var corPoly = new List<Vector2>(); var aqPoly = new List<Vector2>();
        for (int i = 0; i <= 80; i++) { float y = Mathf.Lerp(yF, -yF, i / 80f); corPoly.Add(new Vector2(FrontZ(Mathf.Sqrt(x0 * x0 + y * y)), y)); }
        for (int i = 0; i <= 80; i++) { float y = Mathf.Lerp(-yB, yB, i / 80f); corPoly.Add(new Vector2(BackZ(Mathf.Sqrt(x0 * x0 + y * y)), y)); }
        for (int i = 0; i <= 80; i++) { float y = Mathf.Lerp(yB, -yB, i / 80f); aqPoly.Add(new Vector2(BackZ(Mathf.Sqrt(x0 * x0 + y * y)), y)); }
        aqPoly.Add(new Vector2(-irisZ, -yB)); aqPoly.Add(new Vector2(-irisZ, yB));
        if (!sF && !sB) AddMesh(root, "cap_cornea", CapMesh(x0, new List<List<Vector2>> { corPoly }), Unlit(new Color(.12f, .38f, .55f)));
        if (!sB && !sI) AddMesh(root, "cap_aqueous", CapMesh(x0, new List<List<Vector2>> { aqPoly }), Unlit(new Color(.84f, .92f, .97f, .45f), true));
        float hw = Mathf.Sqrt(Mathf.Max(0, irisR * irisR - x0 * x0)), dxp = x0 - pc.x, ph = Mathf.Sqrt(Mathf.Max(0, pR * pR - dxp * dxp));
        var irisPolys = new List<List<Vector2>>(); const float irisTh = 0.35f;
        void IrisRect(float y0, float y1) { if (y1 > y0) irisPolys.Add(new List<Vector2> { new Vector2(-irisZ, y0), new Vector2(-irisZ, y1), new Vector2(-irisZ + irisTh, y1), new Vector2(-irisZ + irisTh, y0) }); }
        if (ph > 0) { IrisRect(-hw, pc.y - ph); IrisRect(pc.y + ph, hw); } else IrisRect(-hw, hw);
        if (!sI) AddMesh(root, "cap_iris", CapMesh(x0, irisPolys), Unlit(new Color(.43f, .17f, 0f)));
        var irisMat = ShadowMatchJob.IrisT != null ? ShadowMatchJob.IrisT.GetComponent<MeshRenderer>().sharedMaterial : null;
        if (!sI) AddMesh(root, "iris_disc", Annulus(e, x0, pc, pR, irisR, -irisZ), irisMat != null ? Mat(irisMat) : Unlit(new Color(.43f, .17f, 0f)));
        AddMesh(root, "pupil", Annulus(e, x0, pc, 0, pR, -irisZ + 0.05f), Unlit(Color.black));

        // camera lines of sight that land on the upper iris within 0.06 mm of the plane
        var cam = st.virtualCam; var rt = new RenderTexture(720, 540, 24); var prevRT = cam.targetTexture; cam.targetTexture = rt;
        var camRays = new List<(Vector3 far, Vector3 pA, Vector3 pI, bool clear)>();
        for (int y = 0; y < 540; y += 2)
            for (int x = 0; x < 720; x += 2)
            {
                var ray = cam.ScreenPointToRay(new Vector3(x + 0.5f, y + 0.5f, 0)); var o = eye.InverseTransformPoint(ray.origin); var d = eye.InverseTransformDirection(ray.direction).normalized;
                if (!ForwardIris.ToIris(e, o, d, out var pI, out _, out _, out var tA)) continue;
                if (Mathf.Abs(pI.x - x0) > 0.06f || pI.y < pc.y) continue;
                var pA = o + d * tA; float occ = ForwardIris.PathTo(ray.origin, eye.TransformPoint(pA), true, true, e.lashT, out _, out _);
                camRays.Add((pA - d * 18f, pA, pI, occ > 0));
            }
        cam.targetTexture = prevRT; rt.Release();
        var green = Unlit(new Color(.15f, .68f, .38f)); var red = Unlit(new Color(.91f, .30f, .24f)); var orange = Unlit(new Color(.95f, .61f, .07f)); var purple = Unlit(new Color(.56f, .27f, .68f));
        var raysGo = new GameObject("camera_rays"); raysGo.transform.SetParent(root.transform, false); raysGo.SetActive(ShowRays);
        for (int i = 0; i < camRays.Count; i += 2) { var c = camRays[i]; Line(raysGo.transform, c.clear ? green : red, 0.02f, c.far, c.pA, c.pI); }
        // LED photons (refracted at the cornea) that reach the upper iris near the plane
        var leds = ShadowMatchJob.LastLeds.Select(l => eye.InverseTransformPoint(st.transform.TransformPoint(l.Item2))).ToArray();
        var phGo = new GameObject("led_photons"); phGo.transform.SetParent(root.transform, false); phGo.SetActive(ShowRays);
        var rng = new System.Random(3); int found = 0; float yLit = float.NaN;
        for (int k = 0; k < 600000 && found < 240 && leds.Length > 0; k++)
        {
            var Lp = leds[k % leds.Length]; float rh = 5.6f * Mathf.Sqrt((float)rng.NextDouble()), ah = (float)(rng.NextDouble() * 2 * Math.PI);
            float qx = rh * Mathf.Cos(ah), qy = rh * Mathf.Sin(ah); if (Mathf.Abs(qx - x0) > 1.2f) continue;
            var Qp = new Vector3(qx, qy, FrontZ(rh)); var d = (Qp - Lp).normalized;
            if (!ForwardIris.ToIris(e, Lp, d, out var pI, out _, out _, out var tA)) continue;
            if (Mathf.Abs(pI.x - x0) > 0.12f || pI.y < pc.y) continue;
            var pA = Lp + d * tA; var wL = eye.TransformPoint(Lp); var wA = eye.TransformPoint(pA);
            float occ = ForwardIris.PathTo(wL, wA, true, true, e.lashT, out _, out _); found++;
            if (occ > 0) { Line(phGo.transform, orange, 0.02f, Lp, pA, pI); if (float.IsNaN(yLit) || pI.y > yLit) yLit = pI.y; }
            else if (found % 2 == 0)
            {
                int mask = (1 << ForwardIris.LayerHead) | (1 << ForwardIris.LayerShell);
                if (Physics.Raycast(wL, (wA - wL).normalized, out var hit, (wA - wL).magnitude, mask)) Line(phGo.transform, purple, 0.012f, Lp, eye.InverseTransformPoint(hit.point));
            }
        }
        for (int i = 0; i < leds.Length; i++)
        {
            var s = GameObject.CreatePrimitive(PrimitiveType.Sphere); UnityEngine.Object.DestroyImmediate(s.GetComponent<Collider>());
            s.name = i == 0 ? "LED_nasal" : "LED_temporal"; s.transform.SetParent(root.transform, false); s.transform.localPosition = leds[i]; s.transform.localScale = Vector3.one * 2 * a.ledR;
            s.GetComponent<MeshRenderer>().sharedMaterial = orange; L.Add(leds[i] + Vector3.up * 2, s.name, new Color(.95f, .61f, .07f));
        }

        // ---- dimensions (in the plane: (z, y)) ----
        var dimGo = new GameObject("dimensions"); dimGo.transform.SetParent(root.transform, false);
        var blue = Unlit(new Color(.1f, .2f, 1f)); var mag = Unlit(new Color(.85f, .1f, .85f)); var blk = Unlit(Color.black);
        Vector3 P3(Vector2 q) => new Vector3(x0 + 0.05f, q.y, q.x);   // slightly on the removed side, in front of the caps
        List<(Vector2, Vector2)> lid = segAll.TryGetValue("margin", out var ms) && ms.Count > 0 ? ms : (segAll.TryGetValue("skin", out var ss) ? ss : new List<(Vector2, Vector2)>());
        var lidPts = lid.SelectMany(s => new[] { s.Item1, s.Item2 }).ToList();
        var surf = new List<Vector2>(); for (int i = 0; i <= 200; i++) { float y = Mathf.Lerp(-yF, yF, i / 200f); surf.Add(new Vector2(FrontZ(Mathf.Sqrt(x0 * x0 + y * y)), y)); }
        if (segAll.TryGetValue("sclera", out var sc)) surf.AddRange(sc.SelectMany(s => new[] { s.Item1, s.Item2 }).Where(p => p.y > 0));
        var irisPts = new List<Vector2>(); float yTop = Mathf.Max(pc.y + ph, 0); for (int i = 0; i <= 80; i++) irisPts.Add(new Vector2(-irisZ, Mathf.Lerp(yTop, hw, i / 80f)));
        (Vector2, Vector2, float) Closest(List<Vector2> A, List<Vector2> Bp)
        {
            Vector2 bp = Vector2.zero, bq = Vector2.zero; float bd = float.MaxValue;
            foreach (var p in A) foreach (var q in Bp) { float dd = (p - q).sqrMagnitude; if (dd < bd) { bd = dd; bp = p; bq = q; } }
            return (bp, bq, Mathf.Sqrt(bd));
        }
        var inv = System.Globalization.CultureInfo.InvariantCulture; string F(float v) => v.ToString("F2", inv);
        var cRed = new Color(.91f, .3f, .24f); var cMag = new Color(.85f, .1f, .85f); var cOr = new Color(.83f, .54f, .06f);
        if (lidPts.Count > 0)
        {
            var g = Closest(lidPts, surf); Line(dimGo.transform, blue, 0.03f, P3(g.Item1), P3(g.Item2)); L.Add(P3(g.Item1) + new Vector3(0, 0.6f, -1.5f), $"lid margin - cornea gap {F(g.Item3)} mm", new Color(.1f, .2f, 1f));
            var m = Closest(lidPts, irisPts); Line(dimGo.transform, mag, 0.03f, P3(m.Item1), P3(m.Item2)); L.Add(P3((m.Item1 + m.Item2) / 2) + new Vector3(0, 0.3f, 0.3f), $"margin - iris shortest {F(m.Item3)} mm", cMag);
            float zmin = lidPts.Min(p => p.x), zmax = lidPts.Max(p => p.x);
            L.Add(P3(lidPts.OrderByDescending(p => p.y).First()) + new Vector3(0, 0.8f, -2f), $"lid margin {F(a.marginThick)} mm thick (round {F(a.marginRound)}), section depth {F(zmax - zmin)} mm", new Color(.69f, .23f, .18f));
        }
        var clear = camRays.Where(c => c.clear).ToList(); var blocked = camRays.Where(c => !c.clear).OrderBy(c => c.pI.y).ToList();
        if (clear.Count > 0 && blocked.Count > 0)
        {
            float ycov = 0.5f * (clear.Max(c => c.pI.y) + blocked[0].pI.y);
            Line(dimGo.transform, red, 0.03f, new Vector3(x0 + 0.05f, ycov, -irisZ - 0.6f), new Vector3(x0 + 0.05f, ycov, -irisZ + 0.6f));
            L.Add(new Vector3(x0, ycov - 0.25f, -irisZ + 0.8f), $"camera sees iris up to y = {F(ycov)} mm (lid covers {F(hw - ycov)} mm of the iris top)", cRed);
            var b0 = blocked[0]; var wF = eye.TransformPoint(b0.far); var wA = eye.TransformPoint(b0.pA);
            int mask = (1 << ForwardIris.LayerHead) | (1 << ForwardIris.LayerLash) | (1 << ForwardIris.LayerShell);
            if (Physics.Raycast(wF, (wA - wF).normalized, out var hit, (wA - wF).magnitude, mask))
            {
                var h = eye.InverseTransformPoint(hit.point); float los = (h - b0.pA).magnitude + (b0.pA - b0.pI).magnitude;
                Line(dimGo.transform, mag, 0.04f, h, b0.pA, b0.pI); L.Add(h + new Vector3(0, -0.9f, -1.5f), $"along the camera ray: lid -> iris {F(los)} mm", cMag);
            }
        }
        if (!float.IsNaN(yLit))
        {
            Line(dimGo.transform, orange, 0.03f, new Vector3(x0 + 0.05f, yLit, -irisZ - 0.6f), new Vector3(x0 + 0.05f, yLit, -irisZ + 0.6f));
            L.Add(new Vector3(x0, yLit - 0.5f, -irisZ + 0.8f), $"LED light reaches iris up to y = {F(yLit)} mm", cOr);
        }
        else L.Add(new Vector3(x0, 2.6f, -irisZ + 0.8f), "LED light: no sampled photon reaches the upper iris in this plane", cOr);
        Line(dimGo.transform, blk, 0.03f, new Vector3(x0 + 0.05f, -1.2f, -apex), new Vector3(x0 + 0.05f, -1.2f, -irisZ)); L.Add(new Vector3(x0, -1.5f, -apex + 0.3f), $"ACD apex -> iris {F(apex - irisZ)} mm", Color.black);
        L.Add(new Vector3(x0, -2.3f, FrontZ(Mathf.Abs(x0)) - 0.5f), $"cornea {F(th)} mm thick (apex); Pentacam pop. front R {F(R)} Q {F(Q)}, back R {F(R2)} Q {F(Q2)}", new Color(.12f, .38f, .55f));
        L.Add(new Vector3(x0, 9.5f, -16f), $"{(State == "ML" ? "ML f324" : "BN f531")} - sagittal section at x = {F(x0)} mm ({(Mathf.Abs(Offset) < 1e-3f ? "pupil centre" : F(Offset) + " mm from the pupil centre, - = nasal")})" +
            $"\nhead x0.935, fitted lid, margin {F(a.marginThick)}/{F(a.marginRound)}, no meniscus, LEDs d {a.dNasal} aim {a.aimUpMm}{(scan != null ? "; SCANNED anterior segment " + System.IO.Path.GetFileName(scan.source) + " (dimension labels use the analytic eye)" : "")}; globe fix moved {st.GlobeFixMoved} lid vertices", Color.white);
        Info = $"{State}: plane x = {F(x0)} mm; {camRays.Count} camera rays, {found} LED photons ({(float.IsNaN(yLit) ? "none lit" : "lit up to y " + F(yLit))}); globe fix moved {st.GlobeFixMoved} vertices";
        Debug.Log("Section view: " + Info);
        EditorSceneManager.MarkSceneDirty(root.scene);
        SceneView.RepaintAll();
    }

    // ---- geometry helpers ----
    enum Cap { Auto, Ribbon, Inward }
    static readonly Dictionary<Color, Material> unlitCache = new Dictionary<Color, Material>();
    static Material Unlit(Color c, bool transparent = false)
    {
        if (unlitCache.TryGetValue(c, out var m) && m != null) return m;
        m = new Material(Shader.Find("HDRP/Unlit")) { name = "Section_" + ColorUtility.ToHtmlStringRGBA(c) };
        m.SetColor("_UnlitColor", c); m.SetFloat("_DoubleSidedEnable", 1f); m.SetFloat("_CullMode", 0f);
        if (transparent) HDMaterial.SetSurfaceType(m, true);
        HDMaterial.ValidateMaterial(m); unlitCache[c] = m; return m;
    }
    static Material Mat(Material src)
    {
        if (src == null) return Unlit(Color.gray);
        var m = new Material(src) { name = src.name + "_section" }; m.SetFloat("_DoubleSidedEnable", 1f); m.SetFloat("_CullMode", 0f); HDMaterial.ValidateMaterial(m); return m;
    }
    static GameObject AddMesh(GameObject root, string name, Mesh mesh, Material m)
    {
        var go = new GameObject(name); go.transform.SetParent(root.transform, false);
        go.AddComponent<MeshFilter>().sharedMesh = mesh; var r = go.AddComponent<MeshRenderer>(); r.sharedMaterial = m; r.shadowCastingMode = ShadowCastingMode.Off; return go;
    }
    // a polyline as a thin mesh tube (two crossed ribbons per segment): visible from every orbit angle, in every pipeline
    static void Line(Transform parent, Material m, float w, params Vector3[] pts)
    {
        var V = new List<Vector3>(); var T = new List<int>();
        for (int i = 0; i + 1 < pts.Length; i++)
        {
            var a = pts[i]; var b = pts[i + 1]; var d = b - a; if (d.sqrMagnitude < 1e-12f) continue; d.Normalize();
            var u = Vector3.Cross(d, Mathf.Abs(d.x) < 0.9f ? Vector3.right : Vector3.up).normalized * (w / 2); var v = Vector3.Cross(d, u).normalized * (w / 2);
            foreach (var o in new[] { u, v }) { int k = V.Count; V.AddRange(new[] { a - o, a + o, b - o, b + o }); T.AddRange(new[] { k, k + 2, k + 1, k + 1, k + 2, k + 3 }); }
        }
        var mesh = new Mesh(); mesh.SetVertices(V); mesh.SetTriangles(T, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
        var go = AddMesh(parent.gameObject, "line", mesh, m);
    }
    // cut a mesh (any transform) at x = x0 in the Eye frame, keep x <= x0; the cut polylines -> caps
    static void CutMesh(GameObject root, string name, Mesh src, Transform tr, Transform eye, float x0, Material surfMat, Material capMat, Cap mode, float ribbonW, Dictionary<string, List<(Vector2, Vector2)>> segAll)
    {
        if (src == null) return;
        var V = src.vertices.Select(v => eye.InverseTransformPoint(tr.TransformPoint(v))).ToArray();
        var Nn = src.normals; var N = Nn != null && Nn.Length == V.Length ? Nn.Select(n => eye.InverseTransformDirection(tr.TransformDirection(n)).normalized).ToArray() : null;
        var U = src.uv; bool hasUv = U != null && U.Length == V.Length;
        var oV = new List<Vector3>(); var oN = new List<Vector3>(); var oU = new List<Vector2>(); var oT = new List<int>(); var map = new Dictionary<int, int>();
        var segs = new List<(Vector2, Vector2)>();
        int Keep(int i) { if (map.TryGetValue(i, out int k)) return k; k = oV.Count; oV.Add(V[i]); oN.Add(N != null ? N[i] : Vector3.zero); oU.Add(hasUv ? U[i] : Vector2.zero); map[i] = k; return k; }
        int NewV(int i, int j, float t) { int k = oV.Count; oV.Add(Vector3.Lerp(V[i], V[j], t)); oN.Add(N != null ? Vector3.Lerp(N[i], N[j], t).normalized : Vector3.zero); oU.Add(hasUv ? Vector2.Lerp(U[i], U[j], t) : Vector2.zero); return k; }
        for (int s = 0; s < src.subMeshCount; s++)
        {
            var T = src.GetTriangles(s);
            for (int t = 0; t < T.Length; t += 3)
            {
                int[] id = { T[t], T[t + 1], T[t + 2] }; float[] d = { V[id[0]].x - x0, V[id[1]].x - x0, V[id[2]].x - x0 };
                if (d[0] <= 0 && d[1] <= 0 && d[2] <= 0) { oT.Add(Keep(id[0])); oT.Add(Keep(id[1])); oT.Add(Keep(id[2])); continue; }
                if (d[0] > 0 && d[1] > 0 && d[2] > 0) continue;
                var poly = new List<int>(); var cut = new List<Vector3>();
                for (int k = 0; k < 3; k++)
                {
                    int i = id[k], j = id[(k + 1) % 3]; float di = d[k], dj = d[(k + 1) % 3];
                    if (di <= 0) poly.Add(Keep(i));
                    if ((di <= 0) != (dj <= 0)) { float tt = di / (di - dj); int nv = NewV(i, j, tt); poly.Add(nv); cut.Add(oV[nv]); }
                }
                for (int k = 1; k + 1 < poly.Count; k++) { oT.Add(poly[0]); oT.Add(poly[k]); oT.Add(poly[k + 1]); }
                if (cut.Count == 2) segs.Add((new Vector2(cut[0].z, cut[0].y), new Vector2(cut[1].z, cut[1].y)));
            }
        }
        if (oT.Count == 0) return;
        var mesh = new Mesh { indexFormat = IndexFormat.UInt32, name = name + "_cut" }; mesh.SetVertices(oV); mesh.SetTriangles(oT, 0);
        if (hasUv) mesh.SetUVs(0, oU);
        if (N != null) mesh.SetNormals(oN); else mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        AddMesh(root, name, mesh, surfMat);
        if (!segAll.ContainsKey(name)) segAll[name] = new List<(Vector2, Vector2)>();
        segAll[name].AddRange(segs);
        // caps: closed loops filled (ear clipping), open polylines / failures as ribbons in the plane
        var loops = Chain(segs, out var open);
        var capPolys = new List<List<Vector2>>(); var ribbons = new List<(List<Vector2>, bool)>();
        if (mode == Cap.Auto) { foreach (var l in loops) { if (l.Count >= 3 && l.Count < 4000) capPolys.Add(l); else ribbons.Add((l, true)); } }
        else foreach (var l in loops) ribbons.Add((l, true));
        foreach (var o in open) ribbons.Add((o, false));
        var capMesh = CapMesh(x0, capPolys, out var failed);
        foreach (var f in failed) ribbons.Add((f, true));
        var rib = Ribbons(x0, ribbons, ribbonW, mode == Cap.Inward);
        AddMesh(root, name + "_cap", Merge(capMesh, rib), capMat);
    }

    // segments -> closed loops + open polylines (endpoints matched to 1e-3 mm)
    static List<List<Vector2>> Chain(List<(Vector2, Vector2)> segs, out List<List<Vector2>> open)
    {
        open = new List<List<Vector2>>(); var loops = new List<List<Vector2>>();
        (long, long) K(Vector2 p) => ((long)Mathf.Round(p.x * 1000), (long)Mathf.Round(p.y * 1000));
        var adj = new Dictionary<(long, long), List<int>>(); var pt = new Dictionary<(long, long), Vector2>();
        for (int i = 0; i < segs.Count; i++)
            foreach (var p in new[] { segs[i].Item1, segs[i].Item2 }) { var k = K(p); if (!adj.TryGetValue(k, out var l)) adj[k] = l = new List<int>(); l.Add(i); pt[k] = p; }
        var used = new bool[segs.Count];
        List<Vector2> Walk(int s0, (long, long) start)
        {
            var line = new List<Vector2> { pt[start] }; var cur = start; int s = s0;
            while (s >= 0 && !used[s])
            {
                used[s] = true; var a = K(segs[s].Item1); var b = K(segs[s].Item2); var nxt = a.Equals(cur) ? b : a;
                line.Add(pt[nxt]); cur = nxt; s = -1;
                foreach (var j in adj[cur]) if (!used[j]) { s = j; break; }
            }
            return line;
        }
        foreach (var kv in adj.ToList()) if (kv.Value.Count == 1 && !used[kv.Value[0]]) open.Add(Walk(kv.Value[0], kv.Key));
        for (int i = 0; i < segs.Count; i++)
            if (!used[i])
            {
                var l = Walk(i, K(segs[i].Item1));
                if (l.Count > 3 && (l[0] - l[l.Count - 1]).sqrMagnitude < 1e-5f) { l.RemoveAt(l.Count - 1); loops.Add(l); } else open.Add(l);
            }
        return loops;
    }
    static Mesh CapMesh(float x0, List<List<Vector2>> polys) => CapMesh(x0, polys, out _);
    static Mesh CapMesh(float x0, List<List<Vector2>> polys, out List<List<Vector2>> failed)
    {
        failed = new List<List<Vector2>>(); var V = new List<Vector3>(); var T = new List<int>();
        foreach (var p in polys)
        {
            var tri = EarClip(p); if (tri == null) { failed.Add(p); continue; }
            int b = V.Count; V.AddRange(p.Select(q => new Vector3(x0, q.y, q.x))); T.AddRange(tri.Select(i => i + b));
        }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds(); return m;
    }
    static List<int> EarClip(List<Vector2> P)
    {
        int n = P.Count; if (n < 3) return null;
        float area = 0; for (int i = 0; i < n; i++) { var a = P[i]; var b = P[(i + 1) % n]; area += a.x * b.y - b.x * a.y; }
        var idx = Enumerable.Range(0, n).ToList(); if (area < 0) idx.Reverse();
        var T = new List<int>(); int guard = 0;
        float Cross(Vector2 a, Vector2 b, Vector2 c) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        while (idx.Count > 3 && guard++ < 20 * n)
        {
            bool cut = false;
            for (int i = 0; i < idx.Count; i++)
            {
                int ia = idx[(i + idx.Count - 1) % idx.Count], ib = idx[i], ic = idx[(i + 1) % idx.Count];
                var a = P[ia]; var b = P[ib]; var c = P[ic];
                float cr = Cross(a, b, c);
                if (Mathf.Abs(cr) < 1e-10f) { idx.RemoveAt(i); cut = true; break; }   // degenerate
                if (cr < 0) continue;                                                // reflex
                bool inside = false;
                foreach (int j in idx) { if (j == ia || j == ib || j == ic) continue; var q = P[j]; if (Cross(a, b, q) > 0 && Cross(b, c, q) > 0 && Cross(c, a, q) > 0) { inside = true; break; } }
                if (inside) continue;
                T.Add(ia); T.Add(ib); T.Add(ic); idx.RemoveAt(i); cut = true; break;
            }
            if (!cut) return null;
        }
        if (idx.Count == 3) { T.Add(idx[0]); T.Add(idx[1]); T.Add(idx[2]); }
        return T;
    }
    static Mesh Ribbons(float x0, List<(List<Vector2> pts, bool closed)> lines, float w, bool inward)
    {
        var V = new List<Vector3>(); var T = new List<int>();
        foreach (var (pts, closed) in lines)
        {
            int n = pts.Count; if (n < 2) continue; int b = V.Count;
            for (int i = 0; i < n; i++)
            {
                var p = pts[i]; Vector2 q0, q1;
                if (inward) { q0 = p; q1 = p * Mathf.Max(0, 1 - w / Mathf.Max(1e-3f, p.magnitude)); }
                else
                {
                    var t = pts[Mathf.Min(n - 1, i + 1)] - pts[Mathf.Max(0, i - 1)]; if (t.sqrMagnitude < 1e-12f) t = Vector2.right; t.Normalize();
                    var nn = new Vector2(-t.y, t.x); q0 = p - nn * w / 2; q1 = p + nn * w / 2;
                }
                V.Add(new Vector3(x0, q0.y, q0.x)); V.Add(new Vector3(x0, q1.y, q1.x));
            }
            int segN = closed ? n : n - 1;
            for (int i = 0; i < segN; i++) { int a = b + 2 * i, c = b + 2 * ((i + 1) % n); T.AddRange(new[] { a, c, a + 1, a + 1, c, c + 1 }); }
        }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds(); return m;
    }
    static Mesh Merge(Mesh a, Mesh b)
    {
        var m = new Mesh { indexFormat = IndexFormat.UInt32 };
        var ci = new List<CombineInstance>();
        if (a.vertexCount > 0) ci.Add(new CombineInstance { mesh = a, transform = Matrix4x4.identity });
        if (b.vertexCount > 0) ci.Add(new CombineInstance { mesh = b, transform = Matrix4x4.identity });
        if (ci.Count > 0) m.CombineMeshes(ci.ToArray(), true, true);
        return m;
    }
    // surface of revolution about the optical (z) axis, r in [rMin, rMax], cut at x0 (keep x <= x0)
    static Mesh Revolve(float x0, float rMin, float rMax, Func<float, float> z)
    {
        int nr = 60, na = 180; var V = new List<Vector3>(); var T = new List<int>();
        for (int i = 0; i <= nr; i++) for (int j = 0; j <= na; j++) { float r = Mathf.Lerp(rMin, rMax, i / (float)nr), an = j * 2 * Mathf.PI / na; V.Add(new Vector3(r * Mathf.Cos(an), r * Mathf.Sin(an), z(r))); }
        for (int i = 0; i < nr; i++)
            for (int j = 0; j < na; j++)
            {
                int a = i * (na + 1) + j, b = a + 1, c = a + na + 1, d = c + 1;
                if (V[a].x <= x0 && V[b].x <= x0 && V[c].x <= x0 && V[d].x <= x0) T.AddRange(new[] { a, c, b, b, c, d });
            }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds(); return m;
    }
    // planar annulus on z = zPlane between the circles (centre c, rIn) and (0, rOut); uv = the forward-trace iris mapping
    static Mesh Annulus(ForwardIris.Eye e, float x0, Vector2 c, float rIn, float rOut, float zPlane)
    {
        int nr = 40, na = 240; var V = new List<Vector3>(); var U = new List<Vector2>(); var T = new List<int>();
        for (int i = 0; i <= nr; i++)
            for (int j = 0; j <= na; j++)
            {
                float an = j * 2 * Mathf.PI / na, f = i / (float)nr; var dir = new Vector2(Mathf.Cos(an), Mathf.Sin(an));
                var p = Vector2.Lerp(c + dir * rIn, dir * rOut, f);
                V.Add(new Vector3(p.x, p.y, zPlane)); U.Add(ForwardIris.Uv(e, new Vector3(p.x, p.y, -e.irisZ)));
            }
        for (int i = 0; i < nr; i++)
            for (int j = 0; j < na; j++)
            {
                int a = i * (na + 1) + j, b = a + 1, cc = a + na + 1, d = cc + 1;
                if (V[a].x <= x0 && V[b].x <= x0 && V[cc].x <= x0 && V[d].x <= x0) T.AddRange(new[] { a, cc, b, b, cc, d });
            }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V); m.SetUVs(0, U); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds(); return m;
    }

    // batch check: build BN at the pupil centre and 2 mm nasal, write a Scene-camera snapshot of each
    public static void BatchCheck()
    {
        foreach (var s in new[] { "BN", "ML" })
            foreach (var off in new[] { 0f, -2f })
            {
                State = s; Offset = off; prepared = prepared == s ? s : null; Build();
                var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var l = UnityEngine.Object.FindFirstObjectByType<SectionLabels>();
                var go = new GameObject("SnapCam"); var cam = go.AddComponent<Camera>(); go.AddComponent<HDAdditionalCameraData>();
                cam.transform.position = st.eye.TransformPoint(new Vector3(l.planeX + 30f, 2.5f, -13f));
                cam.transform.rotation = Quaternion.LookRotation(st.eye.TransformDirection(Vector3.left), st.eye.TransformDirection(Vector3.up));
                cam.fieldOfView = 26; cam.nearClipPlane = 1f; cam.farClipPlane = 500f; cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = Color.white;
                var hd = go.GetComponent<HDAdditionalCameraData>(); hd.clearColorMode = HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = Color.white;
                var rt = new RenderTexture(1400, 1000, 24, RenderTextureFormat.ARGB32); cam.targetTexture = rt;
                for (int i = 0; i < 3; i++) cam.Render();
                RenderTexture.active = rt; var tex = new Texture2D(1400, 1000, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, 1400, 1000), 0, 0); tex.Apply(); RenderTexture.active = null;
                System.IO.Directory.CreateDirectory("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor");
                System.IO.File.WriteAllBytes($"D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor/section_{s}_{(off == 0 ? "pupil" : "nasal2")}.png", tex.EncodeToPNG());
                System.IO.File.WriteAllText($"D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor/section_{s}_{(off == 0 ? "pupil" : "nasal2")}_labels.txt",
                    string.Join("\n", l.text.Select((t, i) => $"{l.pos[i].x:F2},{l.pos[i].y:F2},{l.pos[i].z:F2}\t{t}")) + "\n" + Info);
                cam.targetTexture = null; rt.Release(); UnityEngine.Object.DestroyImmediate(go);
            }
        Off();
    }
}

// labels of every SectionView, drawn in the Scene view
[InitializeOnLoad]
public static class SectionLabelsDrawer
{
    static SectionLabelsDrawer() { SceneView.duringSceneGui += Draw; }
    static GUIStyle style, boxed;
    static void Draw(SceneView sv)
    {
        var all = UnityEngine.Object.FindObjectsByType<SectionLabels>(FindObjectsSortMode.None); if (all.Length == 0) return;
        if (style == null) { style = new GUIStyle(EditorStyles.boldLabel) { fontSize = 12 }; boxed = new GUIStyle(style); boxed.normal.background = Texture2D.grayTexture; }
        foreach (var l in all)
            for (int i = 0; i < l.pos.Count; i++)
            {
                var c = i < l.color.Count ? l.color[i] : Color.white; var s = c == Color.white || c == Color.black ? boxed : style;
                s.normal.textColor = c == Color.black ? Color.white : c;
                Handles.Label(l.transform.TransformPoint(l.pos[i]), l.text[i], s);
            }
    }
}

// job "section_view" (render server): builds the BN/ML sections at the pupil centre and 2 mm nasal and writes snapshots
public class SectionViewJob : IIrisJob
{
    public string Kind => "section_view";
    public System.Collections.IEnumerator Run(JobContext ctx)
    {
        SectionView.BatchCheck();
        ctx.Result("{\"dir\":\"D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/cross_section/editor\"}");
        yield break;
    }
}
