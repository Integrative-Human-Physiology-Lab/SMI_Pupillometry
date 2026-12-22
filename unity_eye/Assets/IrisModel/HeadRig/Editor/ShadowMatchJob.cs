// ShadowMatchJob.cs -- render-server job "shadow_match": the LID + LASH shadow of SMI_Head_Rig vs BN_070622 L f531.
// Opens SMI_Head_Rig.unity (not saved back), then, in the rig frame (mm, eye centre at the origin, gaze -z,
// x = subject's LEFT, VirtualCam unflipped; the SMI picture is VirtualCam flipped left-right):
//  1. framing: VirtualCam at eye height 73 mm in front; FOV and aim fitted so the limbus (iris radius, iris plane)
//     projects to R 392 px and the pupil centre to picture (566, 506) in a 1451 x 1080 frame;
//  2. eye: geometric (SpikeBuilder: opaque sclera, refracting cornea IOR 1.376, iris disc) + a pupil disc;
//  3. lid: eye_blink_2 (or upr_lid_up_1) weight bisected so the lid's occluding edge crosses the pupil-centre column
//     at picture y = 225 (physics raycast against the baked head mesh);
//  4. lashes: upper lash cards rotated down/forward about their roots, lengthened, duplicated with jitter; NIR albedo,
//     semi-transparent (thin hair transmits NIR);
//  5. LEDs: emissive spheres (r 1 mm) on the rays that reflect the camera rays through BN's two glint pixels off the
//     cornea sphere (centre (0,0,-6) mm, R 7.85 mm), at distance d along each ray;
//  6. path tracing in short slices (per-frame 1 spp, chunks with different seeds); variants full / nolash / nolid.
// Outputs <outDir>/<tag>_<variant>.f32 (linear luminance, Unity order), <tag>_depth.f32 (ray distance, m), <tag>_geom.json.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public class ShadowMatchJob : IIrisJob
{
    [Serializable] public class In
    {
        public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/shadow_match";
        public string tag = "sm";
        public int width = 960, height = 715, spp = 1024, chunk = 32;   // 960x715: above the 720x480 SD sensor, light on the shared GPU
        public float dNasal = 20f, dTemporal = 20f, ledR = 1f;      // mm
        public float cdNasal = 45f, cdTemporal = 150f;              // LED intensity, candela (nasal ~0.3x: BN glint fit)
        public float cupAlbedo = 0.08f;                             // foam eye cup NIR reflectance (bounce light)
        public string ledSource = "rig";                            // "rig": the committed rig's rim LEDs (LedBuilder, glint-checked); "glints": my sphere solve
        public Vector2 aimNasal = new Vector2(0, -999f), aimTemporal = new Vector2(0, -999f);   // per-LED beam aim point (Eye-frame x, y mm on the apex plane); y -999 = aimUpMm
        public float beamSkirtFrac = 0f, beamSkirtHalfDeg = 60f, tubeDepth = 0f, tubeRadius = 2f;   // two-component beam + LED recess (ForwardIris.BeamProfile / TubeFraction; raster: spot cookie)
        public float beamHalfDeg = 25f;                             // 3 mm IR LED, half-power half-angle (dome lens), aimed at the corneal apex
        public float gazeNasalDeg = 1.5f;                           // Brock-string fixation at 1-2 m: left eye ~1-2 deg nasal (convergence)
        public float lidTargetY = 0f;                               // picture y at the pupil-centre column; 0: from the target JSON; < 0: Gawain's neutral lid
        public float limbusR = 0f, limbusX = 0f, limbusY = 0f;        // overrides (hand measurement checked against the image)
        public Vector2 framingOffset = new Vector2(-21f, 3f);   // picture px: the geometric iris-plane centre is framed here relative to the VISIBLE limbus centre (refraction + oblique view put the rendered eye +21 px right / 3 px up of the plain projection; measured on BN f531, ML f324, DB f530 pupil overlays 2026-12-21: +19.4/+22.8/+20.8, -0.3/-4.9/-3.3)
        public string scanEye = DefaultScanEye, scanFrame = "apex"; public bool scanFlipX = true;   // ONE real eye (Meta OCT scan): its cornea front/back meshes (right eye -> flipX)
        public string irisMorph = DefaultMorphRaw; public float morphPupilR = -1f, morphRefR = -1f;   // morphing OCT iris (IrisMorph): model .irm; pupil radius / texture reference radius (mm; < 0 = this frame's pupil)   // imported anterior segment (ScanEye.cs); "" = analytic Le Grand + flat iris
        public string lidSquintGrid = "0,15,30,45,60";
        public string headScaleXGrid = "1";                           // fissure shape: horizontal head scale about the eye centre, tried with every squint value (lid_line fit)
        // one-bounce indirect light on the iris (ForwardIris.Indirect): skin/lid/cup surfaces lit by the LEDs and the
        // sclera glowing from inside (diffuse transmission scleraTrans, Vogel 1991 ~0.45 at 950 nm), lid occlusion included
        public bool indirectOn = false; public float indirectGain = 1f, scleraTrans = 0.45f; public int indirectGrid = 64, indirectSpp = 64;                // eye_squint_3 weights tried when the target has a lid_line
        public float acdMm = 3.3f;                                  // anterior chamber depth: iris/pupil plane behind the corneal apex
        public float emitterRadiance = 30f;                         // path tracing: LEDs are emissive spheres (refracted light needs BSDF-sampled paths)
        public float lashTiltDeg = 20f, lashLength = 1.0f, lashJitterDeg = 8f, lashAlpha = 0.6f, lashGray = 0.1f;
        public int lashDup = 1;
        public float irisAlbedo = 0.4f, scleraAlbedo = 0.45f,   /* sclera: Vogel 1991 diffuse R > 40 % at 804-1064 nm (was 0.65: saturated) */ skinAlbedo = 0.55f, pupilAlbedo = 0.015f;   /* fundus return relative to the mean iris irradiance (BN f531: (pupil 13 - black 3)/(iris 83 - 3) x iris albedo 0.12) */   // NIR ~940 nm (params_derivation.md)
        public float skinSssMm = 2.0f;
        public float limbusMm = DefaultLimbusMm, scleraLimbusDepth = DefaultLimbusDepth; public bool analyticSclera = true;   // limbus of THAT eye (sclera inner edge in the scan); sclera meets the scan cornea at its depth   // fine sclera shell meeting the corneal edge (replaces the low-poly sample mesh)   // anatomical limbus radius (population HVID 11.7 mm); <= 0 = the sample eye mesh's 5.24
        public float corneaQ = -0.23f, corneaRmm = 7.89f, corneaBackR = 6.18f, corneaBackQ = -0.31f, cctMm = 0.55f;   // ANATOMICAL default (2026-12-21): Pentacam population cornea front R 7.89 Q -0.23, back R 6.18 Q -0.31, CCT 0.55 (was Le Grand 7.8/-0.25, back sphere 6.5)
        public float tearIor = 1.327f;                              // tear film / meniscus
        public string lashMode = "strands";                         // "cards" (Gawain's, edited) or "strands" (RIT-Eyes-like hair)
        // lash shape (2026-12-21, measured: 90-160 upper lashes in 5-6 rows, 7-8 mm, longest centrally, curling UP):
        // "curlup" = each strand leaves the lash line pointing forward, lashTakeoffDeg below horizontal, and bends on a
        // circular arc to lashTipDeg above horizontal at the tip; "droop" = the old drooping strands (lashDroopDeg, lashCurl)
        public int lashSeed = 0;   // strand randomisation (jittered renders for the lash matcher)
        public string lashShape = "curlup"; public float lashTakeoffDeg = 15f, lashTipDeg = 35f, lashRowDepth = 0.8f, lashCentralBoost = 0.3f; public int lashRows = 5;
        // lash direction along the lid (2026-12-21, BN f531: nasal lashes hang down across the fissure, measured lash-line
        // orientation -70 deg in the image vs +15..+30 centrally): towards the nasal end the take-off/tip angles and an
        // extra nasal yaw blend in (smoothstep over the nasal part of the lid, |xn| from lashNasalFrom to 1)
        public float lashNasalTakeoffDeg = 15f, lashNasalTipDeg = 35f, lashNasalYawDeg = 0f, lashNasalFrom = 0.2f;
        public int lashStrands = 130; public float lashStrandLen = 9f, lashStrandWidth = 0.09f, lashDroopDeg = 30f, lashCurl = 0.25f;                              // NIR mean free path in skin, mm (random-walk SSS in the path tracer)
        public float pupilFrac = 0.57f;                             // physical pupil / iris radius (cornea magnifies ~1.13x)
        public string variants = "full,nolash,nolid,flat,occluder";
        public bool depth = true;
        public int ptBounces = 3;
        public int fwPhotons = 1500000, fwGrid = 256; public float lashTransmission = 0.4f;   // forward iris light trace
        public string irisTexture = "";                              // per-subject IR iris (Assets/ThirdParty/Reference/iris_<subj>.png)
        public float aimUpMm = 0f;                                   // LED beam axis aimed this far above the corneal apex
        public float gazeDownDeg = 0f;                               // per-frame gaze (holdout f924: looking down)
        public bool marginOn = false;                                // upper lid margin block + tear meniscus (LidMargin)
        public float marginThick = 1.75f, marginRound = 0.3f, menH = 0.25f, menR = 0.32f;
        public bool menOn = false; public float marginTilt = 0f;   // meniscus default OFF (fails the 2D brightness-map test, 2026-12-21)
        public float marginAlbedo = -1f, marginSmooth = 0.5f;
        public bool roomOn = true;
        public bool hideTearline = true; public bool hideCaruncle = true;   // Gawain lacrima/caruncle mesh = the flat low-poly wedge at the nasal canthus: hidden by default (2026-12-21 test: smooth canthus without it)   // Gawain's "Eye_left_blur" tearline strip is a real-time blur trick (flat planes over the corners), not anatomy: hidden (showed as a flat triangle + dark wedge at the nasal canthus)
        public bool lashInTrace = true, lashInCamera = true;
        public float limbusSoftMm = 0.5f, limbusSoftCentreMm = 0.3f;   // iris -> sclera albedo blend: centre outside the limbus radius, half-width (BN f531: flat iris level to +0.2 mm, sclera reached by +0.8 mm)
                                    // soft limbus half-width (real limbus: ~0.5-1 mm transition)          // separate the two lash effects: shadowing LED light (forward trace) / occluding the camera (raster + camera rays)                                   // the room (RoomBuilder): shaded incandescent lamp in the corner left of the door, ON by default (Valentin 2026-12-21)       // lid-margin face material: < 0 = the skin material; else a wet, darker margin (NIR albedo, smoothness)                                    // tear meniscus (Valentin 2026-12-21: dropped -> false)
        public bool glints = true;                                   // analytic LED glints (cornea + meniscus) on every raster frame
        // in-process sweep (ray-traced quick pass, metrics in C#): LED distance along the glint rays x variants; then stop
        public bool sweep = false;
        public bool rebuild = false;                                // rebuild SMI_Head_Rig with the current rig code first
        public bool clampToCup = true;                              // false: LEDs exactly at dNasal/dTemporal along the glint rays
        public string renderer = "pathtracer";                      // or "raster" (ray-traced shadows, no GI; robust on the shared GPU)
        public int rasterAccum = 64;
        public string sweepDistances = "10,14,18,22,26,30";
        public string sweepVariants = "full,nolash,nolid,flat";
        public int sweepAccum = 16;
        public string ambientGrid = "0,0.1,0.2,0.35,0.5,0.75,1";      // ambient share of the iris-below level, fitted per row in C#
        public float irisDiscScale = 1.15f;                          // iris disc extends under the limbus (sclera-grey outside): no dark ring at the cornea edge
        public string targetPng = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/target_BN_f531_picture.png";
        public string targetJson = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/target_BN_f531.json";
        public string liveDir = "";                                 // live.png + live_log.txt after each sweep variant
    }
    [Serializable] class Out { public string tag; public float fovDeg, lidWeight, lidY, lidSquint, lidLineErr, headScaleX = 1f; public string lidShape, lidLineResid; public Vector3 ledNasal, ledTemporal; public float dNasal, dTemporal, dMaxNasal, dMaxTemporal; public int lashCards, lashCardsAfter; public float seconds; public string files; }

    public string Kind => "shadow_match";
    const int GogglesLayer = 8;
    // target geometry (picture coordinates, mirrored like the SMI video, y down), set from the target JSON in Run()
    static float W0 = 1451f, H0 = 1080f, PupilR = 251.8f, LimbusR = 392f, LidYc = 225f;
    // ANATOMICAL default eye: the Meta OCT morphing iris (population mean; front + back surfaces, real depth/bowing) at each
    // frame's measured pupil radius, in the light trace and camera rays (ScanEye iris), with the Pentacam cornea. "" = old flat disc.
    static float IrisRosL = 0.22f;   // limbus radius in the eye mesh's object space (ForwardIris uv mapping)
    // DEFAULT EYE (2026-12-22, Valentin: "why give me an average"): ONE real scan, 080187a6d4be_014 (pupil r 3.27 ~ BN 3.29;
    // full annulus coverage): cornea front/back meshes + static raw iris from the same scan (scan_eye_build.py). Population /
    // per-person IrisMorph models stay available (irisMorph = models/population_mean.irm, scanEye = "") for dynamics.
    public const string DefaultScanEye = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scan_eye/meta/080187a6d4be_014/cornea.obj";
    public const float DefaultLimbusMm = 6.12f, DefaultLimbusDepth = 2.69f;
    public const string DefaultMorphRaw = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models/raw_080187a6d4be_014.irm";
    public const string DefaultMorph = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models/population_mean.irm";
    static Vector2 PupilPic = new Vector2(566.04f, 505.91f), LimbusPic = new Vector2(566.04f, 505.91f);
    static List<Vector2> LidLine = new List<Vector2>();   // target "lid_line": centre of the dark margin line per column (picture px)
    static Vector2[] GlintPic = { new Vector2(772.54f, 520.01f), new Vector2(293.37f, 549.02f) };   // nasal, temporal
    [Serializable] class TJ { public float[] picture_px, pupil_centre_px; public float pupil_radius_px, limbus_radius_px, upper_lid_y_at_pupil_centre_px; public TJLimbus limbus; public TJGlint[] glints; }
    [Serializable] class TJLimbus { public float x, y, y_assumed, R; }
    [Serializable] class TJGlint { public float x, y, diam_px; }
    static void LoadTarget(In a)
    {
        var t = JsonUtility.FromJson<TJ>(File.ReadAllText(a.targetJson));
        if (t.picture_px != null && t.picture_px.Length == 2) { W0 = t.picture_px[0]; H0 = t.picture_px[1]; }
        PupilPic = new Vector2(t.pupil_centre_px[0], t.pupil_centre_px[1]); PupilR = t.pupil_radius_px;
        LimbusR = t.limbus_radius_px > 0 ? t.limbus_radius_px : (t.limbus != null ? t.limbus.R : 392f);
        LimbusPic = PupilPic;
        if (a.limbusR > 0) LimbusR = a.limbusR;
        if (a.limbusX > 0) LimbusPic = new Vector2(a.limbusX, a.limbusY);
        LidYc = a.lidTargetY != 0 ? a.lidTargetY : t.upper_lid_y_at_pupil_centre_px;
        var g2 = t.glints.Take(2).OrderByDescending(g => g.x).ToArray();          // mirrored left eye: nasal = image right
        GlintPic = new[] { new Vector2(g2[0].x, g2[0].y), new Vector2(g2[1].x, g2[1].y) };
        LidLine = new List<Vector2>();
        var txt = File.ReadAllText(a.targetJson); int k0 = txt.IndexOf("\"lid_line\"");
        if (k0 >= 0)
        {
            int s0 = txt.IndexOf('[', k0), depth = 0, e0 = s0;
            for (; e0 < txt.Length; e0++) { if (txt[e0] == '[') depth++; else if (txt[e0] == ']' && --depth == 0) break; }
            foreach (System.Text.RegularExpressions.Match m in System.Text.RegularExpressions.Regex.Matches(txt.Substring(s0, e0 - s0 + 1), @"\[\s*([-0-9.eE]+)\s*,\s*([-0-9.eE]+)\s*\]"))
                LidLine.Add(new Vector2(float.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture), float.Parse(m.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture)));
        }
    }
    static float Rl => LimbusR;
    public static int[] BandColsFor() => new[] { -1.06f, -0.55f, 0f, 0.55f, 1.11f, 1.62f }.Select(k => Mathf.RoundToInt(Mathf.Clamp(PupilPic.x + k * Rl, 20, W0 - 21))).ToArray();
    static readonly Vector3 CorneaC = new Vector3(0, 0, -6f); const float CorneaR = 7.85f;

    // picture (mirrored, y down, 1451 x 1080) -> unmirrored Unity screen (y up) at the render size
    static Vector2 PicToScreen(Vector2 p, int w, int h) => new Vector2((W0 - 1 - p.x) * w / W0, (H0 - p.y) * h / H0);

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        LoadTarget(a);
        var o = new Out { tag = a.tag }; double t0 = JobFiles.Now();
        Directory.CreateDirectory(a.outDir);
        if (a.rebuild) HeadRigBuilder.Build();
        EditorSceneManager.OpenScene(HeadRigBuilder.ScenePath);
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>();
        st.overlayOn = false; st.dofOn = false; st.gazeX = -a.gazeNasalDeg; st.gazeY = -a.gazeDownDeg; st.Apply();   // +gazeX = toward +x = temporal (left eye)
        var root = st.transform; var cam = st.virtualCam;
        var p = new RigParams();
        var g = RigBuilder.Last;   // may be null after a domain reload: use the build info instead
        float irisZ = 11.84824f, irisR = st.irisR;
        var bi = Path.Combine(Application.dataPath, "../Logs/head_rig_build.json");
        float builtinR = 0; if (File.Exists(bi)) { var b = JsonUtility.FromJson<BuildInfo>(File.ReadAllText(bi)); if (b != null && b.irisZ > 0) irisZ = b.irisZ; if (b != null && b.irisR > 0) builtinR = b.irisR; }
        if (builtinR <= 0) builtinR = 5.237329f;   // sample eye mesh: built-in iris radius 0.22 OS = 5.237 mm
        float mmPerOS = builtinR / RigBuilder.BuiltinIrisRadiusOS;
        irisR = a.limbusMm > 0 ? a.limbusMm : builtinR; st.irisR = irisR; IrisRosL = irisR / mmPerOS;   // limbus radius: mm and eye object space

        // ---- 2. geometric eye + pupil ----
        var eyeR = st.eye.GetComponentInChildren<MeshRenderer>();
        SpikeBuilder.GeometricEye(p, eyeR, false, IrisRosL);
        var irisGeo = eyeR.transform.Find("IrisGeo");
        // ANATOMICAL sclera: the sample eye mesh is low-poly; its big facets span the limbus and poke ~1-2 mm in front of the
        // cornea edge, and its 12 mm sphere meets the limbus 0.9 mm behind the cornea edge. Replace it by a fine shell (sphere
        // about the eye centre) whose opening is exactly the corneal edge: limbus r = irisR at the cornea front's depth.
        if (a.analyticSclera)
        {
            var sclT = eyeR.transform.Find("ScleraGeo"); sclT.GetComponent<MeshFilter>().sharedMesh = AnatomicalEye.ScleraShell(sclT, st.eye, irisR, a.corneaRmm, a.corneaQ, out float Rs, string.IsNullOrEmpty(a.scanEye) ? -1f : a.scleraLimbusDepth);
            Debug.Log($"Anatomical sclera: shell R {Rs:F2} mm about the eye centre, opening r {irisR:F2} at the corneal edge");
        }
        // BN's own IR iris (make_nir_textures.py): planar UVs on a disc
        float acdIrisZ = 13.85f - a.acdMm;                                  // iris plane distance in front of the eye centre (Eye frame)
        float rSclAtIris = Mathf.Sqrt(Mathf.Max(1f, 12f * 12f - acdIrisZ * acdIrisZ)) - 0.05f;   // stay inside the 12 mm globe
        irisGeo.GetComponent<MeshFilter>().sharedMesh = UvDisc(IrisRosL, 256, Mathf.Min(a.irisDiscScale, rSclAtIris / irisR));
        var irisM = HdrpUtil.Lit(Color.white, 0.2f); irisM.SetTexture("_BaseColorMap", LoadPng(string.IsNullOrEmpty(a.irisTexture) ? Path.Combine(Application.dataPath, "ThirdParty/Reference/iris_BN_f531_NIR.png") : a.irisTexture, false));
        HDMaterial.ValidateMaterial(irisM); irisGeo.GetComponent<MeshRenderer>().sharedMaterial = irisM;
        var scl = eyeR.transform.Find("ScleraGeo"); scl.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(a.scleraAlbedo), 0.5f, 0f, true);   // double-sided: the generated shell's winding must not matter
        irisGeoT = irisGeo; irisAlbedoTex = (Texture2D)irisM.GetTexture("_BaseColorMap"); irisMatLit = irisM;
        var pup = GameObject.CreatePrimitive(PrimitiveType.Quad); UnityEngine.Object.DestroyImmediate(pup.GetComponent<Collider>());
        pup.name = "PupilGeo"; pup.transform.SetParent(eyeR.transform, false);
        pup.GetComponent<MeshFilter>().sharedMesh = irisGeo.GetComponent<MeshFilter>().sharedMesh;
        pup.transform.localPosition = irisGeo.localPosition + new Vector3(0, 0, 0.0005f); pup.transform.localScale = Vector3.one * a.pupilFrac;
        // anterior chamber: iris + pupil acdMm behind the corneal apex (Le Grand ~3.0-3.5 mm; the sample mesh's plane is at 2.0 mm)
        var irisW = st.eye.TransformPoint(new Vector3(0, 0, -acdIrisZ));
        irisGeo.position = irisW;
        // pupil decentration as measured (target pupil centre vs limbus centre), on the iris plane; picture is mirrored, y down
        float mmPerPx = irisR / LimbusR; var dPic = PupilPic - LimbusPic;
        pup.transform.position = irisW + st.eye.TransformVector(new Vector3(-dPic.x * mmPerPx, -dPic.y * mmPerPx, -0.01f));
        pup.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(a.pupilAlbedo));
        foreach (var r in new[] { irisGeo, scl, pup.transform }) if (!r.GetComponent<MeshCollider>()) r.gameObject.AddComponent<MeshCollider>();
        pupT = pup.transform; pupMatLit = pup.GetComponent<MeshRenderer>().sharedMaterial;
        // cornea: RIT-Eyes prolate conic (apex R 7.8 mm, Q -0.25) replaces the sample mesh's cornea; IOR 1.376 (tissue)
        var oldCor = eyeR.transform.Find("CorneaGeo"); var corMat = oldCor.GetComponent<MeshRenderer>().sharedMaterial; oldCor.gameObject.SetActive(false);
        var cor = new GameObject("CorneaConic"); cor.transform.SetParent(st.eye, false);
        cor.AddComponent<MeshFilter>().sharedMesh = ConicCap(a.corneaRmm, a.corneaQ, 13.85f, irisR + 0.35f, 96, 256);
        var corR = cor.AddComponent<MeshRenderer>(); corR.sharedMaterial = corMat;
        // the path tracer's shadow (NEE) rays do not refract: let them pass the cornea (camera rays still refract)
        corR.shadowCastingMode = ShadowCastingMode.Off;
        // swappable anterior segment: imported cornea / iris meshes replace the analytic ones they provide
        scanS = null; morphGo = null;
        if (!string.IsNullOrEmpty(a.scanEye))
        {
            var eUv = new ForwardIris.Eye { eye = st.eye, iris = irisGeoT, irisZ = 13.85f - a.acdMm, irisRmm = st.irisR, irisRos = IrisRosL };
            scanS = ScanEye.Build(st.eye, a.scanEye, a.scanFrame, a.scanFlipX, 13.85f, corMat, irisM, eUv);
            if (scanS != null)
            {
                if (scanS.front != null || scanS.back != null) corR.enabled = false;
                if (scanS.iris != null) irisGeo.GetComponent<MeshRenderer>().enabled = false;
            }
        }
        // morphing iris (Meta OCT model): a closed iris mesh driven by the pupil radius; its front surface is the ScanEye iris
        if (!string.IsNullOrEmpty(a.irisMorph))
        {
            var old = st.eye.Find("IrisMorph"); if (old != null) UnityEngine.Object.DestroyImmediate(old.gameObject);
            morphGo = new GameObject("IrisMorph"); morphGo.transform.SetParent(st.eye, false); morphGo.layer = ScanEye.Layer;
            var im = morphGo.AddComponent<IrisMorph>(); im.modelPath = a.irisMorph; im.flipX = true; im.irisRmm = st.irisR;
            var pcE = st.eye.InverseTransformPoint(pupT.position); im.centreOffset = new Vector2(pcE.x, pcE.y);
            float rpF = a.pupilFrac * st.irisR; im.pupilRadius = a.morphPupilR > 0 ? a.morphPupilR : rpF; im.refPupilRadius = a.morphRefR > 0 ? a.morphRefR : rpF;
            var mcM = morphGo.AddComponent<MeshCollider>(); im.Rebuild(); mcM.sharedMesh = im.colliderMesh;
            morphGo.GetComponent<MeshRenderer>().sharedMaterial = irisM; morphGo.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;
            irisGeo.GetComponent<MeshRenderer>().enabled = false;
            if (scanS == null) scanS = new ScanEye.Surfaces { root = morphGo, source = a.irisMorph };
            scanS.iris = mcM; scanS.normals[2] = im.frontNormals; scanS.tris[2] = im.frontTris; Physics.SyncTransforms();
            Debug.Log($"IrisMorph: {a.irisMorph} at pupil r {im.pupilRadius:F2} mm (texture ref {im.refPupilRadius:F2}), model range {im.rpMin:F2}-{im.rpMax:F2}");
        }
        // tear film: wet (glossy) sclera; Gawain's tearline strip along the lid margin as a clear meniscus (IOR 1.336)
        scl.GetComponent<MeshRenderer>().sharedMaterial.SetFloat("_Smoothness", 0.9f);
        foreach (var r in st.headRoot.GetComponentsInChildren<MeshRenderer>()) if (r.name == "Tearline")
        {
            var tm = new Material(Shader.Find("HDRP/Lit")); tm.SetColor("_BaseColor", new Color(1, 1, 1, 0)); tm.SetFloat("_Smoothness", 0.98f);
            HDMaterial.SetSurfaceType(tm, true); tm.SetFloat("_RefractionModel", 3f); tm.SetFloat("_Ior", a.tearIor); tm.SetFloat("_DoubleSidedEnable", 1f);
            HDMaterial.ValidateMaterial(tm); r.sharedMaterial = tm; r.shadowCastingMode = ShadowCastingMode.Off; r.enabled = !a.hideTearline;
        }
        // goggles: keep the foam eye cup (bounce light, its aperture frames the view), drop the plate and housing
        // (VirtualCam is the unfolded optical path through the hot mirror)
        var gog = root.Find("Goggles");
        var cupT = gog.Find("EyeCup");
        foreach (var r in gog.GetComponentsInChildren<Renderer>(true)) if (cupT == null || !r.transform.IsChildOf(cupT)) r.enabled = false;
        if (cupT != null) foreach (var r in cupT.GetComponentsInChildren<Renderer>(true)) r.sharedMaterial = HdrpUtil.Lit(Gray(a.cupAlbedo), 0.2f, 0f, true);
        st.virtualCam.cullingMask |= 1 << GogglesLayer;   // the cushion ring takes part in every render (it occludes LED light), sweep included

        // ---- materials (NIR, flat albedos so the profile normalisation means something) ----
        var skin = st.head.sharedMaterial = new Material(st.head.sharedMaterial);
        // RIT-Eyes: the IR skin texture is the red channel of the diffuse map; scaled so its linear mean is skinAlbedo
        var redTex = LoadPng(Path.Combine(Application.dataPath, "ThirdParty/Gawain/Textures/Gawain_face_NIR_red.png"), false);
        skin.SetTexture("_BaseColorMap", redTex); skin.SetColor("_BaseColor", Gray(Mathf.Clamp01(a.skinAlbedo / 0.332f)));
        if (a.skinSssMm > 0)
        {
            // NIR skin: grey, mm-scale scattering (the scene unit is 1 mm -> worldScale 0.001 m)
            var dp = ScriptableObject.CreateInstance<DiffusionProfileSettings>();
            dp.scatteringDistance = Color.white; dp.worldScale = 0.001f;
            var dpPath = GawainHead.Gen + "/DP_SkinNIR.asset"; AssetDatabase.DeleteAsset(dpPath); AssetDatabase.CreateAsset(dp, dpPath);
            var so = new SerializedObject(dp); var mul = so.FindProperty("profile.scatteringDistanceMultiplier"); if (mul != null) { mul.floatValue = a.skinSssMm; so.ApplyModifiedPropertiesWithoutUndo(); }
            AssetDatabase.SaveAssets();
            // SetDiffusionProfile needs the material to be an asset
            var skinPath = GawainHead.Gen + "/Skin_NIR_shadowmatch.mat"; AssetDatabase.DeleteAsset(skinPath); skin.name = "Skin_NIR"; AssetDatabase.CreateAsset(skin, skinPath);
            skinDp = dp; skin.SetMaterialType(MaterialId.LitSSS); HDMaterial.SetDiffusionProfile(skin, dp);
        }
        HDMaterial.ValidateMaterial(skin);
        foreach (var r in st.headRoot.GetComponentsInChildren<MeshRenderer>())
            if (r.name == "Brow" || r.name == "Caruncle") { var m = new Material(r.sharedMaterial); m.SetColor("_BaseColor", Gray(r.name == "Brow" ? a.lashGray : a.skinAlbedo * 0.8f)); HDMaterial.ValidateMaterial(m); r.sharedMaterial = m; }

        // ---- 1. framing ----
        cam.usePhysicalProperties = false;
        cam.transform.localPosition = new Vector3(0, 0, -p.camDist); cam.transform.localRotation = Quaternion.identity;   // rig camera path (86 mm); FOV fitted below
        var rtFit = new RenderTexture(a.width, a.height, 24); cam.targetTexture = rtFit;
        var irisC = root.TransformPoint(new Vector3(0, 0, -irisZ));
        var tgt = PicToScreen(LimbusPic + a.framingOffset, a.width, a.height); float limbTgt = LimbusR * a.height / H0;
        for (int it = 0; it < 15; it++)
        {
            var s0 = cam.WorldToScreenPoint(irisC); float r = 0;
            for (int k = 0; k < 16; k++) { float an = k * Mathf.PI / 8; r += ((Vector2)cam.WorldToScreenPoint(irisC + root.TransformVector(new Vector3(Mathf.Cos(an), Mathf.Sin(an), 0) * irisR)) - (Vector2)s0).magnitude / 16; }
            cam.fieldOfView = 2 * Mathf.Atan(Mathf.Tan(cam.fieldOfView * Mathf.Deg2Rad / 2) * r / limbTgt) * Mathf.Rad2Deg;
            var sp = cam.WorldToScreenPoint(irisC); float f = a.height / 2f / Mathf.Tan(cam.fieldOfView * Mathf.Deg2Rad / 2);
            cam.transform.Rotate(Vector3.up, Mathf.Atan((sp.x - tgt.x) / f) * Mathf.Rad2Deg, Space.Self);
            cam.transform.Rotate(Vector3.right, -Mathf.Atan((sp.y - tgt.y) / f) * Mathf.Rad2Deg, Space.Self);
        }
        o.fovDeg = cam.fieldOfView;
        yield return null;

        // ---- 3. lid: bisect the blendshape weight on the occluding edge at the pupil-centre column ----
        var headCol = st.head.gameObject.GetComponent<MeshCollider>(); if (headCol == null) headCol = st.head.gameObject.AddComponent<MeshCollider>();
        var baked = new Mesh();
        float LidY(float w)
        {
            st.blinkL = Mathf.Max(0, w); st.upperLidUpL = Mathf.Max(0, -w); st.Apply();
            st.head.BakeMesh(baked, false); headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms();   // useScale false: the collider on the same transform applies the scale
            for (float y = tgt.y; y < a.height; y += 0.5f)
            {
                var ray = cam.ScreenPointToRay(new Vector3(tgt.x, y, 0));
                if (Physics.Raycast(ray, out var hit, 500f, ~(1 << ScanEye.Layer)) && hit.collider == headCol) return (a.height - y) * H0 / a.height;
            }
            return -1f;
        }
        float lo = -100, hi = 100, wgt = 0, ly = 0;
        var pupScr = PicToScreen(PupilPic, a.width, a.height); tgt = pupScr;   // lid measured at the pupil-centre column
        // the occluding lid edge at another picture column (same bake), searched upward from the pupil-centre row
        float LidYAt(float picX)
        {
            var sc = PicToScreen(new Vector2(picX, PupilPic.y), a.width, a.height);
            for (float y = sc.y; y < a.height; y += 0.5f)
            {
                var ray = cam.ScreenPointToRay(new Vector3(sc.x, y, 0));
                if (Physics.Raycast(ray, out var hit, 500f, ~(1 << ScanEye.Layer)) && hit.collider == headCol) return (a.height - y) * H0 / a.height;
            }
            return -1f;
        }
        float FitWeight() { float l = -100, h = 100, w = 0; for (int it = 0; it < 16; it++) { w = (l + h) / 2; float yy = LidY(w); if (yy < 0 || yy > LidYc) h = w; else l = w; } return w; }
        // lid shape: with a measured lid line, the squint blendshape is chosen (grid) so the whole edge matches, the
        // blink/lid-up weight still puts the pupil-column edge on the target
        var sqGrid = LidLine.Count >= 5 && LidYc > 0 ? a.lidSquintGrid.Split(',').Select(v => float.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray() : new[] { st.squintL };
        float bestErr = float.MaxValue, bestSq = st.squintL, bestW = 0, bestSx = 1f; string bestRes = "";
        var hr = st.headRoot; var hrS0 = hr.localScale; var hrP0 = hr.localPosition; var eyeL = hr.parent != null ? hr.parent.InverseTransformPoint(st.eye.position) : st.eye.position;
        void SetSx(float sx) { hr.localScale = new Vector3(hrS0.x * sx, hrS0.y, hrS0.z); hr.localPosition = new Vector3(eyeL.x + sx * (hrP0.x - eyeL.x), hrP0.y, hrP0.z); st.HeadRootBase = hr.localPosition - st.headOffset; Physics.SyncTransforms(); }
        var sxGrid = LidLine.Count >= 5 ? a.headScaleXGrid.Split(',').Select(v => float.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray() : new[] { 1f };
        foreach (var sx in sxGrid)
        foreach (var sq in sqGrid)
        {
            SetSx(sx); st.squintL = sq; float w = LidYc > 0 ? FitWeight() : 0; LidY(w);
            if (LidLine.Count < 5) { bestSq = sq; bestW = w; break; }
            var res = LidLine.Select(q => { float m = LidYAt(q.x); return m < 0 ? float.NaN : m - q.y; }).ToArray();
            var ok = res.Where(v => !float.IsNaN(v)).ToArray(); float err = ok.Length > 0 ? ok.Select(Mathf.Abs).Average() : float.MaxValue;
            Debug.Log($"lid fit: head x-scale {sx}, squint {sq} -> weight {w:F1}, mean |model - real| over {ok.Length} columns {err:F1} px");
            if (err < bestErr) { bestErr = err; bestSq = sq; bestW = w; bestSx = sx; bestRes = string.Join(" ", LidLine.Select((q, i) => $"{q.x:F0}:{(float.IsNaN(res[i]) ? "nan" : res[i].ToString("F0"))}")); }
        }
        SetSx(bestSx); st.squintL = bestSq; wgt = bestW; o.headScaleX = bestSx; o.lidSquint = bestSq; o.lidLineErr = bestErr < float.MaxValue ? bestErr : -1; o.lidLineResid = bestRes;
        o.lidWeight = Mathf.Abs(wgt); o.lidShape = wgt >= 0 ? "eye_blink_2" : "upr_lid_up_1"; o.lidY = LidY(wgt);
        if (st.globeFix && st.FixedHeadMesh != null) { baked = st.FixedHeadMesh; headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms(); Debug.Log($"globe fix: {st.GlobeFixMoved} head vertices pushed out of the globe"); }
        ctx.Progress(0.1f, $"lid {o.lidShape} {o.lidWeight:F1} -> y {o.lidY:F1}");
        yield return null;

        // ---- 4. lashes ----
        var lashMf = st.lashes; var lashMesh = UnityEngine.Object.Instantiate(lashMf.sharedMesh);
        st.lashRest = null;                                             // freeze the lid-followed lashes
        if (a.lashMode == "strands") Strands(lashMesh, a, out o.lashCards, out o.lashCardsAfter);
        // the model's lash ROOT line in picture px (for lash_matcher --root-line): the upper-lash roots, projected
        if (LastLashRoots.Count > 1)
        {
            var rtR = new RenderTexture(a.width, a.height, 24); var prevR = cam.targetTexture; cam.targetTexture = rtR;
            var inv2 = System.Globalization.CultureInfo.InvariantCulture; var pts = new List<string>();
            foreach (var rl in LastLashRoots)
            {
                var sp = cam.WorldToScreenPoint(lashMf.transform.TransformPoint(rl)); if (sp.z <= 0) continue;
                float xp = (W0 - 1) - sp.x * W0 / a.width, yp = H0 - sp.y * H0 / a.height;   // mirrored picture coordinates
                pts.Add($"[{xp.ToString("F1", inv2)},{yp.ToString("F1", inv2)}]");
            }
            cam.targetTexture = prevR; rtR.Release();
            File.WriteAllText(Path.Combine(a.outDir, a.tag + "_lashroots.json"), "[" + string.Join(",", pts) + "]");
        }
        else LashEdit(lashMesh, a, out o.lashCards, out o.lashCardsAfter);
        lashMf.sharedMesh = lashMesh;
        var lm = new Material(lashMf.GetComponent<MeshRenderer>().sharedMaterial);
        if (a.lashMode == "strands") { lm.SetTexture("_BaseColorMap", null); lm.SetTexture("_NormalMap", null); }
        HDMaterial.SetSurfaceType(lm, true); lm.SetFloat("_BlendMode", 0f); HDMaterial.SetAlphaClipping(lm, true); HDMaterial.SetAlphaCutoff(lm, 0.15f);
        lm.SetColor("_BaseColor", new Color(a.lashGray, a.lashGray, a.lashGray, a.lashAlpha)); HDMaterial.ValidateMaterial(lm);
        lashMf.GetComponent<MeshRenderer>().sharedMaterial = lm;
        if (!lashMf.GetComponent<MeshCollider>()) lashMf.gameObject.AddComponent<MeshCollider>().sharedMesh = lashMesh;
        Physics.SyncTransforms();

        // ---- 4b. lid margin + tear meniscus ----
        marginGo = meniscusGo = null;
        if (a.marginOn)
        {
            var lp = new LidMargin.Params { tiltDeg = a.marginTilt, thick = a.marginThick, round = a.marginRound, menH = a.menH, menR = a.menR, corneaR = a.corneaRmm, corneaQ = a.corneaQ };
            var built = LidMargin.Build(lp, st.eye, headCol, st.head.sharedMaterial, root);
            marginGo = built.margin; meniscusGo = built.meniscus;
            if (!a.menOn && meniscusGo != null) { UnityEngine.Object.DestroyImmediate(meniscusGo); meniscusGo = null; }
            if (marginGo != null) marginGo.layer = ForwardIris.LayerHead;
            if (marginGo != null && a.marginAlbedo >= 0) marginGo.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(a.marginAlbedo), a.marginSmooth);
            Debug.Log($"LidMargin: {built.columns} contact columns, thick {a.marginThick} round {a.marginRound} meniscus {a.menH}/{a.menR}");
        }
        // ---- 4c. the room around the rig (lamp ON): the raster passes see its light; the forward trace adds it below ----
        if (a.roomOn) RoomBuilder.Build(false);
        // ---- 5. LEDs: emitters on the glint reflection rays ----
        foreach (var L in st.ledRoot.GetComponentsInChildren<Light>()) L.gameObject.SetActive(false);
        var leds = new List<(string, Vector3)>();
        var gP = new Vector3[2]; var gR = new Vector3[2];
        for (int i = 0; i < 2; i++)
        {
            var s = PicToScreen(GlintPic[i], a.width, a.height);
            var rayW = cam.ScreenPointToRay(new Vector3(s.x, s.y, 0));
            // reflect the camera ray off the SAME cornea that is rendered: the Le Grand prolate conic (R 7.8 mm, Q -0.25,
            // apex 13.85 mm in front of the eye centre), in the Eye frame (gaze included); results back in the rig frame
            var oE = st.eye.InverseTransformPoint(rayW.origin); var dE = st.eye.InverseTransformDirection(rayW.direction).normalized;
            float Fc(Vector3 q) { float sg = q.z + 13.85f; return (1 + a.corneaQ) * sg * sg - 2 * a.corneaRmm * sg + q.x * q.x + q.y * q.y; }
            float tHit = -1, tPrev = 0; float fPrev = Fc(oE);
            for (float tt = 0.05f; tt < 200f; tt += 0.05f)
            {
                var q = oE + dE * tt; float fq = Fc(q);
                if (Mathf.Sign(fq) != Mathf.Sign(fPrev) && q.z + 13.85f >= 0 && q.z + 13.85f < 4f)
                {
                    float lo2 = tPrev, hi2 = tt; for (int k = 0; k < 40; k++) { float m = (lo2 + hi2) / 2; if (Mathf.Sign(Fc(oE + dE * m)) == Mathf.Sign(fPrev)) lo2 = m; else hi2 = m; }
                    tHit = (lo2 + hi2) / 2; break;
                }
                tPrev = tt; fPrev = fq;
            }
            if (tHit < 0) throw new Exception("glint ray misses the cornea");
            var PE = oE + dE * tHit; float sgP = PE.z + 13.85f;
            var NE = new Vector3(2 * PE.x, 2 * PE.y, 2 * (1 + a.corneaQ) * sgP - 2 * a.corneaRmm).normalized; if (Vector3.Dot(NE, dE) > 0) NE = -NE;
            var RE = Vector3.Reflect(dE, NE);
            var P = root.InverseTransformPoint(st.eye.TransformPoint(PE)); var R = root.InverseTransformDirection(st.eye.TransformDirection(RE)).normalized;
            gP[i] = P; gR[i] = R;
            // open cushion ring: the LEDs sit on the goggle frame/rim, i.e. where the reflected ray leaves the cushion's inner
            // opening (ellipse: nasal/temporal half-widths, half-height) or reaches the frame plane z = cupFrontZ
            float dMax = 0; for (float dd = 1; dd < 60; dd += 0.1f)
            {
                var q = P + R * dd; float hw = q.x < 0 ? p.cupNasalHalfW : p.cupTemporalHalfW;
                if (q.z < p.cupFrontZ || (q.x / hw) * (q.x / hw) + (q.y / p.cupHalfH) * (q.y / p.cupHalfH) > 1f) break; dMax = dd;
            }
            float d = i == 0 ? a.dNasal : a.dTemporal; if (d <= 0 || (a.clampToCup && d > dMax)) d = dMax;
            if (i == 0) { o.dMaxNasal = dMax; o.dNasal = d; } else { o.dMaxTemporal = dMax; o.dTemporal = d; }
            var pos = LedOnRay(P, R, d, headCol, root, out bool slid0); if (slid0) Debug.Log($"ShadowMatch: LED {i} slid out of the skin");
            if (a.ledSource == "rig")
            {
                var rigLed = st.ledRoot.GetComponentsInChildren<Light>(true).FirstOrDefault(L => L.name.ToLower().Contains(i == 0 ? "nasal" : "temporal"));
                if (rigLed != null) pos = root.InverseTransformPoint(rigLed.transform.position);
            }
            leds.Add((i == 0 ? "nasal" : "temporal", pos));
        }
        Light[] MakeLeds(bool beam)
        {
            var ls = new Light[2];
            for (int i = 0; i < 2; i++)
            {
                // spherical emitter (radius ledR): next-event estimation in the path tracer -> penumbrae + multi-bounce GI.
                // beam: spot aimed at the corneal apex with a smooth cone (half power at ~beamHalfDeg); flat: isotropic
                var L = HdrpUtil.PointLight("LED_" + leds[i].Item1, leds[i].Item2, i == 0 ? a.cdNasal : a.cdTemporal, a.ledR, true, root);
                if (beam)
                {
                    L.type = LightType.Spot; L.transform.localRotation = Quaternion.LookRotation(AimPoint(a, i) - leds[i].Item2);
                    if (a.beamSkirtFrac > 0 || a.tubeDepth > 0)
                    {   // the full angular profile (core + skirt + recess) as a cookie over a wide cone (no built-in falloff)
                        const float A = 80f; L.spotAngle = 2 * A; L.innerSpotAngle = 2 * A - 0.5f; int Nc = 128; var ck = new Texture2D(Nc, Nc, TextureFormat.RGBA32, false, true) { wrapMode = TextureWrapMode.Clamp };
                        float tA = Mathf.Tan(A * Mathf.Deg2Rad), mx = 0; var px = new float[Nc * Nc];
                        for (int yy = 0; yy < Nc; yy++) for (int xx = 0; xx < Nc; xx++)
                            {
                                var dl = new Vector3(((xx + 0.5f) / Nc * 2 - 1) * tA, ((yy + 0.5f) / Nc * 2 - 1) * tA, 1f).normalized; float th = Mathf.Acos(dl.z);
                                float v = ForwardIris.BeamProfile(dl.z, a.beamHalfDeg) * ForwardIris.TubeFraction(th, a.ledR); px[yy * Nc + xx] = v; mx = Mathf.Max(mx, v);
                            }
                        var cols = new Color[Nc * Nc]; for (int k = 0; k < cols.Length; k++) { float g = px[k] / Mathf.Max(1e-9f, mx); cols[k] = new Color(g, g, g, 1); }   // linear texture
                        ck.SetPixels(cols); ck.Apply(); L.cookie = ck; L.intensity *= mx;
                    }
                    else { L.spotAngle = 2 * a.beamHalfDeg * 1.6f; L.innerSpotAngle = 2 * a.beamHalfDeg * 0.4f; }
                }
                ls[i] = L;
            }
            return ls;
        }
        o.ledNasal = leds[0].Item2; o.ledTemporal = leds[1].Item2; LastLeds = new List<(string, Vector3)>(leds);

        // ---- geometry + depth for the post-render optics ----
        cam.targetTexture = null; rtFit.Release();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        string V(Vector3 v) => string.Format(inv, "[{0},{1},{2}]", v.x / 1000f, v.y / 1000f, v.z / 1000f);   // metres (optics.py)
        string Vd(Vector3 v) => string.Format(inv, "[{0},{1},{2}]", v.x, v.y, v.z);
        File.WriteAllText(Path.Combine(a.outDir, a.tag + "_geom.json"),
            "{" + $"\"W\":{a.width},\"H\":{a.height},\"vfov\":{cam.fieldOfView.ToString(inv)},\"cam_pos\":{V(root.InverseTransformPoint(cam.transform.position))}," +
            $"\"cam_fwd\":{Vd(root.InverseTransformDirection(cam.transform.forward))},\"cam_up\":{Vd(root.InverseTransformDirection(cam.transform.up))},\"cam_right\":{Vd(root.InverseTransformDirection(cam.transform.right))}," +
            $"\"cornea_c\":{V(CorneaC)},\"cornea_r\":{(CorneaR / 1000f).ToString(inv)},\"eye_c\":[0,0,0],\"apex\":{V(new Vector3(0, 0, -13.85f))},\"iris_z_mm\":{irisZ.ToString(inv)},\"zCap\":0.0," +
            $"\"leds\":[{{\"name\":\"LED_nasal\",\"pos\":{V(o.ledNasal)},\"r\":{(a.ledR / 1000f).ToString(inv)}}},{{\"name\":\"LED_temporal\",\"pos\":{V(o.ledTemporal)},\"r\":{(a.ledR / 1000f).ToString(inv)}}}]" + "}");
        if (a.depth)
        {
            headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms();
            var buf = new byte[a.width * a.height * 4]; var rtD = new RenderTexture(a.width, a.height, 24); cam.targetTexture = rtD;
            for (int y = 0; y < a.height; y++)
            {
                for (int x = 0; x < a.width; x++)
                {
                    var ray = cam.ScreenPointToRay(new Vector3(x + 0.5f, y + 0.5f, 0));
                    float dd = Physics.Raycast(ray, out var hit, 500f, ~(1 << ScanEye.Layer)) ? hit.distance / 1000f : 1f;
                    BitConverter.GetBytes(dd).CopyTo(buf, (y * a.width + x) * 4);
                }
                if (y % 120 == 0) yield return null;
            }
            cam.targetTexture = null; rtD.Release();
            File.WriteAllBytes(Path.Combine(a.outDir, a.tag + "_depth.f32"), buf);
        }

        if (a.sweep)
        {
            foreach (var step in Sweep(a, ctx, cam, st, lashMf, leds, gP, gR, MakeLeds, headCol, root)) yield return step;
            o.files = Path.Combine(a.outDir, a.tag + "_sweep.md"); o.seconds = (float)(JobFiles.Now() - t0);
            ctx.Result(JsonUtility.ToJson(o)); yield break;
        }
        // ---- 6. path tracing ----
        var vol = root.GetComponentsInChildren<Volume>().First(v => v.name == "GlobalVolume");
        vol.sharedProfile = UnityEngine.Object.Instantiate(vol.sharedProfile);
        bool anyPT = a.variants.Split(',').Any(v => v.StartsWith("pt_")) || (a.renderer != "raster" && a.variants.Split(',').Any(v => !v.StartsWith("rt_")));
        if (anyPT) SpikeBuilder.EnablePathTracing(vol, a.chunk);
        if (skinDp != null) { var dpl = vol.sharedProfile.Add<DiffusionProfileList>(true); dpl.diffusionProfiles.Override(new[] { skinDp }); }
        vol.sharedProfile.TryGet<PathTracing>(out var pt);
        if (pt != null)
        {
            pt.maximumDepth.Override(a.ptBounces);         // multi-bounce, kept low (crash-safe on the shared 8 GB GPU)
            pt.seedMode.Override(SeedMode.Custom); pt.maximumIntensity.Override(50f);
        }
        cam.cullingMask |= 1 << GogglesLayer;
        HdrpUtil.SetCameraRayTracing(cam, true);
        var files = new List<string>(); bool ambOn = false;
        var lidRenderers = st.head.GetComponentsInChildren<Renderer>();
        // raster (rt_) variants first, then path-traced (pt_) ones; unprefixed = a.renderer
        var vlist = a.variants.Split(',').OrderBy(v => v.StartsWith("pt_") || (!v.StartsWith("rt_") && a.renderer != "raster") ? 1 : 0).ToList();
        foreach (var variant in vlist)
        {
            bool isFW = variant.StartsWith("fw_");
            bool isPT = !isFW && (variant.StartsWith("pt_") || (!variant.StartsWith("rt_") && a.renderer != "raster"));
            string vb = variant.StartsWith("pt_") || variant.StartsWith("rt_") || isFW ? variant.Substring(3) : variant;
            // forward-traced iris: the raster frame gets a black iris + pupil; the refracted LED light is added afterwards
            var black = HdrpUtil.Unlit(Color.black);
            irisGeoT.GetComponent<MeshRenderer>().sharedMaterial = isFW ? black : irisMatLit;
            pupT.GetComponent<MeshRenderer>().sharedMaterial = isFW ? black : pupMatLit;
            if (scanS != null && scanS.iris != null) scanS.iris.GetComponent<MeshRenderer>().sharedMaterial = isFW ? black : irisMatLit;
            if (pt != null) pt.enable.Override(isPT);
            lashMf.GetComponent<MeshRenderer>().enabled = vb != "nolash" && vb != "nolid" && a.lashInCamera;
            st.SetHeadVisible(vb != "nolid");
            foreach (var r in st.headRoot.GetComponentsInChildren<MeshRenderer>()) if (r != lashMf.GetComponent<MeshRenderer>()) r.enabled = vb != "nolid" && !(a.hideTearline && r.name == "Tearline") && !(a.hideCaruncle && r.name == "Caruncle");
            if (marginGo != null) marginGo.SetActive(vb != "nolid");
            if (meniscusGo != null) meniscusGo.SetActive(vb != "nolid");
            // path tracing: LEDs are emissive spheres (r ledR) so the light reaching the iris is refracted by the cornea
            // (the path tracer's next-event rays toward light components do not refract); raster: spherical lights
            Light[] lights = new Light[0]; var emitters = new List<GameObject>();
            if (isPT)
            {
                for (int i = 0; i < 2; i++)
                {
                    var e = GameObject.CreatePrimitive(PrimitiveType.Sphere); UnityEngine.Object.DestroyImmediate(e.GetComponent<Collider>());
                    e.name = "LED_" + leds[i].Item1 + "_emitter"; e.transform.SetParent(root, false); e.transform.localPosition = leds[i].Item2; e.transform.localScale = Vector3.one * 2f * a.ledR;
                    e.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Unlit(Color.white * a.emitterRadiance * (i == 0 ? a.cdNasal / a.cdTemporal : 1f));
                    e.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off; emitters.Add(e);
                }
                // the cornea must refract (and shadow) in the path-traced variants
                foreach (var r in st.eye.GetComponentsInChildren<MeshRenderer>(true)) if (r.name == "CorneaConic") r.shadowCastingMode = ShadowCastingMode.On;
            }
            else if (vb == "amb")
            {
                // diffuse bounce term: uniform-sky ambient only (no LEDs); weight fitted against the target
                var gp = vol.sharedProfile; gp.TryGet<VisualEnvironment>(out var ven); var gsk = gp.Add<GradientSky>(true);
                gsk.top.Override(Color.white); gsk.middle.Override(Color.white); gsk.bottom.Override(Color.white); ven.skyType.Override((int)SkyType.Gradient);
                ambOn = true;
            }
            else
            {
                lights = MakeLeds(vb != "flat");
                foreach (var r in st.eye.GetComponentsInChildren<MeshRenderer>(true)) if (r.name == "CorneaConic") r.shadowCastingMode = ShadowCastingMode.Off;
            }
            GameObject occ = null;
            if (variant == "occluder")
            {
                // occluder test: a 0.6 mm vertical bar halfway between the temporal LED and the temporal iris must cast a shadow there
                occ = GameObject.CreatePrimitive(PrimitiveType.Cube); UnityEngine.Object.DestroyImmediate(occ.GetComponent<Collider>());
                occ.name = "OccluderTest"; occ.transform.SetParent(root, false);
                var irisPt = new Vector3(3.5f, 0, -12.6f);                     // temporal iris, between pupil and limbus
                occ.transform.localPosition = 0.5f * (leds[1].Item2 + irisPt); occ.transform.localScale = new Vector3(0.6f, 30f, 0.6f);
                occ.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(0.05f));
            }
            if (!isPT)
            {
                var pxr = HdrpUtil.RenderFloat(cam, a.width, a.height, a.rasterAccum);
                var lumr = pxr.Select(c => 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b).ToArray();
                if (variant == "rt_full") { rtIrisBelow = new Pic { v = lumr, w = a.width, h = a.height, unity = true }.IrisBelow(); LastLum["rt_full"] = (float[])lumr.Clone(); }
                if (isFW)
                {
                    foreach (var step in ForwardCompose(a, ctx, cam, st, lashMf, leds, vb, lumr, root)) yield return null;
                }
                if (a.glints && vb != "amb")
                {
                    var eG = MakeEye(a, st); var ledsEyeG = leds.Select(l => st.eye.InverseTransformPoint(root.TransformPoint(l.Item2))).ToArray();
                    var pos = lumr.Where(v => v > 0).OrderBy(v => v).ToArray(); float Lg = (pos.Length > 0 ? pos[pos.Length / 2] : 1f) * 4000f;
                    ForwardIris.AddGlints(eG, cam, lumr, a.width, a.height, ledsEyeG, a.ledR, Lg, vb != "nolash" && vb != "nolid", vb != "nolid");
                }
                LastLum[vb == "amb" ? "amb" : variant] = lumr; LastW = a.width; LastH = a.height;
                var bufr = new byte[lumr.Length * 4];
                for (int i = 0; i < lumr.Length; i++) BitConverter.GetBytes(lumr[i]).CopyTo(bufr, i * 4);
                var fnr = Path.Combine(a.outDir, $"{a.tag}_{variant}.f32"); File.WriteAllBytes(fnr, bufr); files.Add(fnr);
                foreach (var L in lights) UnityEngine.Object.DestroyImmediate(L.gameObject);
                if (occ != null) UnityEngine.Object.DestroyImmediate(occ);
                if (ambOn) { vol.sharedProfile.TryGet<VisualEnvironment>(out var ven2); ven2.skyType.Override(0); ambOn = false; }
                ctx.Progress(0.5f, $"raster {variant}"); yield return null; continue;
            }
            var acc = new float[a.width * a.height]; int nChunks = Mathf.Max(1, a.spp / a.chunk);
            var rt = new RenderTexture(a.width, a.height, 24, UnityEngine.Experimental.Rendering.GraphicsFormat.R32G32B32A32_SFloat); rt.Create(); cam.targetTexture = rt;
            cam.Render();
            var hdrp = RenderPipelineManager.currentPipeline as HDRenderPipeline;
            for (int c = 0; c < nChunks; c++)
            {
                if (ctx.CancelRequested) throw new OperationCanceledException("shadow_match cancelled");
                pt.customSeed.Override(1000 + 7919 * c);
                hdrp.ResetPathTracing(); hdrp.BeginRecording(a.chunk, 1f, 0f, 1f);
                for (int i = 0; i < a.chunk + 1; i++) { hdrp.PrepareNewSubFrame(); cam.Render(); }
                hdrp.EndRecording();
                RenderTexture.active = rt; var tc = new Texture2D(a.width, a.height, TextureFormat.RGBAFloat, false, true);
                tc.ReadPixels(new Rect(0, 0, a.width, a.height), 0, 0); tc.Apply(); RenderTexture.active = null;
                var px = tc.GetPixels(); UnityEngine.Object.DestroyImmediate(tc);
                for (int i = 0; i < px.Length; i++) acc[i] += 0.2126f * px[i].r + 0.7152f * px[i].g + 0.0722f * px[i].b;
                ctx.Progress(0.2f + 0.8f * (files.Count + (c + 1f) / nChunks) / a.variants.Split(',').Length, $"{variant}: chunk {c + 1}/{nChunks}");
                yield return null;
            }
            cam.targetTexture = null; rt.Release();
            var buf = new byte[acc.Length * 4];
            for (int i = 0; i < acc.Length; i++) BitConverter.GetBytes(acc[i] / nChunks).CopyTo(buf, i * 4);
            var fn = Path.Combine(a.outDir, $"{a.tag}_{variant}.f32"); File.WriteAllBytes(fn, buf); files.Add(fn);
            foreach (var L in lights) UnityEngine.Object.DestroyImmediate(L.gameObject);
            foreach (var e in emitters) UnityEngine.Object.DestroyImmediate(e);
            if (occ != null) UnityEngine.Object.DestroyImmediate(occ);
        }
        o.files = string.Join(";", files); o.seconds = (float)(JobFiles.Now() - t0);
        ctx.Result(JsonUtility.ToJson(o));
    }

    static DiffusionProfileSettings skinDp;
    public static Dictionary<string, float[]> LastLum = new Dictionary<string, float[]>();   // per variant, Unity order (for ShadowFitJob)
    public static int LastW, LastH;
    static GameObject marginGo, meniscusGo, morphGo; static ScanEye.Surfaces scanS;
    public static ScanEye.Surfaces Scan => scanS;
    static Transform irisGeoT, pupT; static Texture2D irisAlbedoTex; static Material irisMatLit, pupMatLit; static float rtIrisBelow = -1;

    // forward light trace of the LEDs onto the iris + camera-side refraction; adds the iris radiance into lum (Unity order)
    static IEnumerable<int> ForwardCompose(In a, JobContext ctx, Camera cam, HeadRigState st, MeshFilter lashMf, List<(string, Vector3)> leds, string vb, float[] lum, Transform root)
    {
        // occluder layers: head (opaque), lashes (partial), goggle shell (opaque)
        var headCol = st.head.GetComponent<MeshCollider>(); headCol.gameObject.layer = ForwardIris.LayerHead;
        var lc = lashMf.GetComponent<MeshCollider>(); if (lc == null) lc = lashMf.gameObject.AddComponent<MeshCollider>(); lc.sharedMesh = DoubleSided(lashMf.sharedMesh); lashMf.gameObject.layer = ForwardIris.LayerLash;   // double-sided: thin strands are hit from both sides (was single-sided: lashes missed by most rays)
        var gog = root.Find("Goggles");
        if (gog != null) foreach (var r in gog.GetComponentsInChildren<MeshRenderer>()) if (r.enabled && r.GetComponent<MeshFilter>() != null)
                { var mc = r.GetComponent<MeshCollider>(); if (mc == null) mc = r.gameObject.AddComponent<MeshCollider>(); mc.sharedMesh = r.GetComponent<MeshFilter>().sharedMesh; r.gameObject.layer = ForwardIris.LayerShell; }
        Physics.SyncTransforms();
        var e = MakeEye(a, st);
        var ledsEye = leds.Select(l => st.eye.InverseTransformPoint(root.TransformPoint(l.Item2))).ToArray();
        float[] power = { a.cdNasal / a.cdTemporal, 1f };
        int N = a.fwGrid; var E = new float[N * N]; var E0 = new float[N * N];
        bool lashes = vb != "nolash" && vb != "nolid", lid = vb != "nolid";
        bool lashTr = lashes && a.lashInTrace, lashCam = lashes && a.lashInCamera;
        int it = 0;
        ForwardIris.BeamSkirtFrac = a.beamSkirtFrac; ForwardIris.BeamSkirtHalfDeg = a.beamSkirtHalfDeg; ForwardIris.TubeDepth = a.tubeDepth; ForwardIris.TubeRadius = a.tubeRadius;
        var aimE = new[] { st.eye.InverseTransformPoint(root.TransformPoint(AimPoint(a, 0))), st.eye.InverseTransformPoint(root.TransformPoint(AimPoint(a, 1))) };
        foreach (var k in ForwardIris.Trace(e, ledsEye, power, a.ledR, a.beamHalfDeg, a.fwPhotons, N, lashTr, lid, E, E0, new System.Random(5), a.aimUpMm, aimE))
        { if ((it++ & 7) == 0) ctx.Progress(0.5f, $"forward trace {vb}: {k}"); yield return 0; }
        // the room lamp: the same photon map, ~isotropic shade (radius = shade radius), intensity in temporal-LED units
        // from the measured 10 lux at the forehead (RoomParams.LampTraceIntensity, hot-mirror NIR transmission included)
        var room = UnityEngine.Object.FindFirstObjectByType<RoomParams>();
        if (a.roomOn && room != null && room.lampOn)
        {
            var lampEye = st.eye.InverseTransformPoint(room.transform.TransformPoint(room.lampPosition));
            float Ilamp = room.LampTraceIntensity(lampEye.magnitude);
            foreach (var k in ForwardIris.Trace(e, new[] { lampEye }, new[] { Ilamp }, room.shadeDiameter / 2, 89.5f, a.fwPhotons, N, lashTr, lid, E, E0, new System.Random(6), a.aimUpMm))
            { if ((it++ & 7) == 0) ctx.Progress(0.55f, $"forward trace lamp {vb}: {k}"); yield return 0; }
            Debug.Log($"ForwardIris: room lamp at {lampEye} mm (Eye frame), intensity {Ilamp:G4} temporal-LED units ({room.bulb})");
        }
        // normalised blur: bins without photons (the pupil hole, outside the iris) do not darken their neighbours
        var mask = E0.Select(v => v > 0 ? 1f : 0f).ToArray(); var mb = ForwardIris.Blur(mask, N, 2);
        var Eb = ForwardIris.Blur(E, N, 2); var E0b = ForwardIris.Blur(E0, N, 2);
        for (int i = 0; i < Eb.Length; i++) { float m = mb[i]; if (m > 1e-6f) { Eb[i] /= m; E0b[i] /= m; } }
        // photon sums -> irradiance (LED intensity units / mm^2): each photon stands for A_disc / photons of cornea area
        float eIrisMean = 0; { int cnt = 0; for (int i = 0; i < Eb.Length; i++) if (Eb[i] > 0) { eIrisMean += Eb[i]; cnt++; } eIrisMean /= Mathf.Max(1, cnt); }
        float mmPerUv = 2 * e.uvScale * e.irisRos * (e.iris.lossyScale.x / st.eye.lossyScale.x), aBin = (mmPerUv / N) * (mmPerUv / N);
        float eDirScale = Mathf.PI * e.hMax * e.hMax / Mathf.Max(1, a.fwPhotons) / aBin;
        float[] Eind = null; int Ni = a.indirectGrid;
        if (a.indirectOn)
        {
            Eind = ForwardIris.Indirect(e, ledsEye, power, a.beamHalfDeg, a.aimUpMm, Ni, a.indirectSpp, a.skinAlbedo, a.cupAlbedo, a.scleraTrans, lashes, lid, new System.Random(9), out string istats);
            var Eib = ForwardIris.Blur(Eind, Ni, 1); Eind = Eib;
            float dirMean = 0, indMean = 0; int cnt = 0;
            for (int iy = 0; iy < Ni; iy++) for (int ix = 0; ix < Ni; ix++) { float vI = Eind[iy * Ni + ix]; if (vI <= 0) continue; var uvq = new Vector2((ix + 0.5f) / Ni, (iy + 0.5f) / Ni); dirMean += ForwardIris.Sample(Eb, N, uvq) * eDirScale; indMean += vI; cnt++; }
            istats += $"; mean over the iris: direct {dirMean / Mathf.Max(1, cnt):G4}, indirect {indMean / Mathf.Max(1, cnt):G4} (gain {a.indirectGain})";
            Debug.Log("ForwardIris " + istats);
            File.WriteAllText(Path.Combine(a.outDir, $"{a.tag}_fw_{vb}_indirect.txt"), istats + "\n");
            SaveMap(Eind, Ni, Path.Combine(a.outDir, $"{a.tag}_fw_{vb}_irisEind.png"));
        }
        // albedo texture (BN's IR iris, linear) sampled at uv
        var alb = irisAlbedoTex; var albPx = alb.GetPixels(0); int aw = alb.width, ah = alb.height;
        float Alb(Vector2 uv) { int x = Mathf.Clamp((int)(uv.x * aw), 0, aw - 1), y = Mathf.Clamp((int)(uv.y * ah), 0, ah - 1); return albPx[y * aw + x].grayscale; }
        // camera rays: exact refraction to the iris plane, lashes in front attenuate, opaque occluders keep the raster pixel
        var add = new float[lum.Length]; var rtD = new RenderTexture(a.width, a.height, 24); cam.targetTexture = rtD;
        for (int y = 0; y < a.height; y++)
        {
            for (int x = 0; x < a.width; x++)
            {
                var ray = cam.ScreenPointToRay(new Vector3(x + 0.5f, y + 0.5f, 0));
                var o = st.eye.InverseTransformPoint(ray.origin); var d = st.eye.InverseTransformDirection(ray.direction).normalized;
                if (!ForwardIris.ToIris(e, o, d, out var pI, out var T, out var cosA, out var tA)) continue;
                var pA = st.eye.TransformPoint(o + d * tA);
                float occ = ForwardIris.PathTo(ray.origin, pA, lashCam, lid, e.lashT, out bool water, out var wh); if (occ <= 0) continue;
                if (water && !ForwardIris.ThroughWater(e, wh, ray.direction, out pI, out T, out _)) continue;
                var r2 = new Vector2(pI.x, pI.y).magnitude; if (r2 > st.irisR * a.irisDiscScale) continue;
                var uv = ForwardIris.Uv(e, pI);
                float albedo = ForwardIris.InPupil(e, pI) ? a.pupilAlbedo : Alb(uv);
                // soft limbus: the iris albedo blends into the sclera's over +-limbusSoftMm around the limbus radius
                if (a.limbusSoftMm > 0 && !ForwardIris.InPupil(e, pI)) albedo = Mathf.Lerp(albedo, a.scleraAlbedo, Mathf.SmoothStep(0, 1, Mathf.InverseLerp(st.irisR + a.limbusSoftCentreMm - a.limbusSoftMm, st.irisR + a.limbusSoftCentreMm + a.limbusSoftMm, r2)));
                float Eir = a.indirectOn ? ForwardIris.Sample(Eb, N, uv) * eDirScale + a.indirectGain * ForwardIris.Sample(Eind, Ni, uv) : ForwardIris.Sample(Eb, N, uv);
                // pupil: diffuse fundus return ~ the light entering the pupil ~ the mean iris irradiance (not 0: the photon map has
                // no samples inside the pupil); pupilAlbedo is then the fundus return relative to that (BN: ~0.015)
                if (ForwardIris.InPupil(e, pI)) Eir = (a.indirectOn ? eDirScale : 1f) * eIrisMean;
                add[y * a.width + x] = occ * T * albedo * Eir;
            }
            if ((y & 31) == 0) yield return 0;
        }
        cam.targetTexture = null; rtD.Release();
        // scale: the iris below the pupil as bright as in the ray-traced pass (only relative levels are compared)
        // scale: over all pixels that see the forward-traced iris, its median = the ray-traced pass's median there (robust
        // when the box below the pupil is covered by the lower lid, e.g. gaze down)
        var rtLum = LastLum.ContainsKey("rt_full") ? LastLum["rt_full"] : null;
        var idx = Enumerable.Range(0, add.Length).Where(i => add[i] > 0).ToArray();
        float medAdd = idx.Length > 0 ? idx.Select(i => add[i]).OrderBy(v => v).ElementAt(idx.Length / 2) : 1f;
        float medRt = (rtLum != null && idx.Length > 0) ? idx.Select(i => rtLum[i]).OrderBy(v => v).ElementAt(idx.Length / 2) : medAdd;
        float K = medRt / Mathf.Max(1e-12f, medAdd);
        for (int i = 0; i < lum.Length; i++) lum[i] += K * add[i];
        // maps + shadow factor along the pupil edge (iris side), angles in the SMI picture (mirrored; 0 = image right, 90 = up)
        string pre = Path.Combine(a.outDir, $"{a.tag}_fw_{vb}");
        SaveMap(Eb, N, pre + "_irisE.png"); SaveMap(E0b, N, pre + "_irisE0.png");
        var fac = new float[N * N]; for (int i = 0; i < fac.Length; i++) fac[i] = E0b[i] > 1e-12f ? Eb[i] / E0b[i] : 0; SaveMap(fac, N, pre + "_shadowfactor.png", 1f);
        var lines = new List<string> { "angle_picture_deg,picture_x,picture_y,shadow_factor,E_rel" };
        float eMax = E0b.Max(); var rtC = new RenderTexture(a.width, a.height, 24); cam.targetTexture = rtC;
        for (int deg = 0; deg < 360; deg += 5)
        {
            float an = deg * Mathf.Deg2Rad; var pE = new Vector3(e.pupilC.x + (e.pupilR + 0.15f) * Mathf.Cos(an), e.pupilC.y + (e.pupilR + 0.15f) * Mathf.Sin(an), -e.irisZ);
            var uv = ForwardIris.Uv(e, pE); var sp = cam.WorldToScreenPoint(st.eye.TransformPoint(pE));
            float xp = (W0 - 1) - sp.x * W0 / a.width, yp = H0 - sp.y * H0 / a.height;
            float ang = Mathf.Atan2(-(yp - PupilPic.y), xp - PupilPic.x) * Mathf.Rad2Deg; if (ang < 0) ang += 360;
            lines.Add($"{ang:F1},{xp:F1},{yp:F1},{ForwardIris.Sample(fac, N, uv):F4},{ForwardIris.Sample(E0b, N, uv) / Mathf.Max(1e-12f, eMax):F4}");
        }
        cam.targetTexture = null; rtC.Release();
        File.WriteAllLines(pre + "_pupil_edge_shadow.csv", lines);
        Debug.Log($"ForwardIris {vb}: K {K:G4}, maps + pupil-edge shadow factor -> {pre}_*");
    }

    public static ForwardIris.Eye MakeEyePublic(In a, HeadRigState st) => MakeEye(a, st);
    public static GameObject MarginGo => marginGo; public static GameObject MeniscusGo => meniscusGo;
    public static Transform IrisT => irisGeoT; public static Transform PupilT => pupT;
    public static List<(string, Vector3)> LastLeds = new List<(string, Vector3)>();
    static ForwardIris.Eye MakeEye(In a, HeadRigState st)
    {
        var e = new ForwardIris.Eye { eye = st.eye, iris = irisGeoT, R = a.corneaRmm, Q = a.corneaQ, R2 = a.corneaBackR, Q2 = a.corneaBackQ, thick = a.cctMm, irisZ = 13.85f - a.acdMm, irisRmm = st.irisR, lashT = a.lashTransmission, scan = scanS, irisRos = IrisRosL };
        var pc = st.eye.InverseTransformPoint(pupT.position); e.pupilC = new Vector2(pc.x, pc.y); e.pupilR = a.pupilFrac * st.irisR; return e;
    }

    static void SaveMap(float[] m, int N, string path, float max = -1)
    {
        float mx = max > 0 ? max : Mathf.Max(1e-12f, m.Max()); var t = new Texture2D(N, N, TextureFormat.RGB24, false); var c = new Color[N * N];
        for (int i = 0; i < c.Length; i++) { float g = Mathf.Clamp01(m[i] / mx); c[i] = new Color(g, g, g, 1); }
        t.SetPixels(c); t.Apply(); File.WriteAllBytes(path, t.EncodeToPNG());
    }

    static void SetVariant(string v, HeadRigState st, MeshFilter lashMf)
    {
        lashMf.GetComponent<MeshRenderer>().enabled = v != "nolash" && v != "nolid";
        st.SetHeadVisible(v != "nolid");
        foreach (var r in st.headRoot.GetComponentsInChildren<MeshRenderer>()) if (r != lashMf.GetComponent<MeshRenderer>()) r.enabled = v != "nolid" && r.name != "Tearline";   // (sweep path: tearline always hidden)
    }

    // an LED on its glint ray at distance d from the corneal reflection point, but never inside the skin: if the ray
    // meets the head first, the LED slides back along the ray to 1.5 mm in front of the skin (as the rig, 1fa278e)
    public static Vector3 LedOnRay(Vector3 P, Vector3 R, float d, Collider head, Transform root, out bool slid)
    {
        slid = false;
        if (head != null)
        {
            var ray = new Ray(root.TransformPoint(P), root.TransformDirection(R));
            if (head.Raycast(ray, out var hit, d)) { slid = true; return P + R * Mathf.Max(0.5f, hit.distance - 1.5f); }
        }
        return P + R * d;
    }
    public static Action<Texture2D, string> Live;                    // set by ShadowSweepLive (visible Editor)

    // 5x7 bitmap font for labels burned into live.png (rows top->bottom, 5 bits each)
    static readonly Dictionary<char, byte[]> Font = new Dictionary<char, byte[]>
    {
        ['0']=new byte[]{14,17,19,21,25,17,14},['1']=new byte[]{4,12,4,4,4,4,14},['2']=new byte[]{14,17,1,2,4,8,31},['3']=new byte[]{31,2,4,2,1,17,14},
        ['4']=new byte[]{2,6,10,18,31,2,2},['5']=new byte[]{31,16,30,1,1,17,14},['6']=new byte[]{6,8,16,30,17,17,14},['7']=new byte[]{31,1,2,4,8,8,8},
        ['8']=new byte[]{14,17,17,14,17,17,14},['9']=new byte[]{14,17,17,15,1,2,12},['A']=new byte[]{14,17,17,31,17,17,17},['B']=new byte[]{30,17,17,30,17,17,30},
        ['C']=new byte[]{14,17,16,16,16,17,14},['D']=new byte[]{28,18,17,17,17,18,28},['E']=new byte[]{31,16,16,30,16,16,31},['F']=new byte[]{31,16,16,30,16,16,16},
        ['G']=new byte[]{14,17,16,23,17,17,15},['H']=new byte[]{17,17,17,31,17,17,17},['I']=new byte[]{14,4,4,4,4,4,14},['J']=new byte[]{7,2,2,2,2,18,12},
        ['K']=new byte[]{17,18,20,24,20,18,17},['L']=new byte[]{16,16,16,16,16,16,31},['M']=new byte[]{17,27,21,21,17,17,17},['N']=new byte[]{17,17,25,21,19,17,17},
        ['O']=new byte[]{14,17,17,17,17,17,14},['P']=new byte[]{30,17,17,30,16,16,16},['Q']=new byte[]{14,17,17,17,21,18,13},['R']=new byte[]{30,17,17,30,20,18,17},
        ['S']=new byte[]{15,16,16,14,1,1,30},['T']=new byte[]{31,4,4,4,4,4,4},['U']=new byte[]{17,17,17,17,17,17,14},['V']=new byte[]{17,17,17,17,17,10,4},
        ['W']=new byte[]{17,17,17,21,21,21,10},['X']=new byte[]{17,17,10,4,10,17,17},['Y']=new byte[]{17,17,17,10,4,4,4},['Z']=new byte[]{31,1,2,4,8,16,31},
        ['.']=new byte[]{0,0,0,0,0,12,12},['=']=new byte[]{0,0,31,0,31,0,0},['-']=new byte[]{0,0,0,31,0,0,0},[':']=new byte[]{0,12,12,0,12,12,0},
        ['/']=new byte[]{1,1,2,4,8,16,16},['_']=new byte[]{0,0,0,0,0,0,31},[' ']=new byte[]{0,0,0,0,0,0,0},['(']=new byte[]{2,4,8,8,8,4,2},[')']=new byte[]{8,4,2,2,2,4,8},
    };
    static void Burn(Color[] img, int w, int h, int x0, int yTop, string text, int scale)
    {
        int x = x0;
        foreach (var ch in text.ToUpperInvariant())
        {
            if (!Font.TryGetValue(ch, out var g)) g = Font[' '];
            for (int r = 0; r < 7; r++) for (int c = 0; c < 5; c++)
                {
                    bool on = ((g[r] >> (4 - c)) & 1) == 1;
                    for (int sy = 0; sy < scale; sy++) for (int sx = 0; sx < scale; sx++)
                        {
                            int px = x + c * scale + sx, py = h - 1 - (yTop + r * scale + sy);
                            if (px >= 0 && px < w && py >= 0 && py < h) img[py * w + px] = on ? new Color(1, 1, 0, 1) : new Color(0, 0, 0, 1);
                        }
                }
            x += 6 * scale;
        }
    }

    [Serializable] class TargetJson { public DProf darkening_profile_above_pupil; }
    [Serializable] class DProf { public int start_row; public float[] mean_gray; }


    // picture-space accessor (1451 x 1080, mirrored like the SMI video, y down) over an image of size w x h
    public class Pic
    {
        public float[] v; public int w, h; public bool unity;   // unity: row 0 = bottom, unmirrored (a render)
        public float At(float xp, float yp)
        {
            int x, y;
            if (unity) { x = Mathf.Clamp(Mathf.RoundToInt((W0 - 1 - xp) * w / W0), 0, w - 1); y = Mathf.Clamp(Mathf.RoundToInt((H0 - 1 - yp) * h / H0), 0, h - 1); }
            else { x = Mathf.Clamp(Mathf.RoundToInt(xp * w / W0), 0, w - 1); y = Mathf.Clamp(Mathf.RoundToInt(yp * h / H0), 0, h - 1); }
            return v[y * w + x];
        }
        // iris below the pupil (target-relative; BN: rows 775-860, cols 491-641)
        public float IrisBelow()
        {
            int y0 = Mathf.RoundToInt(PupilPic.y + PupilR + 0.045f * Rl), y1 = Mathf.RoundToInt(Mathf.Min(PupilPic.y + PupilR + 0.26f * Rl, LimbusPic.y + 0.9f * Rl));
            int x0 = Mathf.RoundToInt(PupilPic.x - 0.19f * Rl), x1 = Mathf.RoundToInt(PupilPic.x + 0.19f * Rl);
            var l = new List<float>(); for (int y = y0; y < y1; y += 2) for (int x = x0; x < x1; x += 2) l.Add(At(x, y)); l.Sort(); return Mathf.Max(1e-9f, l[l.Count / 2]);
        }
        // pupil-column darkening profile: from the row above the pupil top upward, cols pupil x +- 0.19 limbus R
        public float[] ColProfile()
        {
            int top = Mathf.RoundToInt(PupilPic.y - PupilR) - 1, n = Mathf.Max(10, top); int x0 = Mathf.RoundToInt(PupilPic.x - 0.19f * Rl), x1 = Mathf.RoundToInt(PupilPic.x + 0.19f * Rl);
            var r = new float[n]; float k = IrisBelow(); for (int i = 0; i < n; i++) { float s = 0; for (int x = x0; x <= x1; x++) s += At(x, top - i); r[i] = s / (x1 - x0 + 1) / k; } return r;
        }
        // band under the lid margin at column x: margin = darkest (smoothed) row in the lid zone; profile y0-30..y0+120 / median(y0+90..y0+120)
        public (int y0, float min, int width) Band(int x)
        {
            int Hh = Mathf.RoundToInt(H0);
            var c = new float[Hh]; for (int y = 0; y < Hh; y++) { float s = 0; for (int dx = -6; dx <= 6; dx++) s += At(x + dx, y); c[y] = s / 13f; }
            var sm = new float[Hh]; for (int y = 4; y < Hh - 4; y++) { float s = 0; for (int d = -4; d <= 4; d++) s += c[y + d]; sm[y] = s / 9f; }
            int lo = Mathf.Max(10, Mathf.RoundToInt(LidYc - 0.27f * Rl));
            int hi = Mathf.Abs(x - PupilPic.x) < 1.05f * PupilR ? Mathf.RoundToInt(PupilPic.y - PupilR) - 3 : Mathf.RoundToInt(PupilPic.y + 0.04f * Rl);
            hi = Mathf.Clamp(hi, lo + 5, Hh - 130);
            int y0 = lo; for (int y = lo; y < hi; y++) if (sm[y] < sm[y0]) y0 = y;
            var refL = new List<float>(); for (int y = y0 + 90; y <= Mathf.Min(Hh - 5, y0 + 120); y++) refL.Add(sm[y]); refL.Sort(); float rf = Mathf.Max(1e-9f, refL[refL.Count / 2]);
            float mn = 9; int wdt = 0; for (int y = Mathf.Max(4, y0 - 30); y <= Mathf.Min(Hh - 5, y0 + 120); y++) { float q = sm[y] / rf; mn = Mathf.Min(mn, q); if (q < 0.8f) wdt++; }
            return (y0, mn, wdt);
        }
    }

    static IEnumerable Sweep(In a, JobContext ctx, Camera cam, HeadRigState st, MeshFilter lashMf, List<(string, Vector3)> leds, Vector3[] gP, Vector3[] gR, Func<bool, Light[]> makeLeds, Collider headCol, Transform root)
    {
        // target (BN f531)
        var tt = new Texture2D(2, 2); tt.LoadImage(File.ReadAllBytes(a.targetPng));
        var tp = tt.GetPixels32(); var tv = new float[tp.Length]; for (int i = 0; i < tp.Length; i++) tv[i] = tp[(tt.height - 1 - i / tt.width) * tt.width + i % tt.width].r;   // row 0 = top
        var real = new Pic { v = tv, w = tt.width, h = tt.height, unity = false };
        var realProf = real.ColProfile();
        var BandCols = BandColsFor();
        var realBand = BandCols.Select(x => real.Band(x)).ToArray();
        var rows = new List<string> { "| # | LED d (mm) | variant | ambient (share of iris-below) | profile RMSE 0-150 px | @0 | @60 | @150 | " + string.Join(" | ", BandCols.Select(x => $"x{x} min/width")) + " | score |",
                                      "|---|---|---|---|---|---|---|---|" + string.Concat(BandCols.Select(_ => "---|")) + "---|",
                                      $"| BN | - | real | - | 0 | {realProf[3]:F2} | {realProf[60]:F2} | {realProf[150]:F2} | " + string.Join(" | ", realBand.Select(b => $"{b.min:F2}/{b.width}")) + " | - |" };
        var csv = new List<string> { "idx,d_mm,variant,ambient,rmse,p0,p60,p150," + string.Join(",", BandCols.Select(x => $"min{x},w{x}")) + ",score" };
        var dists = a.sweepDistances.Split(',').Select(x => float.Parse(x, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        var vars = a.sweepVariants.Split(',');
        int tw = 240, th = 179, cols = vars.Length, rowsN = dists.Length; var sheet = new Color[cols * tw * rowsN * th];
        int idx = 0; float best = 1e9f; string bestTag = "";
        // weak ambient: uniform-sky diffuse light (gradient sky, all white, dynamic ambient), rendered once per variant with
        // the LEDs off; light is linear, so render = LEDs + w * ambient, with w fitted per row on a grid (C#)
        var ambGrid = a.ambientGrid.Split(',').Select(x => float.Parse(x, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        var ambient = new Dictionary<string, float[]>();
        var gvol = root.GetComponentsInChildren<Volume>().First(vv => vv.name == "GlobalVolume");
        var gprof = gvol.sharedProfile = UnityEngine.Object.Instantiate(gvol.sharedProfile);
        gprof.TryGet<VisualEnvironment>(out var venv);
        var gsky = gprof.Add<GradientSky>(true); gsky.top.Override(Color.white); gsky.middle.Override(Color.white); gsky.bottom.Override(Color.white); gsky.multiplier.Override(1f);
        foreach (var v in vars)
        {
            SetVariant(v, st, lashMf);
            venv.skyType.Override((int)SkyType.Gradient);
            var pxA = HdrpUtil.RenderFloat(cam, a.width, a.height, a.sweepAccum);
            ambient[v] = pxA.Select(c => 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b).ToArray();
            venv.skyType.Override(0);
            yield return null;
        }
        for (int di = 0; di < dists.Length; di++)
            for (int vi = 0; vi < vars.Length; vi++)
            {
                string v = vars[vi]; float d = dists[di];
                string slidNote = "";
                for (int i = 0; i < 2; i++) { leds[i] = (leds[i].Item1, LedOnRay(gP[i], gR[i], d, headCol, root, out bool sl)); if (sl) slidNote += (i == 0 ? "N" : "T") + $"@{(leds[i].Item2 - gP[i]).magnitude:F1}"; }
                SetVariant(v, st, lashMf);
                var lights = makeLeds(v != "flat");
                var px = HdrpUtil.RenderFloat(cam, a.width, a.height, a.sweepAccum);
                foreach (var L in lights) UnityEngine.Object.DestroyImmediate(L.gameObject);
                var lumL = px.Select(c => 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b).ToArray();
                float iL = new Pic { v = lumL, w = a.width, h = a.height, unity = true }.IrisBelow(), iA = new Pic { v = ambient[v], w = a.width, h = a.height, unity = true }.IrisBelow();
                Pic pic = null; float[] prof = null; (int y0, float min, int width)[] band = null; float rmse = 0, bandErr = 0, score = 1e9f, wBest = 0;
                foreach (var wa in ambGrid)
                {
                    float g = wa * iL / Mathf.Max(1e-9f, iA);
                    var lum = new float[lumL.Length]; for (int i = 0; i < lum.Length; i++) lum[i] = lumL[i] + g * ambient[v][i];
                    var pc = new Pic { v = lum, w = a.width, h = a.height, unity = true };
                    var pr = pc.ColProfile(); var bd = BandCols.Select(x => pc.Band(x)).ToArray();
                    float rm = Mathf.Sqrt(Enumerable.Range(0, Mathf.Min(151, Mathf.Min(pr.Length, realProf.Length))).Average(i => (pr[i] - realProf[i]) * (pr[i] - realProf[i])));
                    float be = Enumerable.Range(0, BandCols.Length).Average(i => Mathf.Abs(bd[i].min - realBand[i].min) + Mathf.Abs(bd[i].width - realBand[i].width) / 60f);
                    if (rm + be < score) { score = rm + be; rmse = rm; bandErr = be; pic = pc; prof = pr; band = bd; wBest = wa; }
                }
                if (v == "full" && score < best) { best = score; bestTag = $"d={d}, ambient {wBest}"; }
                rows.Add($"| {idx} | {d}{(slidNote != "" ? " (skin: " + slidNote + ")" : "")} | {v} | {wBest} | {rmse:F3} | {prof[3]:F2} | {prof[60]:F2} | {prof[150]:F2} | " + string.Join(" | ", band.Select(b => $"{b.min:F2}/{b.width}")) + $" | {score:F3} |");
                csv.Add($"{idx},{d},{v},{wBest},{rmse:F4},{prof[3]:F3},{prof[60]:F3},{prof[150]:F3}," + string.Join(",", band.Select(b => $"{b.min:F3},{b.width}")) + $",{score:F4}");
                // contact sheet tile (mirrored like the SMI picture, gain = iris below -> 83/255)
                float k = 83f / 255f / pic.IrisBelow();
                if (!string.IsNullOrEmpty(a.liveDir))
                {
                    int lw = 726, lh = 540; var img = new Color[2 * lw * lh];
                    float kr = 83f / 255f / real.IrisBelow();
                    for (int yy = 0; yy < lh; yy++) for (int xx = 0; xx < lw; xx++)
                    {
                        float xp = xx * W0 / lw, yp = (lh - 1 - yy) * H0 / lh;
                        float gr = Mathf.Clamp01(real.At(xp, yp) * kr), gs = Mathf.Clamp01(pic.At(xp, yp) * k);
                        img[yy * 2 * lw + xx] = new Color(gr, gr, gr, 1); img[yy * 2 * lw + lw + xx] = new Color(gs, gs, gs, 1);
                    }
                    string label = $"{idx} D={d} MM {v} AMB {wBest} SCORE {score:F2}";
                    Burn(img, 2 * lw, lh, 8, 8, "BN F531 (TARGET)", 2); Burn(img, 2 * lw, lh, lw + 8, 8, label, 2);
                    Burn(img, 2 * lw, lh, lw + 8, 30, $"P0 {prof[3]:F2} P60 {prof[60]:F2} P150 {prof[150]:F2} (BN {realProf[3]:F2} {realProf[60]:F2} {realProf[150]:F2})", 2);
                    var lt = new Texture2D(2 * lw, lh, TextureFormat.RGB24, false); lt.SetPixels(img); lt.Apply();
                    JobFiles.WriteAtomic(Path.Combine(a.liveDir, "live.png"), lt.EncodeToPNG());
                    File.AppendAllText(Path.Combine(a.liveDir, "live_log.txt"), $"{DateTime.Now:HH:mm:ss} #{idx} d={d}mm {v} score={score:F3} rmse={rmse:F3} p0={prof[3]:F2} p60={prof[60]:F2} p150={prof[150]:F2} | " + string.Join(" ", BandCols.Select((x, j) => $"x{x}:{band[j].min:F2}/{band[j].width}")) + "\n");
                    Live?.Invoke(lt, $"#{idx}  LED d={d} mm  {v}   score {score:F3}  (profile RMSE {rmse:F3}, band err {bandErr:F3})");
                }
                for (int ty = 0; ty < th; ty++) for (int tx = 0; tx < tw; tx++)
                {
                    float g = Mathf.Clamp01(pic.At(tx * W0 / tw, (th - 1 - ty) * H0 / th) * k);
                    sheet[((rowsN - 1 - di) * th + ty) * (cols * tw) + vi * tw + tx] = new Color(g, g, g, 1);   // row 0 of the sheet = first distance at the top
                }
                ctx.Progress((idx + 1f) / (dists.Length * vars.Length), $"sweep {idx}: d={d} {v} score {score:F3}");
                idx++;
                yield return null;
            }
        // occluder sanity check once (middle distance, full)
        rows.Add(""); rows.Add($"best full variant: {bestTag} (score {best:F3}); score = profile RMSE (0-150 px above the pupil, / iris below) + mean over the 6 columns of |band min diff| + |band width diff|/60");
        rows.Add($"contact sheet {a.tag}_sweep_sheet.png: rows = LED distance {a.sweepDistances} mm (top to bottom), columns = {a.sweepVariants}");
        File.WriteAllLines(Path.Combine(a.outDir, a.tag + "_sweep.md"), rows); File.WriteAllLines(Path.Combine(a.outDir, a.tag + "_sweep.csv"), csv);
        var sh = new Texture2D(cols * tw, rowsN * th, TextureFormat.RGB24, false); sh.SetPixels(sheet); sh.Apply();
        File.WriteAllBytes(Path.Combine(a.outDir, a.tag + "_sweep_sheet.png"), sh.EncodeToPNG());
    }

    static Texture2D LoadPng(string path, bool linear)
    {
        var t = new Texture2D(2, 2, TextureFormat.RGBA32, true, linear); t.LoadImage(File.ReadAllBytes(path)); t.wrapMode = TextureWrapMode.Clamp; t.Apply(true); return t;
    }

    // disc in the object xy plane facing +z with planar UVs (u, v) = 0.5 + 0.5 (x, y) / r
    static Mesh UvDisc(float r, int n, float scale = 1f)
    {
        // radius r * scale; the texture's unit circle (the limbus) stays at r; outside it the texture is sclera grey
        var V = new List<Vector3> { Vector3.zero }; var U = new List<Vector2> { new Vector2(0.5f, 0.5f) }; var T = new List<int>();
        for (int i = 0; i <= n; i++) { float an = 2 * Mathf.PI * i / n; V.Add(new Vector3(r * scale * Mathf.Cos(an), r * scale * Mathf.Sin(an), 0)); U.Add(new Vector2(0.5f + 0.5f * scale * Mathf.Cos(an) / 1.2f, 0.5f + 0.5f * scale * Mathf.Sin(an) / 1.2f)); }
        for (int i = 1; i <= n; i++) { T.Add(0); T.Add(i + 1); T.Add(i); }
        U[0] = new Vector2(0.5f, 0.5f);
        var m = new Mesh(); m.SetVertices(V); m.SetUVs(0, U); m.SetTriangles(T, 0); m.RecalculateNormals();
        if (m.normals[0].z < 0) { for (int i = 0; i < T.Count; i += 3) { int x = T[i + 1]; T[i + 1] = T[i + 2]; T[i + 2] = x; } m.SetTriangles(T, 0); m.RecalculateNormals(); }
        m.RecalculateTangents(); return m;
    }

    // prolate conic cornea in the Eye frame (axis -z, apex at z = -apexDist): sag s(h) with (1+Q) s^2 - 2 R s + h^2 = 0
    public static Mesh ConicCap(float R, float Q, float apexDist, float hMax, int nr, int na)
    {
        var V = new List<Vector3>(); var T = new List<int>();
        float Sag(float h) => (R - Mathf.Sqrt(Mathf.Max(0, R * R - (1 + Q) * h * h))) / (1 + Q);
        V.Add(new Vector3(0, 0, -apexDist));
        for (int i = 1; i <= nr; i++) { float h = hMax * i / nr; for (int j = 0; j < na; j++) { float an = 2 * Mathf.PI * j / na; V.Add(new Vector3(h * Mathf.Cos(an), h * Mathf.Sin(an), -apexDist + Sag(h))); } }
        for (int j = 0; j < na; j++) { T.Add(0); T.Add(1 + j); T.Add(1 + (j + 1) % na); }
        for (int i = 1; i < nr; i++) for (int j = 0; j < na; j++)
        {
            int a0 = 1 + (i - 1) * na + j, a1 = 1 + (i - 1) * na + (j + 1) % na, b0 = a0 + na, b1 = a1 + na;
            T.AddRange(new[] { a0, b0, a1, a1, b0, b1 });
        }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals();
        if (m.normals[0].z > 0) { for (int i = 0; i < T.Count; i += 3) { int x = T[i + 1]; T[i + 1] = T[i + 2]; T[i + 2] = x; } m.SetTriangles(T, 0); m.RecalculateNormals(); }   // outward = toward -z at the apex
        m.RecalculateBounds(); return m;
    }

    // upper lashes as hair strands (RIT-Eyes uses strands): roots along the upper lid margin (from Gawain's upper card
    // roots, interpolated in x), each a thin camera-facing ribbon tapering to the tip, leaving forward (-z) and drooping
    // down by lashDroopDeg, with a slight curl; lower cards kept.
    public static List<Vector3> LastLashRoots = new List<Vector3>();   // upper-lash root points of the last Strands (lash-mesh local)
    static void Strands(Mesh m, In a, out int nCardsIn, out int nOut)
    {
        var v = m.vertices; var t = m.triangles; var uvIn = m.uv;
        var parent = Enumerable.Range(0, v.Length).ToArray();
        int Find(int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
        for (int i = 0; i < t.Length; i += 3) { int r0 = Find(t[i]); parent[Find(t[i + 1])] = r0; parent[Find(t[i + 2])] = r0; }
        var groups = Enumerable.Range(0, v.Length).GroupBy(Find).ToDictionary(gr => gr.Key, gr => gr.ToArray());
        nCardsIn = groups.Count;
        var roots = new List<Vector3>(); var keepTris = new List<int>();
        var rootOf = groups.ToDictionary(kv => kv.Key, kv => v[kv.Value.OrderBy(i => v[i].magnitude).First()]);
        for (int i = 0; i < t.Length; i += 3) { var r = rootOf[Find(t[i])]; if (r.y <= 1.0f) keepTris.AddRange(new[] { t[i], t[i + 1], t[i + 2] }); }
        foreach (var kv in rootOf) if (kv.Value.y > 1.0f) roots.Add(kv.Value);
        roots = roots.OrderBy(r => r.x).ToList(); LastLashRoots = new List<Vector3>(roots);
        var V = new List<Vector3>(v); var UV = new List<Vector2>(uvIn.Length == v.Length ? uvIn : new Vector2[v.Length]); var T = new List<int>(keepTris);
        var rng = new System.Random(11 + a.lashSeed);
        int segs = 10;
        for (int k = 0; k < a.lashStrands && roots.Count > 1; k++)
        {
            float f = (k + (float)rng.NextDouble()) / a.lashStrands * (roots.Count - 1); int i0 = Mathf.Min((int)f, roots.Count - 2);
            var root = Vector3.Lerp(roots[i0], roots[i0 + 1], f - i0) + new Vector3(0, (float)(rng.NextDouble() - 0.5) * 0.3f, 0);
            float L = a.lashStrandLen * (0.75f + 0.5f * (float)rng.NextDouble());
            if (a.lashShape == "curlup")
            {
                // rows behind the lash line (into the lid, +z), longest centrally, take-off below horizontal, curl up
                int row = k % Mathf.Max(1, a.lashRows); float xmid = 0.5f * (roots[0].x + roots[roots.Count - 1].x), xh = Mathf.Max(1f, 0.5f * (roots[roots.Count - 1].x - roots[0].x));
                float xn = (root.x - xmid) / xh; L = a.lashStrandLen * (1f + a.lashCentralBoost * (1f - xn * xn)) / (1f + a.lashCentralBoost * 0.66f) * (0.85f + 0.3f * (float)rng.NextDouble());
                root += new Vector3(0, -0.15f * row / Mathf.Max(1, a.lashRows - 1), a.lashRowDepth * row / Mathf.Max(1, a.lashRows - 1));
                float yawC = (float)(rng.NextDouble() * 2 - 1) * 10f * Mathf.Deg2Rad + xn * 25f * Mathf.Deg2Rad;              // fan out toward the canthi
                float wN = xn < 0 ? Mathf.SmoothStep(0, 1, Mathf.InverseLerp(a.lashNasalFrom, 1f, -xn)) : 0f;   // nasal = -x (left eye)
                float tk = Mathf.Lerp(a.lashTakeoffDeg, a.lashNasalTakeoffDeg, wN), tp = Mathf.Lerp(a.lashTipDeg, a.lashNasalTipDeg, wN);
                yawC -= wN * a.lashNasalYawDeg * Mathf.Deg2Rad;
                float th0 = -(tk + (float)(rng.NextDouble() * 2 - 1) * 8f), th1 = tp + (float)(rng.NextDouble() * 2 - 1) * 12f;
                Vector3 Dir(float thDeg) { float th = thDeg * Mathf.Deg2Rad; return new Vector3(Mathf.Sin(yawC) * Mathf.Cos(th), Mathf.Sin(th), -Mathf.Cos(yawC) * Mathf.Cos(th)); }
                int b0 = V.Count; var pc = root;
                for (int sgi = 0; sgi <= segs; sgi++)
                {
                    float s0 = (float)sgi / segs; var tan = Dir(Mathf.Lerp(th0, th1, s0));
                    var s1 = Vector3.Cross(tan, Vector3.up).normalized; var s2 = Vector3.Cross(tan, s1).normalized;   // two crossed ribbons: visible from any view
                    float w = a.lashStrandWidth * (1f - 0.7f * s0) * 0.5f;
                    V.Add(pc - s1 * w); V.Add(pc + s1 * w); V.Add(pc - s2 * w); V.Add(pc + s2 * w);
                    UV.Add(new Vector2(0, s0)); UV.Add(new Vector2(1, s0)); UV.Add(new Vector2(0, s0)); UV.Add(new Vector2(1, s0));
                    if (sgi < segs) pc += Dir(Mathf.Lerp(th0, th1, (sgi + 0.5f) / segs)) * (L / segs);
                }
                for (int sgi = 0; sgi < segs; sgi++) for (int rb = 0; rb < 2; rb++) { int q = b0 + 4 * sgi + 2 * rb; T.AddRange(new[] { q, q + 4, q + 1, q + 1, q + 4, q + 5 }); }
                continue;
            }
            float droop = (a.lashDroopDeg + (float)(rng.NextDouble() * 2 - 1) * 12f) * Mathf.Deg2Rad;
            float yaw = (float)(rng.NextDouble() * 2 - 1) * 12f * Mathf.Deg2Rad + root.x * 0.02f;          // fan out toward the canthi
            var d0 = new Vector3(Mathf.Sin(yaw) * Mathf.Cos(droop), -Mathf.Sin(droop), -Mathf.Cos(yaw) * Mathf.Cos(droop));
            var curl = Vector3.up * a.lashCurl * (0.5f + (float)rng.NextDouble());
            int baseI = V.Count;
            for (int sgi = 0; sgi <= segs; sgi++)
            {
                float s = (float)sgi / segs; var pnt = root + L * (s * d0 + s * s * curl);
                var tan = (d0 + 2 * s * curl).normalized; var side = Vector3.Cross(tan, Vector3.forward).normalized;   // ribbon faces the camera (-z)
                float w = a.lashStrandWidth * (1f - 0.8f * s) * 0.5f;
                V.Add(pnt - side * w); V.Add(pnt + side * w); UV.Add(new Vector2(0, s)); UV.Add(new Vector2(1, s));
            }
            for (int sgi = 0; sgi < segs; sgi++) { int q = baseI + 2 * sgi; T.AddRange(new[] { q, q + 2, q + 1, q + 1, q + 2, q + 3 }); }
        }
        nOut = a.lashStrands;
        m.Clear(); m.indexFormat = IndexFormat.UInt32; m.SetVertices(V); m.SetUVs(0, UV); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds(); m.RecalculateTangents();
    }
    [Serializable] class BuildInfo { public float irisZ, irisR, apexR; }
    static Color Gray(float v) => new Color(v, v, v, 1);
    // per-LED beam aim point (rig frame, mm): default the corneal apex raised by aimUpMm
    static Vector3 AimPoint(In a, int i) { var v = i == 0 ? a.aimNasal : a.aimTemporal; return new Vector3(v.x, v.y < -900f ? a.aimUpMm : v.y, -13.85f); }
    static Mesh DoubleSided(Mesh m)
    {
        var d = new Mesh { indexFormat = IndexFormat.UInt32, name = m.name + "_2sided" }; d.SetVertices(m.vertices); var t = m.triangles; var t2 = new List<int>(t);
        for (int i = 0; i < t.Length; i += 3) t2.AddRange(new[] { t[i], t[i + 2], t[i + 1] });
        d.SetTriangles(t2, 0); d.RecalculateBounds(); return d;
    }

    // lash cards = connected components of the lash mesh. Upper-lid cards (root above the eye centre): rotated toward
    // -y (down) about the axis cross(dir, down) by tiltDeg, scaled by lashLength about the root, duplicated lashDup
    // times with random tilt/twist jitter and a small shift along the lid. Lower lashes unchanged.
    static void LashEdit(Mesh m, In a, out int nCards, out int nAfter)
    {
        var v = m.vertices; var uv = m.uv; var n = m.normals; var t = m.triangles;
        var parent = Enumerable.Range(0, v.Length).ToArray();
        int Find(int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
        for (int i = 0; i < t.Length; i += 3) { int r0 = Find(t[i]); parent[Find(t[i + 1])] = r0; parent[Find(t[i + 2])] = r0; }
        // weld coincident positions too (cards may be split by UV seams)
        var groups = Enumerable.Range(0, v.Length).GroupBy(Find).Select(gr => gr.ToArray()).ToList();
        nCards = groups.Count;
        var V = new List<Vector3>(); var UV = new List<Vector2>(); var N = new List<Vector3>(); var T = new List<int>();
        var rng = new System.Random(7);
        var triByGroup = new Dictionary<int, List<int>>();
        for (int i = 0; i < t.Length; i += 3) { int gr = Find(t[i]); if (!triByGroup.TryGetValue(gr, out var l)) triByGroup[gr] = l = new List<int>(); l.Add(i); }
        int cards = 0;
        foreach (var gr in groups)
        {
            int key = Find(gr[0]); if (!triByGroup.ContainsKey(key)) continue;
            var root = gr.OrderBy(i => v[i].magnitude).First();          // the lash base is the card point nearest the eye centre
            Vector3 r0 = v[root]; var tip = gr.OrderByDescending(i => (v[i] - r0).sqrMagnitude).First();
            bool upper = r0.y > 1.0f;
            int copies = upper ? 1 + a.lashDup : 1;
            for (int c = 0; c < copies; c++)
            {
                Quaternion q = Quaternion.identity; float s = 1f; Vector3 shift = Vector3.zero;
                if (upper)
                {
                    var dir = (v[tip] - r0).normalized; var axis = Vector3.Cross(dir, Vector3.down);
                    if (axis.sqrMagnitude < 1e-6f) axis = Vector3.right; axis.Normalize();
                    float jt = c == 0 ? 0 : (float)(rng.NextDouble() * 2 - 1) * a.lashJitterDeg;
                    float tw = c == 0 ? 0 : (float)(rng.NextDouble() * 2 - 1) * a.lashJitterDeg;
                    q = Quaternion.AngleAxis(tw, dir) * Quaternion.AngleAxis(a.lashTiltDeg + jt, axis);
                    s = a.lashLength * (c == 0 ? 1f : 0.85f + 0.3f * (float)rng.NextDouble());
                    if (c > 0) shift = new Vector3((float)(rng.NextDouble() * 2 - 1) * 0.35f, 0, 0);
                }
                var map = new Dictionary<int, int>();
                foreach (var i in gr) { map[i] = V.Count; V.Add(r0 + shift + q * ((v[i] - r0) * s)); UV.Add(uv.Length == v.Length ? uv[i] : Vector2.zero); N.Add(n.Length == v.Length ? q * n[i] : Vector3.up); }
                foreach (var ti in triByGroup[key]) { T.Add(map[t[ti]]); T.Add(map[t[ti + 1]]); T.Add(map[t[ti + 2]]); }
                cards++;
            }
        }
        nAfter = cards;
        m.Clear(); m.indexFormat = IndexFormat.UInt32; m.SetVertices(V); m.SetUVs(0, UV); m.SetNormals(N); m.SetTriangles(T, 0); m.RecalculateBounds(); m.RecalculateTangents();
    }
}
