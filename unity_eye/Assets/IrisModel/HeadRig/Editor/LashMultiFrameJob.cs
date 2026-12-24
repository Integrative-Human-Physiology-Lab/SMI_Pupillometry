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
    [Serializable] public class Frame { public int frame; public float pupilX, pupilY; public float[] lidX, lidY; public float squint = -1f, weight = -999f; public float pupilRmm = -1f; public float sectorDeg = 0f, sectorWidthDeg = 0f, sectorMm = 0f; }   // sector*: GROUND-TRUTH local margin change (step 4b): r(phi) = pupilRmm + sectorMm x raised-cosine window of full width sectorWidthDeg about Eye-frame angle sectorDeg (IrisMorph Profile drive)   // pupilRmm > 0: per-frame TRUE pupil radius (IrisMorph)   // squint/weight >= given: lid pose fixed (no refit)
    // a detected real lash (strands3): picture-px polyline from the ROOT (on the lash line) outward
    [Serializable] public class SeedLash { public int frame; public float[] x, y; }
    // a MEASURED 3D lash (2026-12-22, for LASH_MATCH/depth): polyline from the ROOT (on the lash line) to the tip, in mm, in the
    // RIG frame (st.transform local = the frame of <tag>_geom.json x 1000: eye centre at the origin, gaze-independent, lid-bound)
    // or the EYE frame (st.eye local, rotates with gaze) or world; frame = clip frame it belongs to (-1 = every frame).
    // width / widthTip: ribbon width at root / tip (mm; < 0 -> seedWidthMm and 25 % of it); transmit: NIR transmission of the
    // hair (0 opaque .. 1 invisible), drawn as alpha 1 - transmit (binned to 0.05).
    [Serializable] public class Lash3D { public int frame = -1; public string id = ""; public float[] x, y, z; public float width = -1f, widthTip = -1f, transmit = 0f; }
    [Serializable] public class Lash3DFile { public string space = "rig"; public string source = ""; public Lash3D[] lashes = new Lash3D[0]; }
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
        public float[] hangFrac = { 0f, 0f, 0f, 0f, 0f };   // 2026-12-22: 0 - of 192 rooted real BN lashes (LASH_MATCH/depth stage A, 6 frames) NONE hangs (tip below root); the old 0.05/0.1/0.15 drew lashes hanging ~5 mm over the cornea (the dark line over the image-right iris)   // fraction of lashes hanging (take-off drawn ~ -40 deg) per segment
        public float[] squintGrid = { 20f, 40f, 60f, 80f, 100f };
        public float[] marginFourierA = new float[0], marginFourierPhaseDeg = new float[0];   // GROUND TRUTH asymmetry (step 4): IrisMorph Fourier drive, k = 1..6 amplitudes (mm, TRUE margin) and phases (deg, Eye-frame angle: 0 = +x = subject's left, ccw, +y up); k = 0 = the frame's pupilRmm
        public int ptSpp = 0, ptBounces = 4;   // > 0: the FULL render is HDRP PATH-TRACED (spp samples, ptBounces bounces: inter-reflected light computed, no indirect share to tune); nolash / mask stay raster
        public float lowerLidY = -1f;   // > 0: MEASURED lower-lid border (picture px) at the pupil column; lwr_lid_dn/up blendshape bisected so the model's lower lid edge lands there (the head's default lower lid covered BN's lower iris)
        public float goggleShiftMm = 0f;   // PER-PERSON EYE POSE in the SHARED goggle rig: camera + LEDs (one rigid goggle frame for everyone) moved this far toward the eye along the camera axis (person-specific magnification comes from eye distance, not from camera intrinsics)
        public bool refractIris = true; public float aimPupilX = -1f, aimPupilY = -1f;   // > 0: camera re-aimed ONCE (first frame) so the model's virtual pupil centre lands on this real pupil-blob centre (picture px)
         public float camMag = 1f, irisBase = 0.5f; public bool anatomicalEye = true; public string irisTexture = ""; public string hideRenderers = ""; public string irisModel = ""; public float eyeScale = 1f; public bool goggleDark = false; public SeedLash[] seedLashes = new SeedLash[0]; public float seedWidthMm = 0.09f, seedTakeoffDeg = 20f; public bool reflections = true; public bool marginStrip = true, stripShadows = true, stripPullUp = true; public bool marginCorrect = false; public float marginMaxMm = 4f, marginFalloffMm = 4f;   // per-column lid-margin correction (see MarginCorrect)
        public bool ptHideCornea = true;    // 2026-12-22: in PATH-TRACED shots the cornea surface is left out of light transport: HDRP's path tracer cannot connect the small LED spheres through a transparent surface (next-event shadow rays are blocked; refracted paths are caustics), so the iris got NO direct LED light (f305 2-bounce: lower iris 0.0000 with the cornea, 0.0347 without). The iris is drawn at its virtual image and lit unrefracted (the raster convention); cost: no corneal glints / ~2.5 % Fresnel reflection in PT shots
        public bool goggleEnclosure = false; public float enclosureAlbedo = 0.07f, enclosureFrontMm = 92f;   // black goggle interior (black plastic NIR ~5-10 %): what the eye sees through the 45-deg hot mirror is the mirror image of the black temple box around the (virtual) camera; the goggle body blocks the room. A box open toward the head, front face just behind the camera
        // INVERSE LIGHTING (2026-12-22, Valentin: the LED positions were never observed): basisLights = flattened xyz (RIG frame, mm) of
        // candidate sources fixed in the goggle frame; per frame every candidate is rendered ALONE (isotropic point source, 1 cd,
        // radius basisRadiusMm, ray-traced shadows; the fitted LEDs off) into a LINEAR luminance f{frame}_B{i:03}.f32 (+ the no-lash
        // twin if basisNolash). customLightPos / customLightCd (rig mm / candela): the SOLVED lighting replaces the fitted LEDs.
        public float[] basisLights = new float[0]; public float basisRadiusMm = 1.0f; public bool basisNolash = false, basisOnly = true, basisPT = false;
        public float[] basisArea = new float[0]; public float basisAreaNits = 1f; public int basisAvg = 1; public bool basisAreaFilter = true;   // EXTENDED basis sources: per source x, y, z (rig mm), width, height (mm): an HDRP RECTANGLE area light facing the globe centre (luminance basisAreaNits), ray-traced area shadows (32 samples, HDRP shadow filter if basisAreaFilter); written f{frame}_A{i:03}.f32 (+ _nolash), each the mean of basisAvg shots (ray-traced shadow noise)
        public float maxShadowDistanceMm = -1f;   // > 0: HDShadowSettings.maxShadowDistance overridden in every volume for this job (the default profile has 150 = mm: punctual lights farther than that from the camera got NO shadows, e.g. a source at 364 mm)
        public float[] basisCd = new float[0];   // per basis source intensity (cd; default 1): far sources need ~ (r / 33 mm)^2 x LED cd or the linear shot sits at the float floor
        public string basisNoShadowFrom = ""; public bool basisIsolate = false;   // basis shots only: renderers whose name (or parent name) contains one of these comma keys cast no shadow (e.g. goggle enclosure / temple box / room that would block a far source), and with basisIsolate every other Light is off (the basis image = that source alone)
        public bool basisLedShot = false;   // 2026-12-22 (light-source test): with basisLights, ALSO one LINEAR shot of the fitted glint LEDs alone (as they are) f{frame}_LED.f32 (+ _LED_nolash.f32 if basisNolash), so solved extra sources can be superposed on the LEDs in linear light   // basisPT: path-traced basis (ptSpp samples; corneal reflections of the lashes need the cornea in PT -> set ptHideCornea false)
        public float[] customLightPos = new float[0], customLightCd = new float[0]; public float customLightRadiusMm = 1.0f;
        public float ledSpotDeg = 150f, ledInnerDeg = 40f;   // LED beam (HDRP spot, full outer angle / inner angle, aimed at the corneal apex). Unknown part: bracket. A ~30 deg FWHM emitter ~ outer 60 / inner 0 (smooth falloff reaches ~0.5 at 15 deg)
        public float marginAlbedoScale = 1f;   // margin tissue albedo relative to the adjacent lid skin (wet mucocutaneous margin / mucosa is darker in NIR than skin)
        public bool hideOldMargin = true;   // the rig's LidMargin block + meniscus (ShadowMatchJob, built ONCE at the rig's default lid pose) hidden while the per-frame strip is on: it hung below the measured border as a dark slab / black PT wedge over the iris (f80)
        public bool ptNolash = false;       // with ptSpp > 0: the NO-LASH shot is path-traced too (shadow ratio full / nolash from one renderer)
        public string lashes3dFile = ""; public string lashes3dSpace = "rig"; public Lash3D[] lashes3d = new Lash3D[0];   // measured 3D lashes (file: Lash3DFile json; inline: lashes3d + lashes3dSpace); replace parametric / seeded lashes on their frames
        public bool ledShadows = true, ledRtShadows = true; public string noShadowFrom = "";   // diagnostics: comma list of object-name substrings whose renderers stop casting shadows   // diagnostics: LED shadows off / shadow maps instead of ray tracing
        public float[] bend = { 0f, 0f, 0f, 0f, 0f };   // per segment LATERAL bend (deg over the lash, random sign per lash): curly lashes (2D prior: median |turn| of the detected real strands)
        public bool tubes = true; public int tubeSides = 6;   // lashes as round TUBES (shadow width = diameter from every LED direction) instead of camera-facing ribbons (~20 % narrow toward the LEDs)
        public bool fullOnly = false;   // statistics runs: only the full shot (no no-lash / mask / reflection / raster twin)
        public bool meniscus = false; public float menHmm = 0.25f, menArcMm = 0.32f, menIor = 1.336f;   // tear meniscus along the strip (water wedge, LidMarginStrip.BuildMeniscus)
        public float bandDepthMm = 1.2f, alongJitter = 0.45f, lengthJitter = 0.18f, angleJitterDeg = 8f, albedo = 0.05f;
        // 2026-12-22 (band_physics, dark band under the lid border): PATH TRACING WITH THE REAL REFRACTING CORNEA. The band is the lid
        // contact line's shadow on the iris cast THROUGH the cornea (light bends at the cornea, so inside the eye it reaches the upper
        // iris from above-front and the posterior lid lip cuts it); the camera's own refraction maps that shadow line onto the border.
        // ptRefractCornea: the scan cornea_front (the anatomical eye has no back surface = a one-surface reduced eye) becomes a
        // dielectric sheet (IOR corneaIor, keratometric 1.3375), refractIris and ptHideCornea forced off (iris at its TRUE place).
        // ptEmitLeds: HDRP's path tracer cannot connect punctual lights through a refracting surface (next-event rays are blocked:
        // the old iris got no LED light), so each LED becomes an EMISSIVE sphere (radius ledEmitRmm, radiance = cd / (pi r^2), same
        // intensity), found by BSDF sampling through the cornea; ptMaxIntensity > 0 replaces the firefly clamp (50), which would
        // otherwise cut the LED paths (too rare through the cornea: speckle at 2048 spp -> use ptDome).
        // 2026-12-23 (UNITY_HELP/pt_cornea_fix.md): the SAME sheet, material (WaterMaterial 1.3375), scan cornea, iris models and
        // accumulation path-traced in the open Editor MAGNIFIES correctly: pupil x1.121-1.126 (raw model) vs the ray trace x1.113
        // and the raster virtual image x1.123. HDRP's PT is per-interface (no medium stack), so an open sheet is exact for camera
        // rays; winding / refraction model / closure do not matter (as the 12-22 diagnostics found). The 12-22 BATCH result
        // (f305 154 px of 211 = a black core inside a dark iris-textured annulus at the unrefracted pupil edge, not a uniform
        // minification) was NOT reproduced in the Editor; its cause is not identified - re-run input_diag_single.json in the
        // render server (Editor closed) and compare the pupil with the raster virtual image before trusting a batch PT render.
        public bool ptRefractCornea = false; public float corneaIor = 1.3375f; public bool corneaFlip = false, corneaSingleSided = false;   // diagnostics: force the sheet winding flipped / single-sided dielectric
        public bool corneaClose = false; public float corneaCloseBackMm = 7f;   // close the dielectric: a cylinder from the cornea rim back to apex + corneaCloseBackMm and a cap behind the iris (same IOR), so the anterior segment is ONE closed solid (diagnostic; not needed: HDRP PT refracts per interface)
        public bool ptEmitLeds = false; public float ledEmitRmm = 2.5f, ptMaxIntensity = -1f;
        // ptDome: a BROAD goggle-fixed light field for the path tracer (the emissive LED spheres are found too rarely through the
        // refracting cornea: speckle): an emissive spherical-cap ring of radius domeRmm about the eye centre, axis toward the
        // camera, from domeInnerDeg (a dark frontal cone: the real corneal reflection over the pupil is black) to domeOuterDeg,
        // facing the eye, radiance domeNits; the LED lights are switched off. = the 'ambient' light of band_physics/bandtrace.py.
        public bool ptDome = false; public float domeRmm = 40f, domeInnerDeg = 20f, domeOuterDeg = 70f, domeNits = 1f;
    }
    public string Kind => "lash_multiframe";
    const float W0 = 1451f, H0 = 1080f; const int MaskLayer = 29; static float refNormalElev = float.NaN;
    static Vector2 PicToScreen(Vector2 p, int w, int h) => new Vector2((W0 - 1 - p.x) * w / W0, (H0 - p.y) * h / H0);

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson); Directory.CreateDirectory(a.outDir); ptOn = null;
        if (a.ptRefractCornea) { a.refractIris = false; a.ptHideCornea = false; }
        // 1. rig once: BN, anatomical eye, no Gawain upper lashes
        var mj = SectionView.MatchIn("BN"); mj.tag = "lash_multiframe"; mj.lashStrands = 0; mj.fwPhotons = 20000; mj.width = a.width; mj.height = a.height;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var cam = st.virtualCam;
        foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None))
            foreach (var prof in new[] { vol.sharedProfile, vol.HasInstantiatedProfile() ? vol.profile : null })
                if (prof != null && prof.TryGet<PathTracing>(out var pt)) { pt.enable.Override(false); pt.active = false; }
        st.dofOn = a.dof; st.fNumber = a.fNumber; st.focusMm = a.focusMm; st.Apply();
        PathTracing ptO = null;
        if (a.ptSpp > 0)
        {
            var volG = UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None).FirstOrDefault(v => v.isGlobal) ?? UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None).First();
            volG.sharedProfile = UnityEngine.Object.Instantiate(volG.sharedProfile);
            if (!volG.sharedProfile.TryGet<PathTracing>(out ptO)) ptO = volG.sharedProfile.Add<PathTracing>(true);
            ptO.active = true; ptO.enable.Override(true); ptO.maximumSamples.Override(a.ptSpp); ptO.maximumDepth.Override(a.ptBounces); ptO.maximumIntensity.Override(50f); if (a.ptMaxIntensity > 0f) ptO.maximumIntensity.Override(a.ptMaxIntensity); ptO.seedMode.Override(SeedMode.Custom);
            HdrpUtil.SetCameraRayTracing(cam, true); ptOn = ptO; ptSppS = a.ptSpp;
        }
        // CAMERA MAGNIFICATION (2026-12-22): the rig camera magnified ~13 % too little vs BN (population limbus 6.0 +- 0.25 mm prior
        // -> 65.1 px/mm; thin-lens f 12 mm at 60-70 mm -> 68.3, agrees within 4.9 %). camMag narrows the field of view by that
        // factor and re-aims the camera so the eye apex keeps its picture position. Restored at the end.
        float fov0 = cam.fieldOfView, fl0 = cam.focalLength; var camRot0 = cam.transform.rotation; string magInfo = "";
        if (a.camMag > 0f && Mathf.Abs(a.camMag - 1f) > 1e-4f)
        {
            var apexW = st.eye.TransformPoint(new Vector3(0, 0, -13.85f)); var sp0 = cam.WorldToViewportPoint(apexW);
            if (cam.usePhysicalProperties) cam.focalLength = fl0 * a.camMag;   // physical camera: the FOV follows focal length / sensor (setting fieldOfView did nothing)
            else cam.fieldOfView = 2f * Mathf.Atan(Mathf.Tan(fov0 * 0.5f * Mathf.Deg2Rad) / a.camMag) * Mathf.Rad2Deg;
            magInfo = $"physical {cam.usePhysicalProperties} focal {fl0:F2}->{cam.focalLength:F2} mm fov {fov0:F2}->{cam.fieldOfView:F2}";
            var want = cam.ViewportPointToRay(new Vector3(sp0.x, sp0.y, 0)).direction; var have = (apexW - cam.transform.position).normalized;
            cam.transform.rotation = Quaternion.FromToRotation(want, have) * cam.transform.rotation;
        }
        // EYE SCALE (ratio to BN's limbus, no absolute mm: no checkerboard) and the IRIS MODEL (a person IrisMorph with a pupil
        // range) - restored at the end of the job
        var eyeScale0 = st.eye.localScale; if (a.eyeScale > 0f && Mathf.Abs(a.eyeScale - 1f) > 1e-4f) st.eye.localScale = eyeScale0 * a.eyeScale;
        var imM = st.eye.GetComponentInChildren<IrisMorph>(true); string irisModel0 = imM != null ? imM.modelPath : "";
        if (imM != null && !string.IsNullOrEmpty(a.irisModel)) { imM.modelPath = a.irisModel; imM.Load(); imM.Rebuild(); }
        // ANATOMICAL EYE exactly as the scene builds it (AnatomicalEye.PreviewLook: old PupilGeo off, black pupil backdrop, scan
        // cornea raster settings) + a stroma-only iris texture (pupil and limbus come from geometry). Until 2026-12-22 the job
        // rendered the old rig eye's grey PupilGeo disc and the BN-photo iris texture with its painted pupil / limbus ring.
        string eyeLog = "";
        if (a.anatomicalEye)
        {
            AnatomicalEye.PreviewLook(st);
            var imA = st.eye.GetComponentInChildren<IrisMorph>(true);
            if (imA != null && !string.IsNullOrEmpty(a.irisTexture) && File.Exists(a.irisTexture))
            {
                var mrA = imA.GetComponent<MeshRenderer>(); var tx = new Texture2D(2, 2, TextureFormat.RGBA32, true) { name = Path.GetFileName(a.irisTexture) }; tx.LoadImage(File.ReadAllBytes(a.irisTexture));
                var mA = new Material(mrA.sharedMaterial) { name = "IrisStroma" }; mA.SetTexture("_BaseColorMap", tx); mA.SetColor("_BaseColor", new Color(a.irisBase, a.irisBase, a.irisBase, 1f)); HDMaterial.ValidateMaterial(mA); mrA.sharedMaterial = mA;
            }
            foreach (var r0 in st.eye.GetComponentsInChildren<MeshRenderer>(true)) if (r0.name == "IrisGeo" || r0.name == "PupilGeo") r0.enabled = false;
            // CORNEA: specular only. The preview glaze is a transparent WHITE diffuse (albedo 0.95 at 5 % opacity): lit by the LEDs it
            // veiled the pupil (grey 46 with it, 0 without). A clear cornea has no diffuse reflectance: base colour black, opacity 0,
            // smooth -> only the Fresnel specular remains (HDRP dielectric F0 0.04; cornea ((1.376-1)/2.376)^2 = 0.025)
            foreach (var t0 in st.eye.GetComponentsInChildren<Transform>(true))
            {
                if (t0.name != "cornea_front" && t0.name != "CorneaConic") continue; var r0 = t0.GetComponent<MeshRenderer>(); if (r0 == null) continue;
                var cg = HdrpUtil.Lit(new Color(0f, 0f, 0f, 0f), 0.97f); cg.name = "CorneaSpecularOnly";
                HDMaterial.SetSurfaceType(cg, true); cg.SetFloat("_RefractionModel", 0f); cg.SetFloat("_DoubleSidedEnable", 0f); HDMaterial.ValidateMaterial(cg);
                r0.sharedMaterial = cg; r0.shadowCastingMode = ShadowCastingMode.Off;
            }
        }
        string corneaLog = ""; var corneaRestore = new List<(MeshFilter, Mesh)>(); GameObject corneaClosure = null;
        if (a.ptRefractCornea)   // band_physics: the cornea as a dielectric sheet (see In.ptRefractCornea)
            foreach (var t0 in st.eye.GetComponentsInChildren<Transform>(true))
            {
                if (t0.name != "cornea_front" && t0.name != "CorneaConic") continue; var r0 = t0.GetComponent<MeshRenderer>(); if (r0 == null || !r0.enabled) continue;
                var cwm = LidMarginStrip.WaterMaterial(a.corneaIor); if (a.corneaSingleSided) { cwm.SetFloat("_DoubleSidedEnable", 0f); HDMaterial.ValidateMaterial(cwm); } r0.sharedMaterial = cwm; r0.shadowCastingMode = ShadowCastingMode.Off; corneaLog += t0.name + (a.corneaSingleSided ? " single-sided " : " ");
                // the path tracer decides entering / leaving the dielectric by the FRONT face: the sheet's front faces must point OUT of
                // the eye (away from the cornea centre, eye frame z -5.96), else every camera ray 'leaves glass' and the iris is minified
                var cmf = t0.GetComponent<MeshFilter>();
                if (cmf != null && cmf.sharedMesh != null)
                {
                    var cm0 = cmf.sharedMesh; var cv = cm0.vertices; var tri = cm0.triangles; var cc = st.eye.TransformPoint(new Vector3(0, 0, -5.96f)); double sgn = 0;
                    for (int ti = 0; ti + 2 < tri.Length; ti += 3 * Mathf.Max(1, tri.Length / 3000))
                    {
                        Vector3 p0 = t0.TransformPoint(cv[tri[ti]]), p1 = t0.TransformPoint(cv[tri[ti + 1]]), p2 = t0.TransformPoint(cv[tri[ti + 2]]);
                        sgn += Vector3.Dot(Vector3.Cross(p1 - p0, p2 - p0), (p0 + p1 + p2) / 3f - cc);
                    }
                    // Unity: clockwise winding seen from the front = front face; Cross(p1-p0, p2-p0) (left-handed) points to the FRONT side
                    bool frontOut = sgn > 0; corneaLog += $"(front faces {(frontOut ? "out" : "IN")}{((!frontOut) ^ a.corneaFlip ? " -> flipped" : "")}, det {Mathf.Sign(t0.lossyScale.x * t0.lossyScale.y * t0.lossyScale.z)}) ";
                    if (a.corneaClose && corneaClosure == null)
                    {   // rim of the sheet in the EYE frame (axis z, apex -13.85): widest vertex ring
                        float rr = 0f, zr = 0f; int nr = 0; var ev = new Vector3[cv.Length]; for (int vi = 0; vi < cv.Length; vi++) { ev[vi] = st.eye.InverseTransformPoint(t0.TransformPoint(cv[vi])); rr = Mathf.Max(rr, new Vector2(ev[vi].x, ev[vi].y).magnitude); }
                        foreach (var q in ev) if (new Vector2(q.x, q.y).magnitude > rr - 0.02f) { zr += q.z; nr++; }
                        zr /= Mathf.Max(1, nr); float zb = -13.85f + a.corneaCloseBackMm; int na = 256; var CV = new List<Vector3>(); var CT = new List<int>();
                        for (int k2 = 0; k2 < na; k2++) { float ph = 2 * Mathf.PI * k2 / na; CV.Add(new Vector3(rr * Mathf.Cos(ph), rr * Mathf.Sin(ph), zr)); CV.Add(new Vector3(rr * Mathf.Cos(ph), rr * Mathf.Sin(ph), zb)); }
                        int ci = CV.Count; CV.Add(new Vector3(0, 0, zb));
                        for (int k2 = 0; k2 < na; k2++) { int a0 = 2 * k2, a1 = 2 * ((k2 + 1) % na); CT.AddRange(new[] { a0, a1, a0 + 1, a1, a1 + 1, a0 + 1 }); CT.AddRange(new[] { ci, a0 + 1, a1 + 1 }); }
                        var clm = new Mesh { name = "CorneaClosure" }; clm.SetVertices(CV); clm.SetTriangles(CT, 0); clm.RecalculateNormals();
                        // front faces OUT of the solid: test one side triangle and one cap triangle against the axis / back direction (eye frame)
                        var cn = clm.normals; bool flipS = Vector3.Dot(cn[0], new Vector3(CV[0].x, CV[0].y, 0)) < 0; bool flipC = Vector3.Dot(cn[ci], Vector3.forward) < 0;
                        for (int ti = 0; ti < CT.Count; ti += 3) { bool cap = CT[ti] == ci; if ((cap && flipC) || (!cap && flipS)) { int tmp = CT[ti + 1]; CT[ti + 1] = CT[ti + 2]; CT[ti + 2] = tmp; } }
                        clm.SetTriangles(CT, 0); clm.RecalculateNormals(); clm.RecalculateBounds();
                        corneaClosure = new GameObject("CorneaClosure"); corneaClosure.transform.SetParent(st.eye, false); corneaClosure.AddComponent<MeshFilter>().sharedMesh = clm;
                        var clr = corneaClosure.AddComponent<MeshRenderer>(); clr.sharedMaterial = r0.sharedMaterial; clr.shadowCastingMode = ShadowCastingMode.Off; clr.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.DynamicGeometry;
                        corneaLog += $"closure rim r {rr:F2} z {zr:F2} -> back z {zb:F2} (side flip {flipS}, cap flip {flipC}) ";
                    }
                    if (!frontOut ^ a.corneaFlip)
                    {
                        var fm = UnityEngine.Object.Instantiate(cm0); fm.name = cm0.name + "_outward"; var t2 = fm.triangles; for (int ti = 0; ti + 2 < t2.Length; ti += 3) { int tmp = t2[ti + 1]; t2[ti + 1] = t2[ti + 2]; t2[ti + 2] = tmp; }
                        fm.triangles = t2; var nn = fm.normals; for (int ni = 0; ni < nn.Length; ni++) nn[ni] = -nn[ni]; fm.normals = nn; cmf.sharedMesh = fm; corneaRestore.Add((cmf, cm0)); r0.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.DynamicGeometry;   // a swapped mesh is only seen by the path tracer as dynamic geometry
                    }
                }
            }
        {   // ONE-EYE GUARD: list the eye's renderers; fail loudly if an old-eye part is still drawn or the iris is not exactly one
            if (TwoEyesDemo.IsOn()) throw new Exception("ONE-EYE GUARD: two_eyes is on (a second eye, face and goggle unit are in the scene and light the eye): run 'two_eyes off' before a lash job");
            var rs = st.eye.GetComponentsInChildren<Renderer>(true).Where(r0 => r0.enabled && r0.gameObject.activeInHierarchy).ToList();
            eyeLog = string.Join(", ", rs.Select(r0 => r0.name)); int nIris = rs.Count(r0 => r0.GetComponent<IrisMorph>() != null || r0.name == "IrisGeo");
            bool oldDrawn = rs.Any(r0 => r0.name == "PupilGeo" || r0.name == "IrisGeo");
            Debug.Log("[lash_multiframe] eye renderers: " + eyeLog);
            if (a.anatomicalEye && (oldDrawn || nIris != 1)) throw new Exception($"ONE-EYE GUARD: expected exactly one anatomical iris and no old eye parts, got iris {nIris}, old {oldDrawn}: {eyeLog}");
        }
        // GOGGLE-DARK environment: inside the SMI goggles the eye sees unlit goggle interior, so no sky light / sky reflection in the
        // cornea (the default HDRP sky lit the pupil backdrop and mirrored in the cornea: pupil grey 34 vs BN 15)
        var veSaved = new List<(UnityEngine.Rendering.HighDefinition.VisualEnvironment, int)>();
        var shSaved = new List<(UnityEngine.Rendering.HighDefinition.HDShadowSettings, float, bool)>();
        if (a.maxShadowDistanceMm > 0)
            foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                foreach (var prof in new[] { vol.sharedProfile, vol.HasInstantiatedProfile() ? vol.profile : null })
                {
                    if (prof == null) continue;
                    if (!prof.TryGet<UnityEngine.Rendering.HighDefinition.HDShadowSettings>(out var hs)) hs = prof.Add<UnityEngine.Rendering.HighDefinition.HDShadowSettings>();
                    shSaved.Add((hs, hs.maxShadowDistance.value, hs.maxShadowDistance.overrideState)); hs.maxShadowDistance.Override(a.maxShadowDistanceMm);
                }
        if (a.goggleDark)
            foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                foreach (var prof in new[] { vol.sharedProfile, vol.HasInstantiatedProfile() ? vol.profile : null })
                {
                    if (prof == null) continue;
                    if (!prof.TryGet<UnityEngine.Rendering.HighDefinition.VisualEnvironment>(out var ve)) ve = prof.Add<UnityEngine.Rendering.HighDefinition.VisualEnvironment>();
                    veSaved.Add((ve, ve.skyType.value)); ve.skyType.Override(0);
                }
        ptHidden.Clear();
        if (a.ptHideCornea) foreach (var t0 in st.eye.GetComponentsInChildren<Transform>(true)) if (t0.name == "cornea_front" || t0.name == "CorneaConic") { var r0 = t0.GetComponent<Renderer>(); if (r0 != null) ptHidden.Add(r0); }
        GameObject enclosure = a.goggleEnclosure ? BuildEnclosure(st, a.enclosureAlbedo, a.enclosureFrontMm) : null;
        // the rig job leaves no LED lights when it renders no variants: the two LEDs at their fitted positions, apex-aimed
        // point emitters (1.4 mm) at the fitted powers, ray-traced shadows (lash shadows on the eye)
        var ledGos = new List<GameObject>();
        var ledList = ShadowMatchJob.LastLeds.ToList();
        if (a.customLightPos != null && a.customLightPos.Length >= 3)
        {   // solved sources: isotropic point emitters at these rig-frame positions with these intensities
            for (int i = 0; i + 2 < a.customLightPos.Length; i += 3)
            {
                var Lc = HdrpUtil.PointLight($"Custom_{i / 3:D2}", new Vector3(a.customLightPos[i], a.customLightPos[i + 1], a.customLightPos[i + 2]), i / 3 < a.customLightCd.Length ? a.customLightCd[i / 3] : 1f, a.customLightRadiusMm, a.ledRtShadows, st.transform);
                ledGos.Add(Lc.gameObject);
            }
            ledList.Clear();
        }
        foreach (var (nm, pos) in ledList)
        {
            var L = HdrpUtil.PointLight("LashJob_LED_" + nm, pos, nm.Contains("nasal") ? mj.cdNasal : mj.cdTemporal, 1.4f, a.ledRtShadows, st.transform); ledGos.Add(L.gameObject);
            // a wide spot aimed at the corneal apex (smooth falloff), so skin around the eye is lit as in the real frames
            L.type = LightType.Spot; L.spotAngle = a.ledSpotDeg; L.innerSpotAngle = Mathf.Min(a.ledInnerDeg, a.ledSpotDeg); L.transform.localRotation = Quaternion.LookRotation(st.transform.InverseTransformPoint(st.eye.TransformPoint(new Vector3(0, 0, -13.85f))) - pos);
            if (!a.ledShadows) L.shadows = LightShadows.None;
        }
        // GOGGLE vs EYE (Valentin 2026-12-22): camera, lens and LEDs are one rigid goggle frame shared by all subjects; each person
        // wears it differently, so the per-person magnification is the EYE's distance in that frame. goggleShiftMm moves the
        // camera AND the LEDs together toward the eye (restored at the end); camMag (intrinsics) stays 1 for that reason.
        var camPos0 = cam.transform.position; Vector3 gShift = Vector3.zero;
        if (Mathf.Abs(a.goggleShiftMm) > 1e-4f)
        {
            gShift = cam.transform.forward * a.goggleShiftMm * st.eye.lossyScale.x; cam.transform.position += gShift;
            foreach (var g in ledGos) { g.transform.position += gShift; g.transform.rotation = Quaternion.LookRotation(st.eye.TransformPoint(new Vector3(0, 0, -13.85f)) - g.transform.position); }
        }
        GameObject domeGo = null;
        if (a.ptDome && a.ptSpp > 0)
        {
            var cW = st.eye.TransformPoint(Vector3.zero); var ax = (cam.transform.position - cW).normalized; var e1 = Vector3.Cross(ax, Vector3.up).normalized; var e2 = Vector3.Cross(ax, e1);
            float Rw = a.domeRmm * st.transform.lossyScale.x; int nT = 40, nP = 128; var V = new List<Vector3>(); var T = new List<int>();
            for (int i = 0; i <= nT; i++) { float th = Mathf.Deg2Rad * Mathf.Lerp(a.domeInnerDeg, a.domeOuterDeg, i / (float)nT); for (int k = 0; k < nP; k++) { float ph = 2 * Mathf.PI * k / nP; V.Add(cW + Rw * (Mathf.Cos(th) * ax + Mathf.Sin(th) * (Mathf.Cos(ph) * e1 + Mathf.Sin(ph) * e2))); } }
            for (int i = 0; i < nT; i++) for (int k = 0; k < nP; k++) { int q0 = i * nP + k, q1 = i * nP + (k + 1) % nP, q2 = q0 + nP, q3 = q1 + nP; T.AddRange(new[] { q0, q2, q1, q1, q2, q3 }); }
            var dm = new Mesh { name = "EmissiveDome" }; dm.SetVertices(V); dm.SetTriangles(T, 0); dm.RecalculateNormals();
            // winding: the normal must face the eye centre
            var nrm = dm.normals; if (Vector3.Dot(nrm[nP + 1], cW - V[nP + 1]) < 0) { for (int t = 0; t < T.Count; t += 3) { int tmp = T[t + 1]; T[t + 1] = T[t + 2]; T[t + 2] = tmp; } dm.SetTriangles(T, 0); dm.RecalculateNormals(); }
            dm.RecalculateBounds(); domeGo = new GameObject("EmissiveDome"); domeGo.AddComponent<MeshFilter>().sharedMesh = dm; var dmr = domeGo.AddComponent<MeshRenderer>();
            var dmat = HdrpUtil.Lit(new Color(0f, 0f, 0f, 1f), 0f); dmat.name = "DomeEmitter"; dmat.SetColor("_EmissiveColor", new Color(a.domeNits, a.domeNits, a.domeNits, 1f)); HDMaterial.ValidateMaterial(dmat);
            dmr.sharedMaterial = dmat; dmr.shadowCastingMode = ShadowCastingMode.Off; dmr.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.Static;
            foreach (var g in ledGos) { var L = g.GetComponent<Light>(); if (L != null) L.enabled = false; }
        }
        var emitGos = new List<GameObject>(); string emitLog = "";
        if (a.ptEmitLeds && a.ptSpp > 0)   // band_physics: LEDs as emissive spheres for the path tracer (see In.ptEmitLeds)
            foreach (var g in ledGos)
            {
                var L = g.GetComponent<Light>(); if (L == null) continue;
                float cd = g.name.Contains("nasal") ? mj.cdNasal : g.name.Contains("temporal") ? mj.cdTemporal : 1f;
                float rW = a.ledEmitRmm * st.transform.lossyScale.x; float nits = cd / (Mathf.PI * rW * rW);
                var sp = GameObject.CreatePrimitive(PrimitiveType.Sphere); sp.name = g.name + "_emitter"; UnityEngine.Object.DestroyImmediate(sp.GetComponent<Collider>());
                sp.transform.position = g.transform.position; sp.transform.localScale = Vector3.one * 2f * rW;
                var em = HdrpUtil.Lit(new Color(0f, 0f, 0f, 1f), 0f); em.name = "LedEmitter"; em.SetColor("_EmissiveColor", new Color(nits, nits, nits, 1f)); HDMaterial.ValidateMaterial(em);
                var mr = sp.GetComponent<MeshRenderer>(); mr.sharedMaterial = em; mr.shadowCastingMode = ShadowCastingMode.Off; mr.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.DynamicTransform;
                L.enabled = false; emitGos.Add(sp); emitLog += $"{g.name} cd {cd:F0} r {a.ledEmitRmm} mm ({rW:E2} world) L {nits:E3}; ";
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
        var pmf = proxyGo.AddComponent<MeshFilter>(); var pmr = proxyGo.AddComponent<MeshRenderer>(); pmr.sharedMaterials = st.head.sharedMaterials; pmr.shadowCastingMode = (a.marginCorrect || a.marginStrip) ? ShadowCastingMode.On : ShadowCastingMode.ShadowsOnly; var proxyMesh = new Mesh();
        bool headVis0 = st.head.enabled; if (a.marginCorrect || a.marginStrip) st.head.enabled = false;   // the corrected static head is the visible one
        // ONE HEAD, ONE MARGIN in every renderer (2026-12-22, PT black band / missing lash roots): (1) the skinned head and the
        // globe-fixed head copy are taken out of the ray-tracing structure too (a disabled renderer is not drawn by the raster
        // but its ray-tracing mode was left on: the path tracer could still see the UN-pulled lid hanging over the lash roots
        // and z-fighting with the proxy = speckle); (2) the rig's old LidMargin block + meniscus (built once at the rig's
        // default lid pose) are hidden: the per-frame strip is the margin.
        var rtSaved = new List<(Renderer r, UnityEngine.Experimental.Rendering.RayTracingMode m, bool en)>(); var goSaved = new List<(GameObject g, bool act)>();
        if (a.marginCorrect || a.marginStrip)
        {
            rtSaved.Add((st.head, st.head.rayTracingMode, st.head.enabled)); st.head.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.Off;
            var gfx = st.head.transform.Find("HeadGlobeFixed"); var gfr = gfx != null ? gfx.GetComponent<MeshRenderer>() : null;
            if (gfr != null) { rtSaved.Add((gfr, gfr.rayTracingMode, gfr.enabled)); gfr.enabled = false; gfr.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.Off; }
        }
        if (a.marginStrip && a.hideOldMargin)
            foreach (var g in new[] { ShadowMatchJob.MarginGo, ShadowMatchJob.MeniscusGo }) if (g != null) { goSaved.Add((g, g.activeSelf)); g.SetActive(false); }
        string rtDbg = "";   // every renderer within 20 mm of the eye, INCLUDING disabled ones, with its ray-tracing mode (what the PT may see)
        foreach (var rr in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (rr.bounds.SqrDistance(st.eye.position) < 20f * 20f)
            {   // ONE-EYE GUARD for the ray tracer too: a renderer the raster does not draw (disabled / inactive: old IrisGeo, PupilGeo,
                // Tearline, ...) is also taken out of the ray-tracing structure explicitly (restored at the end)
                if ((!rr.enabled || !rr.gameObject.activeInHierarchy) && rr.rayTracingMode != UnityEngine.Experimental.Rendering.RayTracingMode.Off && rr != st.head)
                { rtSaved.Add((rr, rr.rayTracingMode, rr.enabled)); rr.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.Off; }
                rtDbg += $"{rr.name}[{(rr.enabled ? "on" : "off")},{(rr.gameObject.activeInHierarchy ? "act" : "inact")},{rr.rayTracingMode}] ";
            }
        rtDbg = rtDbg.Replace("\"", "'");
        // lash objects: lit (visible) and unlit-white mask copy on its own layer
        var lashGo = new GameObject("LashModel"); lashGo.transform.SetParent(st.transform, false);
        var lmf = lashGo.AddComponent<MeshFilter>(); var lmr = lashGo.AddComponent<MeshRenderer>(); lmr.sharedMaterial = HdrpUtil.Lit(new Color(a.albedo, a.albedo, a.albedo), 0.3f, 0f, true); lmr.shadowCastingMode = ShadowCastingMode.TwoSided;
        var maskGo = new GameObject("LashMask"); maskGo.transform.SetParent(st.transform, false); maskGo.layer = MaskLayer;
        var kmf = maskGo.AddComponent<MeshFilter>(); var kmr = maskGo.AddComponent<MeshRenderer>(); kmr.sharedMaterial = HdrpUtil.Unlit(Color.white, true); kmr.shadowCastingMode = ShadowCastingMode.Off;
        int mainMask = cam.cullingMask & ~(1 << MaskLayer);
        var lashCol = lashGo.AddComponent<MeshCollider>();
        var lashMat0 = lmr.sharedMaterial; var maskMat0 = kmr.sharedMaterial;
        // measured 3D lashes (file overrides inline)
        var l3All = new List<Lash3D>(); string l3Space = a.lashes3dSpace, l3Src = "";
        if (!string.IsNullOrEmpty(a.lashes3dFile))
        {
            if (!File.Exists(a.lashes3dFile)) throw new Exception("lashes3dFile not found: " + a.lashes3dFile);
            var lf = JsonUtility.FromJson<Lash3DFile>(File.ReadAllText(a.lashes3dFile)); if (lf != null && lf.lashes != null) l3All.AddRange(lf.lashes);
            l3Space = lf != null && !string.IsNullOrEmpty(lf.space) ? lf.space : "rig"; l3Src = (lf?.source ?? "").Replace("\"", "'");
        }
        else if (a.lashes3d != null) l3All.AddRange(a.lashes3d);
        var lashMatBins = new Dictionary<int, Material>();
        var log = new System.Text.StringBuilder("["); refNormalElev = float.NaN; float prevW = -38f;
        var seedList = a.seeds != null && a.seeds.Length > 0 ? a.seeds : new[] { a.seed }; string outRoot = a.outDir;
        string eyeDbg = ""; bool aimed = false;
        LidMarginStrip.Result strip = null; MeshCollider stripCol = null; string stripDbg = ""; Material marginMat = null, marginSkin = null; GameObject menGo = null; Material waterMat = null;
        foreach (var seed in seedList)
        foreach (var fr in a.frames)
        {
            a.seed = seed; a.outDir = $"{outRoot}/seed{seed:00}"; Directory.CreateDirectory(a.outDir);
            // the previous frame's strip goes BEFORE this frame's lid fit (2026-12-22): EdgeAt also ray-casts the strip collider, so
            // the weight fit of every frame after the first was scanning against the OLD frame's margin
            if (strip != null && strip.go != null) UnityEngine.Object.DestroyImmediate(strip.go);
            if (menGo != null) UnityEngine.Object.DestroyImmediate(menGo);
            strip = null; stripCol = null; menGo = null;
            // 2a gaze from the pupil displacement (px -> mm -> deg about the eye centre, pupil ~10.5 mm in front of it)
            float dxmm = (fr.pupilX - a.refPupilX) / a.pxPerMm, dymm = (fr.pupilY - a.refPupilY) / a.pxPerMm;
            if (!float.IsNaN(fr.pupilX)) { st.gazeX = Mathf.Asin(Mathf.Clamp(dxmm / 10.5f, -0.9f, 0.9f)) * Mathf.Rad2Deg; st.gazeY = -Mathf.Asin(Mathf.Clamp(dymm / 10.5f, -0.9f, 0.9f)) * Mathf.Rad2Deg; }
            st.squintL = sq0; st.Apply();
            string pupInfo = "";
            if (!string.IsNullOrEmpty(a.hideRenderers))   // DIAGNOSTIC: disable renderers by exact name (comma list)
                foreach (var rh in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None)) if (a.hideRenderers.Split(',').Contains(rh.name)) rh.enabled = false;
            if (eyeDbg == "")
            {   // which renderers make the eye: enabled renderers whose bounds come within 16 mm of the eye centre (path, lossy scale)
                string Path_(Transform t) { var q = t.name; while (t.parent != null) { t = t.parent; q = t.name + "/" + q; } return q; }
                eyeDbg = string.Join(" | ", UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None).Where(r => r.enabled && r.gameObject.activeInHierarchy && r.bounds.SqrDistance(st.eye.position) < 16f * 16f)
                    .Select(r => $"{Path_(r.transform)} [{r.GetType().Name}] s{r.transform.lossyScale.x:F2}").Take(30)).Replace("\"", "'");
            }
            if (fr.pupilRmm > 0f) { var imP = st.eye.GetComponentInChildren<IrisMorph>(true); if (imP != null) { imP.pupilRadius = fr.pupilRmm;
                    if (a.marginFourierA != null && a.marginFourierA.Length > 1)
                    {   // injected asymmetry: r(phi) = pupilRmm + sum_k A_k cos(k (phi - phase_k))
                        imP.drive = IrisMorph.Drive.Fourier; imP.fourierA = new float[7]; imP.fourierPhaseDeg = new float[7]; imP.fourierA[0] = fr.pupilRmm;
                        for (int k = 1; k < 7 && k < a.marginFourierA.Length; k++) { imP.fourierA[k] = a.marginFourierA[k]; imP.fourierPhaseDeg[k] = k < a.marginFourierPhaseDeg.Length ? a.marginFourierPhaseDeg[k] : 0f; }
                    }
                    else if (fr.sectorWidthDeg > 0f && Mathf.Abs(fr.sectorMm) > 0f)
                    {   // LOCAL margin change (step 4b): raised-cosine window of full width sectorWidthDeg about sectorDeg (Eye frame), TRUE mm
                        imP.drive = IrisMorph.Drive.Profile; imP.profileGain = 1f; imP.profile360 = new float[360];
                        for (int d = 0; d < 360; d++) { float dd = Mathf.DeltaAngle(d, fr.sectorDeg), hw = 0.5f * fr.sectorWidthDeg; imP.profile360[d] = fr.pupilRmm + (Mathf.Abs(dd) < hw ? fr.sectorMm * 0.5f * (1f + Mathf.Cos(Mathf.PI * dd / hw)) : 0f); }
                    }
                    else imP.drive = IrisMorph.Drive.Radius;
                    imP.Rebuild(); pupInfo = $"{imP.pupilRadius:F2}mm (model {imP.rpMin:F2}-{imP.rpMax:F2}) drive {imP.drive}" + (imP.lastR != null ? $" margin r {imP.lastR.Min():F5}..{imP.lastR.Max():F5}" : ""); } }
            // 2a' AIM (once, first frame): the absolute camera aim is not measured (no checkerboard); rotate the camera so the model's
            // virtual pupil centre (refracted, camera-exact) lands on the real pupil-blob centre, then keep it for all frames
            if (a.aimPupilX > 0f && !aimed)
            {
                var imQ = st.eye.GetComponentInChildren<IrisMorph>(true);
                if (imQ != null && imQ.mesh != null)
                    for (int it = 0; it < 4; it++)
                    {
                        var Vw = st.eye.TransformPoint(a.refractIris ? new Virt(st, cam).Map(PupilCentreEye(st, imQ)) : PupilCentreEye(st, imQ));
                        var tg = PicToScreen(new Vector2(a.aimPupilX, a.aimPupilY), a.width, a.height);
                        var want = cam.ScreenPointToRay(new Vector3(tg.x, tg.y, 0)).direction; var have = (Vw - cam.transform.position).normalized;
                        cam.transform.rotation = Quaternion.FromToRotation(want, have) * cam.transform.rotation;
                    }
                aimed = true;
            }
            // 2b lid weight: occluding lid edge at the pupil column on the measured contour
            var colX = float.IsNaN(fr.pupilX) ? a.refPupilX : fr.pupilX; float yT = Interp(fr.lidX, fr.lidY, colX);
            void Pose(float w) { st.blinkL = Mathf.Max(0, w); st.upperLidUpL = Mathf.Max(0, -w); st.Apply(); st.head.BakeMesh(baked, false); headCol.sharedMesh = null; headCol.sharedMesh = baked; Physics.SyncTransforms(); }
            // occluding upper-lid edge at picture column x (current pose): searched upward from below the lid; also returns the hit
            float EdgeAt(float x, out RaycastHit eh)
            {
                eh = default;   // scan start: 1.5 mm below the measured contour at this column (a fixed row 2.2 mm below the pupil hit the lower lid near the canthi)
                var sc = PicToScreen(new Vector2(x, Mathf.Min(a.refPupilY + 2.2f * a.pxPerMm, Interp(fr.lidX, fr.lidY, x) + 1.5f * a.pxPerMm)), a.width, a.height);
                for (float y = sc.y; y < a.height; y += 0.5f)
                {   // direct collider rays (Physics.Raycast returned the first collider - a lash in front made the scan skip the lid)
                    var ry = cam.ScreenPointToRay(new Vector3(sc.x, y, 0)); bool hh = headCol.Raycast(ry, out var hit, 500f);
                    if (stripCol != null && stripCol.Raycast(ry, out var hs, 500f) && (!hh || hs.distance < hit.distance)) { hit = hs; hh = true; }
                    if (hh) { eh = hit; return (a.height - y) * H0 / a.height; }
                }
                return -1f;
            }
            float LidY(float w) { Pose(w); return EdgeAt(colX, out _); }
            float wgt = 0, bestErrSh = -1f;
            if (fr.squint >= 0 && fr.weight > -500f) { st.squintL = fr.squint; wgt = fr.weight; Pose(wgt); }
            else
            {
            // ROBUST lid weight: scan the weight range, take the bracket where the occluding-edge height crosses the target that is
            // nearest to the previous frame's weight (the edge ray can jump across the lash fringe / lid fold), then bisect in it
            { var ws = new List<float>(); var ys = new List<float>(); for (float w = -100; w <= 100.1f; w += 5f) { ws.Add(w); ys.Add(LidY(w)); }
              float best = float.MaxValue, blo = float.NaN, bhi = float.NaN;
              for (int q = 0; q + 1 < ws.Count; q++) { if (ys[q] < 0 || ys[q + 1] < 0) continue; if ((ys[q] - yT) * (ys[q + 1] - yT) > 0) continue; float mid = 0.5f * (ws[q] + ws[q + 1]); float dd = Mathf.Abs(mid - prevW); if (dd < best) { best = dd; blo = ws[q]; bhi = ws[q + 1]; } }
              if (float.IsNaN(blo)) { int qb = 0; float eb = float.MaxValue; for (int q = 0; q < ws.Count; q++) if (ys[q] >= 0 && Mathf.Abs(ys[q] - yT) < eb) { eb = Mathf.Abs(ys[q] - yT); qb = q; } wgt = ws[qb]; }
              else { float lo = blo, hi = bhi, ylo = LidY(lo); for (int it = 0; it < 14; it++) { wgt = 0.5f * (lo + hi); float yy = LidY(wgt); if ((yy - yT) * (ylo - yT) > 0) { lo = wgt; ylo = yy; } else hi = wgt; } }
              prevW = wgt; }
            // lid SHAPE along the whole measured contour: squint blendshape grid, weight refitted at the pupil column for each,
            // keep the squint whose edge matches the contour best over 9 columns (roots then land along the full lid)
            float bestSq = st.squintL, bestW = wgt; bestErrSh = float.MaxValue; float cxs = fr.lidX.Min(), cxe = fr.lidX.Max();
            foreach (var sq in a.squintGrid)
            {
                st.squintL = sq; float w2 = wgt;
                { float bl = float.NaN, bh = float.NaN, pv = LidY(prevW - 30f); for (float w = prevW - 25f; w <= prevW + 30.1f; w += 5f) { float yv = LidY(w); if (pv >= 0 && yv >= 0 && (pv - yT) * (yv - yT) <= 0) { bl = w - 5f; bh = w; break; } pv = yv; }
                  if (!float.IsNaN(bl)) { float l2 = bl, h2 = bh, yl = LidY(l2); for (int it = 0; it < 12; it++) { w2 = 0.5f * (l2 + h2); float yy = LidY(w2); if ((yy - yT) * (yl - yT) > 0) { l2 = w2; yl = yy; } else h2 = w2; } } else continue; }
                Pose(w2); float err = 0; int ne = 0;
                for (int c = 1; c <= 9; c++) { float x = Mathf.Lerp(cxs, cxe, c / 10f), ym = EdgeAt(x, out _); if (ym > 0) { err += Mathf.Abs(ym - Interp(fr.lidX, fr.lidY, x)); ne++; } }
                if (ne >= 6 && err / ne < bestErrSh) { bestErrSh = err / ne; bestSq = sq; bestW = w2; }
            }
            st.squintL = bestSq; wgt = bestW; prevW = wgt; Pose(wgt);
            }
            string lowInfo = "";
            if (a.lowerLidY > 0f)
            {   // LOWER LID: first head hit scanning DOWN from the pupil row at the pupil column; signed weight w > 0 = lwr_lid_dn, < 0 = lwr_lid_up
                float LowY(float w)
                {
                    st.lowerLidDownL = Mathf.Max(0, w); st.lowerLidUpL = Mathf.Max(0, -w); Pose(wgt);
                    var c0 = PicToScreen(new Vector2(colX, float.IsNaN(fr.pupilY) ? a.refPupilY : fr.pupilY), a.width, a.height);
                    for (float y = c0.y; y > 0; y -= 0.5f) { var ry = cam.ScreenPointToRay(new Vector3(c0.x, y, 0)); if (headCol.Raycast(ry, out _, 500f)) return (a.height - y) * H0 / a.height; }
                    return -1f;
                }
                float lo = -100f, hi = 100f, ylo = LowY(lo), yhi = LowY(hi), wl = 0f;
                if (ylo > 0 && yhi > 0 && (ylo - a.lowerLidY) * (yhi - a.lowerLidY) < 0)
                    for (int it = 0; it < 16; it++) { wl = 0.5f * (lo + hi); float yy = LowY(wl); if ((yy - a.lowerLidY) * (ylo - a.lowerLidY) > 0) { lo = wl; ylo = yy; } else hi = wl; }
                else wl = Mathf.Abs(ylo - a.lowerLidY) < Mathf.Abs(yhi - a.lowerLidY) ? lo : hi;
                float yl = LowY(wl); lowInfo = $"w {wl:F1} edge {yl:F1} target {a.lowerLidY:F1} (range {ylo:F0}..{yhi:F0})";
            }
            float yFit = EdgeAt(colX, out _);
            // a NEW mesh object every frame: rewriting the proxy's vertices in place left HDRP's ray-traced shadow structure on an
            // earlier frame's geometry (f531 after 8 frames: lower lid / cheek black, mean 16 vs 103 when rendered alone)
            { var oldPM = proxyMesh; proxyMesh = new Mesh { name = $"HeadProxy_f{fr.frame}" }; pmf.sharedMesh = null; headCol.sharedMesh = null; if (oldPM != null) UnityEngine.Object.DestroyImmediate(oldPM); }
            st.head.BakeMesh(proxyMesh, false);
            string corrLog = "";
            if (a.marginCorrect)
            {   // PER-COLUMN LID-MARGIN CORRECTION: the blendshapes cannot make BN's fissure (squint saturates), so the margin is
                // deformed: lid vertices near the margin are rotated about the eye centre's horizontal axis (= moved along the
                // eye surface, keeping lid-globe contact) by the column's residual (measured posterior margin - model edge),
                // full at the edge, fading to 0 at marginFalloffMm above it; smooth in x (residuals interpolated); 3 passes.
                for (int pass = 0; pass < 3; pass++)
                {
                    headCol.sharedMesh = null; headCol.sharedMesh = proxyMesh; Physics.SyncTransforms();
                    var cols = new List<float>(); var res = new List<float>(); var yedge = new List<float>();
                    for (int c = 0; c <= 24; c++) { float x = Mathf.Lerp(fr.lidX.Min(), fr.lidX.Max(), c / 24f), ym = EdgeAt(x, out _); if (ym > 0) { cols.Add(x); res.Add(Interp(fr.lidX, fr.lidY, x) - ym); yedge.Add(ym); } }
                    if (cols.Count < 6) break;
                    float meanAbs = res.Select(Mathf.Abs).Average(); corrLog += $"{meanAbs:F1}>";
                    if (pass == 2 || meanAbs < 1.5f) break;
                    var sm = res.ToArray(); for (int it = 0; it < 2; it++) for (int q = 1; q + 1 < sm.Length; q++) sm[q] = 0.25f * sm[q - 1] + 0.5f * sm[q] + 0.25f * sm[q + 1];
                    var vv = proxyMesh.vertices; var ht = st.head.transform; var ec = st.eye.position; var axis = st.eye.right;
                    // sign: which rotation moves a point DOWN in the picture
                    var tp = st.eye.TransformPoint(new Vector3(0, 6f, -10f)); var tq = Quaternion.AngleAxis(1f, axis) * (tp - ec) + ec;
                    float sgn = (cam.WorldToScreenPoint(tq).y < cam.WorldToScreenPoint(tp).y) ? 1f : -1f;   // screen y up: moving down = smaller y
                    float pxmm = a.pxPerMm, Reye = 12f * st.eye.lossyScale.x;
                    for (int i = 0; i < vv.Length; i++)
                    {
                        var wp = ht.TransformPoint(vv[i]); if ((wp - ec).magnitude > 17f * st.eye.lossyScale.x) continue;
                        var sp = cam.WorldToScreenPoint(wp); if (sp.z <= 0) continue; float X = W0 - 1 - sp.x * W0 / a.width, Y = H0 - sp.y * H0 / a.height;
                        if (X < cols[0] || X > cols[cols.Count - 1]) continue;
                        float ye = Interp(cols.ToArray(), yedge.ToArray(), X), above = (ye - Y) / pxmm;   // mm above the model edge
                        if (above < -0.6f || above > a.marginFalloffMm) continue;
                        float wgtV = 1f - Mathf.SmoothStep(0f, 1f, Mathf.Clamp01(above / a.marginFalloffMm));
                        float dmm = Mathf.Clamp(Interp(cols.ToArray(), sm, X) / pxmm, -a.marginMaxMm, a.marginMaxMm) * wgtV;
                        float ang = sgn * dmm * st.eye.lossyScale.x / Reye * Mathf.Rad2Deg;
                        vv[i] = ht.InverseTransformPoint(Quaternion.AngleAxis(ang, axis) * (wp - ec) + ec);
                    }
                    proxyMesh.vertices = vv; proxyMesh.RecalculateNormals(); proxyMesh.RecalculateBounds();
                }
            }
            if (a.marginStrip && a.stripPullUp)
            {   // HEAD LID BELOW THE MEASURED BORDER (nasal side): head-proxy vertices projecting up to 3 mm below the border inside the
                // strip span are rotated UP about the eye centre's horizontal axis (along the eye surface) to 0.1 mm above it, so the
                // strip's posterior edge is the visible border there too; 2 passes (projection is not linear in the angle)
                var ht = st.head.transform; var ec = st.eye.position; var axis = st.eye.right; float pxmm = a.pxPerMm;
                var tp = st.eye.TransformPoint(new Vector3(0, 6f, -10f)); var tq = Quaternion.AngleAxis(1f, axis) * (tp - ec) + ec;
                float sgnDown = (cam.WorldToScreenPoint(tq).y < cam.WorldToScreenPoint(tp).y) ? 1f : -1f;
                float pX0 = float.IsNaN(fr.pupilX) ? a.refPupilX : fr.pupilX, half = 99999f, pY0 = float.IsNaN(fr.pupilY) ? a.refPupilY : fr.pupilY; /* full measured contour (nasal third was left out) */ float lx0 = fr.lidX.Min(), lx1 = fr.lidX.Max(); int moved = 0;
                for (int pass = 0; pass < 3; pass++)
                {
                    var vv = proxyMesh.vertices;
                    for (int i = 0; i < vv.Length; i++)
                    {
                        var wp = ht.TransformPoint(vv[i]); float rW = (wp - ec).magnitude; if (rW > 17f * st.eye.lossyScale.x) continue;
                        // UPPER lid only: projected above the pupil row (an eye-frame 'up > 2 mm' test also excluded the low-lying nasal lid)
                        var sp = cam.WorldToScreenPoint(wp); if (sp.z <= 0) continue; float X = W0 - 1 - sp.x * W0 / a.width, Yp = H0 - sp.y * H0 / a.height;
                        if (Mathf.Abs(X - pX0) > half || X < lx0 || X > lx1 || Yp > pY0 - 0.5f * pxmm) continue;
                        float below = (Yp - Interp(fr.lidX, fr.lidY, X)) / pxmm; if (below <= 0f || below > 3f) continue;
                        var rel = wp - ec; float rAx = (rel - axis * Vector3.Dot(rel, axis)).magnitude;   // radius ABOUT THE AXIS (|p - centre| under-rotated the nasal canthus ~2x)
                        float ang = -sgnDown * (below + 0.1f) * st.eye.lossyScale.x / Mathf.Max(rAx, 3f * st.eye.lossyScale.x) * Mathf.Rad2Deg;
                        vv[i] = ht.InverseTransformPoint(Quaternion.AngleAxis(ang, axis) * (wp - ec) + ec); if (pass == 0) moved++;
                    }
                    proxyMesh.vertices = vv;
                }
                proxyMesh.RecalculateNormals(); proxyMesh.RecalculateBounds(); headCol.sharedMesh = null; headCol.sharedMesh = proxyMesh; Physics.SyncTransforms();
                corrLog += $"pulledUp{moved}";
            }
            pmf.sharedMesh = null; pmf.sharedMesh = proxyMesh;
            if (a.marginCorrect) { headCol.sharedMesh = null; headCol.sharedMesh = proxyMesh; Physics.SyncTransforms(); yFit = EdgeAt(colX, out _); }
            // EXPLICIT LID MARGIN (LidMarginStrip): posterior edge = the measured border back-projected onto the globe (touching
            // it), anterior edge 1.36 mm out, joined to the head lid's own edge; lash roots then sit on the anterior edge
            if (strip != null && strip.go != null) UnityEngine.Object.DestroyImmediate(strip.go);
            if (menGo != null) UnityEngine.Object.DestroyImmediate(menGo);
            strip = null; stripCol = null; menGo = null;
            if (a.marginStrip)
            {
                Material skin = st.head.sharedMaterials[0];
                if (EdgeAt(colX, out var eh0) >= 0 && eh0.triangleIndex >= 0)
                {   // the skin material = the submesh the head's edge hit belongs to
                    var mh = headCol.sharedMesh; int tIdx = eh0.triangleIndex * 3;
                    for (int sm = 0; sm < mh.subMeshCount; sm++) { var d = mh.GetSubMesh(sm); if (tIdx >= d.indexStart && tIdx < d.indexStart + d.indexCount) { skin = st.head.sharedMaterials[Mathf.Min(sm, st.head.sharedMaterials.Length - 1)]; break; } }
                }
                float pX = float.IsNaN(fr.pupilX) ? a.refPupilX : fr.pupilX;
                // margin material (2026-12-22): the lid skin itself (its albedo map read through the strip's UVs = the skin texel at the
                // lash line of each column) wetted by the tear film (smoothness 0.9). The earlier 'lit white slab' with the skin
                // material was texel (0,0) of the face map (the strip had no UVs), not physics; the flat 0.13 grey replacing it was a guess.
                if (marginMat == null || marginSkin != skin) { marginMat = LidMarginStrip.WetMarginMaterial(skin); marginSkin = skin; if (Mathf.Abs(a.marginAlbedoScale - 1f) > 1e-4f) { var bc = marginMat.GetColor("_BaseColor"); marginMat.SetColor("_BaseColor", new Color(bc.r * a.marginAlbedoScale, bc.g * a.marginAlbedoScale, bc.b * a.marginAlbedoScale, bc.a)); } }
                strip = LidMarginStrip.Build(cam, st.eye, st.transform, fr.lidX, fr.lidY, pX, 99999f, a.width, a.height, marginMat,
                                             x => EdgeAt(x, out var hx) >= 0 ? hx : (RaycastHit?)null);
                stripCol = strip.col; yFit = EdgeAt(colX, out _);
                if (a.meniscus) { if (waterMat == null) waterMat = LidMarginStrip.WaterMaterial(a.menIor); menGo = LidMarginStrip.BuildMeniscus(strip, st.eye, st.transform, a.menHmm, a.menArcMm, waterMat); }
                if (!a.stripShadows && strip.go != null) strip.go.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;
                // strip debug: columns, projected P / A at the middle column (picture px), and a direct ray hit on the strip
                stripDbg = $"n{strip.xs.Count} go{(strip.go != null ? 1 : 0)} eyeScale{st.eye.lossyScale.x:F3}";
                if (strip.xs.Count > 2)
                {
                    int km = strip.xs.Count / 2; var sp = cam.WorldToScreenPoint(strip.P[km]); var sa = cam.WorldToScreenPoint(strip.A[km]); var su = cam.WorldToScreenPoint(strip.U[km]);
                    var ray = cam.ScreenPointToRay(new Vector3(sp.x, sp.y + 0.3f, 0)); bool hitS = stripCol != null && stripCol.Raycast(ray, out var hsd, 500f);
                    stripDbg += $" x{strip.xs[km]:F0} Py{H0 - sp.y * H0 / a.height:F1} Ay{H0 - sa.y * H0 / a.height:F1} Uy{H0 - su.y * H0 / a.height:F1} zP{sp.z:F1} hit{(hitS ? 1 : 0)} |P-eye|{(strip.P[km] - st.eye.position).magnitude:F2}";
                }
            }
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
                    Vector3 rp, rn;
                    if (strip != null && LidMarginStrip.AnteriorAt(strip, cam, x, out rp, out rn)) { }   // root on the strip's anterior edge (lash line)
                    else if (EdgeAt(x, out var hit) >= 0) { rp = hit.point; rn = hit.normal; }            // outside the fissure: the head lid's own edge
                    else { rng.NextDouble(); rng.NextDouble(); continue; }
                    // follicle band: inward across the margin = toward the eye (eye-frame +z) projected on the lid surface
                    var inward = Vector3.ProjectOnPlane(st.eye.TransformDirection(Vector3.forward), rn).normalized;
                    var root = rp + inward * (a.bandDepthMm * (float)rng.NextDouble()) * st.eye.lossyScale.x;
                    lashes.Add((root, rn, s, (float)rng.NextDouble()));
                }
            }
            var seeds = a.seedLashes == null ? new List<SeedLash>() : a.seedLashes.Where(q => q.frame == fr.frame && q.x != null && q.x.Length >= 3).ToList();
            string seedInfo = "";
            var l3 = l3All.Where(q => (q.frame == fr.frame || q.frame < 0) && q.x != null && q.y != null && q.z != null && q.x.Length >= 2).ToList();
            lmr.sharedMaterials = new[] { lashMat0 }; kmr.sharedMaterials = new[] { maskMat0 };
            if (l3.Count > 0) { seedInfo = BuildLashes3D(lmf, kmf, lmr, kmr, l3, l3Space, a, st, cam, strip, lashMat0, maskMat0, lashMatBins) + (l3Src != "" ? " src " + l3Src : ""); lashes.Clear(); }
            else if (seeds.Count > 0 && strip != null) { var r3 = BuildSeedLashes(lmf, kmf, seeds, a, st, cam, strip); seedInfo = r3; lashes.Clear(); }
            else BuildLashes(lmf, kmf, lashes, a, st, cam, rng, lidRot);
            lashCol.sharedMesh = null; lashCol.sharedMesh = lmf.sharedMesh; Physics.SyncTransforms();
            // 2c' REFRACTED ANTERIOR CHAMBER (refractIris): the raster cornea is a specular-only surface (HDRP screen-space refraction
            // darkens and distorts), so the iris, pupil backdrop and limbal wall are drawn at their VIRTUAL IMAGE through the cornea
            string refrInfo = a.refractIris ? RefractInterior(st, cam) : "off"; if (a.ptRefractCornea) refrInfo += " | " + TrueBackdrop(st); refrInfo += (corneaLog != "" ? " | cornea dielectric IOR " + a.corneaIor.ToString("F4", System.Globalization.CultureInfo.InvariantCulture) + " " + corneaLog : "") + (emitLog != "" ? " | emitters " + emitLog : "");
            if (ptOn != null)   // meshes rebuilt every frame (lashes, strip, head proxy, virtual iris): dynamic geometry in the path tracer's acceleration structure (the first PT run drew almost no lashes)
                foreach (var rr in new Renderer[] { lmr, pmr, menGo != null ? menGo.GetComponent<MeshRenderer>() : null, strip != null && strip.go != null ? strip.go.GetComponent<MeshRenderer>() : null, st.eye.GetComponentInChildren<IrisMorph>(true)?.GetComponent<MeshRenderer>() })
                    if (rr != null) rr.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.DynamicGeometry;
            string eyeProj = "";
            {   // picture px of the model's (virtual) pupil centre and of the visible limbus centre (axis point at the sclera opening's depth)
                Vector2 Pic(Vector3 w) { var sp = cam.WorldToScreenPoint(w); return new Vector2(W0 - 1 - sp.x * W0 / a.width, H0 - sp.y * H0 / a.height); }
                var imQ = st.eye.GetComponentInChildren<IrisMorph>(true);
                if (imQ != null && imQ.mesh != null) { var pc = Pic(st.eye.TransformPoint(a.refractIris ? new Virt(st, cam).Map(PupilCentreEye(st, imQ)) : PupilCentreEye(st, imQ))); var lc = Pic(st.eye.TransformPoint(new Vector3(0, 0, -13.85f + ShadowMatchJob.DefaultLimbusDepth))); eyeProj = $"pupil {pc.x:F1},{pc.y:F1} limbus {lc.x:F1},{lc.y:F1}"; }
            }
            // 2d renders: full (lashes) | no lashes | mask
            cam.cullingMask = mainMask; lmr.enabled = true; kmr.enabled = false; if (ptOn != null) ShotPT(cam, $"{a.outDir}/f{fr.frame:D5}_full.png", a.width, a.height); else Shot(cam, $"{a.outDir}/f{fr.frame:D5}_full.png", a.width, a.height, false);
            if (a.basisLights != null && a.basisLights.Length >= 3)
            {   // one linear render per candidate source (others off)
                var lOff = new List<Light>();   // basisIsolate: every Light that is not a job LED / basis source off (room lamp, fills) for the LED shot AND the basis shots
                if (a.basisIsolate) foreach (var lt in UnityEngine.Object.FindObjectsByType<Light>(FindObjectsSortMode.None)) if (lt.enabled && !ledGos.Contains(lt.gameObject)) { lOff.Add(lt); lt.enabled = false; }
                if (a.basisLedShot)
                {   // the glint LEDs alone, linear (raster), with and without lashes (normal shadow casters)
                    lmr.enabled = true; ShotLinear(cam, $"{a.outDir}/f{fr.frame:D5}_LED.f32", a.width, a.height);
                    if (a.basisNolash) { lmr.enabled = false; ShotLinear(cam, $"{a.outDir}/f{fr.frame:D5}_LED_nolash.f32", a.width, a.height); lmr.enabled = true; }
                }
                foreach (var g in ledGos) g.SetActive(false);
                bool bPT = a.basisPT && ptOn != null; if (ptOn != null) ptOn.enable.Override(bPT);
                var bOff = new List<(Renderer, ShadowCastingMode)>();
                if (!string.IsNullOrEmpty(a.basisNoShadowFrom))
                    foreach (var rd in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None))
                        foreach (var key in a.basisNoShadowFrom.Split(','))
                            if (key.Length > 0 && rd.shadowCastingMode != ShadowCastingMode.Off && (rd.name.Contains(key) || (rd.transform.parent != null && rd.transform.parent.name.Contains(key)) || (rd.transform.parent != null && rd.transform.parent.parent != null && rd.transform.parent.parent.name.Contains(key)))) { bOff.Add((rd, rd.shadowCastingMode)); rd.shadowCastingMode = ShadowCastingMode.Off; break; }
                shadowLog.Append($" basisNoShadow {bOff.Count} renderers, basisIsolate {lOff.Count} lights off ({string.Join("|", lOff.Select(l => l.name))})");
                for (int i = 0; i + 2 < a.basisLights.Length; i += 3)
                {
                    var Lb = HdrpUtil.PointLight($"Basis_{i / 3:D3}", new Vector3(a.basisLights[i], a.basisLights[i + 1], a.basisLights[i + 2]), (a.basisCd != null && i / 3 < a.basisCd.Length) ? a.basisCd[i / 3] : 1f, a.basisRadiusMm, a.ledRtShadows, st.transform);
                    lmr.enabled = true; if (bPT) ShotPT(cam, $"{a.outDir}/f{fr.frame:D5}_B{i / 3:D3}.png", a.width, a.height); else ShotLinear(cam, $"{a.outDir}/f{fr.frame:D5}_B{i / 3:D3}.f32", a.width, a.height);
                    if (a.basisNolash) { lmr.enabled = false; if (bPT) ShotPT(cam, $"{a.outDir}/f{fr.frame:D5}_B{i / 3:D3}_nolash.png", a.width, a.height); else ShotLinear(cam, $"{a.outDir}/f{fr.frame:D5}_B{i / 3:D3}_nolash.f32", a.width, a.height); lmr.enabled = true; }
                    UnityEngine.Object.DestroyImmediate(Lb.gameObject);
                }
                for (int i = 0; a.basisArea != null && i + 4 < a.basisArea.Length; i += 5)
                {
                    var go = new GameObject($"BasisArea_{i / 5:D3}"); go.transform.SetParent(st.transform, false); go.transform.localPosition = new Vector3(a.basisArea[i], a.basisArea[i + 1], a.basisArea[i + 2]);
                    go.transform.rotation = Quaternion.LookRotation(st.eye.position - go.transform.position);
                    var hdA = go.AddHDLight(LightType.Rectangle); var LA = go.GetComponent<Light>(); LA.lightUnit = LightUnit.Nits; LA.intensity = a.basisAreaNits; LA.areaSize = new Vector2(a.basisArea[i + 3], a.basisArea[i + 4]); LA.range = 5000f;
                    LA.shadows = LightShadows.Soft; hdA.useRayTracedShadows = true; hdA.numRayTracingSamples = 32; hdA.filterTracedShadow = a.basisAreaFilter; hdA.filterSizeTraced = 16; hdA.shadowNearPlane = 0.1f;
                    lmr.enabled = true; ShotLinearAvg(cam, $"{a.outDir}/f{fr.frame:D5}_A{i / 5:D3}.f32", a.width, a.height, a.basisAvg);
                    if (a.basisNolash) { lmr.enabled = false; ShotLinearAvg(cam, $"{a.outDir}/f{fr.frame:D5}_A{i / 5:D3}_nolash.f32", a.width, a.height, a.basisAvg); lmr.enabled = true; }
                    UnityEngine.Object.DestroyImmediate(go);
                }
                foreach (var (rd, m) in bOff) rd.shadowCastingMode = m; foreach (var lt in lOff) lt.enabled = true;
                foreach (var g in ledGos) g.SetActive(true);
                if (ptOn != null) ptOn.enable.Override(true);
                if (a.basisOnly) { log.Append((log.Length > 1 ? "," : "") + $"{{\"frame\":{fr.frame},\"basis\":{a.basisLights.Length / 3},\"cam\":{CamRig(st, cam)},\"stripRig\":[{StripRig(strip, st)}],\"lidWeight\":{wgt:F2}}}"); yield return null; continue; }
            }
            if (a.fullOnly) { log.Append((log.Length > 1 ? "," : "") + $"{{\"frame\":{fr.frame},\"pupil\":\"{pupInfo}\",\"refract\":\"{refrInfo}\",\"eyeProj\":\"{eyeProj}\",\"lidWeight\":{wgt:F2},\"lidFit\":{yFit:F1},\"lidTarget\":{yT:F1},\"gazeX\":{st.gazeX:F3},\"gazeY\":{st.gazeY:F3}}}"); yield return null; continue; }
            if (ptOn != null && a.ptNolash) { lmr.enabled = false; ShotPT(cam, $"{a.outDir}/f{fr.frame:D5}_nolash.png", a.width, a.height); lmr.enabled = true; }
            if (ptOn != null) { ptOn.enable.Override(false); Shot(cam, $"{a.outDir}/f{fr.frame:D5}_full_raster.png", a.width, a.height, false); }   // nolash (unless ptNolash) / mask / the raster twin of the PT shot: raster
            lmr.enabled = false; Shot(cam, $"{a.outDir}/f{fr.frame:D5}_nolash{(ptOn != null && a.ptNolash ? "_raster" : "")}.png", a.width, a.height, false);
            lmr.enabled = false; kmr.enabled = true; int cm = cam.cullingMask; cam.cullingMask = 1 << MaskLayer; Shot(cam, $"{a.outDir}/f{fr.frame:D5}_mask.png", a.width, a.height, true); cam.cullingMask = mainMask; kmr.enabled = false; lmr.enabled = true;
            if (ptOn != null) ptOn.enable.Override(true);
            // 2e corneal REFLECTION of lashes / lid (tear-film mirror, exact Fresnel): camera ray -> cornea front -> reflected
            // ray -> lash collider / head; map value = Fresnel R x (1 for lash hits = dark streak marker; lid/skin hits stored
            // separately) on a coarse grid over the cornea
            if (a.reflections) ReflectionMaps(a, st, cam, lashCol, headCol, $"{a.outDir}/f{fr.frame:D5}_refl.png");
            var rootsPic = lashes.Select(l => { var sp = cam.WorldToScreenPoint(l.root); return $"[{W0 - 1 - sp.x * W0 / a.width:F1},{H0 - sp.y * H0 / a.height:F1},{l.seg}]"; });
            // EDGE DIAGNOSTIC: per column the model's occluding edge (picture px), the hit point's height above the globe
            // (|p - eye centre| / scale - 12 mm: ~0 = posterior margin on the globe, > ~1 = anterior lid / skin) and the hit
            // normal's facing (dot with the direction to the camera)
            var edgeD = new List<string>();
            for (int c = 0; c <= 48; c++)
            {
                float x = Mathf.Lerp(fr.lidX.Min(), fr.lidX.Max(), c / 48f), ym = EdgeAt(x, out var eh2); if (ym < 0) continue;
                float dep = Mathf.Min((eh2.point - st.eye.position).magnitude / st.eye.lossyScale.x - LidMarginStrip.ScleraR, (eh2.point - st.eye.TransformPoint(new Vector3(0, 0, LidMarginStrip.CorneaZ))).magnitude / st.eye.lossyScale.x - LidMarginStrip.CorneaR), fac = Vector3.Dot(eh2.normal, (cam.transform.position - eh2.point).normalized);
                edgeD.Add($"[{x:F1},{ym:F1},{Interp(fr.lidX, fr.lidY, x):F1},{dep:F3},{fac:F2},{(stripCol != null && eh2.collider == stripCol ? 1 : 0)}]");   // last: 1 = the strip was hit
            }
            log.Append((log.Length > 1 ? "," : "") + $"{{\"seed\":{seed},\"squint\":{st.squintL:F0},\"marginResidual\":\"{corrLog}\",\"seeded\":\"{seedInfo}\",\"pupil\":\"{pupInfo}\",\"refract\":\"{refrInfo}\",\"eyeProj\":\"{eyeProj}\",\"lowerLid\":\"{lowInfo}\",\"eyeRenderers\":\"{eyeDbg}\",\"eyeParts\":\"{eyeLog}\",\"camMag\":\"{magInfo}\",\"strip\":\"{stripDbg}\",\"edge\":[{string.Join(",", edgeD)}],\"shapeErr\":{bestErrSh:F1},\"frame\":{fr.frame},\"lidWeight\":{wgt:F2},\"lidTarget\":{yT:F1},\"lidFit\":{yFit:F1},\"gazeX\":{st.gazeX:F2},\"gazeY\":{st.gazeY:F2},\"lashes\":{lashes.Count},\"rt\":\"{(log.Length > 1 ? "" : rtDbg)}\",\"cam\":{CamRig(st, cam)},\"stripRig\":[{StripRig(strip, st)}],\"roots\":[{string.Join(",", rootsPic)}]}}");
            yield return null;
        }
        a.outDir = outRoot; File.WriteAllText($"{a.outDir}/frames.json", log + "]");
        if (strip != null && strip.go != null) UnityEngine.Object.DestroyImmediate(strip.go);
        if (menGo != null) UnityEngine.Object.DestroyImmediate(menGo);
        if (enclosure != null) UnityEngine.Object.DestroyImmediate(enclosure); ptHidden.Clear();
        UnityEngine.Object.DestroyImmediate(lashGo); UnityEngine.Object.DestroyImmediate(maskGo); foreach (var g in ledGos) UnityEngine.Object.DestroyImmediate(g); foreach (var g in emitGos) UnityEngine.Object.DestroyImmediate(g); if (domeGo != null) UnityEngine.Object.DestroyImmediate(domeGo); foreach (var (cmf, cm0) in corneaRestore) cmf.sharedMesh = cm0; if (corneaClosure != null) UnityEngine.Object.DestroyImmediate(corneaClosure);
        cam.targetTexture = camRt0; rtCam.Release(); UnityEngine.Object.DestroyImmediate(proxyGo); st.head.shadowCastingMode = headSc0; st.head.enabled = headVis0;
        foreach (var (rr, m, en) in rtSaved) { rr.rayTracingMode = m; rr.enabled = en; } foreach (var (g, act) in goSaved) g.SetActive(act);
        // restore the job-level overrides (until 2026-12-22 this block sat INSIDE the frame loop - from 08e873d on, camMag, eyeScale,
        // irisModel and goggleDark were undone before every frame was rendered: the raw scan's static 3.27 mm pupil was drawn
        // whatever pupilRmm said, and the sky lit the pupil)
        st.eye.localScale = eyeScale0; cam.transform.position = camPos0; if (cam.usePhysicalProperties) cam.focalLength = fl0; else cam.fieldOfView = fov0; cam.transform.rotation = camRot0; if (imM != null && !string.IsNullOrEmpty(a.irisModel)) { imM.modelPath = irisModel0; imM.Load(); imM.Rebuild(); }
        foreach (var (ve, v) in veSaved) ve.skyType.Override(v);
        foreach (var (hs, v, o) in shSaved) { hs.maxShadowDistance.value = v; hs.maxShadowDistance.overrideState = o; }
        if (ptOn != null) { ptOn.enable.Override(false); ptOn = null; }
        if (imM != null && imM.mesh != null) { var mfI = imM.GetComponent<MeshFilter>(); if (mfI != null) mfI.sharedMesh = imM.mesh; }   // un-refracted iris back
        ctx.Result($"{{\"dir\":\"{a.outDir}\",\"frames\":{a.frames.Length},\"noShadow\":\"{shadowLog}\",\"casters\":\"{string.Join(" ", UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None).Where(r => r.enabled && r.shadowCastingMode != ShadowCastingMode.Off).Select(r => r.name).Distinct().Take(40))}\"}}");
    }

    // VIRTUAL IMAGE OF THE ANTERIOR CHAMBER through the cornea, exact for the render camera (2026-12-22). The raster cornea is
    // specular only, so without this the iris was drawn at its TRUE size and depth: the pupil came out 1.13-1.15x too small
    // (eyesize_derive.py: raw scan 3.27 mm pupil 204 px straight vs 231 px through the cornea; rendered 205-208). For every
    // vertex P inside the cornea (IrisMorph, pupil backdrop, the sclera shell's limbal wall) the camera ray that reaches P after
    // refraction at the cornea front and back (ForwardIris.ThroughCornea: the same scan surfaces and 950 nm indices as the
    // photon trace and RayValidation) is solved by Newton on its apex-plane aim point, from the camera and from a point 2 mm
    // to its right; the virtual vertex is the closest approach of the two AIR rays (the virtual image the lens focuses on).
    // Picture position is exact (the vertex lies on its true camera ray); depth is the virtual depth (DOF, occlusion order).
    // Vertices no air ray reaches through the cornea (behind the limbus) stay where they are (hidden by the sclera).
    // Lighting of the virtual iris is NOT refracted (the LED light is not bent): shading approximation, picture geometry exact.
    static Vector3[] wallSrc; static Mesh wallMesh;
    // camera-exact virtual image of eye-frame points inside the cornea (see RefractInterior)
    class Virt
    {
        readonly ForwardIris.Eye e; readonly Vector3 C0, C1; public int ok, fail;
        Vector2 prevA0 = new Vector2(float.NaN, 0), prevA1 = new Vector2(float.NaN, 0); Vector3 prevP;
        public Virt(HeadRigState st, Camera cam)
        {
            e = new ForwardIris.Eye { eye = st.eye, apex = 13.85f, scan = ShadowMatchJob.Scan, irisRmm = st.irisR };
            float mmW = st.eye.lossyScale.x; C0 = st.eye.InverseTransformPoint(cam.transform.position); C1 = st.eye.InverseTransformPoint(cam.transform.position + cam.transform.right * 2f * mmW);
        }
        Vector2 Straight(Vector3 C, Vector3 P) { float tz = (-e.apex - C.z) / (P.z - C.z); return new Vector2(C.x + (P.x - C.x) * tz, C.y + (P.y - C.y) * tz); }
        bool Err(Vector3 C, Vector3 P, Vector2 A, out Vector2 er, out Vector3 dAir)
        {
            er = Vector2.zero; dAir = (new Vector3(A.x, A.y, -e.apex) - C).normalized;
            if (!ForwardIris.ThroughCornea(e, C, dAir, out var p2, out var d2)) return false;
            var q = p2 + d2 * ((P.z - p2.z) / d2.z); er = new Vector2(q.x - P.x, q.y - P.y); return true;
        }
        bool Aim(Vector3 C, Vector3 P, ref Vector2 prevA, out Vector3 dAir)
        {
            dAir = Vector3.zero; var S = Straight(C, P);
            var A = (!float.IsNaN(prevA.x) && (P - prevP).sqrMagnitude < 0.25f) ? prevA + (S - Straight(C, prevP)) * 0.88f : S * 0.88f;
            for (int it = 0; it < 25; it++)
            {
                if (!Err(C, P, A, out var e0, out dAir)) return false;
                if (e0.sqrMagnitude < 1e-8f) { prevA = A; return true; }
                const float h = 1e-3f;
                if (!Err(C, P, A + new Vector2(h, 0), out var ex, out _) || !Err(C, P, A + new Vector2(0, h), out var ey, out _)) return false;
                float a11 = (ex.x - e0.x) / h, a21 = (ex.y - e0.y) / h, a12 = (ey.x - e0.x) / h, a22 = (ey.y - e0.y) / h, det = a11 * a22 - a12 * a21;
                if (Mathf.Abs(det) < 1e-8f) return false;
                var dA = new Vector2((-e0.x * a22 + e0.y * a12) / det, (-a11 * e0.y + a21 * e0.x) / det);
                if (dA.magnitude > 1f) dA = dA.normalized; A += dA;
            }
            if (Err(C, P, A, out var ef, out dAir) && ef.sqrMagnitude < 1e-6f) { prevA = A; return true; }
            return false;
        }
        public Vector3 Map(Vector3 P)
        {
            if (!Aim(C0, P, ref prevA0, out var d0) || !Aim(C1, P, ref prevA1, out var d1)) { fail++; prevP = P; return P; }
            prevP = P; ok++;
            // closest approach of the two air lines C0 + d0 s, C1 + d1 t
            var w = C0 - C1; float b = Vector3.Dot(d0, d1), d = Vector3.Dot(d0, w), f = Vector3.Dot(d1, w), den = 1 - b * b;
            float s0 = den > 1e-9f ? (b * f - d) / den : Vector3.Dot(P - C0, d0); var V = C0 + d0 * s0;
            float vz = V.z + e.apex, pz = P.z + e.apex; if (!(vz > 0.3f * pz && vz < 1.2f * pz)) { float t = (-e.apex + 0.8f * pz - C0.z) / d0.z; V = C0 + d0 * t; }   // guard: paraxial 0.8 depth
            return V;
        }
    }
    // eye-frame pupil centre at the margin depth (mean of IrisMorph's margin ring, un-refracted mesh)
    static Vector3 PupilCentreEye(HeadRigState st, IrisMorph im)
    {
        var src = im.mesh.vertices; int ring = im.NS + 2; float z = 0; for (int i = 0; i < im.NA; i++) z += st.eye.InverseTransformPoint(im.transform.TransformPoint(src[i * ring])).z;
        return new Vector3(im.centreOffset.x, im.centreOffset.y, z / im.NA);
    }
    // band_physics: with the real refracting cornea (ptRefractCornea) the black pupil backdrop must cover the TRUE pupil (the scene's
    // default disc is smaller: the lit globe interior showed through the pupil as a grey ring); same disc as RefractInterior, unmapped
    static string TrueBackdrop(HeadRigState st)
    {
        var bd = st.eye.Find("PupilBackdrop (display only)"); var im = st.eye.GetComponentInChildren<IrisMorph>(true); if (bd == null || im == null) return "backdrop n/a";
        float rb = (im.lastR != null && im.lastR.Length > 0 ? im.lastR.Max() : im.pupilRadius) + 0.6f; var V = new List<Vector3> { Vector3.zero }; var T = new List<int>();
        for (int k = 0; k < 96; k++) { float ph = 2 * Mathf.PI * k / 96; V.Add(new Vector3(rb * Mathf.Cos(ph), rb * Mathf.Sin(ph), 0)); T.AddRange(new[] { 0, 1 + k, 1 + (k + 1) % 96 }); }
        var bm = new Mesh { name = "PupilBackdrop_true" }; bm.SetVertices(V); bm.SetTriangles(T, 0); bm.RecalculateNormals(); bd.GetComponent<MeshFilter>().sharedMesh = bm;
        var r0 = bd.GetComponent<MeshRenderer>(); if (r0 != null) r0.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.DynamicGeometry;
        return $"true backdrop r {rb:F2} mm";
    }
    internal static string RefractInterior(HeadRigState st, Camera cam)
    {
        var vt = new Virt(st, cam); Vector3 Map(Vector3 P) => vt.Map(P);
        float sumRatio = 0; int nRatio = 0;
        // 1. iris (IrisMorph's own un-refracted mesh -> a mapped copy on the renderer)
        var im = st.eye.GetComponentInChildren<IrisMorph>(true); string info = "";
        if (im != null && im.mesh != null)
        {
            var src = im.mesh.vertices; var dst = new Vector3[src.Length]; var tI = im.transform;
            for (int i = 0; i < src.Length; i++) dst[i] = tI.InverseTransformPoint(st.eye.TransformPoint(Map(st.eye.InverseTransformPoint(tI.TransformPoint(src[i])))));
            // apparent / true radius at the pupil margin (ring 0 of the front surface, every column)
            int ring = im.NS + 2;
            for (int i = 0; i < im.NA; i++) { var p0 = st.eye.InverseTransformPoint(tI.TransformPoint(src[i * ring])); var v0 = st.eye.InverseTransformPoint(tI.TransformPoint(dst[i * ring])); var c2 = im.centreOffset; float rr = (new Vector2(p0.x, p0.y) - c2).magnitude; if (rr > 0.1f) { sumRatio += (new Vector2(v0.x, v0.y) - c2).magnitude / rr; nRatio++; } }
            var mf = im.GetComponent<MeshFilter>(); var vm = mf.sharedMesh != null && mf.sharedMesh != im.mesh ? mf.sharedMesh : new Mesh { name = "IrisMorph_virtual", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.DontSave };
            vm.Clear(); vm.vertices = dst; vm.uv = im.mesh.uv; vm.triangles = im.mesh.triangles; vm.RecalculateNormals(); vm.RecalculateBounds(); mf.sharedMesh = vm;
            info += $"iris {vt.ok}/{vt.ok + vt.fail} mapped, margin apparent/true {(nRatio > 0 ? sumRatio / nRatio : 0):F4}; ";
        }
        // 2. black pupil backdrop, rebuilt at the current pupil (radius max margin + 0.6 mm, 4.6 mm behind the apex) and mapped
        var bd = st.eye.Find("PupilBackdrop (display only)");
        if (bd != null && im != null)
        {
            float rb = (im.lastR != null && im.lastR.Length > 0 ? im.lastR.Max() : im.pupilRadius) + 0.6f; var V = new List<Vector3> { Vector3.zero }; var T = new List<int>();
            for (int k = 0; k < 96; k++) { float ph = 2 * Mathf.PI * k / 96; V.Add(new Vector3(rb * Mathf.Cos(ph), rb * Mathf.Sin(ph), 0)); T.AddRange(new[] { 0, 1 + k, 1 + (k + 1) % 96 }); }
            var bt = bd.transform; int f0 = vt.fail;
            for (int i = 0; i < V.Count; i++) V[i] = bt.InverseTransformPoint(st.eye.TransformPoint(Map(st.eye.InverseTransformPoint(bt.TransformPoint(V[i])))));
            var bm = new Mesh { name = "PupilBackdrop_virtual" }; bm.SetVertices(V); bm.SetTriangles(T, 0); bm.RecalculateNormals(); bd.GetComponent<MeshFilter>().sharedMesh = bm;
            info += $"backdrop r {rb:F2} ({vt.fail - f0} unmapped); ";
        }
        // 3. the sclera shell's limbal wall (first 8 x 256 vertices of AnatomicalEye.ScleraShell): inside the cornea, seen through it
        var scl = st.eye.GetComponentsInChildren<MeshFilter>(true).FirstOrDefault(m => m.name == "ScleraGeo");
        if (scl != null && scl.sharedMesh != null && scl.sharedMesh.name.StartsWith("AnatomicalSclera"))
        {
            if (wallMesh != scl.sharedMesh || wallSrc == null) { wallSrc = scl.sharedMesh.vertices; }
            var vv = (Vector3[])wallSrc.Clone(); var sT = scl.transform; int f0 = vt.fail, nW = Mathf.Min(8 * 256, vv.Length);
            for (int i = 0; i < nW; i++) vv[i] = sT.InverseTransformPoint(st.eye.TransformPoint(Map(st.eye.InverseTransformPoint(sT.TransformPoint(wallSrc[i])))));
            var sm = scl.sharedMesh; sm.vertices = vv; sm.RecalculateNormals(); sm.RecalculateBounds(); wallMesh = sm;
            info += $"limbal wall {nW - (vt.fail - f0)}/{nW} mapped";
        }
        return info;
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
    internal static float Interp(float[] xs, float[] ys, float x)
    {
        if (x <= xs[0]) return ys[0]; for (int i = 1; i < xs.Length; i++) if (x <= xs[i]) return Mathf.Lerp(ys[i - 1], ys[i], Mathf.InverseLerp(xs[i - 1], xs[i], x)); return ys[ys.Length - 1];
    }
    // each lash: a tapered TUBE (or camera-facing ribbon, tubes = false) along a curve leaving the lid along its outward normal tilted by the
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
            float bnd = (a.bend != null && s < a.bend.Length ? a.bend[s] : 0f) * (rng.NextDouble() < 0.5 ? -1f : 1f) * (0.5f + (float)rng.NextDouble());   // lateral bend, random sign, magnitude 0.5-1.5 x the segment median
            // lash frame: forward = toward the camera (eye -z), up = eye up, both rotated with the lid (lidRot about the eye's x axis);
            // elevation angles (take-off, curl) are measured from that forward axis, + = up
            var rotQ = Quaternion.AngleAxis(-lidRot, st.eye.right); var n = rotQ * (-st.eye.forward); var upT = rotQ * up;
            var p = root; var pts = new List<Vector3> { p };
            for (int i = 1; i <= segs; i++)
            {
                float t = i / (float)segs, ang = to + cu * Mathf.Pow(t, 1.5f);
                var yawQ = Quaternion.AngleAxis(-(yw + bnd * t), upT);   // picture is mirrored: + yaw toward image right; the bend turns the lash sideways along its length
                var dir = yawQ * (Mathf.Cos(ang) * n + Mathf.Sin(ang) * upT);
                p += dir * (L / segs); pts.Add(p);
            }
            AddStrand(V, T, pts, w, 0.25f * w, cam, a.tubes, a.tubeSides);
        }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V.Select(v => lit.transform.InverseTransformPoint(v)).ToList()); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds();
        lit.sharedMesh = m; mask.sharedMesh = m;
    }
    // MEASURED 3D lashes: each polyline drawn as a camera-facing ribbon through its own 3D points (no re-shaping), width tapering
    // linearly root -> tip; lashes binned by NIR transmission into submeshes (bin 0 = the opaque lash material, others a
    // transparent copy with alpha 1 - transmit). The mask is geometric coverage (white, every submesh). Reports the root's
    // picture offset from the strip's lash line (roots should sit ON it) and the mean 3D length.
    internal static string BuildLashes3D(MeshFilter lit, MeshFilter mask, MeshRenderer lmr, MeshRenderer kmr, List<Lash3D> ls, string space, In a, HeadRigState st, Camera cam,
                                LidMarginStrip.Result strip, Material mat0, Material maskMat, Dictionary<int, Material> bins)
    {
        Vector3 W(float x, float y, float z) { var p = new Vector3(x, y, z); return space == "eye" ? st.eye.TransformPoint(p) : space == "world" ? p : st.transform.TransformPoint(p); }
        float sc = st.eye.lossyScale.x; var V = new List<Vector3>(); var byBin = new SortedDictionary<int, List<int>>();
        float lenSum = 0; var dys = new List<float>(); int made = 0;
        foreach (var L in ls)
        {
            int n = Mathf.Min(L.x.Length, Mathf.Min(L.y.Length, L.z.Length)); if (n < 2) continue;
            var pts = new List<Vector3>(); for (int i = 0; i < n; i++) pts.Add(W(L.x[i], L.y[i], L.z[i]));
            for (int i = 1; i < n; i++) lenSum += (pts[i] - pts[i - 1]).magnitude / sc;
            float w0 = (L.width > 0 ? L.width : a.seedWidthMm) * sc, w1 = (L.widthTip > 0 ? L.widthTip : 0.25f * (L.width > 0 ? L.width : a.seedWidthMm)) * sc;
            int bin = Mathf.Clamp(Mathf.RoundToInt(Mathf.Clamp01(L.transmit) / 0.05f), 0, 19);
            if (!byBin.TryGetValue(bin, out var T)) { T = new List<int>(); byBin[bin] = T; }
            AddStrand(V, T, pts, w0, w1, cam, a.tubes, a.tubeSides);
            made++;
            if (strip != null)
            {   // root vs the strip's lash line in picture px (same column)
                var sp = cam.WorldToScreenPoint(pts[0]); float X = W0 - 1 - sp.x * W0 / a.width, Y = H0 - sp.y * H0 / a.height;
                // vs the strip's ANTERIOR EDGE A at the same picture column (2026-12-22: AnteriorAt returns U, the joined head edge, and
                // reported -30 px for roots that sit exactly on A, checked by projection)
                int m2 = strip.xs.Count; if (m2 >= 2 && X >= strip.xs[0] && X <= strip.xs[m2 - 1]) { int k2 = 0; while (k2 + 2 < m2 && strip.xs[k2 + 1] < X) k2++; var A2 = Vector3.Lerp(strip.A[k2], strip.A[k2 + 1], Mathf.InverseLerp(strip.xs[k2], strip.xs[k2 + 1], X)); var sa = cam.WorldToScreenPoint(A2); dys.Add(Y - (H0 - sa.y * H0 / a.height)); }
            }
        }
        var m = new Mesh { indexFormat = IndexFormat.UInt32, subMeshCount = Mathf.Max(1, byBin.Count) }; m.SetVertices(V.Select(v => lit.transform.InverseTransformPoint(v)).ToList());
        var mats = new List<Material>(); int si = 0;
        foreach (var kv in byBin)
        {
            m.SetTriangles(kv.Value, si++);
            if (kv.Key == 0) mats.Add(mat0);
            else
            {
                if (!bins.TryGetValue(kv.Key, out var mt))
                {
                    float al = 1f - kv.Key * 0.05f; mt = new Material(mat0) { name = $"Lash_transmit{kv.Key * 5:D2}" }; var c = mat0.GetColor("_BaseColor"); c.a = al; mt.SetColor("_BaseColor", c);
                    HDMaterial.SetSurfaceType(mt, true); mt.SetFloat("_BlendMode", 0f); mt.SetFloat("_DoubleSidedEnable", 1f); HDMaterial.ValidateMaterial(mt); bins[kv.Key] = mt;
                }
                mats.Add(mt);
            }
        }
        m.RecalculateNormals(); m.RecalculateBounds();
        lit.sharedMesh = m; mask.sharedMesh = m; lmr.sharedMaterials = mats.Count > 0 ? mats.ToArray() : new[] { mat0 }; kmr.sharedMaterials = Enumerable.Repeat(maskMat, Mathf.Max(1, mats.Count)).ToArray();
        return $"3D {made}/{ls.Count} lashes ({space}), mean 3D length {(made > 0 ? lenSum / made : 0):F2} mm, root - lash line median {(dys.Count > 0 ? dys.OrderBy(q => q).ElementAt(dys.Count / 2) : float.NaN):F1} px (n {dys.Count}; lash line = the strip's anterior edge A), transmit bins {string.Join("/", byBin.Keys.Select(k => k * 5))}%";
    }
    // one hair strand through pts (root first), width w0 at the root tapering linearly (arc length) to w1 at the tip.
    // tube: a ring of `sides` vertices per point (parallel-transported frame, smooth normals) - the same diameter seen from the
    // camera AND from every LED (shadows); ribbon: two vertices per point, facing the camera.
    static void AddStrand(List<Vector3> V, List<int> T, List<Vector3> pts, float w0, float w1, Camera cam, bool tube, int sides)
    {
        int n = pts.Count; if (n < 2) return; float tot = 0; for (int i = 1; i < n; i++) tot += (pts[i] - pts[i - 1]).magnitude; float cum = 0; int b = V.Count;
        sides = Mathf.Max(3, sides); Vector3 nrm = Vector3.zero;
        for (int i = 0; i < n; i++)
        {
            if (i > 0) cum += (pts[i] - pts[i - 1]).magnitude; float t = tot > 0 ? cum / tot : 0, rad = 0.5f * Mathf.Lerp(w0, w1, t);
            var tang = (pts[Mathf.Min(i + 1, n - 1)] - pts[Mathf.Max(i - 1, 0)]).normalized;
            if (!tube)
            {
                var view = (cam.transform.position - pts[i]).normalized; var wv = Vector3.Cross(tang, view).normalized * rad;
                V.Add(pts[i] - wv); V.Add(pts[i] + wv);
                if (i > 0) { int q = b + 2 * (i - 1); T.AddRange(new[] { q, q + 1, q + 2, q + 1, q + 3, q + 2 }); }
                continue;
            }
            if (i == 0) nrm = Vector3.Cross(tang, Mathf.Abs(Vector3.Dot(tang, Vector3.up)) < 0.9f ? Vector3.up : Vector3.right).normalized;
            else nrm = Vector3.ProjectOnPlane(nrm, tang).normalized;   // parallel transport
            var bin = Vector3.Cross(tang, nrm);
            for (int k = 0; k < sides; k++) { float ph = 2 * Mathf.PI * k / sides; V.Add(pts[i] + (Mathf.Cos(ph) * nrm + Mathf.Sin(ph) * bin) * rad); }
            if (i > 0)
                for (int k = 0; k < sides; k++)
                {
                    int a0 = b + (i - 1) * sides + k, a1 = b + (i - 1) * sides + (k + 1) % sides, c0 = a0 + sides, c1 = a1 + sides;
                    T.AddRange(new[] { a0, c0, a1, a1, c0, c1 });
                }
        }
    }
    // the render camera in the RIG frame (mm; st.transform local) - what an external 3D lash solver needs (after goggleShift + aim)
    static string CamRig(HeadRigState st, Camera cam)
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture; var t = st.transform;
        string V(Vector3 v) => string.Format(inv, "[{0:F4},{1:F4},{2:F4}]", v.x, v.y, v.z);
        return "{" + $"\"pos\":{V(t.InverseTransformPoint(cam.transform.position))},\"fwd\":{V(t.InverseTransformDirection(cam.transform.forward))},\"up\":{V(t.InverseTransformDirection(cam.transform.up))},\"right\":{V(t.InverseTransformDirection(cam.transform.right))},\"vfov\":{cam.fieldOfView.ToString("F5", inv)},\"eye\":{V(t.InverseTransformPoint(st.eye.position))}" + "}";
    }
    // the strip rows (posterior P on the globe, anterior A = lash line, U = joined head edge) in the RIG frame, every 4th column
    static string StripRig(LidMarginStrip.Result s, HeadRigState st)
    {
        if (s == null || s.xs.Count < 2) return ""; var inv = System.Globalization.CultureInfo.InvariantCulture; var t = st.transform; var o = new List<string>();
        for (int k = 0; k < s.xs.Count; k += 4) { var p = t.InverseTransformPoint(s.P[k]); var q = t.InverseTransformPoint(s.A[k]); var u = t.InverseTransformPoint(s.U[k]);
            o.Add(string.Format(inv, "[{0:F1},{1:F3},{2:F3},{3:F3},{4:F3},{5:F3},{6:F3},{7:F3},{8:F3},{9:F3}]", s.xs[k], p.x, p.y, p.z, q.x, q.y, q.z, u.x, u.y, u.z)); }
        return string.Join(",", o);
    }
    // SEEDED lashes (3D triangulation of detected real lashes): the root lies on the camera ray of the root pixel at the depth of
    // the strip's lash-line point there; every further pixel's 3D point is the point on ITS camera ray closest to the smooth
    // continuation of the lash so far (step = the pixel step in mm x 1.2, direction blended 60/40 old/new), starting from a
    // take-off prior (the lash-line normal tilted seedTakeoffDeg up). Depth along each ray is thus set by continuity from the
    // root; the image path is reproduced exactly. Ribbons facing the camera, width seedWidthMm tapering to 25 %.
    static string BuildSeedLashes(MeshFilter lit, MeshFilter mask, List<SeedLash> seeds, In a, HeadRigState st, Camera cam, LidMarginStrip.Result strip)
    {
        var V = new List<Vector3>(); var T = new List<int>(); float sc = st.eye.lossyScale.x; int made = 0; float lenSum = 0;
        foreach (var sd in seeds)
        {
            Vector3 Ray0(float px, float py, out Vector3 o) { var s2 = LidMarginStrip.PicToScreen(new Vector2(px, py), a.width, a.height); var r = cam.ScreenPointToRay(new Vector3(s2.x, s2.y, 0)); o = r.origin; return r.direction; }
            if (!LidMarginStrip.AnteriorAt(strip, cam, sd.x[0], out var A, out var nA)) continue;
            var dr0 = Ray0(sd.x[0], sd.y[0], out var o0); var P = o0 + dr0 * Vector3.Dot(A - o0, dr0);
            float to = a.seedTakeoffDeg * Mathf.Deg2Rad; var d = (Mathf.Cos(to) * nA + Mathf.Sin(to) * st.eye.up).normalized;
            var pts = new List<Vector3> { P };
            for (int i = 1; i < sd.x.Length; i++)
            {
                float pd = Mathf.Sqrt((sd.x[i] - sd.x[i - 1]) * (sd.x[i] - sd.x[i - 1]) + (sd.y[i] - sd.y[i - 1]) * (sd.y[i] - sd.y[i - 1])) / a.pxPerMm * sc * 1.2f;
                var dr = Ray0(sd.x[i], sd.y[i], out var o); var Q = P + d * pd; var Pi = o + dr * Vector3.Dot(Q - o, dr);
                var dn = (Pi - P).normalized; d = (0.6f * d + 0.4f * dn).normalized; lenSum += (Pi - P).magnitude / sc; P = Pi; pts.Add(P);
            }
            float w = a.seedWidthMm * sc; AddStrand(V, T, pts, w, 0.25f * w, cam, a.tubes, a.tubeSides);
            made++;
        }
        var m = new Mesh { indexFormat = IndexFormat.UInt32 }; m.SetVertices(V.Select(v => lit.transform.InverseTransformPoint(v)).ToList()); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds();
        lit.sharedMesh = m; mask.sharedMesh = m;
        return $"{made}/{seeds.Count} lashes, mean 3D length {(made > 0 ? lenSum / made : 0):F2} mm";
    }
    static PathTracing ptOn; static int ptSppS; static List<Renderer> ptHidden = new List<Renderer>();
    // black goggle enclosure (eye-parent frame, mm): front face at z = -frontMm (behind the camera), sides at x +-55, y -45..+50, from the
    // front face back to z = +15 (into the head); inward-facing, double-sided, albedo a (black plastic / foam NIR reflectance)
    static GameObject BuildEnclosure(HeadRigState st, float a, float frontMm)
    {
        var go = new GameObject("GoggleEnclosure"); go.transform.SetParent(st.eye.parent, false); go.transform.position = st.eye.position; go.transform.rotation = st.eye.parent.rotation;
        float zf = -frontMm, zb = 15f, x0 = -55f, x1 = 55f, y0 = -45f, y1 = 50f; var s = st.eye.lossyScale.x;
        Vector3 P(float x, float y, float z) => new Vector3(x, y, z) * s / go.transform.lossyScale.x;
        var V = new List<Vector3>(); var T = new List<int>();
        void Quad(Vector3 a0, Vector3 a1, Vector3 a2, Vector3 a3) { int b = V.Count; V.AddRange(new[] { a0, a1, a2, a3 }); T.AddRange(new[] { b, b + 1, b + 2, b, b + 2, b + 3 }); }
        Quad(P(x0, y0, zf), P(x1, y0, zf), P(x1, y1, zf), P(x0, y1, zf));   // front (mirror image of the temple box)
        Quad(P(x0, y1, zf), P(x1, y1, zf), P(x1, y1, zb), P(x0, y1, zb));   // top
        Quad(P(x0, y0, zb), P(x1, y0, zb), P(x1, y0, zf), P(x0, y0, zf));   // bottom
        Quad(P(x0, y0, zb), P(x0, y0, zf), P(x0, y1, zf), P(x0, y1, zb));   // side
        Quad(P(x1, y0, zf), P(x1, y0, zb), P(x1, y1, zb), P(x1, y1, zf));   // side
        var m = new Mesh { name = "GoggleEnclosure" }; m.SetVertices(V); m.SetTriangles(T, 0); m.RecalculateNormals(); m.RecalculateBounds();
        go.AddComponent<MeshFilter>().sharedMesh = m; var mr = go.AddComponent<MeshRenderer>(); mr.sharedMaterial = HdrpUtil.Lit(new Color(a, a, a), 0.3f, 0f, true); mr.shadowCastingMode = ShadowCastingMode.TwoSided;
        mr.rayTracingMode = UnityEngine.Experimental.Rendering.RayTracingMode.Static; return go;
    }
    // path-traced shot: ptSppS samples accumulated (chunks of 32 with different seeds, as ShadowMatchJob), tonemapped to the
    // same 8-bit output as the raster Shot (ARGB32 target)
    static void ShotPT(Camera cam, string path, int w, int h)
    {
        var hdrp = RenderPipelineManager.currentPipeline as HDRenderPipeline; int chunk = Mathf.Min(32, ptSppS), n = Mathf.Max(1, ptSppS / chunk);
        var hid = new List<Renderer>(); foreach (var r0 in ptHidden) if (r0 != null && r0.enabled) { r0.enabled = false; hid.Add(r0); }
        var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGBFloat); rt.Create(); var old = cam.targetTexture; cam.targetTexture = rt; cam.Render();
        var acc = new Color[w * h];
        for (int c = 0; c < n; c++)
        {
            ptOn.customSeed.Override(1000 + 7919 * c); hdrp.ResetPathTracing(); hdrp.BeginRecording(chunk, 1f, 0f, 1f);
            for (int i = 0; i < chunk + 1; i++) { hdrp.PrepareNewSubFrame(); cam.Render(); }
            hdrp.EndRecording();
            RenderTexture.active = rt; var tc = new Texture2D(w, h, TextureFormat.RGBAFloat, false, true); tc.ReadPixels(new Rect(0, 0, w, h), 0, 0); tc.Apply(); RenderTexture.active = null;
            var px = tc.GetPixels(); UnityEngine.Object.DestroyImmediate(tc); for (int i = 0; i < px.Length; i++) acc[i] += px[i];
        }
        cam.targetTexture = old; rt.Release(); foreach (var r0 in hid) r0.enabled = true;
        // the ARGB32 raster target stores sRGB-encoded values; encode the averaged linear radiance the same way
        var o = new Texture2D(w, h, TextureFormat.RGB24, false); var op = new Color32[w * h];
        for (int i = 0; i < op.Length; i++) { var cc = acc[i] / n; byte E(float v) => (byte)Mathf.Clamp(Mathf.RoundToInt(255f * Mathf.LinearToGammaSpace(Mathf.Max(0, v))), 0, 255); op[i] = new Color32(E(cc.r), E(cc.g), E(cc.b), 255); }
        o.SetPixels32(op); o.Apply(); File.WriteAllBytes(path, o.EncodeToPNG()); UnityEngine.Object.DestroyImmediate(o);
        File.WriteAllBytes(path.Replace(".png", ".f32"), acc.SelectMany(cc => BitConverter.GetBytes((0.2126f * cc.r + 0.7152f * cc.g + 0.0722f * cc.b) / n)).ToArray());
    }
    // raster shot into a FLOAT target -> linear luminance .f32 (Unity row order, as ShotPT)
    static void ShotLinearAvg(Camera cam, string path, int w, int h, int n)
    {   // mean of n linear shots (ray-traced area-shadow noise differs per render)
        n = Mathf.Max(1, n); float[] acc = null;
        for (int k = 0; k < n; k++)
        {
            var tmp = path + ".tmp"; ShotLinear(cam, tmp, w, h); var b = File.ReadAllBytes(tmp); File.Delete(tmp);
            if (acc == null) acc = new float[b.Length / 4];
            for (int j = 0; j < acc.Length; j++) acc[j] += BitConverter.ToSingle(b, 4 * j) / n;
        }
        File.WriteAllBytes(path, acc.SelectMany(v => BitConverter.GetBytes(v)).ToArray());
    }
    static void ShotLinear(Camera cam, string path, int w, int h)
    {
        var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGBFloat); rt.Create(); var old = cam.targetTexture; cam.targetTexture = rt;
        for (int i = 0; i < 3; i++) cam.Render();
        RenderTexture.active = rt; var tc = new Texture2D(w, h, TextureFormat.RGBAFloat, false, true); tc.ReadPixels(new Rect(0, 0, w, h), 0, 0); tc.Apply(); RenderTexture.active = null;
        var px = tc.GetPixels(); UnityEngine.Object.DestroyImmediate(tc); cam.targetTexture = old; rt.Release();
        File.WriteAllBytes(path, px.SelectMany(cc => BitConverter.GetBytes(0.2126f * cc.r + 0.7152f * cc.g + 0.0722f * cc.b)).ToArray());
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
