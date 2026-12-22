// ShadowFitJob.cs -- render-server job "shadow_fit": ONE joint, physics-bounded fit of the lid + lash band to several
// target frames, in one run (C#, the SMI_Head_Rig scene, forward-traced iris + ray-traced quick pass elsewhere).
// Parameters: shared (goggle / LEDs): LED distance along the glint rays, beam aim above the apex, emitter radius;
// per subject (lashes): strand length, droop, density, transmission; per frame: lid height (bisected to the image),
// gaze; one diffuse bounce term per frame (ambient weight, fitted in closed form on a grid: inter-reflection).
// Objective per frame: RMSE of the darkening profile above the pupil (0-150 px, / iris below) + mean over 6 columns
// along the lid margin (iris AND sclera) of |band min diff| + |band width diff| / 60. Coarse-to-fine coordinate
// descent from physics starting values; each step logged with its reason. Then holdout frames with all fitted
// parameters fixed (holdout subjects get the mean of the fitted lash parameters). Outputs <outDir>/fit_table.md,
// fit_log.md, fit_contact_sheet.png, and per-frame pupil-edge shadow factor CSVs (from the forward trace).
using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;

public class ShadowFitJob : IIrisJob
{
    [Serializable] public class Frame { public string name, subject, targetJson, targetPng, irisTexture; public float limbusR, limbusX, limbusY, lidY, gazeDownDeg, pupilFrac = 0.57f; public bool holdout; }
    [Serializable] public class In
    {
        public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/shadow_fit";
        public Frame[] frames;
        public Vector2 framingOffset = new Vector2(-21f, 3f);   // see ShadowMatchJob.In.framingOffset
        public int width = 720, height = 540, photons = 600000, passes = 2;
        public float d0 = 18f, aim0 = 0f, ledR0 = 1f;                         // physics starting values (sweep best, apex aim, 3 mm LED dome)
        public float len0 = 9f, droop0 = 30f, trans0 = 0.4f; public int strands0 = 130;
        public string ambGrid = "0,0.15,0.3,0.5,0.75,1,1.5,2";
        public string fixedLash = "";
        public string mode = "full";                                           // "full": LED + lash fit; "margin": lid margin + meniscus fit (LEDs, lashes frozen)
        public float lashTOverride = -1f;                                      // e.g. 0.9: lashes nearly transparent so the margin effect is isolated
        public float thick0 = 1.75f, round0 = 0.3f, menH0 = 0.25f, menR0 = 0.32f; public bool menOn = false; public float tilt0 = 0f, acd0 = 3.3f; public float marginAlbedo = -1f, marginSmooth = 0.5f; public bool roomOn = true; public float beamHalfDeg = 25f; public float beamSkirtFrac = 0f, beamSkirtHalfDeg = 60f, tubeDepth = 0f, tubeRadius = 2f; public Vector2 aimNasal = new Vector2(0, -999f), aimTemporal = new Vector2(0, -999f); public float lashCentralBoost = 0.3f; public int lashSeed = 0; public string headScaleXGrid = "1", lidSquintGrid = "0,15,30,45,60"; public bool hideCaruncle = true; public float cdNasal = 45f, cdTemporal = 150f, limbusSoftMm = 0.5f, limbusSoftCentreMm = 0.3f; public bool lashInTrace = true, lashInCamera = true; public int lashRows = 5; public float lashTakeoffDeg = 15f; public float lashNasalTakeoffDeg = 15f, lashNasalTipDeg = 35f, lashNasalYawDeg = 0f; public float lashTipDeg = 35f; public string scanEye = ShadowMatchJob.DefaultScanEye, scanFrame = "apex"; public bool scanFlipX = true; public string irisMorph = ShadowMatchJob.DefaultMorphRaw; public float morphPupilR = -1f; public bool indirectOn = false; public float indirectGain = 1f, scleraTrans = 0.45f; public string lashShape = "curlup";                                          // "BN:7,42,180,0.18;ML:10,36,130,0.63" (with passes = 0: evaluate only)
    }
    class P { public float d, aim, ledR, thick, round, menH, menR; public bool margin; public Dictionary<string, float[]> lash = new Dictionary<string, float[]>(); }   // lash: len, droop, strands, trans
    public string Kind => "shadow_fit";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson); Directory.CreateDirectory(a.outDir);
        var log = new List<string> { "# shadow fit log", "" };
        var subjects = a.frames.Where(f => !f.holdout).Select(f => f.subject).Distinct().ToList();
        var p = new P { d = a.d0, aim = a.aim0, ledR = a.ledR0, thick = a.thick0, round = a.round0, menH = a.menH0, menR = a.menR0, margin = a.mode == "margin" };
        foreach (var s in subjects) p.lash[s] = new[] { a.len0, a.droop0, a.strands0, a.trans0 };
        foreach (var part in (a.fixedLash ?? "").Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = part.Split(':'); p.lash[kv[0]] = kv[1].Split(',').Select(x => float.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        }
        var ambGrid = a.ambGrid.Split(',').Select(x => float.Parse(x, CultureInfo.InvariantCulture)).ToArray();

        // ---- evaluate one parameter set on a list of frames ----
        var lastErr = new Dictionary<string, (float err, float rmse, float band, float amb, float[] prof, float[] realProf, (int, float, int)[] bands, (int, float, int)[] realBands, int[] cols, float[] lum)>();
        IEnumerable EvalFrame(Frame f, float[] lash, string tag)
        {
            var jin = new ShadowMatchJob.In
            {
                tag = tag, outDir = a.outDir, width = a.width, height = a.height, variants = "rt_full,fw_full,rt_amb", depth = false, skinSssMm = 0,
                ledSource = "glints", clampToCup = false, dNasal = p.d, dTemporal = p.d, ledR = p.ledR, aimUpMm = p.aim,
                lashStrandLen = lash[0], lashDroopDeg = lash[1], lashStrands = Mathf.RoundToInt(lash[2]), lashTransmission = a.lashTOverride >= 0 ? a.lashTOverride : lash[3],
                marginOn = p.margin, marginThick = p.thick, marginRound = p.round, menH = p.menH, menR = p.menR, menOn = a.menOn, marginTilt = a.tilt0, acdMm = a.acd0, marginAlbedo = a.marginAlbedo, marginSmooth = a.marginSmooth, roomOn = a.roomOn, beamHalfDeg = a.beamHalfDeg, beamSkirtFrac = a.beamSkirtFrac, beamSkirtHalfDeg = a.beamSkirtHalfDeg, tubeDepth = a.tubeDepth, tubeRadius = a.tubeRadius, aimNasal = a.aimNasal, aimTemporal = a.aimTemporal, lashCentralBoost = a.lashCentralBoost, lashSeed = a.lashSeed, headScaleXGrid = a.headScaleXGrid, lidSquintGrid = a.lidSquintGrid, hideCaruncle = a.hideCaruncle, cdNasal = a.cdNasal, cdTemporal = a.cdTemporal, limbusSoftMm = a.limbusSoftMm, limbusSoftCentreMm = a.limbusSoftCentreMm, lashInTrace = a.lashInTrace, lashInCamera = a.lashInCamera, lashRows = a.lashRows, lashTakeoffDeg = a.lashTakeoffDeg, lashTipDeg = a.lashTipDeg, lashNasalTakeoffDeg = a.lashNasalTakeoffDeg, lashNasalTipDeg = a.lashNasalTipDeg, lashNasalYawDeg = a.lashNasalYawDeg, scanEye = a.scanEye, scanFrame = a.scanFrame, scanFlipX = a.scanFlipX, irisMorph = a.irisMorph, morphPupilR = a.morphPupilR, indirectOn = a.indirectOn, indirectGain = a.indirectGain, scleraTrans = a.scleraTrans, lashShape = a.lashShape,
                targetJson = f.targetJson, targetPng = f.targetPng, irisTexture = f.irisTexture, limbusR = f.limbusR, limbusX = f.limbusX, limbusY = f.limbusY, framingOffset = a.framingOffset,
                lidTargetY = f.lidY, gazeDownDeg = f.gazeDownDeg, pupilFrac = f.pupilFrac, fwPhotons = a.photons, rebuild = false
            };
            var sub = new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(jin), JobsDir = ctx.JobsDir };
            var r = new JobRunner(new ShadowMatchJob().Run(sub));
            while (!r.Done) { r.Step(0.05); yield return null; }
            var lumF = ShadowMatchJob.LastLum["fw_full"]; var amb = ShadowMatchJob.LastLum["amb"]; int w = ShadowMatchJob.LastW, h = ShadowMatchJob.LastH;
            // target metrics (statics now hold this frame's geometry)
            var tt = new Texture2D(2, 2); tt.LoadImage(File.ReadAllBytes(f.targetPng)); var tp = tt.GetPixels32(); var tv = new float[tp.Length];
            for (int i = 0; i < tp.Length; i++) tv[i] = tp[(tt.height - 1 - i / tt.width) * tt.width + i % tt.width].r;
            var real = new ShadowMatchJob.Pic { v = tv, w = tt.width, h = tt.height, unity = false };
            var cols = ShadowMatchJob.BandColsFor(); var realProf = real.ColProfile(); var realBands = cols.Select(x => real.Band(x)).ToArray();
            var pf = new ShadowMatchJob.Pic { v = lumF, w = w, h = h, unity = true }; var pa = new ShadowMatchJob.Pic { v = amb, w = w, h = h, unity = true };
            float iF = pf.IrisBelow(), iA = pa.IrisBelow();
            (float, float, float, float, float[], (int, float, int)[], float[]) best = (1e9f, 0, 0, 0, null, null, null);
            foreach (var wa in ambGrid)
            {
                float g = wa * iF / Mathf.Max(1e-9f, iA); var lum = new float[lumF.Length]; for (int i = 0; i < lum.Length; i++) lum[i] = lumF[i] + g * amb[i];
                var pc = new ShadowMatchJob.Pic { v = lum, w = w, h = h, unity = true }; var pr = pc.ColProfile(); var bd = cols.Select(x => pc.Band(x)).ToArray();
                int n = Mathf.Min(151, Mathf.Min(pr.Length, realProf.Length));
                float rm = Mathf.Sqrt(Enumerable.Range(0, n).Average(i => (pr[i] - realProf[i]) * (pr[i] - realProf[i])));
                float be = Enumerable.Range(0, cols.Length).Average(i => Mathf.Abs(bd[i].min - realBands[i].min) + Mathf.Abs(bd[i].width - realBands[i].width) / 60f);
                if (rm + be < best.Item1) best = (rm + be, rm, be, wa, pr, bd, lum);
            }
            lastErr[f.name] = (best.Item1, best.Item2, best.Item3, best.Item4, best.Item5, realProf, best.Item6, realBands, cols, best.Item7);
        }
        float lastTotal = 0;
        IEnumerable EvalAll(string why)
        {
            float tot = 0;
            foreach (var f in a.frames.Where(f => !f.holdout)) { foreach (var x in EvalFrame(f, p.lash[f.subject], "fit_" + f.name)) yield return x; tot += lastErr[f.name].err; }
            lastTotal = tot;
            log.Add($"- {why}: " + (p.margin ? $"margin ON thick {p.thick:F2} round {p.round:F2} meniscus h {p.menH:F2} R {p.menR:F2}; " : "margin OFF; ") + $"d {p.d:F1} mm, aim {p.aim:F1} mm, ledR {p.ledR:F2} mm, " + string.Join(", ", subjects.Select(s => $"{s} lash [len {p.lash[s][0]:F1} droop {p.lash[s][1]:F0} n {p.lash[s][2]:F0} T {p.lash[s][3]:F2}]")) +
                    $" -> total {tot:F3} (" + string.Join(", ", a.frames.Where(f => !f.holdout).Select(f => $"{f.name} {lastErr[f.name].err:F3}, amb {lastErr[f.name].amb}")) + ")");
            File.WriteAllLines(Path.Combine(a.outDir, "fit_log.md"), log);
        }

        foreach (var x in EvalAll(a.passes > 0 ? "start (physics values)" : "fixed parameters (evaluation only)")) yield return x;
        float bestTot = lastTotal;
        // coordinate descent: (getter, setter, step, lo, hi, reason)
        var coords = new List<(string name, Func<float> get, Action<float> set, float step, float lo, float hi, string why)>();
        if (a.mode == "margin")
        {
            coords.Add(("margin thickness", () => p.thick, v => p.thick = v, 0.25f, 1.5f, 2.0f, "anterior lash line to posterior mucocutaneous junction (1.5-2 mm): sets how far out the margin's lower face shadows grazing LED light"));
            coords.Add(("margin roundness", () => p.round, v => p.round = v, 0.2f, 0.1f, 0.6f, "rounding of the anterior-lower edge: sets the softness of the shadow edge"));
            coords.Add(("meniscus height", () => p.menH, v => p.menH = v, 0.05f, 0.2f, 0.3f, "tear meniscus height 0.2-0.3 mm: water strip that refracts light under the margin"));
            coords.Add(("meniscus radius", () => p.menR, v => p.menR = v, 0.075f, 0.25f, 0.4f, "meniscus curvature radius 0.25-0.4 mm: lens power of the strip (bright/dark rim)"));
        }
        else coords.AddRange(new List<(string name, Func<float> get, Action<float> set, float step, float lo, float hi, string why)>
        {
            ("LED distance d", () => p.d, v => p.d = v, 4f, 8f, 30f, "shared: sets LED solid angle + incidence through the cornea (band contrast)"),
            ("LED aim up", () => p.aim, v => p.aim = v, 2f, -3f, 6f, "shared: a beam aimed higher lights the upper lid/skin more (band ends)"),
            ("LED radius", () => p.ledR, v => p.ledR = v, 0.4f, 0.5f, 2f, "shared: emitter size sets the penumbra width of the lid/lash shadow"),
        });
        if (a.mode != "margin") foreach (var s in subjects)
        {
            var ss = s;
            coords.Add(($"{ss} lash length", () => p.lash[ss][0], v => p.lash[ss][0] = v, 2f, 5f, 13f, "per subject: lash length sets how far the fringe reaches over the iris"));
            coords.Add(($"{ss} lash droop", () => p.lash[ss][1], v => p.lash[ss][1] = v, 12f, 0f, 70f, "per subject: droop angle sets the fringe position in the image"));
            coords.Add(($"{ss} lash density", () => p.lash[ss][2], v => p.lash[ss][2] = v, 50f, 60f, 260f, "per subject: strand count sets the band depth"));
            coords.Add(($"{ss} lash transmission", () => p.lash[ss][3], v => p.lash[ss][3] = v, 0.15f, 0.1f, 0.8f, "per subject: thin hair transmits NIR; sets shadow depth"));
        }
        for (int pass = 0; pass < a.passes; pass++)
            foreach (var c in coords)
            {
                float step = c.step / (pass + 1), v0 = c.get(); bool moved = false;
                foreach (var dir in new[] { +1f, -1f })
                {
                    float v = Mathf.Clamp(v0 + dir * step, c.lo, c.hi); if (Mathf.Approximately(v, v0)) continue;
                    c.set(v);
                    foreach (var x in EvalAll($"pass {pass + 1}: {c.name} {v0:F2} -> {v:F2} ({c.why})")) yield return x;
                    if (lastTotal < bestTot - 1e-4f) { bestTot = lastTotal; moved = true; log.Add($"  kept ({c.name} = {v:F2})"); break; }
                    c.set(v0);
                }
                if (!moved) log.Add($"  {c.name} stays {v0:F2}");
                ctx.Progress(0.1f + 0.7f * (pass + coords.IndexOf(c) / (float)coords.Count) / a.passes, $"fit pass {pass + 1}: {c.name}");
            }
        // final: all frames (fit + holdout) with the fitted parameters fixed; holdout subjects get the mean lash parameters
        var meanLash = Enumerable.Range(0, 4).Select(i => subjects.Average(s => p.lash[s][i])).ToArray();
        var rows = new List<string> { "| frame | set | total err | profile RMSE | band err | ambient | " + "col min/width real vs model (6 columns) |", "|---|---|---|---|---|---|---|" };
        foreach (var f in a.frames)
        {
            var lash = f.holdout || !p.lash.ContainsKey(f.subject) ? meanLash : p.lash[f.subject];
            foreach (var x in EvalFrame(f, lash, "final_" + f.name)) yield return x;
            var e = lastErr[f.name];
            rows.Add($"| {f.name} | {(f.holdout ? "holdout" : "fit")} | {e.err:F3} | {e.rmse:F3} | {e.band:F3} | {e.amb} | " +
                     string.Join("; ", Enumerable.Range(0, e.cols.Length).Select(i => $"x{e.cols[i]} {e.realBands[i].Item2:F2}/{e.realBands[i].Item3} vs {e.bands[i].Item2:F2}/{e.bands[i].Item3}")) + " |");
            ctx.Progress(0.85f, $"final {f.name}");
        }
        rows.Add(""); rows.Add($"fitted: LED d {p.d:F1} mm along the glint rays, beam aim {p.aim:F1} mm above the apex, emitter radius {p.ledR:F2} mm; " +
                               string.Join("; ", subjects.Select(s => $"{s} lashes: length {p.lash[s][0]:F1} mm, droop {p.lash[s][1]:F0} deg, {p.lash[s][2]:F0} strands, transmission {p.lash[s][3]:F2}")) +
                               $"; holdout lashes = mean ({meanLash[0]:F1} mm, {meanLash[1]:F0} deg, {meanLash[2]:F0}, {meanLash[3]:F2})");
        File.WriteAllLines(Path.Combine(a.outDir, "fit_table.md"), rows); File.WriteAllLines(Path.Combine(a.outDir, "fit_log.md"), log);
        // contact sheet: real | model per frame (mirrored like the SMI picture), the model with its fitted ambient
        int tw = 480, th = 357; var sheet = new Color[2 * tw * th * a.frames.Length];
        for (int fi = 0; fi < a.frames.Length; fi++)
        {
            var f = a.frames[fi]; var e = lastErr[f.name];
            var tt = new Texture2D(2, 2); tt.LoadImage(File.ReadAllBytes(f.targetPng)); var tp = tt.GetPixels32(); var tv = new float[tp.Length];
            for (int i = 0; i < tp.Length; i++) tv[i] = tp[(tt.height - 1 - i / tt.width) * tt.width + i % tt.width].r;
            var real = new ShadowMatchJob.Pic { v = tv, w = tt.width, h = tt.height, unity = false };
            var model = new ShadowMatchJob.Pic { v = e.lum, w = a.width, h = a.height, unity = true };
            float W0 = tt.width, H0 = tt.height;
            // geometry statics belong to the last evaluated frame: use per-picture scaling only
            float kr = 83f / 255f / Med(real, W0, H0), km = 83f / 255f / Med(model, W0, H0);
            for (int y = 0; y < th; y++) for (int x = 0; x < tw; x++)
            {
                float xp = x * W0 / tw, yp = (th - 1 - y) * H0 / th; float gr = Mathf.Clamp01(real.At(xp, yp) * kr), gm = Mathf.Clamp01(model.At(xp, yp) * km);
                int row = (a.frames.Length - 1 - fi) * th + y; sheet[row * 2 * tw + x] = new Color(gr, gr, gr, 1); sheet[row * 2 * tw + tw + x] = new Color(gm, gm, gm, 1);
            }
        }
        var sh = new Texture2D(2 * tw, th * a.frames.Length, TextureFormat.RGB24, false); sh.SetPixels(sheet); sh.Apply();
        File.WriteAllBytes(Path.Combine(a.outDir, "fit_contact_sheet.png"), sh.EncodeToPNG());
        ctx.Result("{\"table\":\"" + Path.Combine(a.outDir, "fit_table.md").Replace("\\", "/") + "\",\"total\":" + bestTot.ToString(CultureInfo.InvariantCulture) + "}");
    }
    static float Med(ShadowMatchJob.Pic p, float W0, float H0)
    {
        var l = new List<float>(); for (int y = (int)(H0 * 0.3f); y < H0 * 0.7f; y += 8) for (int x = (int)(W0 * 0.2f); x < W0 * 0.8f; x += 8) l.Add(p.At(x, y)); l.Sort(); return Mathf.Max(1e-9f, l[l.Count / 2]);
    }
}
