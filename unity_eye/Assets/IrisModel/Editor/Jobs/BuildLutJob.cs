// BuildLutJob.cs -- job "build_lut" (Plan 2, Task 9): the shadow lookup table of one session, ONE file, checkpointed.
// factor[lidY0, lidTilt, lidCurv, gazeX, gazeY, pupilR, angle, offset] (+ pupil_px, noise, done per state node,
// meta.json) in LUT/<session>/lut.npz, read by analysis/eyemodel/shadow_lut.py. Nodes run pose by pose (gazeX, gazeY,
// pupilR outer): the no-lid reference is rendered once per pose and shared by its lid nodes. The file is rewritten
// atomically every `checkpoint_every` nodes and on cancel; a rerun loads it when the meta (grid + hashes) matches and
// renders only the nodes not done. A meta mismatch is refused (naming the difference). Over max_hours (planned renders
// x s_per_render) it refuses unless force. meta.complete is true only when every node is done.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

public class BuildLutJob : IIrisJob
{
    [Serializable] public class Axes { public float[] lidY0, lidTilt, lidCurv, gazeX, gazeY, pupilR; }
    [Serializable] public class Grid { public Axes axes = new Axes(); public float[] angles_deg, offsets_mm; }
    [Serializable] public class In
    {
        public Grid grid = new Grid();
        public string @out = "";
        public float max_hours = 10.5f, s_per_render = 20f;
        public bool force;
        public string rig_hash = "", shadow_hash = "", session = "";
        public string sampler = "real";          // "real" (path tracer, Task 8) | "fake" (FakeShadowSampler.Linear)
        public int checkpoint_every = 5;
        public RigParams rig = new RigParams();  // the fitted session rig (camera, LEDs, lidThick, LED size)
    }
    [Serializable] public class Meta
    {
        public bool complete; public Grid grid; public string rig_hash, shadow_hash, session, fingerprint, server_version, date;
        public int nodes, nodes_done, nolid_renders;
    }
    [Serializable] class Out { public string path; public bool complete; public int nodes, rendered, skipped, nolid; public float hours_planned; }

    public string Kind => "build_lut";
    public IShadowSampler Sampler;               // tests inject a FakeShadowSampler
    public static Func<In, IShadowSampler> RealSampler;   // set by the real ShadowSampler (Task 8)

    public static int[] Dims(Grid g) => new[] { g.axes.lidY0.Length, g.axes.lidTilt.Length, g.axes.lidCurv.Length,
                                                 g.axes.gazeX.Length, g.axes.gazeY.Length, g.axes.pupilR.Length };

    public static string GridKey(Grid g) => JsonUtility.ToJson(g);

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson);
        if (string.IsNullOrEmpty(a.@out)) throw new ArgumentException("build_lut: 'out' (the lut.npz path) is required");
        var g = a.grid;
        var d = Dims(g);
        int nA = g.angles_deg.Length, nO = g.offsets_mm.Length;
        int nodes = d[0] * d[1] * d[2] * d[3] * d[4] * d[5], perNode = nA * nO;
        var factor = new float[nodes * perNode];
        var pupilPx = new float[nodes]; var noise = new float[nodes]; var done = new bool[nodes];
        for (int i = 0; i < factor.Length; i++) factor[i] = float.NaN;

        // resume from the checkpoint (same grid and hashes) or refuse a mismatch
        if (File.Exists(a.@out))
        {
            var (arrs, texts) = NpzWriter.Read(a.@out);
            var m = JsonUtility.FromJson<Meta>(texts["meta.json"]);
            var diff = new List<string>();
            if (GridKey(m.grid) != GridKey(g)) diff.Add("grid");
            if (m.rig_hash != a.rig_hash) diff.Add($"rig_hash {m.rig_hash} != {a.rig_hash}");
            if (m.shadow_hash != a.shadow_hash) diff.Add($"shadow_hash {m.shadow_hash} != {a.shadow_hash}");
            if (diff.Count > 0) throw new InvalidOperationException($"build_lut: {a.@out} exists with a different meta ({string.Join("; ", diff)}): refusing (move it away to rebuild)");
            factor = NpzWriter.ToF32(arrs["factor"]); pupilPx = NpzWriter.ToF32(arrs["pupil_px"]);
            noise = NpzWriter.ToF32(arrs["noise"]); done = NpzWriter.ToBool(arrs["done"]);
        }
        int todo = 0; foreach (var x in done) if (!x) todo++;
        // poses still needed (a pose is needed if any of its lid nodes is not done)
        int nPose = d[3] * d[4] * d[5], posesTodo = 0;
        for (int q = 0; q < nPose; q++) { if (PoseNodes(d, q).Exists(n => !done[n])) posesTodo++; }
        float hours = (todo + posesTodo) * a.s_per_render / 3600f;
        ctx.Progress(0f, $"build_lut: {nodes} nodes ({todo} to render) + {posesTodo} no-lid poses = {todo + posesTodo} renders, ~{hours:F1} h planned");
        if (hours > a.max_hours && !a.force)
            throw new InvalidOperationException($"build_lut: planned {hours:F1} h > max_hours {a.max_hours} (pass force)");

        var sampler = Sampler ?? (a.sampler == "fake" ? new FakeShadowSampler() :
                                  RealSampler != null ? RealSampler(a) : throw new InvalidOperationException("build_lut: no real ShadowSampler registered (Plan 2 Task 8)"));
        int rendered = 0, nolid = 0, sinceCk = 0;
        var t0 = JobFiles.Now();
        for (int q = 0; q < nPose; q++)
        {
            var pn = PoseNodes(d, q);
            if (!pn.Exists(n => !done[n])) continue;
            int i3 = q / (d[4] * d[5]), i4 = (q / d[5]) % d[4], i5 = q % d[5];
            var pose = new ShadowPose { gazeX = g.axes.gazeX[i3], gazeY = g.axes.gazeY[i4], pupilR = g.axes.pupilR[i5] };
            var p = JsonUtility.FromJson<RigParams>(JsonUtility.ToJson(a.rig));
            p.gazeX = pose.gazeX; p.gazeY = pose.gazeY; p.pupilR = pose.pupilR;
            yield return sampler.Nolid(p, pose); nolid++;
            foreach (int n in pn)
            {
                if (done[n]) continue;
                int i0 = n / (d[1] * d[2] * nPose), i1 = (n / (d[2] * nPose)) % d[1], i2 = (n / nPose) % d[2];
                var lid = new LidSpec { lidY0 = g.axes.lidY0[i0], lidTilt = g.axes.lidTilt[i1], lidCurv = g.axes.lidCurv[i2],
                                        lidThick = a.rig.lidThick, lash = a.rig.lash ?? new LashSpec() };
                var r = new ShadowSample();
                yield return sampler.Sample(p, lid, pose, g.angles_deg, g.offsets_mm, r);
                for (int i = 0; i < nA; i++) for (int j = 0; j < nO; j++) factor[n * perNode + i * nO + j] = r.factor[i, j];
                pupilPx[n] = r.apparentPupilPx; noise[n] = r.noise; done[n] = true; rendered++; sinceCk++;
                double el = JobFiles.Now() - t0;
                ctx.Progress((float)(nodes - todo + rendered) / nodes, $"node {n} done ({rendered}/{todo}); {el / rendered:F1} s/node; ETA {(todo - rendered) * el / rendered / 3600:F2} h");
                if (sinceCk >= a.checkpoint_every) { Save(a, d, nA, nO, factor, pupilPx, noise, done, nolid); sinceCk = 0; }
                if (ctx.CancelRequested)
                {
                    Save(a, d, nA, nO, factor, pupilPx, noise, done, nolid);
                    throw new OperationCanceledException($"build_lut cancelled after {rendered} nodes (checkpoint saved)");
                }
                yield return null;
            }
        }
        bool complete = Save(a, d, nA, nO, factor, pupilPx, noise, done, nolid);
        ctx.Result(JsonUtility.ToJson(new Out { path = a.@out, complete = complete, nodes = nodes, rendered = rendered, skipped = nodes - todo, nolid = nolid, hours_planned = hours }));
    }

    // state-node indices (C order over the 6 axes) of pose q = (gazeX, gazeY, pupilR) index
    static List<int> PoseNodes(int[] d, int q)
    {
        int nPose = d[3] * d[4] * d[5]; var l = new List<int>();
        for (int lid = 0; lid < d[0] * d[1] * d[2]; lid++) l.Add(lid * nPose + q);
        return l;
    }

    static bool Save(In a, int[] d, int nA, int nO, float[] factor, float[] pupilPx, float[] noise, bool[] done, int nolid)
    {
        int nd = 0; foreach (var x in done) if (x) nd++;
        var meta = new Meta { complete = nd == done.Length, grid = a.grid, rig_hash = a.rig_hash, shadow_hash = a.shadow_hash,
                              session = a.session, fingerprint = Application.unityVersion, server_version = "plan2-task9",
                              date = DateTime.Now.ToString("s"), nodes = done.Length, nodes_done = nd, nolid_renders = nolid };
        var shp = new List<int>(d) { nA, nO };
        NpzWriter.Write(a.@out, new Dictionary<string, NpzWriter.Arr> {
            { "factor", NpzWriter.F32(factor, shp.ToArray()) },
            { "pupil_px", NpzWriter.F32(pupilPx, d) }, { "noise", NpzWriter.F32(noise, d) }, { "done", NpzWriter.Bool(done, d) } },
            new Dictionary<string, string> { { "meta.json", JsonUtility.ToJson(meta, true) } });
        return meta.complete;
    }
}
