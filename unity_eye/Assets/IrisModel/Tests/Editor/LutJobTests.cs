using System;
using System.IO;
using NUnit.Framework;
using UnityEngine;

public class LutJobTests
{
    public const string Dir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/tests/lut";

    static BuildLutJob.In Input(string name, float maxHours = 10f)
    {
        var g = new BuildLutJob.Grid
        {
            axes = new BuildLutJob.Axes { lidY0 = new[] { 1f, 2f }, lidTilt = new[] { -0.05f, 0.05f }, lidCurv = new[] { 0.01f },
                                          gazeX = new[] { -5f, 5f }, gazeY = new[] { 0f }, pupilR = new[] { 2f, 3f } },
            angles_deg = new[] { 0f, 90f, 180f, 270f }, offsets_mm = new[] { 0f, 0.3f }
        };
        Directory.CreateDirectory(Dir);
        var path = Path.Combine(Dir, name).Replace('\\', '/');
        if (File.Exists(path)) File.Delete(path);
        return new BuildLutJob.In { grid = g, @out = path, max_hours = maxHours, s_per_render = 20, rig_hash = "rigA", shadow_hash = "shA", checkpoint_every = 2 };
    }

    static string Run(BuildLutJob.In a, FakeShadowSampler s, JobContext ctx = null)
    {
        ctx ??= new JobContext();
        ctx.InputJson = JsonUtility.ToJson(a);
        return JobRunner.RunToEnd(new BuildLutJob { Sampler = s }, ctx);
    }

    [Test]
    public void WritesNpzNumpyCanRead()
    {
        // the file is read by numpy in analysis/tests/test_eyemodel_lut.py::test_unity_lut_file_numpy_reads
        var a = Input("fake_linear.npz");
        Run(a, new FakeShadowSampler());
        var (arrs, texts) = NpzWriter.Read(a.@out);
        CollectionAssert.AreEqual(new[] { 2, 2, 1, 2, 1, 2, 4, 2 }, arrs["factor"].shape);
        StringAssert.Contains("\"complete\": true", texts["meta.json"]);
    }

    [Test]
    public void ResumeFromCheckpoint()
    {
        var full = Input("full.npz"); Run(full, new FakeShadowSampler());
        var a = Input("resume.npz");
        var ctx = new JobContext();
        var s1 = new FakeShadowSampler(); s1.AfterSample = n => { if (n == 5) ctx.CancelFlag = true; };
        Assert.Throws<OperationCanceledException>(() => Run(a, s1, ctx));
        Assert.AreEqual(5, s1.SampleCalls);
        StringAssert.Contains("\"complete\": false", NpzWriter.Read(a.@out).texts["meta.json"]);
        var s2 = new FakeShadowSampler();
        Run(a, s2);
        Assert.AreEqual(16 - 5, s2.SampleCalls);                       // only the remaining nodes
        CollectionAssert.AreEqual(NpzWriter.Read(full.@out).arrays["factor"].data, NpzWriter.Read(a.@out).arrays["factor"].data);
        Run(a, new FakeShadowSampler());                                // complete: nothing more to render
    }

    [Test]
    public void RefusesOverBudget()
    {
        var a = Input("budget.npz", maxHours: 0.01f);                  // 16 + 4 renders x 20 s = 0.11 h
        var ex = Assert.Throws<InvalidOperationException>(() => Run(a, new FakeShadowSampler()));
        StringAssert.Contains("max_hours", ex.Message);
        a.force = true;
        Run(a, new FakeShadowSampler());
    }

    [Test]
    public void RefusesMetaMismatch()
    {
        var a = Input("mismatch.npz"); Run(a, new FakeShadowSampler());
        a.rig_hash = "rigB";
        var ex = Assert.Throws<InvalidOperationException>(() => { var c = new JobContext { InputJson = JsonUtility.ToJson(a) }; JobRunner.RunToEnd(new BuildLutJob { Sampler = new FakeShadowSampler() }, c); });
        StringAssert.Contains("rig_hash", ex.Message);
    }

    [Test]
    public void NolidShared()
    {
        var a = Input("nolid.npz"); var s = new FakeShadowSampler();
        Run(a, s);
        Assert.AreEqual(2 * 1 * 2, s.NolidCalls);                       // gazeX x gazeY x pupilR poses
        Assert.AreEqual(16, s.SampleCalls);
    }
}
