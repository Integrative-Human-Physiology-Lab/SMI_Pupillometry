using NUnit.Framework;

public class JobRegistryTests
{
    [Test]
    public void FindsEchoJob()
    {
        var j = JobRegistry.Get("echo");
        Assert.IsNotNull(j);
        Assert.AreEqual("echo", j.Kind);
        Assert.IsNull(JobRegistry.Get("no_such_kind"));
    }

    [Test]
    public void EchoJobReturnsInput()
    {
        var ctx = new JobContext { InputJson = "{\"kind\":\"echo\",\"a\":1}" };
        var r = JobRunner.RunToEnd(JobRegistry.Get("echo"), ctx);
        Assert.AreEqual(ctx.InputJson, r);
        Assert.GreaterOrEqual(ctx.ProgressCount, 2);
    }
}
