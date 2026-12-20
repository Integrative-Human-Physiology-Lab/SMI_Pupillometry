// EchoJob.cs -- job "echo": returns its input; optional sleep_s (cancellable), progress at the start, middle, end.
using System;
using System.Collections;
using UnityEngine;

public class EchoJob : IIrisJob
{
    [Serializable] class In { public float sleep_s; }
    public string Kind => "echo";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        ctx.Progress(0f, "echo: start");
        double t0 = JobFiles.Now();
        bool half = false;
        while (JobFiles.Now() - t0 < a.sleep_s)
        {
            if (ctx.CancelRequested) throw new OperationCanceledException("echo cancelled");
            if (!half && JobFiles.Now() - t0 > a.sleep_s / 2) { ctx.Progress(0.5f, "echo: half"); half = true; }
            yield return null;
        }
        ctx.Progress(1f, "echo: done");
        ctx.Result(ctx.InputJson);
    }
}
