// IJob.cs -- long-running jobs inside the persistent render server (Plan 2, Task 1).
// A job file <id>.json with a "kind" field is dispatched to the IIrisJob of that kind (JobRegistry). Run() is a
// coroutine-style enumerator: the server steps it from EditorApplication.update within a time budget, so long jobs
// yield to the server loop (heartbeat, GPU frames). `yield return <IEnumerator>` runs a sub-coroutine.
// The job reads its input from ctx.InputJson (the whole job file; JsonUtility ignores fields a job does not know),
// reports ctx.Progress(frac, msg) (-> <id>.progress), checks ctx.CancelRequested (<id>.cancel exists) and ends with
// ctx.Result(json) (-> <id>.done). Only the result, the progress/heartbeat and a checkpoint are written.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

public interface IIrisJob
{
    string Kind { get; }
    IEnumerator Run(JobContext ctx);
}

[Serializable] public class JobProgressMsg { public float frac; public string msg; public double time; public int n; }

public class JobContext
{
    public string Id = "job", InputJson = "{}", OutDir, JobsDir, CheckpointPath;
    public string ResultJson;
    public bool CancelFlag;                       // set by tests (no files)
    public float LastFrac; public string LastMsg; public int ProgressCount;
    public Action<float, string> OnProgress;

    public bool CancelRequested => CancelFlag || (JobsDir != null && File.Exists(Path.Combine(JobsDir, Id + ".cancel")));

    public void Progress(float frac, string msg)
    {
        LastFrac = frac; LastMsg = msg; ProgressCount++;
        OnProgress?.Invoke(frac, msg);
        if (JobsDir != null)
            JobFiles.WriteAtomic(Path.Combine(JobsDir, Id + ".progress"),
                JsonUtility.ToJson(new JobProgressMsg { frac = frac, msg = msg, time = JobFiles.Now(), n = ProgressCount }));
    }

    public void Result(string json) { ResultJson = json; }
}

public static class JobFiles
{
    public static double Now() => (DateTime.UtcNow - new DateTime(1970, 1, 1)).TotalSeconds;

    // write to <path>.tmp, then replace <path> (retried: on Windows a reader holding the file blocks the replace)
    public static void WriteAtomic(string path, string text)
    {
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, text);
        Replace(tmp, path);
    }

    public static void WriteAtomic(string path, byte[] data)
    {
        string tmp = path + ".tmp";
        File.WriteAllBytes(tmp, data);
        Replace(tmp, path);
    }

    static void Replace(string tmp, string path)
    {
        for (int i = 0; ; i++)
        {
            try
            {
                if (File.Exists(path)) File.Replace(tmp, path, null);
                else File.Move(tmp, path);
                return;
            }
            catch (IOException) when (i < 50) { System.Threading.Thread.Sleep(10); }
            catch (UnauthorizedAccessException) when (i < 50) { System.Threading.Thread.Sleep(10); }
        }
    }
}

// Steps a job's coroutine (with nested IEnumerators) until it ends.
public class JobRunner
{
    readonly Stack<IEnumerator> stack = new Stack<IEnumerator>();
    public bool Done { get; private set; }

    public JobRunner(IEnumerator root) { stack.Push(root); }

    // advance until `budgetSeconds` are used or the stack is empty; exceptions propagate to the caller
    public void Step(double budgetSeconds)
    {
        var t0 = JobFiles.Now();
        while (stack.Count > 0)
        {
            var top = stack.Peek();
            if (top.MoveNext())
            {
                if (top.Current is IEnumerator sub) stack.Push(sub);
                if (JobFiles.Now() - t0 >= budgetSeconds) return;
            }
            else stack.Pop();
        }
        Done = true;
    }

    // tests: run a job synchronously to its end
    public static string RunToEnd(IIrisJob job, JobContext ctx)
    {
        var r = new JobRunner(job.Run(ctx));
        while (!r.Done) r.Step(1.0);
        return ctx.ResultJson;
    }
}
