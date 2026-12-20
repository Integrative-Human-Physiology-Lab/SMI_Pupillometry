// RunTestsJob.cs -- job "run_tests": runs EditMode tests inside the live render server (TestRunnerApi,
// synchronously), so tests need no second Unity on a project the server already holds. Input: filter (a regex on
// the full test names; empty = all IrisModel tests). Result: {tests: [{name, result, message}]}.
using System;
using System.Collections;
using System.Collections.Generic;
using UnityEditor.TestTools.TestRunner.Api;
using UnityEngine;

public class RunTestsJob : IIrisJob
{
    [Serializable] class In { public string filter = ""; }
    [Serializable] public class Row { public string name, result, message; }
    [Serializable] public class Out { public Row[] tests; }
    public string Kind => "run_tests";

    class Cb : ICallbacks
    {
        public readonly List<Row> rows = new List<Row>();
        public bool finished;
        public void RunStarted(ITestAdaptor t) { }
        public void RunFinished(ITestResultAdaptor r) { finished = true; }
        public void TestStarted(ITestAdaptor t) { }
        public void TestFinished(ITestResultAdaptor r)
        {
            if (r.HasChildren || r.Test.IsSuite) return;
            rows.Add(new Row { name = r.Test.FullName, result = r.TestStatus.ToString(), message = r.Message ?? "" });
        }
    }

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        var api = ScriptableObject.CreateInstance<TestRunnerApi>();
        var cb = new Cb();
        api.RegisterCallbacks(cb);
        var f = new Filter { testMode = TestMode.EditMode, assemblyNames = new[] { "IrisModel.Tests" } };
        if (!string.IsNullOrEmpty(a.filter)) f.groupNames = new[] { a.filter };
        ctx.Progress(0f, "run_tests: " + a.filter);
        api.Execute(new ExecutionSettings(f) { runSynchronously = true });
        double t0 = JobFiles.Now();
        while (!cb.finished && JobFiles.Now() - t0 < 1800) yield return null;
        api.UnregisterCallbacks(cb);
        UnityEngine.Object.DestroyImmediate(api);
        ctx.Result(JsonUtility.ToJson(new Out { tests = cb.rows.ToArray() }));
    }
}
