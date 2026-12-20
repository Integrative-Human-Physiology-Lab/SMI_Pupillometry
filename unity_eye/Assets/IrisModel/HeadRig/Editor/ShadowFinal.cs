// ShadowFinal.cs -- headless entry: run ShadowMatchJob synchronously with a JSON file of inputs.
//   Unity.exe -batchmode -force-d3d12 -projectPath <project> -executeMethod ShadowFinal.Run -shadowJson <file.json> -quit
using System.IO;
using UnityEngine;

public static class ShadowFinal
{
    public static void Run()
    {
        var args = System.Environment.GetCommandLineArgs(); string f = null;
        for (int i = 0; i < args.Length - 1; i++) if (args[i] == "-shadowJson") f = args[i + 1];
        foreach (var job in File.ReadAllText(f).Split('\n'))
        {
            if (string.IsNullOrWhiteSpace(job)) continue;
            var ctx = new JobContext { Id = "final", InputJson = job, OnProgress = (p, m) => Debug.Log($"ShadowFinal {p:F2} {m}") };
            var r = JobRunner.RunToEnd(new ShadowMatchJob(), ctx);
            Debug.Log("ShadowFinal result: " + r);
        }
    }
}
