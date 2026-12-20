// RenderServer.cs -- a persistent Unity render server for the eye rig: Unity starts once, then renders jobs.
//   Unity.exe -batchmode -force-d3d12 -projectPath unity_eye -executeMethod RenderServer.Run [-serverDir <dir>] -logFile <log>
// (no -quit). Python passes a serverDir per project (UNITY_RENDERS/_server/<project key>), so servers of different
// project copies never share jobs; the heartbeat names the project. Polls <serverDir>/jobs/*.json from EditorApplication.update. A job file is a RigParams JSON (with
// outDir and name). Each job is rendered exactly as the one-shot RenderHarness.Render (new scene, full rig build,
// same outputs and info.json), then <job>.done (the info JSON) or <job>.error (the message) is written atomically
// next to it and the job file is removed. A job failure never stops the server. A job {"stop": true} ends it with
// EditorApplication.Exit(0). <serverDir>/heartbeat.json is rewritten every second: pid, time, started, jobsDone,
// busy (the job being rendered; the heartbeat pauses during a render).
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class RenderServer
{
    public const string DefaultDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/_server";

    [Serializable] class Heartbeat { public int pid; public double time, started; public int jobsDone, jobsFailed; public string busy = ""; public string state = "running"; public string project; }
    [Serializable] class StopProbe { public bool stop; }

    static string dir, jobs;
    static Heartbeat hb;
    static double lastBeat;
    static bool working, stopping;

    public static void Run()
    {
        dir = Arg("-serverDir") ?? DefaultDir;
        jobs = Path.Combine(dir, "jobs");
        Directory.CreateDirectory(jobs);
        hb = new Heartbeat { pid = System.Diagnostics.Process.GetCurrentProcess().Id, started = Now(),
                             project = Path.GetFullPath(Path.Combine(Application.dataPath, "..")).Replace('\\', '/') };
        Beat(true);
        EditorApplication.update += Tick;
        Debug.Log($"RenderServer: running (pid {hb.pid}), jobs in {jobs}");
    }

    static double Now() => (DateTime.UtcNow - new DateTime(1970, 1, 1)).TotalSeconds;

    static string Arg(string name)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1];
        return null;
    }

    static void Beat(bool force = false)
    {
        double t = Now();
        if (!force && t - lastBeat < 1.0) return;
        lastBeat = t;
        hb.time = t;
        try { WriteAtomic(Path.Combine(dir, "heartbeat.json"), JsonUtility.ToJson(hb)); }
        catch (Exception) { }          // a client may be reading it right now: the next beat will do
    }

    // write to <path>.tmp, then replace <path> (retried: on Windows a reader holding the file blocks the replace)
    static void WriteAtomic(string path, string text)
    {
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, text);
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

    static void Tick()
    {
        if (working || stopping) return;
        Beat();
        string job;
        try { job = Directory.GetFiles(jobs, "*.json").OrderBy(f => f, StringComparer.Ordinal).FirstOrDefault(); }
        catch (Exception) { return; }
        if (job == null) return;
        working = true;
        string id = Path.GetFileNameWithoutExtension(job);
        string baseName = Path.Combine(jobs, id);
        try
        {
            hb.busy = id; Beat(true);
            string text = File.ReadAllText(job);
            File.Delete(job);
            if (text.Contains("\"stop\"") && JsonUtility.FromJson<StopProbe>(text).stop)
            {
                stopping = true;
                hb.state = "stopped"; hb.busy = ""; Beat(true);
                WriteAtomic(baseName + ".done", "{\"stopped\": true}");
                Debug.Log("RenderServer: stop");
                EditorApplication.update -= Tick;
                EditorApplication.Exit(0);
                return;
            }
            var p = JsonUtility.FromJson<RigParams>(text);
            if (p == null || string.IsNullOrEmpty(p.outDir) || string.IsNullOrEmpty(p.name))
                throw new ArgumentException("job is not a RigParams JSON with outDir and name");
            var t0 = Now();
            var info = RenderHarness.Render(p);
            hb.jobsDone++;
            WriteAtomic(baseName + ".done", JsonUtility.ToJson(info));
            Debug.Log($"RenderServer: job {id} done in {Now() - t0:F1} s");
        }
        catch (Exception e)
        {
            hb.jobsFailed++;
            Debug.LogError("RenderServer: job " + id + " failed: " + e);
            try { WriteAtomic(baseName + ".error", e.GetType().Name + ": " + e.Message + "\n" + e); } catch (Exception) { }
        }
        finally
        {
            if (!stopping)
            {
                // free what the job created (meshes, textures, materials, render textures, probe captures): without
                // this GPU memory grows job after job until the device hangs
                try { EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single); } catch (Exception) { }
                EditorUtility.UnloadUnusedAssetsImmediate(true);
                GC.Collect();
                hb.busy = ""; Beat(true);
            }
            working = false;
        }
    }
}
