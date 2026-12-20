// HeadRigJob.cs -- render-server job "head_rig": (re)build Assets/Scenes/SMI_Head_Rig.unity (HeadRigBuilder.Build)
// and render its cameras for a check: SideCam (the real camera, via the hot mirror) and VirtualCam flipped like the
// SMI video. Input: {"kind":"head_rig","rebuild":true,"width":1440,"height":1080,"accum":8,"outDir":"..."}.
// Result: the PNG paths, the build info (triangles, eye geometry) and the render times.
using System;
using System.Collections;
using System.IO;
using UnityEditor.SceneManagement;
using UnityEngine;

public class HeadRigJob : IIrisJob
{
    [Serializable] class In { public bool rebuild = true; public int width = 1440, height = 1080, accum = 8; public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS"; }
    [Serializable] class Out { public string sideCam, virtualCam, buildInfo; public float secondsBuild, secondsSide, secondsVirtual; }
    public string Kind => "head_rig";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        var o = new Out();
        Directory.CreateDirectory(a.outDir);
        double t = JobFiles.Now();
        if (a.rebuild) { ctx.Progress(0.05f, "head_rig: building the scene"); HeadRigBuilder.Build(); }
        else EditorSceneManager.OpenScene(HeadRigBuilder.ScenePath);
        o.secondsBuild = (float)(JobFiles.Now() - t);
        var info = Path.Combine(Application.dataPath, "../Logs/head_rig_build.json");
        o.buildInfo = File.Exists(info) ? File.ReadAllText(info) : "";
        yield return null;
        if (ctx.CancelRequested) throw new OperationCanceledException("head_rig cancelled");

        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); st.overlayOn = false; st.Apply();
        var side = GameObject.Find("SideCam").GetComponent<Camera>();
        ctx.Progress(0.3f, "head_rig: SideCam");
        t = JobFiles.Now();
        var px = HdrpUtil.RenderFloat(side, a.width, a.height, a.accum);
        o.sideCam = Path.Combine(a.outDir, "head_rig_sidecam.png"); HdrpUtil.SavePng(px, a.width, a.height, o.sideCam);
        o.secondsSide = (float)(JobFiles.Now() - t);
        yield return null;
        ctx.Progress(0.65f, "head_rig: VirtualCam");
        t = JobFiles.Now();
        px = HdrpUtil.RenderFloat(st.virtualCam, a.width, a.height, a.accum);
        o.virtualCam = Path.Combine(a.outDir, "head_rig_virtualcam_flipped.png");
        HdrpUtil.SavePng(HdrpUtil.FlipX(px, a.width, a.height), a.width, a.height, o.virtualCam);
        o.secondsVirtual = (float)(JobFiles.Now() - t);
        ctx.Progress(1f, "head_rig: done");
        ctx.Result(JsonUtility.ToJson(o));
    }
}
