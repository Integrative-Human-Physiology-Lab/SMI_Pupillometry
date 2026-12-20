// ShadowSweepLive.cs -- the shadow sweep in a VISIBLE Editor, for watching (Valentin):
//   Unity.exe -projectPath unity_eye -executeMethod ShadowSweepLive.Run      (no -batchmode; the render server must be stopped)
// Runs ShadowMatchJob (sweep mode: LED distance along the glint rays x {full, nolash, nolid, flat}, ray-traced quick pass,
// band metrics in C#) stepped from EditorApplication.update, so the Game view (VirtualCam) repaints between variants.
// After each variant: UNITY_RENDERS/live/live.png (left: BN f531, right: render, mirrored like the SMI video, label burned in)
// and a line in live/live_log.txt; the "Shadow sweep (live)" window shows the same image and the metrics. The Editor stays open.
using System.IO;
using UnityEditor;
using UnityEngine;

public static class ShadowSweepLive
{
    public const string LiveDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/live";
    static JobRunner runner; static JobContext ctx;
    public static Texture2D LastImage; public static string LastText = "", Status = "";

    [MenuItem("IrisStudy/Head rig/Shadow sweep (live)")]
    public static void Run()
    {
        Directory.CreateDirectory(LiveDir);
        HeadRigBuilder.Build();   // rebuild SMI_Head_Rig with the committed rig (head fit, LEDs in front of the skin)
        File.WriteAllText(Path.Combine(LiveDir, "live_log.txt"), $"shadow sweep started {System.DateTime.Now:HH:mm:ss}\n");
        var input = new ShadowMatchJob.In { sweep = true, tag = "sweep", outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/shadow_match", liveDir = LiveDir, depth = false };
        ctx = new JobContext { Id = "live", InputJson = JsonUtility.ToJson(input), OnProgress = (f, m) => { Status = $"{f * 100:F0}%  {m}"; } };
        runner = new JobRunner(new ShadowMatchJob().Run(ctx));
        ShadowMatchJob.Live = (tex, text) => { LastImage = tex; LastText = text; ShadowSweepWindow.Open(); ShadowSweepWindow.RepaintAll(); };
        EditorApplication.update -= Step; EditorApplication.update += Step;
        ShadowSweepWindow.Open();
    }

    static void Step()
    {
        if (runner == null) return;
        try
        {
            runner.Step(0.02);
            UnityEditorInternal.InternalEditorUtility.RepaintAllViews();
            if (runner.Done)
            {
                Status = "done: " + ctx.ResultJson; runner = null; EditorApplication.update -= Step;
                File.AppendAllText(Path.Combine(LiveDir, "live_log.txt"), $"done {System.DateTime.Now:HH:mm:ss}\n");
                ShadowSweepWindow.RepaintAll();
            }
        }
        catch (System.Exception e)
        {
            Status = "FAILED: " + e.Message; runner = null; EditorApplication.update -= Step;
            File.AppendAllText(Path.Combine(LiveDir, "live_log.txt"), "FAILED " + e + "\n"); Debug.LogException(e);
        }
    }
}

public class ShadowSweepWindow : EditorWindow
{
    public static void Open() { var w = GetWindow<ShadowSweepWindow>("Shadow sweep (live)"); w.minSize = new Vector2(760, 480); }
    public static void RepaintAll() { foreach (var w in Resources.FindObjectsOfTypeAll<ShadowSweepWindow>()) w.Repaint(); }
    void OnGUI()
    {
        EditorGUILayout.LabelField(ShadowSweepLive.Status, EditorStyles.boldLabel);
        EditorGUILayout.LabelField(ShadowSweepLive.LastText, EditorStyles.wordWrappedLabel);
        if (ShadowSweepLive.LastImage != null)
        {
            var r = GUILayoutUtility.GetRect(position.width - 10, position.height - 80);
            GUI.DrawTexture(r, ShadowSweepLive.LastImage, ScaleMode.ScaleToFit);
        }
    }
}
