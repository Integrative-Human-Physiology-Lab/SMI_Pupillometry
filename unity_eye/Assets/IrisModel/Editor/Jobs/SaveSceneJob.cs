// SaveSceneJob.cs -- render-server job "save_scene": rebuild and save Assets/Scenes/SMI_Rig.unity (SaveScene.Build).
using System.Collections;

public class SaveSceneJob : IIrisJob
{
    public string Kind => "save_scene";

    public IEnumerator Run(JobContext ctx)
    {
        ctx.Progress(0.1f, "save_scene: building SMI_Rig");
        SaveScene.Build();
        yield return null;
        ctx.Progress(1f, "save_scene: done");
        ctx.Result("{\"scene\":\"" + SaveScene.ScenePath + "\"}");
    }
}
