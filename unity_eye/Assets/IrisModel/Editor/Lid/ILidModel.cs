// ILidModel.cs -- the replaceable upper-lid model (Plan 2, Task 2). Jobs build the lid only through this interface.
using System.Collections.Generic;
using UnityEngine;

public interface ILidModel
{
    GameObject Build(LidSpec s, RigParams p, Transform root);
    Vector3[] Margin { get; }                       // the inner margin polyline (rig frame, mm)
    IEnumerable<Renderer> ShadowCasters { get; }    // everything of the lid that casts a shadow (lashes included later)
}

public static class LidModels
{
    public static ILidModel For(RigParams p)
    {
        switch (p.lidModel)
        {
            case null: case "": case "shell": return new ShellLid();
            case "head": throw new System.NotImplementedException("lidModel 'head' (head model with eyelashes) is Plan 2 Task 13");
            default: throw new System.ArgumentException("lidModel must be 'shell' or 'head', got " + p.lidModel);
        }
    }
}
