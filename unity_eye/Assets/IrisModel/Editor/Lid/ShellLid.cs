// ShellLid.cs -- ILidModel over LidBuilder (the parameterized shell + lip resting on the eye). No geometry change.
using System.Collections.Generic;
using UnityEngine;

public class ShellLid : ILidModel
{
    GameObject go;
    Vector3[] margin = new Vector3[0];
    public Vector3[] Margin => margin;
    public IEnumerable<Renderer> ShadowCasters => go != null ? go.GetComponentsInChildren<Renderer>() : new Renderer[0];

    public static Material DefaultMaterial() => HdrpUtil.Lit(new Color(0.75f, 0.62f, 0.58f), 0.3f, 0f, true);

    public GameObject Build(LidSpec s, RigParams p, Transform root)
    {
        s.ApplyTo(p);
        var eye = root.Find("Eye").GetComponentInChildren<MeshRenderer>();
        go = LidBuilder.Build(p, root, eye, DefaultMaterial());
        margin = LidBuilder.LastMarginInner.ToArray();
        return go;
    }
}
