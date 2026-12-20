// RigViewsJob.cs -- render-server job "rig_views": open a saved scene (SMI_Rig or SMI_Head_Rig) and render it from
// OUTSIDE cameras with everything visible (goggles, eye cup, head), lit by a headlamp at each viewpoint: for checking
// the rig's geometry against the goggle photos. Input:
//   {"kind":"rig_views","scene":"Assets/Scenes/SMI_Rig.unity","outDir":"...","prefix":"rig","width":1200,"height":900}
// Result: {"views":[png paths]}. The scene is opened, not modified or saved.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;

public class RigViewsJob : IIrisJob
{
    [Serializable] class In { public string scene = "Assets/Scenes/SMI_Rig.unity"; public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/rig_views"; public string prefix = "rig"; public int width = 1200, height = 900; }
    [Serializable] class Out { public List<string> views = new List<string>(); }
    public string Kind => "rig_views";

    // name, camera position (mm, scene frame: eye centre at the origin, gaze -z, +x = subject's left), look-at point
    static readonly (string name, Vector3 pos, Vector3 at)[] Views =
    {
        ("front_oblique", new Vector3(-90f, 60f, -170f), new Vector3(5f, 0f, -20f)),     // in front, nasal side, above
        ("temple_side", new Vector3(170f, 15f, -10f), new Vector3(10f, 0f, -20f)),        // from the temple (outside the box)
        ("top", new Vector3(5f, 190f, -20f), new Vector3(5f, 0f, -20f)),                  // from above
        ("behind_visor", new Vector3(0f, 0f, -150f), new Vector3(0f, 0f, 0f)),           // straight in front, through the visor
    };

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        var o = new Out();
        Directory.CreateDirectory(a.outDir);
        EditorSceneManager.OpenScene(a.scene, OpenSceneMode.Single);
        foreach (var r in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
            if (r.gameObject.name != "ReferenceOverlay (BN_070622 L f531)") r.enabled = true;   // housing etc. may be hidden
        yield return null;
        int k = 0;
        foreach (var v in Views)
        {
            if (ctx.CancelRequested) throw new OperationCanceledException("rig_views cancelled");
            ctx.Progress((float)k / Views.Length, "rig_views: " + v.name);
            var cam = HdrpUtil.MakeCamera("OutsideCam_" + v.name, 35f, null);
            cam.transform.position = v.pos;
            cam.transform.LookAt(v.at, Vector3.up);
            cam.farClipPlane = 5000f;
            float d = (v.at - v.pos).magnitude;
            var lamp = HdrpUtil.PointLight("Headlamp_" + v.name, v.pos + new Vector3(0f, 25f, 0f), d * d * 1.2f, 2f, false, null);
            lamp.shadows = LightShadows.None;
            var px = HdrpUtil.RenderFloat(cam, a.width, a.height, 2);
            string f = Path.Combine(a.outDir, $"{a.prefix}_{v.name}.png");
            HdrpUtil.SavePng(px, a.width, a.height, f);
            o.views.Add(f);
            UnityEngine.Object.DestroyImmediate(cam.gameObject);
            UnityEngine.Object.DestroyImmediate(lamp.gameObject);
            k++;
            yield return null;
        }
        ctx.Progress(1f, "rig_views: done");
        ctx.Result(JsonUtility.ToJson(o));
    }
}
