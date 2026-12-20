using NUnit.Framework;
using UnityEditor.SceneManagement;
using UnityEngine;

public class EyeGeometryTests
{
    static readonly EyeGeometry.Cam Cam = new EyeGeometry.Cam { fPx = 4400, distMm = 78, w = 1452, h = 1079 };
    static readonly Vector2 Euv = new Vector2(726, 540);

    [Test]
    public void MirrorFlipAndGazeSign()
    {
        var uv = EyeGeometry.ModelToFrame(new Vector3(1, 0, -10), Cam, Euv);
        Assert.Less(uv.x, Euv.x);                                   // +x (subject's left) -> frame image left
        Assert.AreEqual(Euv.y, uv.y, 1e-4);
        Assert.Less(EyeGeometry.ModelToFrame(new Vector3(0, 1, -10), Cam, Euv).y, Euv.y);
        var apex = EyeGeometry.GazeDir(20, 0) * 13f;
        Assert.Greater(apex.x, 0f);
        Assert.Less(EyeGeometry.ModelToFrame(apex, Cam, Euv).x, Euv.x);  // gazeX +20 -> cornea apex at frame image left
        Assert.Greater(EyeGeometry.GazeDir(0, 10).y, 0f);
        // FrameToRay inverts ModelToFrame
        var p = new Vector3(2.5f, -1.2f, -11f);
        var r = EyeGeometry.FrameToRay(EyeGeometry.ModelToFrame(p, Cam, Euv), Cam, Euv);
        float t = Vector3.Dot(p - r.origin, r.direction);
        Assert.Less((r.origin + t * r.direction - p).magnitude, 1e-3f);
    }

    [Test]
    public void CorneaSphereNearLeGrand()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var root = new GameObject("Rig");
        var eye = RigBuilder.BuildEye(new RigParams(), root.transform, out _);
        var (cd, R) = EyeGeometry.CorneaSphere(eye.GetComponentInChildren<MeshRenderer>());
        Debug.Log($"EyeGeometryTests: cornea sphere R {R:F3} mm, centre {cd:F3} mm");
        // Plan 2 expected Le Grand's 7.86 mm; the HDRP eye mesh measures 10.19 mm (centre 3.72 mm): its cornea is
        // FLATTER than a human cornea (ledger ruling, Task 2). The test pins the measured sphere that geometry.py and
        // the jobs use, and that it is a clean sphere; replacing the cornea by a 7.8 mm cap is Valentin's call.
        var fit = EyeGeometry.FitSphere(EyeGeometry.CorneaVertices(eye.GetComponentInChildren<MeshRenderer>()));
        Assert.AreEqual(10.19f, R, 0.15f, $"cornea sphere R {R:F3} mm (centre {cd:F3})");
        Assert.AreEqual(3.72f, cd, 0.15f);
        Assert.Less(fit.rms, 0.05f);
    }

    [Test]
    public void InCupRejectsBehindEye()
    {
        var p = new RigParams();
        Assert.IsNotNull(EyeGeometry.InCup(p, new Vector3(0, 0, 5)));
        Assert.IsNotNull(EyeGeometry.InCup(p, new Vector3(0, 0, -5)));          // inside the eyeball
        Assert.IsNull(EyeGeometry.InCup(p, new Vector3(-9.5f, 0f, -20.1f)));   // the default nasal rim LED
    }

    [Test]
    public void ShellLidMatchesLidBuilder()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var p = new RigParams { lidY0 = 1.5f, lidCurv = 0.02f, lidTilt = 0.03f };
        var root = new GameObject("Rig");
        var eye = RigBuilder.BuildEye(p, root.transform, out _);
        LidBuilder.Build(p, root.transform, eye.GetComponentInChildren<MeshRenderer>(), ShellLid.DefaultMaterial());
        var a = LidBuilder.LastMarginInner.ToArray();
        Object.DestroyImmediate(root.transform.Find("Lid").gameObject);
        var lid = new ShellLid();
        lid.Build(LidSpec.From(p), p, root.transform);
        var b = lid.Margin;
        Assert.AreEqual(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++) Assert.Less((a[i] - b[i]).magnitude, 1e-4f);
        Assert.IsNotEmpty(lid.ShadowCasters);
    }
}
