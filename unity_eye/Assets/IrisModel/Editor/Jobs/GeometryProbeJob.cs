// GeometryProbeJob.cs -- job "geometry_probe" (Plan 2, Task 2): the C# side of the geometry conventions, for
// cross-checks against analysis/eyemodel/geometry.py, and the session's eye spheres.
// Input: fPx, distMm, eyeU, eyeV, gap; points px/py/pz (projected); rays u/v with gazes gx/gy (hit on the analytic
// two-sphere eye AND on the eye mesh). Writes <outDir>/session_geometry.json (sclera_R, cornea_R, cornea_centre,
// cornea_fit_rms, mesh) when outDir is given. Result: the same numbers + per-item projections and hits (flat x,y,z).
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEditor.SceneManagement;
using UnityEngine;

public class GeometryProbeJob : IIrisJob
{
    [Serializable] class In
    {
        public float fPx = 4400, distMm = 78, eyeU = 726, eyeV = 540, gap = 0.02f;
        public float[] px = new float[0], py = new float[0], pz = new float[0];
        public float[] u = new float[0], v = new float[0], gx = new float[0], gy = new float[0];
        public string outDir = "";
    }
    [Serializable] public class SessionGeometry { public float sclera_R, cornea_R, cornea_centre, cornea_fit_rms; public string mesh; public int cornea_vertices; }
    [Serializable] class Out
    {
        public SessionGeometry geometry;
        public float[] proj_u, proj_v, hit_sph, hit_mesh;   // hits: x,y,z per ray (NaN = miss)
    }
    public string Kind => "geometry_probe";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson);
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var p = new RigParams();
        var root = new GameObject("Rig");
        var eye = RigBuilder.BuildEye(p, root.transform, out var g);
        var mr = eye.GetComponentInChildren<MeshRenderer>();
        var (cdist, cR) = EyeGeometry.CorneaSphere(mr);
        var fit = EyeGeometry.FitSphere(EyeGeometry.CorneaVertices(mr));
        var geo = new SessionGeometry { sclera_R = p.eyeR, cornea_R = cR, cornea_centre = cdist, cornea_fit_rms = fit.rms,
                                        mesh = RigBuilder.EyePrefab, cornea_vertices = EyeGeometry.CorneaVertices(mr).Count };
        ctx.Progress(0.2f, $"cornea sphere R {cR:F3} mm, centre {cdist:F3} mm");
        yield return null;
        var col = mr.gameObject.AddComponent<MeshCollider>();
        col.sharedMesh = mr.GetComponent<MeshFilter>().sharedMesh;
        var cam = new EyeGeometry.Cam { fPx = a.fPx, distMm = a.distMm };
        var euv = new Vector2(a.eyeU, a.eyeV);
        var o = new Out { geometry = geo, proj_u = new float[a.px.Length], proj_v = new float[a.px.Length],
                          hit_sph = new float[3 * a.u.Length], hit_mesh = new float[3 * a.u.Length] };
        for (int i = 0; i < a.px.Length; i++)
        {
            var uv = EyeGeometry.ModelToFrame(new Vector3(a.px[i], a.py[i], a.pz[i]), cam, euv);
            o.proj_u[i] = uv.x; o.proj_v[i] = uv.y;
        }
        for (int i = 0; i < a.u.Length; i++)
        {
            var r = EyeGeometry.FrameToRay(new Vector2(a.u[i], a.v[i]), cam, euv);
            var hs = EyeGeometry.EyeSurfaceHitSpheres(r, new Vector2(a.gx[i], a.gy[i]), geo.sclera_R, geo.cornea_R, geo.cornea_centre, a.gap);
            eye.transform.localRotation = Quaternion.Euler(a.gy[i], -a.gx[i], 0);
            var hm = EyeGeometry.EyeSurfaceHit(r, col, a.gap);
            Put(o.hit_sph, i, hs); Put(o.hit_mesh, i, hm);
            if (i % 20 == 0) yield return null;
        }
        if (!string.IsNullOrEmpty(a.outDir))
        {
            Directory.CreateDirectory(a.outDir);
            JobFiles.WriteAtomic(Path.Combine(a.outDir, "session_geometry.json"), JsonUtility.ToJson(geo, true));
        }
        ctx.Result(JsonUtility.ToJson(o));
    }

    static void Put(float[] arr, int i, Vector3? h)
    {
        var v = h ?? new Vector3(float.NaN, float.NaN, float.NaN);
        arr[3 * i] = v.x; arr[3 * i + 1] = v.y; arr[3 * i + 2] = v.z;
    }
}
