// LidGapJob.cs -- render-server job "lid_gap": how Gawain's lids rest on OUR eye in SMI_Head_Rig, per lid state.
// For each state (blendshape weights) the head is baked to a MeshCollider and rays are cast from our eye centre
// over the front of the eye (elevation/azimuth -60..60 deg, 0.5 deg): the gap is the distance from our eye surface
// (outermost hit on the eye mesh) to the first head surface beyond it along the ray (negative = the lid is inside the
// eye). Only rays whose head hit lies within 5 mm of the eye count (the lids, not the brow). The MARGIN samples are,
// per azimuth column, the covered direction closest to the pupil centre, for the upper and the lower lid.
// Input: {"kind":"lid_gap","outDir":"...","states":[{"name":"neutral","blinkL":0,"upperLidUpL":0,...}, ...]}
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor.SceneManagement;
using UnityEngine;

public class LidGapJob : IIrisJob
{
    [Serializable] public class State { public string name = "neutral"; public float blinkL, upperLidUpL, lowerLidDownL, lowerLidUpL, squintL; }
    [Serializable] class In { public string outDir = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lid_gap"; public List<State> states = new List<State>(); }
    [Serializable] public class Stats { public string name; public int n, nMarginUpper, nMarginLower; public float median, p05, min, fracInside, marginUpperMedian, marginLowerMedian, marginUpperMin, marginLowerMin; }
    [Serializable] class Out { public float headScale; public List<Stats> states = new List<Stats>(); }
    public string Kind => "lid_gap";

    public IEnumerator Run(JobContext ctx)
    {
        var a = JsonUtility.FromJson<In>(ctx.InputJson) ?? new In();
        if (a.states == null || a.states.Count == 0) a.states = new List<State> { new State() };
        Directory.CreateDirectory(a.outDir);
        EditorSceneManager.OpenScene(HeadRigBuilder.ScenePath, OpenSceneMode.Single);
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>();
        var eyeR = st.eye.GetComponentInChildren<MeshRenderer>();
        var o = new Out { headScale = st.headRoot.localScale.x };
        bool back = Physics.queriesHitBackfaces;
        Physics.queriesHitBackfaces = true;
        var eyeCol = eyeR.gameObject.AddComponent<MeshCollider>(); eyeCol.sharedMesh = eyeR.GetComponent<MeshFilter>().sharedMesh;
        var baked = new Mesh();
        var headGo = new GameObject("lidGapHead"); var headCol = headGo.AddComponent<MeshCollider>();
        try
        {
            foreach (var s in a.states)
            {
                if (ctx.CancelRequested) throw new OperationCanceledException("lid_gap cancelled");
                st.blinkL = s.blinkL; st.upperLidUpL = s.upperLidUpL; st.lowerLidDownL = s.lowerLidDownL; st.lowerLidUpL = s.lowerLidUpL; st.squintL = s.squintL;
                st.Apply();
                st.head.BakeMesh(baked, false);         // unscaled + the renderer's world scale (useScale ignores parents)
                headGo.transform.SetPositionAndRotation(st.head.transform.position, st.head.transform.rotation);
                headGo.transform.localScale = st.head.transform.lossyScale;
                headCol.sharedMesh = null; headCol.sharedMesh = baked;
                Physics.SyncTransforms();
                var all = new List<float>();
                var upperCol = new Dictionary<int, (float el, float gap)>(); var lowerCol = new Dictionary<int, (float el, float gap)>();
                for (int ie = -120; ie <= 120; ie++)
                    for (int ia = -120; ia <= 120; ia++)
                    {
                        float el = ie * 0.5f, az = ia * 0.5f;
                        var d = Quaternion.Euler(-el, az, 0) * Vector3.back;
                        var hits = Physics.RaycastAll(Vector3.zero, d, 40f);
                        float re = -1f, rh = float.MaxValue;
                        foreach (var h in hits)
                        {
                            if (h.collider == eyeCol) re = Mathf.Max(re, h.distance);
                            else if (h.collider == headCol) rh = Mathf.Min(rh, h.distance);
                        }
                        if (re < 0f || rh == float.MaxValue) continue;
                        // first head surface beyond (or just inside) the eye surface, within 5 mm
                        float best = float.MaxValue;
                        foreach (var h in hits) if (h.collider == headCol && h.distance > re - 3f && h.distance < re + 5f) best = Mathf.Min(best, h.distance);
                        if (best == float.MaxValue) continue;
                        float gap = best - re;
                        all.Add(gap);
                        var dict = el >= 0 ? upperCol : lowerCol;
                        if (!dict.TryGetValue(ia, out var cur) || Mathf.Abs(el) < Mathf.Abs(cur.el)) dict[ia] = (el, gap);
                    }
                yield return null;
                all.Sort();
                var mu = upperCol.Values.Select(x => x.gap).OrderBy(x => x).ToList();
                var ml = lowerCol.Values.Select(x => x.gap).OrderBy(x => x).ToList();
                float Med(List<float> l) => l.Count > 0 ? l[l.Count / 2] : float.NaN;
                o.states.Add(new Stats
                {
                    name = s.name, n = all.Count, median = Med(all), p05 = all.Count > 0 ? all[all.Count / 20] : float.NaN,
                    min = all.Count > 0 ? all[0] : float.NaN, fracInside = all.Count > 0 ? all.Count(x => x < 0f) / (float)all.Count : float.NaN,
                    nMarginUpper = mu.Count, nMarginLower = ml.Count, marginUpperMedian = Med(mu), marginLowerMedian = Med(ml),
                    marginUpperMin = mu.Count > 0 ? mu[0] : float.NaN, marginLowerMin = ml.Count > 0 ? ml[0] : float.NaN,
                });
                ctx.Progress((float)o.states.Count / a.states.Count, "lid_gap: " + s.name);
            }
        }
        finally
        {
            Physics.queriesHitBackfaces = back;
            UnityEngine.Object.DestroyImmediate(eyeCol); UnityEngine.Object.DestroyImmediate(headGo);
        }
        var json = JsonUtility.ToJson(o, true);
        File.WriteAllText(Path.Combine(a.outDir, "lid_gap.json"), json);
        ctx.Result(json);
    }
}
