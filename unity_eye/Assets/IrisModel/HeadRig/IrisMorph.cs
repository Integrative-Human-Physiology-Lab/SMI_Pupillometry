// IrisMorph.cs -- a closed iris mesh (front + back surface + pupil-margin rim + root rim) that MORPHS with the pupil
// radius, from the Meta whole-eye OCT point clouds (iris_morph_model.py: per-vertex quadratic in pupil radius, per person
// or the population mean + PCA shape modes). Units mm; built in the parent's frame = the rig's Eye frame (eye centre at
// the origin, -z toward the camera); the model's depth is behind the corneal apex (apex at z = -apexMm).
// Texture: the per-subject iris texture (planar uv, same mapping as ForwardIris.Uv) follows the TISSUE: a material point
// at normalised radius t in the reference state (refPupilRadius = the frame the texture was made from) moves by
// dr = (rp - rp_ref) (1 - t)^stretchExp, so the radial strain is largest at the pupil margin (literature: ~153 % at the
// margin vs ~54 % near the limbus -> exponent ~1.47) and the texture stretches non-uniformly.
// The OCT data are RIGHT eyes in the device frame: flipX mirrors them for the rig's LEFT eye.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;

[ExecuteAlways]
public class IrisMorph : MonoBehaviour
{
    [Header("Model (.irm from iris_morph_model.py)")]
    public string modelPath = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models/person_15649ba8d515.irm";
    [Header("State")]
    public float pupilRadius = 2.0f;                 // mm (physical)
    public float[] modeWeights = new float[0];       // population model: shape-mode coefficients in SD units
    public bool flipX = true;                        // right-eye OCT data -> left eye
    public bool useModelCentre = false;              // add the model's pupil-centre drift (device frame) to centreOffset
    public Vector2 centreOffset = Vector2.zero;      // mm: pupil centre in the Eye frame (rig pupil)
    public float apexMm = 13.85f;
    [Header("Texture")]
    public float refPupilRadius = 2.0f;              // pupil radius of the state the texture was made from
    public float stretchExp = 1.47f;
    public float irisRmm = 5.9f, uvScale = 1.2f;     // ForwardIris.Uv mapping: uv = 0.5 + 0.5 (x / irisRmm) / uvScale
    [Tooltip("visible outer radius (mm): the iris is clipped at the limbus (<= 0: irisRmm); beyond it the root is hidden by the sclera")]
    public float clipRadius = 0f;
    [NonSerialized] public int NA, NS, DEG, K; [NonSerialized] public float RROOT = 6f, rpMin = 1f, rpMax = 3.5f;
    float[] cF, cB, cC, modes, sd; string loaded = "";
    [NonSerialized] public Mesh mesh, colliderMesh; [NonSerialized] public Vector3[] frontNormals; [NonSerialized] public int[] frontTris;

    public bool Load()
    {
        if (loaded == modelPath && cF != null) return true;
        if (!File.Exists(modelPath)) { Debug.LogWarning("IrisMorph: no model " + modelPath); return false; }
        using (var br = new BinaryReader(File.OpenRead(modelPath)))
        {
            if (new string(br.ReadChars(4)) != "IRM1") { Debug.LogError("IrisMorph: bad file"); return false; }
            NA = br.ReadInt32(); NS = br.ReadInt32(); DEG = br.ReadInt32(); K = br.ReadInt32();
            RROOT = br.ReadSingle(); rpMin = br.ReadSingle(); rpMax = br.ReadSingle();
            float[] Read(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = br.ReadSingle(); return a; }
            int G = NA * NS; cF = Read((DEG + 1) * G); cB = Read((DEG + 1) * G); cC = Read((DEG + 1) * 2);
            modes = K > 0 ? Read(K * 2 * G) : new float[0]; sd = K > 0 ? Read(K) : new float[0];
        }
        loaded = modelPath; if (modeWeights == null || modeWeights.Length != K) modeWeights = new float[K];
        return true;
    }

    // depth (mm behind the apex) of the front (b = 0) or back (b = 1) surface at grid (i, j) for pupil radius rp
    float Depth(int b, int i, int j, float rp)
    {
        int G = NA * NS, g = i * NS + j; float v = 0, p = 1; var c = b == 0 ? cF : cB;
        for (int d = 0; d <= DEG; d++) { v += c[d * G + g] * p; p *= rp; }
        for (int k = 0; k < K; k++) v += modeWeights[k] * sd[k] * modes[(k * 2 + b) * G + g];
        return v;
    }
    Vector2 Centre(float rp) { float x = 0, y = 0, p = 1; for (int d = 0; d <= DEG; d++) { x += cC[d * 2] * p; y += cC[d * 2 + 1] * p; p *= rp; } return new Vector2(x, y); }

    void OnEnable() { Rebuild(); }
    void OnValidate() { Rebuild(); }

    public void Rebuild()
    {
        if (!Load()) return;
        float rp = Mathf.Clamp(pupilRadius, 0.5f, RROOT - 0.5f), rp0 = Mathf.Clamp(refPupilRadius, 0.5f, RROOT - 0.5f);
        var c = (useModelCentre ? Centre(rp) - Centre(rp0) : Vector2.zero);
        int ring = NS + 2;                                       // s = 0 (pupil margin), grid rings, s = 1 (root)
        var V = new List<Vector3>(); var U = new List<Vector2>(); var T = new List<int>();
        float SAt(int r) => r == 0 ? 0f : r == ring - 1 ? 1f : (r - 1 + 0.5f) / NS;
        int JAt(int r) => Mathf.Clamp(r - 1, 0, NS - 1);
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < NA; i++)
            {
                float th = (i + 0.5f) / NA * 2 * Mathf.PI; var dir = new Vector2(Mathf.Cos(th), Mathf.Sin(th)); if (flipX) dir.x = -dir.x;
                for (int r = 0; r < ring; r++)
                {
                    float rEnd = Mathf.Min(RROOT, clipRadius > 0 ? clipRadius : irisRmm);
                    float s = SAt(r), rho = rp + s * (rEnd - rp);
                    float sm = Mathf.Clamp01((rho - rp) / (RROOT - rp)) * NS - 0.5f; int j0 = Mathf.Clamp(Mathf.FloorToInt(sm), 0, NS - 1), j1 = Mathf.Min(NS - 1, j0 + 1); float fj = Mathf.Clamp01(sm - j0);
                    float dep = Mathf.Lerp(Depth(b, i, j0, rp), Depth(b, i, j1, rp), fj);
                    if (r == 0) dep = 0.5f * (Depth(0, i, 0, rp) + Depth(1, i, 0, rp));          // margin: front and back meet
                    var xy = centreOffset + (flipX ? new Vector2(-c.x, c.y) : c) + dir * rho;
                    V.Add(new Vector3(xy.x, xy.y, -apexMm + dep));
                    // tissue (material) radius in the reference state -> planar uv
                    float t = Mathf.Clamp01((rho - rp) / (RROOT - rp)); for (int it = 0; it < 12; it++) { float f = rp0 + (RROOT - rp0) * t + (rp - rp0) * Mathf.Pow(1 - t, stretchExp) - rho; float df = (RROOT - rp0) - (rp - rp0) * stretchExp * Mathf.Pow(Mathf.Max(1e-4f, 1 - t), stretchExp - 1); t = Mathf.Clamp01(t - f / df); }
                    var pref = centreOffset + dir * (rp0 + (RROOT - rp0) * t);
                    U.Add(new Vector2(0.5f + 0.5f * (pref.x / irisRmm) / uvScale, 0.5f + 0.5f * (pref.y / irisRmm) / uvScale));
                }
            }
        int Id(int b, int i, int r) => (b * NA + ((i % NA) + NA) % NA) * ring + r;
        frontTris = null; var fT = new List<int>();
        for (int i = 0; i < NA; i++)
            for (int r = 0; r < ring - 1; r++)
            {
                int a = Id(0, i, r), bq = Id(0, i + 1, r), cq = Id(0, i, r + 1), d = Id(0, i + 1, r + 1);
                T.AddRange(new[] { a, cq, bq, bq, cq, d }); fT.AddRange(new[] { a, cq, bq, bq, cq, d });
                a = Id(1, i, r); bq = Id(1, i + 1, r); cq = Id(1, i, r + 1); d = Id(1, i + 1, r + 1);
                T.AddRange(new[] { a, bq, cq, bq, d, cq });
            }
        for (int i = 0; i < NA; i++)                                // rims: pupil margin (r 0) and root (last ring)
            foreach (int r in new[] { 0, ring - 1 })
            {
                int a = Id(0, i, r), bq = Id(0, i + 1, r), cq = Id(1, i, r), d = Id(1, i + 1, r);
                if (r == 0) T.AddRange(new[] { a, bq, cq, bq, d, cq }); else T.AddRange(new[] { a, cq, bq, bq, cq, d });
            }
        if (mesh == null) mesh = new Mesh { name = "IrisMorph", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.DontSave };
        mesh.Clear(); mesh.SetVertices(V); mesh.SetUVs(0, U); mesh.SetTriangles(T, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
        // front surface only, double-sided, for ScanEye (light trace / camera rays)
        if (colliderMesh == null) colliderMesh = new Mesh { name = "IrisMorphFront", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.DontSave };
        var Vf = V.GetRange(0, NA * ring); colliderMesh.Clear(); colliderMesh.SetVertices(Vf);
        var t2 = new List<int>(fT); for (int k = 0; k < fT.Count; k += 3) t2.AddRange(new[] { fT[k], fT[k + 2], fT[k + 1] });
        colliderMesh.SetTriangles(fT, 0); colliderMesh.RecalculateNormals(); frontNormals = colliderMesh.normals; frontTris = fT.ToArray();
        colliderMesh.SetTriangles(t2, 0); colliderMesh.RecalculateBounds();
        var mf = GetComponent<MeshFilter>(); if (mf == null) mf = gameObject.AddComponent<MeshFilter>(); mf.sharedMesh = mesh;
        if (GetComponent<MeshRenderer>() == null) gameObject.AddComponent<MeshRenderer>();
        var mc = GetComponent<MeshCollider>(); if (mc != null) { mc.sharedMesh = null; mc.sharedMesh = colliderMesh; }
    }
}
