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
    // ---- ASYMMETRIC drive (2026-12-21, Valentin: stimulus-driven asymmetric deformation) ----
    // The pupil margin is a PROFILE r(phi) (Eye-frame angle phi: 0 = +x = the subject's LEFT, counter-clockwise, +y up).
    // Every radial line of the mesh evaluates the per-vertex quadratic-in-radius OCT model at its OWN local radius, so
    // ovality / decentration / bulges get the matching local relief, thickness and bowing. Drivers:
    //   Radius  : one radius (pupilRadius)
    //   Fourier : fourierA[k] cos(k (phi - fourierPhaseDeg[k])), k = 0..6 (k = 0: mean radius, k = 1: decentration)
    //   Profile : profile360[phi] (mm), e.g. a measured frame (IrisMorphProfiles: .prf time series)
    //   Sectors : N sector muscles (sphincter / dilator activation 0..1) on a von Mises angular basis -> r(phi) and a
    //             per-vertex radial displacement shape (sphincter within ~sphincterReachMm of the margin, dilator across
    //             the iris). Kinematic placeholder behind IIrisMarginDriver: a biomechanical model can replace it.
    public enum Drive { Radius, Fourier, Profile, Sectors }
    [Header("Margin drive")]
    public Drive drive = Drive.Radius;
    public float[] fourierA = new float[7] { 2f, 0, 0, 0, 0, 0, 0 };
    public float[] fourierPhaseDeg = new float[7];
    public float[] profile360 = new float[0];
    [Tooltip("EXAGGERATION of the profile's deviation from its mean: 1 = the measured (physical) shape; > 1 is NOT physical and must be labelled as such wherever shown")] public float profileGain = 1f;
    public int sectors = 12; public float[] sphincter = new float[12], dilator = new float[12];
    public float sectorKappa = 6f, sphincterGain = 0.45f, dilatorGain = 0.6f, sphincterReachMm = 1.0f;
    [Tooltip("max |r - mean| as a fraction of the mean (tissue continuity: no extreme lobes)")] public float maxLobe = 0.35f;
    [NonSerialized] public IIrisMarginDriver externalDriver;     // optional: replaces the built-in drivers (biomechanical model later)
    [NonSerialized] public float[] lastR, lastSphFrac;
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

    // Eye-frame angle of mesh column i
    float PhiOf(int i) { float th = (i + 0.5f) / NA * 2 * Mathf.PI; var d = new Vector2(Mathf.Cos(th), Mathf.Sin(th)); if (flipX) d.x = -d.x; return Mathf.Atan2(d.y, d.x); }
    static float Sample360(float[] a, float phiRad) { float u = Mathf.Repeat(phiRad * Mathf.Rad2Deg, 360f) * a.Length / 360f; int i0 = (int)u % a.Length, i1 = (i0 + 1) % a.Length; return Mathf.Lerp(a[i0], a[i1], u - (int)u); }
    // margin radius per column + the sphincter share of the local deformation (shapes the radial stretch)
    public void MarginProfile(out float[] r, out float[] sphFrac)
    {
        r = new float[NA]; sphFrac = new float[NA]; var phi = new float[NA]; for (int i = 0; i < NA; i++) phi[i] = PhiOf(i);
        if (externalDriver != null) externalDriver.Evaluate(this, phi, r, sphFrac);
        else if (drive == Drive.Fourier)
            for (int i = 0; i < NA; i++) { float v = 0; for (int k = 0; k < fourierA.Length; k++) v += fourierA[k] * (k == 0 ? 1f : Mathf.Cos(k * (phi[i] - fourierPhaseDeg[k] * Mathf.Deg2Rad))); r[i] = v; }
        else if (drive == Drive.Profile && profile360 != null && profile360.Length >= 8)
        {
            float m = 0; foreach (var v in profile360) m += v; m /= profile360.Length;
            for (int i = 0; i < NA; i++) r[i] = m + profileGain * (Sample360(profile360, phi[i]) - m);
        }
        else if (drive == Drive.Sectors)
        {
            int n = Mathf.Max(1, sectors);
            for (int i = 0; i < NA; i++)
            {
                float ws = 0, a_s = 0, a_d = 0;
                for (int k = 0; k < n; k++) { float w = Mathf.Exp(sectorKappa * (Mathf.Cos(phi[i] - 2 * Mathf.PI * k / n) - 1)); ws += w; a_s += w * (k < sphincter.Length ? sphincter[k] : 0); a_d += w * (k < dilator.Length ? dilator[k] : 0); }
                a_s /= ws; a_d /= ws;
                float con = pupilRadius * sphincterGain * a_s, dil = pupilRadius * dilatorGain * a_d;   // constriction / dilation (mm)
                r[i] = pupilRadius - con + dil; sphFrac[i] = (con + dil) > 1e-6f ? con / (con + dil) : 0f;
            }
        }
        else for (int i = 0; i < NA; i++) r[i] = pupilRadius;
        // tissue continuity: clamp lobes, light circular smoothing, physical bounds
        float mean = 0; for (int i = 0; i < NA; i++) mean += r[i]; mean /= NA;
        for (int i = 0; i < NA; i++) r[i] = Mathf.Clamp(r[i], mean * (1 - maxLobe), mean * (1 + maxLobe));
        var sm = new float[NA]; for (int i = 0; i < NA; i++) sm[i] = 0.25f * r[(i + NA - 1) % NA] + 0.5f * r[i] + 0.25f * r[(i + 1) % NA];
        for (int i = 0; i < NA; i++) r[i] = Mathf.Clamp(sm[i], 0.5f, RROOT - 1f);
    }

    public void Rebuild()
    {
        if (!Load()) return;
        if (rpMax - rpMin < 1e-4f) { pupilRadius = rpMin; refPupilRadius = rpMin; drive = Drive.Radius; }   // STATIC raw single scan: its own pupil, no morph
        MarginProfile(out var rLoc, out var sphF); lastR = rLoc; lastSphFrac = sphF;
        float rpMean = 0; foreach (var v in rLoc) rpMean += v; rpMean /= rLoc.Length;
        float rp = Mathf.Clamp(rpMean, 0.5f, RROOT - 0.5f), rp0 = Mathf.Clamp(refPupilRadius, 0.5f, RROOT - 0.5f);
        var c = (useModelCentre ? Centre(rp) - Centre(rp0) : Vector2.zero);
        int ring = NS + 2;                                       // s = 0 (pupil margin), grid rings, s = 1 (root)
        var V = new List<Vector3>(); var U = new List<Vector2>(); var T = new List<int>();
        float SAt(int r) => r == 0 ? 0f : r == ring - 1 ? 1f : (r - 1 + 0.5f) / NS;
        int JAt(int r) => Mathf.Clamp(r - 1, 0, NS - 1);
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < NA; i++)
            {
                float th = (i + 0.5f) / NA * 2 * Mathf.PI; var dir = new Vector2(Mathf.Cos(th), Mathf.Sin(th)); if (flipX) dir.x = -dir.x;
                float rpi = rLoc[i]; float pExp = stretchExp + sphF[i] * 2f * Mathf.Clamp(1f / Mathf.Max(0.3f, sphincterReachMm), 0.5f, 3f);   // sphincter: strain concentrated within ~sphincterReachMm of the margin
                for (int r = 0; r < ring; r++)
                {
                    // the ROOT ring is centred on the eye axis (limbus), not on the (decentred) pupil: along this ray from the pupil
                    // centre P, end where it meets the limbus circle |x| = rLim
                    float rLim = clipRadius > 0 ? clipRadius : irisRmm; var P = centreOffset + (flipX ? new Vector2(-c.x, c.y) : c);   // to the limbus even if it is beyond the model's RROOT (last ring's depth continues): no gap at the limbus
                    float pd = Vector2.Dot(P, dir), rEnd = -pd + Mathf.Sqrt(Mathf.Max(0f, pd * pd - P.sqrMagnitude + rLim * rLim));
                    float s = SAt(r), rho = rpi + s * (rEnd - rpi);
                    float sm = Mathf.Clamp01((rho - rpi) / (RROOT - rpi)) * NS - 0.5f; int j0 = Mathf.Clamp(Mathf.FloorToInt(sm), 0, NS - 1), j1 = Mathf.Min(NS - 1, j0 + 1); float fj = Mathf.Clamp01(sm - j0);
                    float dep = Mathf.Lerp(Depth(b, i, j0, rpi), Depth(b, i, j1, rpi), fj);                 // the model at the LOCAL margin radius
                    if (r == 0) dep = 0.5f * (Depth(0, i, 0, rpi) + Depth(1, i, 0, rpi));          // margin: front and back meet
                    var xy = centreOffset + (flipX ? new Vector2(-c.x, c.y) : c) + dir * rho;
                    V.Add(new Vector3(xy.x, xy.y, -apexMm + dep));
                    // tissue (material) radius in the reference state -> planar uv
                    float t = Mathf.Clamp01((rho - rpi) / (RROOT - rpi)); for (int it = 0; it < 12; it++) { float f = rp0 + (RROOT - rp0) * t + (rpi - rp0) * Mathf.Pow(1 - t, pExp) - rho; float df = (RROOT - rp0) - (rpi - rp0) * pExp * Mathf.Pow(Mathf.Max(1e-4f, 1 - t), pExp - 1); t = Mathf.Clamp01(t - f / df); }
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


// replaceable margin driver (e.g. a finite-element / biomechanical iris model): fills the margin radius per mesh column
// (phi = Eye-frame angle, rad) and the sphincter share of the local deformation (0..1)
public interface IIrisMarginDriver { void Evaluate(IrisMorph m, float[] phi, float[] r, float[] sphincterFraction); }

// .prf time series of measured margin profiles (profiles_to_prf.py): t (s from stimulus onset), R[frame][360] mm (Eye frame)
public class IrisProfileSeries
{
    public float[] t; public float[][] R; public float stimOff;
    public static IrisProfileSeries Load(string path)
    {
        using (var br = new BinaryReader(File.OpenRead(path)))
        {
            if (new string(br.ReadChars(4)) != "PRF1") return null;
            int nF = br.ReadInt32(), nA = br.ReadInt32(); var s = new IrisProfileSeries { stimOff = br.ReadSingle(), t = new float[nF], R = new float[nF][] };
            for (int i = 0; i < nF; i++) s.t[i] = br.ReadSingle();
            for (int i = 0; i < nF; i++) { s.R[i] = new float[nA]; for (int a = 0; a < nA; a++) s.R[i][a] = br.ReadSingle(); }
            return s;
        }
    }
    // Physiological sanity check (keep in sync with scripts/py/prf_check.py): 1 margin within the iris (0.5 mm .. limbus - 0.5);
    // 2 smooth in angle (residual after a Fourier fit to k = 8: RMS <= 2 %, max <= 5 % of mean r; <= 5 % of frames may fail);
    // 3 no jumps (frame-to-frame SHAPE change > 5 x its noise floor, or mean-radius change > 3 mm/s and > 5 x its floor);
    // 4 <= 20 % held (unmeasured, filled) frames. Noise floors = medians over non-held frames.
    public bool Check(out string report, float limbusMm = 5.85f)
    {
        int nF = R.Length, nA = R[0].Length; float rmin = float.MaxValue, rmax = float.MinValue; int rough = 0;
        var m = new float[nF]; const int K = 8;
        for (int i = 0; i < nF; i++)
        {
            float s = 0; foreach (var v in R[i]) { s += v; rmin = Mathf.Min(rmin, v); rmax = Mathf.Max(rmax, v); if (float.IsNaN(v)) rmin = -1; }
            m[i] = s / nA;
            // Fourier fit up to K
            var fit = new float[nA];
            for (int k = 0; k <= K; k++)
            {
                float c = 0, sn = 0; for (int a = 0; a < nA; a++) { float ph = 2 * Mathf.PI * k * a / nA; c += R[i][a] * Mathf.Cos(ph); sn += R[i][a] * Mathf.Sin(ph); }
                float w = (k == 0 ? 1f : 2f) / nA; for (int a = 0; a < nA; a++) { float ph = 2 * Mathf.PI * k * a / nA; fit[a] += w * (c * Mathf.Cos(ph) + sn * Mathf.Sin(ph)); }
            }
            float e2 = 0, emax = 0; for (int a = 0; a < nA; a++) { float e = R[i][a] - fit[a]; e2 += e * e; emax = Mathf.Max(emax, Mathf.Abs(e)); }
            if (Mathf.Sqrt(e2 / nA) > 0.02f * m[i] || emax > 0.05f * m[i]) rough++;
        }
        var ds = new float[nF - 1]; var dm = new float[nF - 1]; var held = new bool[nF - 1]; var dl = new List<float>(); var dml = new List<float>();
        for (int i = 0; i + 1 < nF; i++)
        {
            float s2 = 0; for (int a = 0; a < nA; a++) { float d = (R[i + 1][a] - m[i + 1]) - (R[i][a] - m[i]); s2 += d * d; }
            ds[i] = Mathf.Sqrt(s2 / nA); dm[i] = Mathf.Abs(m[i + 1] - m[i]); held[i] = ds[i] < 1e-6f;
            if (!held[i]) { dl.Add(ds[i]); dml.Add(dm[i]); }
        }
        float Med(List<float> l) { if (l.Count == 0) return 0; l.Sort(); return l[l.Count / 2]; }
        float nf = Med(dl), nfm = Med(dml); int jumps = 0, nHeld = 0; var jt = new List<string>();
        for (int i = 0; i + 1 < nF; i++)
        {
            if (held[i]) { nHeld++; continue; }
            float dt = Mathf.Max(1e-3f, t[i + 1] - t[i]);
            if (ds[i] > 5 * nf || (dm[i] / dt > 3f && dm[i] > 5 * nfm)) { jumps++; if (jt.Count < 5) jt.Add(t[i + 1].ToString("F1")); }
        }
        bool within = rmin >= 0.5f && rmax <= limbusMm - 0.5f, smooth = rough <= 0.05f * nF, heldOk = nHeld <= 0.2f * (nF - 1);
        bool ok = within && smooth && jumps == 0 && heldOk;
        report = $"{(ok ? "PASS" : "FAIL")}: r {rmin:F2}..{rmax:F2} mm {(within ? "ok" : "OUTSIDE IRIS")}; angle-rough frames {rough}/{nF} {(smooth ? "ok" : "FAIL")}; " +
                 $"jumps {jumps}{(jumps > 0 ? " at t=" + string.Join(",", jt) + " s" : "")} (shape noise floor {nf:F4} mm); held frames {nHeld}/{nF - 1} {(heldOk ? "ok" : "FAIL")}";
        return ok;
    }
    public float[] At(float time)
    {
        int i = Array.BinarySearch(t, time); if (i < 0) i = ~i; i = Mathf.Clamp(i, 1, t.Length - 1);
        float f = Mathf.InverseLerp(t[i - 1], t[i], time); var o = new float[R[i].Length];
        for (int a = 0; a < o.Length; a++) o[a] = Mathf.Lerp(R[i - 1][a], R[i][a], f);
        return o;
    }
}
