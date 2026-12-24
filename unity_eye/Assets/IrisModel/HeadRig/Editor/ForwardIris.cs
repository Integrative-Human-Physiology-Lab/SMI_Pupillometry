// ForwardIris.cs -- forward light trace of the rim LEDs through the Le Grand cornea onto the iris (Valentin's mechanism:
// the lid rests on the cornea, the iris lies ~3.3 mm deeper behind clear cornea + aqueous, so the strip just under
// the lid is in an INTERNAL shadow that only refracted light can show). HDRP's path tracer cannot do this caustic
// efficiently (camera-only paths to 1 mm emitters), so it is computed here on the CPU:
//  - photons: from each LED's emitting disc (radius ledR, beam I(theta) = cos^n, half power at beamHalfDeg, axis at the
//    corneal apex) to uniformly sampled points on the anterior cornea; occlusion S->Q by head (opaque), goggle shell
//    (opaque) and lashes (partial transmission per crossing) via Physics.RaycastAll; Fresnel at both corneal surfaces;
//    refraction air -> cornea (1.369 at 950 nm) -> aqueous (1.329); deposit on the iris plane (acd mm behind the apex) outside the pupil.
//    Two maps: with occluders (E) and without (E0); shadow factor = E / E0.
//  - camera: for every pixel whose ray reaches the cornea before any opaque occluder, the same exact refraction to the
//    iris plane, radiance = albedo(uv) * E(uv) * K, attenuated by the lashes in front; added to a raster frame rendered
//    with the iris and pupil black (sclera / skin / lids / lashes keep the ray-traced direct LED lighting).
// Frames: the Eye transform (gaze included), mm; anterior cornea: prolate conic R 7.8, Q -0.25, apex z = -13.85;
// posterior: sphere R 6.5, apex 0.55 mm behind (Le Grand).
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

public static class ForwardIris
{
    public const int LayerHead = 11, LayerLash = 12, LayerShell = 13;
    // live cornea switch (BnCornea.cs, 'cornea bn|scan'): when AnalyticCornea is set, the analytic front conic (FrontR, FrontQ) and the
    // analytic posterior surface are used even if a scan (ShadowMatchJob.Scan) is loaded. Defaults = the previous behaviour (7.89 / -0.23,
    // scan surfaces when present); batch jobs never set them.
    public static float FrontR = 7.89f, FrontQ = -0.23f; public static bool AnalyticCornea = false;
    public class Eye
    {
        public Transform eye, iris; public float R = FrontR, Q = FrontQ, apex = 13.85f, R2 = 6.18f, Q2 = -0.31f, thick = 0.55f, hMax = 6.2f, tLimbus = 0.70f, backB0 = 3.0f, backB1 = 3.5f;   /* Pentacam population cornea (2026-12-21 default): front R 7.89 Q -0.23, back R 6.18 Q -0.31, CCT 0.55 (was Le Grand 7.8/-0.25, back sphere 6.5) */   /* cornea out to the limbus (was 5.6: photons and camera rays missed the outer ~0.4 mm of the iris -> dark band inside the limbus) */
        public float nC = 1.369f, nA = 1.329f, nTear = 1.327f,   // 950 nm (Navarro 2014 dispersion; tear film 1.327)
                      irisZ, irisRmm, irisRos = 0.22f, uvScale = 1.2f;   // uv = 0.5 + 0.5 (local / irisRos) / uvScale
        public Vector2 pupilC; public float pupilR;
        public float lashT = 0.4f;
        public ScanEye.Surfaces scan;   // imported anterior segment (ScanEye): replaces the analytic surfaces it provides
    }

    public static float Fresnel(float cosi, float n1, float n2)
    {
        // EXACT unpolarized Fresnel reflectance (was Schlick: 1.3 % low in T at 60 deg, 6 % at 80 deg; RayValidation 2026-12-22)
        float ci = Mathf.Clamp01(cosi), eta = n1 / n2, st2 = eta * eta * (1 - ci * ci); if (st2 >= 1f) return 1f;
        float ct = Mathf.Sqrt(1 - st2), rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct), rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci); return 0.5f * (rs * rs + rp * rp);
    }
    public static bool Refract(Vector3 d, Vector3 n, float n1, float n2, out Vector3 t)
    {
        if (Vector3.Dot(d, n) > 0) n = -n;
        float eta = n1 / n2, ci = -Vector3.Dot(d, n), k = 1 - eta * eta * (1 - ci * ci);
        if (k < 0) { t = Vector3.zero; return false; }
        t = (eta * d + (eta * ci - Mathf.Sqrt(k)) * n).normalized; return true;
    }
    // anterior conic: (1+Q) s^2 - 2 R s + x^2 + y^2 = 0, s = z + apex (0 at the apex, increasing toward the eye centre)
    public static bool HitAnterior(Eye e, Vector3 o, Vector3 d, out float t, out Vector3 n)
    {
        if (!AnalyticCornea && e.scan != null && e.scan.front != null) return ScanEye.Hit(e, e.scan.front, 0, o, d, out t, out n);
        t = 0; n = Vector3.zero; float so = o.z + e.apex, q1 = 1 + e.Q;
        float A = q1 * d.z * d.z + d.x * d.x + d.y * d.y, B = 2 * (q1 * so * d.z - e.R * d.z + o.x * d.x + o.y * d.y), C = q1 * so * so - 2 * e.R * so + o.x * o.x + o.y * o.y;
        float disc = B * B - 4 * A * C; if (disc < 0 || Mathf.Abs(A) < 1e-9f) return false;
        float sq = Mathf.Sqrt(disc);
        foreach (var tt in new[] { (-B - sq) / (2 * A), (-B + sq) / (2 * A) })
        {
            if (tt < 1e-4f) continue; var p = o + d * tt; float s = p.z + e.apex;
            if (s < 0 || s > 4f || p.x * p.x + p.y * p.y > e.hMax * e.hMax) continue;
            t = tt; n = new Vector3(2 * p.x, 2 * p.y, 2 * q1 * s - 2 * e.R).normalized; return true;   // outward (toward -z)
        }
        return false;
    }
    static bool HitPosterior(Eye e, Vector3 o, Vector3 d, out float t, out Vector3 n)
    {
        if (!AnalyticCornea && e.scan != null && e.scan.back != null) return ScanEye.Hit(e, e.scan.back, 1, o, d, out t, out n);
        // posterior surface, depth behind the anterior apex BackDepth(r): the Pentacam conic inside the 7 mm zone, blended (r
        // 3.5-4.5) into the front surface + a normal pachymetry rising to 0.70 mm at the limbus (the conic alone, extrapolated,
        // makes the cornea 1.1+ mm thick at r 5 and dips behind the iris). Ray march + bisection; normal from dBack/dr.
        t = 0; n = Vector3.zero; const float step = 0.05f; float tPrev = 0, fPrev = BackF(e, o);
        bool behind0 = fPrev > 0;   // works from either side (cornea -> aqueous, or aqueous -> cornea for the indirect bounce)
        for (float tt = step; tt < 8f; tt += step)
        {
            var p = o + d * tt; if (p.x * p.x + p.y * p.y > e.hMax * e.hMax) return false;
            float f = BackF(e, p);
            if ((f > 0) != behind0)
            {
                float a0 = tPrev, a1 = tt; for (int k = 0; k < 30; k++) { float m = 0.5f * (a0 + a1); if ((BackF(e, o + d * m) > 0) != behind0) a1 = m; else a0 = m; }
                t = 0.5f * (a0 + a1); var q = o + d * t; float r = Mathf.Sqrt(q.x * q.x + q.y * q.y), dr = 1e-3f;
                float g = (BackDepth(e, r + dr) - BackDepth(e, Mathf.Max(0, r - dr))) / (r < dr ? r + dr : 2 * dr);
                var radial = r > 1e-6f ? new Vector2(q.x / r, q.y / r) : Vector2.zero;
                n = new Vector3(g * radial.x, g * radial.y, -1f).normalized; return true;   // toward -z (camera side)
            }
            tPrev = tt; fPrev = f;
        }
        return false;
    }
    public static float FrontDepth(Eye e, float r) => (e.R - Mathf.Sqrt(Mathf.Max(0, e.R * e.R - (1 + e.Q) * r * r))) / (1 + e.Q);
    public static float BackDepth(Eye e, float r)
    {
        float c = e.thick + (e.R2 - Mathf.Sqrt(Mathf.Max(0, e.R2 * e.R2 - (1 + e.Q2) * r * r))) / (1 + e.Q2);
        if (r <= e.backB0 - 0.5f) return c;
        // beyond r0 = backB0: front + NORMAL thickness rising linearly from the conic's own normal thickness at r0 to tLimbus at
        // 5.85 mm (continuous at r0), blended over r0 +- 0.5
        float r0 = e.backB0, fs0 = r0 / Mathf.Sqrt(Mathf.Max(1e-6f, e.R * e.R - (1 + e.Q) * r0 * r0)), sec0 = Mathf.Sqrt(1 + fs0 * fs0);
        float c0 = e.thick + (e.R2 - Mathf.Sqrt(Mathf.Max(0, e.R2 * e.R2 - (1 + e.Q2) * r0 * r0))) / (1 + e.Q2), t0 = (c0 - FrontDepth(e, r0)) / sec0;
        float fs = r / Mathf.Sqrt(Mathf.Max(1e-6f, e.R * e.R - (1 + e.Q) * r * r)), tN = t0 + (e.tLimbus - t0) * Mathf.Clamp01((r - r0) / (5.85f - r0));
        float p = FrontDepth(e, r) + tN * Mathf.Sqrt(1 + fs * fs);
        float w = Mathf.SmoothStep(0, 1, Mathf.InverseLerp(r0 - 0.5f, r0 + 0.5f, r)); return Mathf.Lerp(c, p, w);
    }
    static float BackF(Eye e, Vector3 p) { float r = Mathf.Sqrt(p.x * p.x + p.y * p.y); return (p.z + e.apex) - BackDepth(e, r); }   // > 0 = behind the back surface
    // through the cornea from outside (o, d in the Eye frame, d toward the eye) to the iris plane; returns the iris-plane
    // point, the transmitted fraction (Fresnel) and the cosine at the anterior surface
    public static bool ToIris(Eye e, Vector3 o, Vector3 d, out Vector3 pIris, out float T, out float cosA, out float tA) => ToIris(e, o, d, 1f, out pIris, out T, out cosA, out tA);
    public static bool ToIris(Eye e, Vector3 o, Vector3 d, float n0, out Vector3 pIris, out float T, out float cosA, out float tA)
    {
        pIris = Vector3.zero; T = 0; cosA = 0; tA = 0;
        if (!HitAnterior(e, o, d, out tA, out var n1)) return false;
        cosA = -Vector3.Dot(d, n1); if (cosA <= 0) return false;
        var p1 = o + d * tA;
        if (!Refract(d, n1, n0, e.nC, out var d1)) return false;
        if (!HitPosterior(e, p1, d1, out var t2, out var n2)) return false;
        var p2 = p1 + d1 * t2; float cos2 = Mathf.Abs(Vector3.Dot(d1, n2));
        if (!Refract(d1, n2, e.nC, e.nA, out var d2)) return false;
        if (d2.z <= 1e-4f) return false;
        float t3;
        if (e.scan != null && e.scan.iris != null && ScanEye.Hit(e, e.scan.iris, 2, p2, d2, out t3, out _)) pIris = p2 + d2 * t3;
        else { t3 = (-e.irisZ - p2.z) / d2.z; if (t3 < 0) return false; pIris = p2 + d2 * t3; }   // plane fallback (pupil hole of a scanned iris)
        T = (1 - Fresnel(cosA, n0, e.nC)) * (1 - Fresnel(cos2, e.nC, e.nA));
        return true;
    }
    // an air ray (Eye frame) through the anterior and posterior cornea into the aqueous: exit point on the back surface and
    // direction (LashMultiFrameJob.RefractInterior: virtual image of the anterior chamber)
    public static bool ThroughCornea(Eye e, Vector3 o, Vector3 d, out Vector3 p2, out Vector3 d2)
    {
        p2 = Vector3.zero; d2 = Vector3.zero;
        if (!HitAnterior(e, o, d, out var tA, out var n1) || -Vector3.Dot(d, n1) <= 0) return false;
        var p1 = o + d * tA; if (!Refract(d, n1, 1f, e.nC, out var d1)) return false;
        if (!HitPosterior(e, p1, d1, out var t2, out var n2)) return false;
        p2 = p1 + d1 * t2; return Refract(d1, n2, e.nC, e.nA, out d2) && d2.z > 1e-4f;
    }
    public static Vector2 Uv(Eye e, Vector3 pEye)
    {
        var loc = e.iris.InverseTransformPoint(e.eye.TransformPoint(pEye));
        return new Vector2(0.5f + 0.5f * (loc.x / e.irisRos) / e.uvScale, 0.5f + 0.5f * (loc.y / e.irisRos) / e.uvScale);
    }
    public static bool InPupil(Eye e, Vector3 p) => (new Vector2(p.x, p.y) - e.pupilC).magnitude < e.pupilR;

    // occlusion of a world-space segment: 0 if an opaque occluder (head / shell) is crossed, lashT^k for k lash crossings
    public static float Occlusion(Vector3 a, Vector3 b, bool lashes, bool lid, float lashT)
    {
        var dir = b - a; float dist = dir.magnitude; if (dist < 1e-6f) return 1f; dir /= dist;
        int mask = (lid ? (1 << LayerHead) : 0) | (1 << LayerShell) | (lashes ? (1 << LayerLash) : 0);
        float trans = 1f;
        foreach (var h in Physics.RaycastAll(a, dir, dist - 0.02f, mask))
        {
            int l = h.collider.gameObject.layer;
            if (l == LayerLash) trans *= lashT; else return 0f;
        }
        return trans;
    }

    // first stretch of a world-space segment: lashes attenuate; an opaque occluder -> 0; the tear meniscus -> stop there
    // (water = true, hit returned) so the caller refracts into it
    public static float PathTo(Vector3 a, Vector3 b, bool lashes, bool lid, float lashT, out bool water, out RaycastHit wh)
    {
        water = false; wh = default; var dir = b - a; float dist = dir.magnitude; if (dist < 1e-6f) return 1f; dir /= dist;
        int mask = (lid ? (1 << LayerHead) | (1 << LidMargin.LayerWater) : 0) | (1 << LayerShell) | (lashes ? (1 << LayerLash) : 0);
        var hits = Physics.RaycastAll(a, dir, dist - 0.02f, mask); System.Array.Sort(hits, (x, y) => x.distance.CompareTo(y.distance));
        float trans = 1f;
        foreach (var h in hits)
        {
            int l = h.collider.gameObject.layer;
            if (l == LayerLash) trans *= lashT;
            else if (l == LidMargin.LayerWater) { water = true; wh = h; return trans; }
            else return 0f;
        }
        return trans;
    }
    // into the tear meniscus at a world hit: refract air -> water, then on to the cornea and the iris
    public static bool ThroughWater(Eye e, RaycastHit wh, Vector3 dWorld, out Vector3 pIris, out float T, out Vector3 entryEye)
    {
        pIris = entryEye = Vector3.zero; T = 0;
        var nW = e.eye.InverseTransformDirection(wh.normal).normalized; var d = e.eye.InverseTransformDirection(dWorld).normalized;
        entryEye = e.eye.InverseTransformPoint(wh.point);
        float ci = Mathf.Abs(Vector3.Dot(d, nW));
        if (!Refract(d, nW, 1f, e.nTear, out var dw)) return false;                                     // tear water n 1.327 (950 nm)
        if (!ToIris(e, entryEye + dw * 1e-3f, dw, e.nTear, out pIris, out var T2, out _, out _)) return false;
        T = (1 - Fresnel(ci, 1f, e.nTear)) * T2; return true;
    }

    // photon map on the iris (uv grid N x N): returns E (with occluders as requested) and E0 (none)
    // LED emission model (2026-12-21): two-component beam, I(theta) = (1 - skirtFrac) cos^n1 + skirtFrac cos^n2 (half power at
    // beamHalfDeg / skirtHalfDeg), and an optional recess: the emitter disc sits tubeDepth mm deep in a sleeve of radius
    // tubeRadius (a ray from emitter point e leaves only if its lateral position at the sleeve mouth is inside the radius)
    public static float BeamSkirtFrac = 0f, BeamSkirtHalfDeg = 60f, TubeDepth = 0f, TubeRadius = 2f;
    public static float BeamProfile(float cosT, float coreHalfDeg)
    {
        if (cosT <= 0) return 0;
        float n1 = Mathf.Log(0.5f) / Mathf.Log(Mathf.Cos(coreHalfDeg * Mathf.Deg2Rad)), n2 = Mathf.Log(0.5f) / Mathf.Log(Mathf.Cos(BeamSkirtHalfDeg * Mathf.Deg2Rad));
        return (1 - BeamSkirtFrac) * Mathf.Pow(cosT, n1) + BeamSkirtFrac * Mathf.Pow(cosT, n2);
    }
    // fraction of an emitter disc (radius rE) seen through the sleeve mouth (radius rT) at depth D, for direction angle theta
    public static float TubeFraction(float theta, float rE)
    {
        if (TubeDepth <= 0) return 1f;
        float sft = TubeDepth * Mathf.Tan(Mathf.Min(theta, 1.5f)), r1 = rE, r2 = TubeRadius;
        if (sft >= r1 + r2) return 0f; if (sft <= Mathf.Abs(r2 - r1)) return r2 >= r1 ? 1f : (r2 * r2) / (r1 * r1);
        float a1 = r1 * r1 * Mathf.Acos(Mathf.Clamp((sft * sft + r1 * r1 - r2 * r2) / (2 * sft * r1), -1, 1));
        float a2 = r2 * r2 * Mathf.Acos(Mathf.Clamp((sft * sft + r2 * r2 - r1 * r1) / (2 * sft * r2), -1, 1));
        float a3 = 0.5f * Mathf.Sqrt(Mathf.Max(0, (-sft + r1 + r2) * (sft + r1 - r2) * (sft - r1 + r2) * (sft + r1 + r2)));
        return Mathf.Clamp01((a1 + a2 - a3) / (Mathf.PI * r1 * r1));
    }
    public static IEnumerable<int> Trace(Eye e, Vector3[] ledsEye, float[] ledPower, float ledR, float beamHalfDeg, int photonsPerLed, int N,
                                         bool lashes, bool lid, float[] E, float[] E0, System.Random rng, float aimUp = 0f, Vector3[] aimPts = null)
    {
        float nExp = Mathf.Log(0.5f) / Mathf.Log(Mathf.Cos(beamHalfDeg * Mathf.Deg2Rad));
        var apexP = new Vector3(0, aimUp, -e.apex);
        for (int li = 0; li < ledsEye.Length; li++)
        {
            var L = ledsEye[li]; var axis = ((aimPts != null && li < aimPts.Length ? aimPts[li] : apexP) - L).normalized; apexP.y = aimUp;   // per-LED beam axis (default: the apex + aimUp)
            var u1 = Vector3.Cross(axis, Vector3.up).normalized; var u2 = Vector3.Cross(axis, u1);
            for (int k = 0; k < photonsPerLed; k++)
            {
                // emitting disc point, cornea target point (area-uniform in the projected disc)
                float ra = ledR * Mathf.Sqrt((float)rng.NextDouble()), aa = (float)(rng.NextDouble() * 2 * Math.PI);
                var S = L + u1 * (ra * Mathf.Cos(aa)) + u2 * (ra * Mathf.Sin(aa));
                float rh = e.hMax * Mathf.Sqrt((float)rng.NextDouble()), ah = (float)(rng.NextDouble() * 2 * Math.PI);
                float x = rh * Mathf.Cos(ah), y = rh * Mathf.Sin(ah), s = (e.R - Mathf.Sqrt(Mathf.Max(0, e.R * e.R - (1 + e.Q) * rh * rh))) / (1 + e.Q);
                var Qp = new Vector3(x, y, -e.apex + s); var nQ = new Vector3(2 * x, 2 * y, 2 * (1 + e.Q) * s - 2 * e.R).normalized;
                if (e.scan != null && e.scan.front != null && !ScanEye.FrontAt(e, x, y, out Qp, out nQ)) continue;
                var d = Qp - S; float dist2 = d.sqrMagnitude; d /= Mathf.Sqrt(dist2);
                if (!ToIris(e, S, d, out var pI, out var T, out var cosA, out var tA)) continue;
                var hitP = S + d * tA; if ((hitP - Qp).sqrMagnitude > 1e-3f) continue;          // Q is not the first surface point seen from S
                if (InPupil(e, pI)) continue;
                float dA = 1f / Mathf.Max(0.05f, Mathf.Abs(nQ.z));                                // projected-disc sampling -> surface area
                float beam = BeamProfile(Vector3.Dot(d, axis), beamHalfDeg);
                if (TubeDepth > 0)
                {   // recess: the ray must clear the sleeve mouth at depth TubeDepth along the axis
                    float ca = Vector3.Dot(d, axis); if (ca <= 1e-3f) continue;
                    var lat = (S - L) + d * (TubeDepth / ca); lat -= axis * Vector3.Dot(lat, axis);
                    if (lat.magnitude > TubeRadius) continue;
                }
                float w = ledPower[li] * beam * cosA * dA / dist2 * T;
                var uv = Uv(e, pI); int ix = (int)(uv.x * N), iy = (int)(uv.y * N); if (ix < 0 || iy < 0 || ix >= N || iy >= N) continue;
                E0[iy * N + ix] += w;
                var wS = e.eye.TransformPoint(S); var wQ = e.eye.TransformPoint(Qp);
                float occ = PathTo(wS, wQ, lashes, lid, e.lashT, out bool water, out var wh);
                if (occ <= 0) continue;
                if (!water) { E[iy * N + ix] += w * occ; continue; }
                // through the meniscus: the photon lands elsewhere on the iris
                if (!ThroughWater(e, wh, (wQ - wS).normalized, out var pW, out var Tw, out _)) continue;
                if (InPupil(e, pW)) continue;
                var uv2 = Uv(e, pW); int jx = (int)(uv2.x * N), jy = (int)(uv2.y * N); if (jx < 0 || jy < 0 || jx >= N || jy >= N) continue;
                E[jy * N + jx] += w / Mathf.Max(1e-6f, T) * Tw * occ;
                if ((k & 65535) == 0) yield return k;
            }
        }
    }

    // specular glints of the LEDs: the camera ray reflected off the anterior cornea (or the tear meniscus, whichever it
    // reaches first) hits an LED sphere -> Fresnel x LED radiance (far above the diffuse level: saturates like the real glints)
    public static void AddGlints(Eye e, Camera cam, float[] lum, int w, int h, Vector3[] ledsEye, float ledR, float Lg, bool lashes, bool lid)
    {
        var rt = new RenderTexture(w, h, 24); var prev = cam.targetTexture; cam.targetTexture = rt;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
            {
                var ray = cam.ScreenPointToRay(new Vector3(x + 0.5f, y + 0.5f, 0));
                var o = e.eye.InverseTransformPoint(ray.origin); var d = e.eye.InverseTransformDirection(ray.direction).normalized;
                Vector3 P, n; float tr;
                bool cor = HitAnterior(e, o, d, out var tA, out var nA);
                var far = cor ? ray.origin + ray.direction * tA * e.eye.lossyScale.x : ray.origin + ray.direction * 200f;
                tr = PathTo(ray.origin, far, lashes, lid, e.lashT, out bool water, out var wh);
                if (tr <= 0) continue;
                if (water) { P = e.eye.InverseTransformPoint(wh.point); n = e.eye.InverseTransformDirection(wh.normal).normalized; if (Vector3.Dot(n, d) > 0) n = -n; }
                else if (cor) { P = o + d * tA; n = nA; }
                else continue;
                var R = Vector3.Reflect(d, n); float cosi = Mathf.Abs(Vector3.Dot(d, n));
                foreach (var L in ledsEye)
                {
                    var oc = P - L; float b = Vector3.Dot(oc, R), c = oc.sqrMagnitude - ledR * ledR;
                    if (b * b - c > 0 && -b - Mathf.Sqrt(b * b - c) > 0) { lum[y * w + x] += tr * Fresnel(cosi, 1f, e.nTear) * Lg; break; }   // the glint is the tear film (~2.0 % at normal incidence)
                }
            }
        cam.targetTexture = prev; rt.Release();
    }

    // ---- one-bounce INDIRECT light on the iris (2026-12-21; the blocked-scattered-light test) ----
    // For each iris bin: cosine-weighted rays out of the iris through the aqueous and the cornea (refraction + Fresnel):
    //  - out into the air: the first surface hit (head = skin/lid/margin, goggle shell = cup; lashes attenuate by lashT)
    //    radiates L = albedo/pi * E_LED(P) (Lambertian; E_LED = sum of the LEDs' I*cos/d^2 with a visibility ray);
    //    nothing hit -> 0 (dark goggle interior)
    //  - leaving the anterior chamber outside the cornea (into limbus / sclera): the sclera glows from inside with
    //    L = Tscl/pi * E_LED(Pg) at the outer globe point Pg (diffuse transmission through the sclera, Vogel 1991
    //    ~45 % at 950 nm); a lid over Pg blocks the LEDs there -> no glow (the smooth strip hypothesis)
    // Same units as the photon map after PhotonToIrradiance (LED intensity units / mm^2). Returns N x N in iris uv.
    public static float[] Indirect(Eye e, Vector3[] ledsEye, float[] ledPower, float beamHalfDeg, float aimUp, int N, int spp,
                                   float skinAlb, float cupAlb, float scleraT, bool lashes, bool lid, System.Random rng, out string stats)
    {
        float nExp = Mathf.Log(0.5f) / Mathf.Log(Mathf.Cos(beamHalfDeg * Mathf.Deg2Rad));
        var apexP = new Vector3(0, aimUp, -e.apex); var axes = ledsEye.Select(L => (apexP - L).normalized).ToArray();
        int maskOcc = (1 << LayerHead) | (1 << LayerShell);
        float ELed(Vector3 P, Vector3 n)   // Eye frame point + outward normal
        {
            float E = 0;
            for (int li = 0; li < ledsEye.Length; li++)
            {
                var toL = ledsEye[li] - P; float d2 = toL.sqrMagnitude, d = Mathf.Sqrt(d2); var u = toL / d;
                float c = Vector3.Dot(n, u); if (c <= 0) continue;
                float beam = Mathf.Pow(Mathf.Max(0, Vector3.Dot(-u, axes[li])), nExp); if (beam <= 0) continue;
                var wP = e.eye.TransformPoint(P + n * 0.03f); var wL = e.eye.TransformPoint(ledsEye[li]);
                if (lid && Physics.Raycast(wP, (wL - wP).normalized, (wL - wP).magnitude - 0.05f, maskOcc)) continue;
                E += ledPower[li] * beam * c / d2;
            }
            return E;
        }
        var Eo = new float[N * N]; int nAir = 0, nScl = 0, nDark = 0, nTot = 0;
        float uvToLoc = 2 * e.uvScale * e.irisRos;
        for (int iy = 0; iy < N; iy++)
            for (int ix = 0; ix < N; ix++)
            {
                float u = (ix + 0.5f) / N, v = (iy + 0.5f) / N;
                var pW = e.iris.TransformPoint(new Vector3((u - 0.5f) * uvToLoc, (v - 0.5f) * uvToLoc, 0)); var p = e.eye.InverseTransformPoint(pW);
                if (new Vector2(p.x, p.y).magnitude > e.irisRmm * 1.02f || InPupil(e, p)) continue;
                if (e.scan != null && e.scan.iris != null && ScanEye.Hit(e, e.scan.iris, 2, new Vector3(p.x, p.y, -e.apex - 1f), Vector3.forward, out float ti, out _)) p = new Vector3(p.x, p.y, -e.apex - 1f + ti);
                double sum = 0;
                for (int k = 0; k < spp; k++)
                {
                    // cosine-weighted direction about -z (toward the cornea)
                    float r1 = (float)rng.NextDouble(), r2 = (float)rng.NextDouble(), rr = Mathf.Sqrt(r1), ph = 2 * Mathf.PI * r2;
                    var d = new Vector3(rr * Mathf.Cos(ph), rr * Mathf.Sin(ph), -Mathf.Sqrt(Mathf.Max(0, 1 - r1)));
                    nTot++; float L = 0;
                    bool toScl = false; Vector3 p3 = Vector3.zero, d3 = Vector3.zero; float T = 1;
                    if (!HitPosterior(e, p + d * 1e-3f, d, out var t1, out var n1)) toScl = true;
                    else
                    {
                        var p1 = p + d * (t1 + 1e-3f); if (new Vector2(p1.x, p1.y).magnitude > e.hMax) toScl = true;
                        else if (!Refract(d, n1, e.nA, e.nC, out var d1)) toScl = true;
                        else
                        {
                            T *= 1 - Fresnel(Mathf.Abs(Vector3.Dot(d, n1)), e.nA, e.nC);
                            if (!HitAnterior(e, p1, d1, out var t2, out var n2)) toScl = true;
                            else
                            {
                                var p2 = p1 + d1 * t2; float ci = Mathf.Abs(Vector3.Dot(d1, n2));
                                if (!Refract(d1, n2, e.nC, 1f, out d3)) { nDark++; continue; }          // total internal reflection
                                T *= 1 - Fresnel(ci, e.nC, 1f); p3 = p2;
                            }
                        }
                    }
                    if (toScl)
                    {
                        // into the limbus / sclera: glow of the outer globe surface where the ray meets it
                        var oc = p; float b = Vector3.Dot(oc, d), c = oc.sqrMagnitude - 144f, disc = b * b - c;
                        if (disc < 0) { nDark++; continue; }
                        var pg = p + d * (-b + Mathf.Sqrt(disc)); var ng = pg.normalized;
                        L = scleraT / Mathf.PI * ELed(pg + ng * 0.02f, ng); nScl++;
                    }
                    else
                    {
                        var wO = e.eye.TransformPoint(p3 + d3 * 0.01f); var wD = e.eye.TransformDirection(d3).normalized;
                        int mask = maskOcc | (lashes ? (1 << LayerLash) : 0) | (lid ? 0 : 0);
                        var hits = Physics.RaycastAll(wO, wD, 300f, mask); System.Array.Sort(hits, (x, y) => x.distance.CompareTo(y.distance));
                        float tr = 1;
                        foreach (var h in hits)
                        {
                            int l = h.collider.gameObject.layer;
                            if (l == LayerLash) { tr *= e.lashT; continue; }
                            if (!lid && l == LayerHead) continue;
                            var P = e.eye.InverseTransformPoint(h.point); var n = e.eye.InverseTransformDirection(h.normal).normalized;
                            if (Vector3.Dot(n, e.eye.InverseTransformDirection(wD)) > 0) n = -n;
                            float alb = l == LayerShell ? cupAlb : skinAlb;
                            L = tr * alb / Mathf.PI * ELed(P, n); break;
                        }
                        if (L > 0) nAir++; else nDark++;
                    }
                    sum += T * L;
                }
                Eo[iy * N + ix] = (float)(Mathf.PI * sum / spp);
            }
        stats = $"indirect: {nTot} rays, {nAir} to lit surfaces in front, {nScl} into the sclera/limbus, {nDark} dark";
        return Eo;
    }

    public static float[] Blur(float[] m, int N, int r)
    {
        var o = new float[m.Length]; var t = new float[m.Length];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { float s = 0; int c = 0; for (int d = -r; d <= r; d++) { int xx = x + d; if (xx < 0 || xx >= N) continue; s += m[y * N + xx]; c++; } t[y * N + x] = s / c; }
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { float s = 0; int c = 0; for (int d = -r; d <= r; d++) { int yy = y + d; if (yy < 0 || yy >= N) continue; s += t[yy * N + x]; c++; } o[y * N + x] = s / c; }
        return o;
    }
    public static float Sample(float[] m, int N, Vector2 uv) { int x = Mathf.Clamp((int)(uv.x * N), 0, N - 1), y = Mathf.Clamp((int)(uv.y * N), 0, N - 1); return m[y * N + x]; }
}
