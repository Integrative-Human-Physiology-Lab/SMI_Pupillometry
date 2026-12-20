// GlintOptics.cs -- first-Purkinje glints on the cornea sphere (Plan 2, Task 4), occlusion by head/lid/lashes.
// The camera is the virtual (mirrored) camera at (0, 0, -distMm) looking along +z. A glint of an LED at L is the point
// P on the cornea sphere where the camera ray reflects toward L; solved by Gauss-Newton on the frame pixel (2 unknowns),
// started at the sphere point bisecting the camera and LED directions. Returns the frame pixel or null (no solution,
// glint off the cornea cap, or the reflected/viewing path blocked by an occluder).
using System.Collections.Generic;
using UnityEngine;

public static class GlintOptics
{
    // reflection residual for frame pixel uv: angle-ish (unit-vector difference) between the reflected ray and P->L
    static Vector3 Resid(Vector2 uv, Vector3 led, EyeGeometry.Cam c, Vector2 eyeUv, Vector3 cc, float R, out Vector3 P, out bool hit)
    {
        var r = EyeGeometry.FrameToRay(uv, c, eyeUv);
        var oc = r.origin - cc; float b = Vector3.Dot(r.direction, oc), disc = b * b - (oc.sqrMagnitude - R * R);
        hit = disc >= 0; P = Vector3.zero;
        if (!hit) return new Vector3(1, 1, 1);
        float t = -b - Mathf.Sqrt(disc);
        P = r.origin + t * r.direction;
        var n = (P - cc) / R;
        var refl = r.direction - 2f * Vector3.Dot(r.direction, n) * n;
        return refl.normalized - (led - P).normalized;
    }

    public static Vector2? GlintP1Sphere(Vector3 led, EyeGeometry.Cam c, Vector2 eyeUv, Vector2 gaze, EyeOptics eye, out Vector3 surface)
    {
        var cc = eye.CorneaCentrePos(gaze); float R = eye.corneaR;
        var camPos = new Vector3(0, 0, -c.distMm);
        // start: the sphere normal bisecting the directions to the camera and to the LED
        var nb = ((camPos - cc).normalized + (led - cc).normalized).normalized;
        var uv = EyeGeometry.ModelToFrame(cc + R * nb, c, eyeUv);
        surface = Vector3.zero;
        for (int it = 0; it < 30; it++)
        {
            var f0 = Resid(uv, led, c, eyeUv, cc, R, out var P, out bool hit);
            if (!hit) return null;
            const float h = 0.05f;
            var fu = (Resid(uv + new Vector2(h, 0), led, c, eyeUv, cc, R, out _, out _) - f0) / h;
            var fv = (Resid(uv + new Vector2(0, h), led, c, eyeUv, cc, R, out _, out _) - f0) / h;
            // least squares 3x2: [fu fv] d = -f0
            float a11 = Vector3.Dot(fu, fu), a12 = Vector3.Dot(fu, fv), a22 = Vector3.Dot(fv, fv);
            float b1 = -Vector3.Dot(fu, f0), b2 = -Vector3.Dot(fv, f0), det = a11 * a22 - a12 * a12;
            if (Mathf.Abs(det) < 1e-20f) break;
            var d = new Vector2((a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det);
            uv += d;
            surface = P;
            if (d.magnitude < 1e-4f) break;
        }
        var fin = Resid(uv, led, c, eyeUv, cc, R, out surface, out bool ok);
        if (!ok || fin.magnitude > 1e-3f) return null;
        // must be on the cornea cap (in front of the limbus plane), not on the hidden part of the sphere
        var g = EyeGeometry.GazeDir(gaze.x, gaze.y);
        if (Vector3.Dot(surface, g) < eye.LimbusZ) return null;
        return uv;
    }

    // true if the LED->P or P->camera segment hits any occluder collider
    public static bool Occluded(Vector3 P, Vector3 led, Vector3 camPos, IList<Collider> occ)
    {
        if (occ == null || occ.Count == 0) return false;
        foreach (var seg in new[] { (P, led), (P, camPos) })
        {
            var d = seg.Item2 - seg.Item1; float len = d.magnitude; var ray = new Ray(seg.Item1 + d / len * 0.05f, d / len);
            foreach (var col in occ) if (col != null && col.Raycast(ray, out _, len - 0.05f)) return true;
        }
        return false;
    }

    public static Vector2? GlintP1(Vector3 led, EyeGeometry.Cam c, Vector2 eyeUv, Vector2 gaze, EyeOptics eye, IList<Collider> occ)
    {
        var uv = GlintP1Sphere(led, c, eyeUv, gaze, eye, out var P);
        if (uv == null) return null;
        if (Occluded(P, led, new Vector3(0, 0, -c.distMm), occ)) return null;
        return uv;
    }
}
